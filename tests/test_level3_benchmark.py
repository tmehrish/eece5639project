from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from level1.synth import Camera
from level2.io_schema import BallTrack, STATE_DETECTED, STATE_NONE
from level2.synth import BALL_RADIUS_M, G
from level3.benchmark import _ballistic_positions, prepare_benchmark, prepare_public_annotations
from level3.data import load_manifest
from level3.io_schema import BounceReference


@pytest.fixture(scope="module")
def benchmark(tmp_path_factory):
    manifest = prepare_benchmark(tmp_path_factory.mktemp("benchmark") / "prepared", scenes_per_split=2)
    metadata = json.loads((manifest.parent / "metadata.json").read_text())
    return manifest, metadata, {case.clip_id: case for case in load_manifest(manifest)}


@pytest.mark.parametrize("fractional_frame", [16.137, 18.719])
def test_ball_center_meets_exact_fractional_contact_without_a_clamp(fractional_frame):
    tau = fractional_frame / 30.0
    contact = np.array([5.0, 17.0, -BALL_RADIUS_M])
    before = np.array([1.3, 5.5, 7.2])
    after = np.array([1.04, 4.4, -5.4])
    times = np.array([tau - 0.3, tau - 1e-7, tau, tau + 1e-7, tau + 0.4])
    positions = _ballistic_positions(times, tau, contact, before, after)
    dt = times - tau
    expected = np.vstack([contact + d * (before if d <= 0 else after) + [0, 0, 0.5 * G * d * d]
                          for d in dt])
    np.testing.assert_allclose(positions, expected, atol=1e-14)
    np.testing.assert_array_equal(positions[2], contact)
    assert np.all(positions[[0, 1, 3, 4], 2] < -BALL_RADIUS_M)
    np.testing.assert_allclose((positions[2] - positions[1]) / 1e-7, before, atol=1e-6)
    np.testing.assert_allclose((positions[3] - positions[2]) / 1e-7, after, atol=1e-6)


def test_benchmark_groups_phases_and_parameters_are_independent(benchmark):
    manifest, metadata, cases = benchmark
    groups = {split: {case.group_id for case in cases.values() if case.split == split} for split in ("dev", "eval")}
    assert len(cases) == 24 and len(groups["dev"]) == len(groups["eval"]) == 2
    assert groups["dev"].isdisjoint(groups["eval"])
    phases, cameras, speeds, restitutions = [], [], [], []
    for scene in metadata["scenes"]:
        members = [case for case in cases.values() if case.group_id == scene["group_id"]]
        assert len(members) == 6 and {case.split for case in members} == {scene["split"]}
        phases.append(scene["contact_frame"] % 1)
        cameras.append(json.dumps(scene["camera"], sort_keys=True))
        speeds.append(scene["trajectories"]["bounce"]["velocity_before"])
        restitutions.append(scene["restitution"])
    assert min(phases) > 0.1 and max(phases) < 0.9
    assert len(set(phases)) == len(phases) and np.ptp(phases) > 0.05
    assert len(set(cameras)) == len(cameras)
    assert len({tuple(speed) for speed in speeds}) == len(speeds)
    assert len(set(restitutions)) == len(restitutions)
    payload = json.loads(manifest.read_text())
    assert payload["schema_version"] == "1.0"
    assert all("events" not in row for row in payload["cases"])


def test_clean_projection_physics_and_negative_truth_agree(benchmark):
    _, metadata, cases = benchmark
    for scene in metadata["scenes"]:
        camera = Camera(**{key: np.asarray(value) for key, value in scene["camera"].items()})
        for item in scene["cases"]:
            case = cases[item["clip_id"]]
            track, reference = BallTrack.load(case.track), BounceReference.load(case.reference)
            assert track.source == reference.source == "synthetic"
            assert len(track.df) == 37
            shot = scene["trajectories"][item["trajectory"]]
            dt = np.arange(len(track.df)) / track.fps - shot["event_sec"]
            before, after = np.asarray(shot["velocity_before"]), np.asarray(shot["velocity_after"])
            world = np.asarray(shot["point"]) + dt[:, None] * np.where((dt <= 0)[:, None], before, after)
            world[:, 2] += 0.5 * G * dt ** 2
            assert np.all(world[:, 2] < -BALL_RADIUS_M)
            projected, depth = camera.project(world)
            assert np.all(depth > 0)
            if item["noise_sigma_px"] == 0 and not item["missing_frames"]:
                np.testing.assert_allclose(track.df[["x_raw", "y_raw"]], projected, atol=0.00051)
            if item["trajectory"] == "bounce":
                event, = reference.events
                assert event.frame == scene["contact_frame"]
                assert event.t_sec == scene["contact_sec"] == shot["event_sec"]
                assert event.frame == pytest.approx(event.t_sec * track.fps, abs=1e-13)
                assert shot["point"][2] == -BALL_RADIUS_M
                assert after[2] == pytest.approx(-scene["restitution"] * before[2])
                np.testing.assert_allclose(after[:2], scene["horizontal_retention"] * before[:2])
            else:
                assert reference.events == []
                assert shot["point"][2] < -2.0
                if item["trajectory"] == "apex":
                    np.testing.assert_array_equal(before, after)
                    assert before[2] == 0 and dt[0] < 0 < dt[-1]
                else:
                    assert np.linalg.norm(after - before) > 8


def test_corruptions_preserve_truth_and_original_time_axis(benchmark):
    _, metadata, cases = benchmark
    for scene in metadata["scenes"]:
        members = {item["case_type"]: item for item in scene["cases"]}
        clean_case = cases[members["clean_bounce"]["clip_id"]]
        clean = BallTrack.load(clean_case.track)
        clean_reference = BounceReference.load(clean_case.reference)
        for kind in ("noisy_bounce", "dropout_outlier_bounce", "long_occlusion_bounce"):
            item = members[kind]
            case = cases[item["clip_id"]]
            track, reference = BallTrack.load(case.track), BounceReference.load(case.reference)
            assert reference.events == clean_reference.events
            np.testing.assert_array_equal(track.df["frame"], clean.df["frame"])
            np.testing.assert_array_equal(track.df["t_sec"], clean.df["t_sec"])
            missing = item["missing_frames"]
            assert track.df.index[track.df["state"] == STATE_NONE].tolist() == missing
            if missing:
                absent = track.df.loc[missing]
                assert absent[["x", "y", "x_raw", "y_raw", "vx", "vy", "score"]].isna().all().all()
                assert (absent["track_id"] == -1).all()
            observed = track.df["state"] == STATE_DETECTED
            residual = track.df.loc[observed, ["x_raw", "y_raw"]].to_numpy() - clean.df.loc[observed, ["x_raw", "y_raw"]].to_numpy()
            if kind == "noisy_bounce":
                assert 0.2 < np.std(residual) < 1.2
            elif kind == "dropout_outlier_bounce":
                outlier, = item["outliers"]
                frame = outlier["frame"]
                delta = track.df.loc[frame, ["x_raw", "y_raw"]].to_numpy(float) - clean.df.loc[frame, ["x_raw", "y_raw"]].to_numpy(float)
                np.testing.assert_allclose(delta, outlier["offset_px"], atol=3.0)
                assert len(missing) == 2
            else:
                assert len(missing) > 10
                assert min(missing) < reference.events[0].frame < max(missing)
                assert min(missing) >= 5 and len(track.df) - max(missing) - 1 >= 5


def test_preparation_is_byte_deterministic(benchmark, tmp_path):
    original, _, cases = benchmark
    repeated = prepare_benchmark(tmp_path / "repeat", scenes_per_split=2)
    assert original.read_bytes() == repeated.read_bytes()
    assert (original.parent / "metadata.json").read_bytes() == (repeated.parent / "metadata.json").read_bytes()
    for case in cases.values():
        assert case.track.read_bytes() == (repeated.parent / "tracks" / case.track.name).read_bytes()
        assert case.reference.read_bytes() == (repeated.parent / "references" / case.reference.name).read_bytes()


@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_invalid_scene_counts_do_not_create_outputs(tmp_path, count):
    output = tmp_path / "prepared"
    with pytest.raises(ValueError, match="positive integer"):
        prepare_benchmark(output, count)
    assert not output.exists()


def _rows(game="game1", clip="ClipA", statuses=(0, 2, 2, 1, 0, 2)):
    rows = []
    for frame, status in enumerate(statuses, start=2):
        base = f"dataset/images/{game}/{clip}"
        rows.append({"path1": f"{base}/{frame:04d}.jpg", "path2": f"{base}/{frame-1:04d}.jpg",
                     "path3": f"{base}/{frame-2:04d}.jpg",
                     "gt_path": f"dataset/gaussian_heatmap/{game}/{clip}/{frame:04d}.jpg",
                     "x-coordinate": 100 + 2 * frame, "y-coordinate": 200 - frame,
                     "status": status, "visibility": 1})
    return rows


def _public_csvs(root: Path, rows: list[dict]) -> Path:
    root.mkdir()
    table = pd.DataFrame(rows)
    table.iloc[::2].iloc[::-1].to_csv(root / "labels_train.csv", index=False)
    table.iloc[1::2].iloc[::-1].to_csv(root / "labels_val.csv", index=False)
    return root


def test_public_merge_original_pixels_and_crop_references(tmp_path):
    rows = _rows()
    rows[2]["visibility"] = 0
    rows[2]["x-coordinate"] = rows[2]["y-coordinate"] = np.nan
    source = _public_csvs(tmp_path / "input", rows)
    manifest = prepare_public_annotations(source, tmp_path / "prepared", "dev")
    case, = load_manifest(manifest)
    track, reference = BallTrack.load(case.track), BounceReference.load(case.reference)
    assert track.source == reference.source == "ground_truth"
    np.testing.assert_array_equal(track.df["frame"], np.arange(6))
    np.testing.assert_allclose(track.df["t_sec"], np.arange(6) / 30, atol=0.00051)
    np.testing.assert_allclose(track.df.loc[0, ["x_raw", "y_raw"]].to_numpy(float), [104, 198])
    assert track.df.loc[2, "state"] == STATE_NONE
    assert track.df.loc[2, ["x_raw", "y_raw"]].isna().all()
    assert [event.frame for event in reference.events] == [1.5, 5.0]
    assert [event.t_sec for event in reference.events] == pytest.approx([1.5 / 30, 5.0 / 30])
    metadata = json.loads((manifest.parent / "metadata.json").read_text())
    span, = metadata["cases"]
    assert span["original_start_frame"] == 2 and span["original_end_frame"] == 7
    assert span["original_time_offset_sec"] == 2 / 30
    assert span["first_annotated_path"].endswith("/0002.jpg")
    assert span["last_annotated_path"].endswith("/0007.jpg")
    for item in metadata["sources"]:
        assert item["sha256"] == hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest()
    assert not list(tmp_path.rglob("*.jpg"))


def test_public_splits_use_actual_matches_not_shuffled_csv_partition(tmp_path):
    rows = _rows("game1", "ClipA") + _rows("game7", "ClipB", (0, 1, 0, 0, 0, 0))
    source = _public_csvs(tmp_path / "input", rows)
    dev = load_manifest(prepare_public_annotations(source, tmp_path / "dev", "dev"))
    evaluation = load_manifest(prepare_public_annotations(source, tmp_path / "eval", "eval"))
    assert {case.group_id for case in dev} == {"game1"}
    assert {case.group_id for case in evaluation} == {"game7"}
    assert all(len(BallTrack.load(case.track).df) == 6 for case in dev + evaluation)
    assert BounceReference.load(evaluation[0].reference).events == []


def test_public_limit_uses_complete_subset_but_never_positive_only(tmp_path):
    rows = (_rows(clip="ClipA", statuses=(0, np.nan, 0, 0))
            + _rows(clip="ClipB", statuses=(0, 1, 0, 0))
            + _rows(clip="ClipC", statuses=(0, 2, 0, 2)))
    source = _public_csvs(tmp_path / "input", rows)
    manifest = prepare_public_annotations(source, tmp_path / "prepared", "dev", limit=1)
    case, = load_manifest(manifest)
    assert case.clip_id == "game1_ClipB"
    assert BounceReference.load(case.reference).events == []
    metadata = json.loads((manifest.parent / "metadata.json").read_text())
    assert metadata["eligible_clips_before_limit"] == 2
    assert metadata["excluded_clips"] == [{"original_clip": "game1/ClipA", "reason": "missing_or_unknown_status",
                                           "invalid_status_rows": 1, "observed_rows": 4}]


@pytest.mark.parametrize("defect, message", [
    ("conflict", "conflicting duplicate"), ("gap", "contiguous"), ("prefix", "original frame 2"),
    ("wrong_gt", "disagree"), ("wrong_previous", "disagree"),
    ("missing_xy", "finite coordinates"), ("visibility", "visibility"),
])
def test_public_rejects_conflicts_gaps_and_unsupported_observations(tmp_path, defect, message):
    rows = _rows()
    if defect == "conflict":
        rows.append({**rows[0], "x-coordinate": 999})
    elif defect == "gap":
        rows.pop(2)
    elif defect == "prefix":
        rows.pop(0)
    elif defect == "wrong_gt":
        rows[0]["gt_path"] = rows[1]["gt_path"]
    elif defect == "wrong_previous":
        rows[0]["path2"] = rows[0]["path1"]
    elif defect == "missing_xy":
        rows[0]["x-coordinate"] = np.nan
    else:
        rows[0]["visibility"] = 9
    source = _public_csvs(tmp_path / "input", rows)
    output = tmp_path / "prepared"
    with pytest.raises(ValueError, match=message):
        prepare_public_annotations(source, output, "dev")
    assert not output.exists()


def test_public_identical_duplicate_is_not_a_second_frame(tmp_path):
    rows = _rows()
    source = _public_csvs(tmp_path / "input", rows + [dict(rows[0])])
    manifest = prepare_public_annotations(source, tmp_path / "prepared", "dev")
    case, = load_manifest(manifest)
    assert len(BallTrack.load(case.track).df) == 6
    assert len(BounceReference.load(case.reference).events) == 2
    metadata = json.loads((manifest.parent / "metadata.json").read_text())
    assert metadata["cases"][0]["identical_duplicate_rows_removed"] == 1


def test_public_missing_status_cannot_become_negative_truth(tmp_path):
    source = _public_csvs(tmp_path / "input", _rows(statuses=(np.nan, 0, 0)))
    output = tmp_path / "prepared"
    with pytest.raises(ValueError, match="no complete annotated suffixes"):
        prepare_public_annotations(source, output, "dev")
    assert not output.exists()


@pytest.mark.parametrize("public", [False, True])
def test_fresh_output_guard_preserves_existing_files(tmp_path, public):
    output = tmp_path / "prepared"
    output.mkdir()
    sentinel = output / "important.txt"
    sentinel.write_text("do not overwrite")
    with pytest.raises(FileExistsError, match="overwrite"):
        if public:
            prepare_public_annotations(tmp_path / "not-read", output, "dev")
        else:
            prepare_benchmark(output)
    assert sentinel.read_text() == "do not overwrite"
    assert list(output.iterdir()) == [sentinel]
