from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from level1.synth import Camera
from level2.io_schema import BallTrack
from level2.synth import G, ball_positions
from level3.data import load_manifest, prepare_demo, prepare_tracknet, reference_from_labels
from level3.io_schema import BounceEvent, BounceReference, BounceResult, ReferenceEvent


def _labels() -> pd.DataFrame:
    return pd.DataFrame({"frame": [4, 1, 0, 3, 2], "status": [2, 2, 0, 0, 2],
                         "visibility": [1, 0, 1, 1, 0], "x": [9, np.nan, 5, 8, np.nan],
                         "y": [4, np.nan, 2, 3, np.nan]})


def test_reference_uses_invisible_status_and_groups_adjacent_frames():
    reference = reference_from_labels("rally", _labels(), 25, 5, "game1", "dev")
    assert [event.frame for event in reference.events] == [1.5, 4.0]
    assert [event.t_sec for event in reference.events] == pytest.approx([1.5 / 25, 4 / 25])
    assert reference.source == "ground_truth"


def test_complete_nonbounce_annotations_form_a_negative_reference():
    labels = _labels()
    labels["status"] = [0, 1, 0, 1, 0]
    reference = reference_from_labels("rally", labels, 30, 5, "game1", "dev")
    assert reference.events == []


@pytest.mark.parametrize("defect", ["missing_column", "nan", "unknown", "missing_frame", "duplicate_frame", "fractional_frame"])
def test_incomplete_annotations_are_not_negative_examples(defect):
    labels = _labels()
    if defect == "missing_column":
        labels = labels.drop(columns="status")
    elif defect == "nan":
        labels.loc[0, "status"] = np.nan
    elif defect == "unknown":
        labels.loc[0, "status"] = 3
    elif defect == "missing_frame":
        labels = labels.iloc[:-1]
    elif defect == "duplicate_frame":
        labels.loc[0, "frame"] = labels.loc[1, "frame"]
    else:
        labels["frame"] = labels["frame"].astype(float)
        labels.loc[0, "frame"] = 3.5
    with pytest.raises(ValueError, match="annotations"):
        reference_from_labels("rally", labels, 30, 5, "game1", "dev")


def _write_manifest(path: Path, cases: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": "1.0", "cases": cases}), encoding="utf-8")
    return path


def _case(clip_id="a", group_id="scene1", split="dev") -> dict:
    return {"clip_id": clip_id, "track": f"tracks/{clip_id}.csv", "reference": None,
            "group_id": group_id, "split": split}


def test_manifest_resolves_paths_without_reading_tracks(tmp_path):
    row = _case()
    row["reference"] = "references/a.json"
    path = _write_manifest(tmp_path / "outputs" / "manifest.json", [row])
    case, = load_manifest(path)
    assert case.track == path.parent / "tracks/a.csv"
    assert case.reference == path.parent / "references/a.json"
    assert not case.track.exists()


@pytest.mark.parametrize("cases, message", [
    ([_case(), _case("b", split="eval")], "both dev and eval"),
    ([_case(), _case()], "duplicate clip_id"),
    ([_case("../outside")], "unsafe clip_id"),
    ([_case(split="train")], "split"),
])
def test_manifest_rejects_leakage_duplicates_and_unsafe_names(tmp_path, cases, message):
    path = _write_manifest(tmp_path / "outputs" / "manifest.json", cases)
    with pytest.raises(ValueError, match=message):
        load_manifest(path)


def test_fractional_schema_roundtrip_preserves_provenance_and_real_times(tmp_path):
    result = BounceResult("clip", 30, 12, "synthetic", "bounce_detected",
                          [BounceEvent(3.5, 1.234, (4.25, 6.75), 90.5, 120.5)],
                          reason="localized impulse", n_detected=10, evaluated_frame_range=(1, 10),
                          config_hash="abc", git_commit="123")
    path = result.save(tmp_path / "outputs" / "result.json")
    assert BounceResult.load(path) == result
    reference = BounceReference("clip", 30, 12, [ReferenceEvent(3.45, 1.23)], "scene", "eval", "synthetic")
    assert BounceReference.load(reference.save(tmp_path / "outputs" / "reference.json")) == reference
    assert json.loads(path.read_text())["events"][0]["frame"] == 3.5


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_schemas_reject_nonfinite_data(value):
    with pytest.raises(ValueError):
        ReferenceEvent(value, 0)
    with pytest.raises(ValueError):
        BounceEvent(0, 0, (0, value), 1, 30)
    with pytest.raises(ValueError):
        BounceReference("clip", value, 5, [], "game1", "dev", "ground_truth")


def test_schema_load_and_save_validate_mutable_values(tmp_path):
    path = tmp_path / "outputs" / "result.json"
    result = BounceResult("clip", 30, 5, "tracker", "no_bounce")
    result.save(path)
    original = path.read_text()
    result.fps = float("nan")
    with pytest.raises(ValueError):
        result.save(path)
    assert path.read_text() == original
    path.write_text(original.replace('"fps": 30', '"fps": NaN'))
    with pytest.raises(ValueError, match="nonfinite"):
        BounceResult.load(path)
    payload = json.loads(original)
    payload["schema_version"] = "999"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="version"):
        BounceResult.load(path)


def test_schema_rejects_outside_frames_and_inconsistent_status():
    with pytest.raises(ValueError, match="frame range"):
        BounceReference("clip", 30, 5, [ReferenceEvent(5, 0.1)], "game1", "dev", "ground_truth")
    with pytest.raises(ValueError, match="requires events"):
        BounceResult("clip", 30, 5, "tracker", "bounce_detected")
    with pytest.raises(ValueError, match="requires events"):
        BounceResult("clip", 30, 5, "tracker", "no_bounce", [BounceEvent(2, 0.1, (2, 3), 50, 90)])
    with pytest.raises(ValueError, match="within the clip"):
        BounceResult("clip", 30, 5, "tracker", "unknown", evaluated_frame_range=(0, 5))


def _tracknet_fixture(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "inputs"
    clip = root / "game1" / "Clip2"
    clip.mkdir(parents=True)
    # Frame numbers are not CSV row indices and need not be contiguous.
    for filename in ("0047.jpg", "0003.jpg", "0011.jpg"):
        (clip / filename).touch()
    pd.DataFrame({"File Name": ["0047.jpg", "0011.jpg", "0003.jpg"],
                  "Visibility": [1, 1, 0], "X": [47, 11, 3], "Y": [9, 8, 7],
                  "Trajectory Pattern": [2, 0, 2]}).to_csv(clip / "Label.csv", index=False)
    splits = tmp_path / "inputs" / "splits.yaml"
    splits.write_text("tracknet:\n  dev: [game1]\n  eval: [game2]\ntcd:\n  tune: train\n  eval: val\n")
    return root, splits


def test_tracknet_preserves_frame_filename_order_and_separate_reference(tmp_path):
    root, splits = _tracknet_fixture(tmp_path)
    manifest = prepare_tracknet(root, tmp_path / "outputs", "dev", fps=25, splits_path=splits)
    case, = load_manifest(manifest)
    track = BallTrack.load(case.track)
    reference = BounceReference.load(case.reference)
    assert track.df["frame"].tolist() == [0, 1, 2]
    assert track.df["state"].tolist() == ["none", "detected", "detected"]
    assert track.df.loc[1:, "x_raw"].tolist() == [11, 47]
    assert track.df["t_sec"].tolist() == pytest.approx([0, 1 / 25, 2 / 25])
    assert [event.frame for event in reference.events] == [0, 2]
    assert (case.group_id, case.split, track.source) == ("game1", "dev", "ground_truth")
    assert "events" not in json.loads(manifest.read_text())["cases"][0]


def test_tracknet_rejects_missing_status_and_missing_requested_games(tmp_path):
    root, splits = _tracknet_fixture(tmp_path)
    with pytest.raises(FileNotFoundError, match="game2"):
        prepare_tracknet(root, tmp_path / "outputs" / "eval", "eval", splits_path=splits)
    labels_path = root / "game1" / "Clip2" / "Label.csv"
    pd.read_csv(labels_path).drop(columns="Trajectory Pattern").to_csv(labels_path, index=False)
    with pytest.raises(ValueError, match="event status"):
        prepare_tracknet(root, tmp_path / "outputs" / "dev", "dev", splits_path=splits)
    assert not (tmp_path / "outputs" / "dev" / "manifest.json").exists()


def test_tracknet_rejects_group_split_overlap_and_invalid_limit(tmp_path):
    root, splits = _tracknet_fixture(tmp_path)
    splits.write_text("tracknet:\n  dev: [game1]\n  eval: [game1]\n")
    with pytest.raises(ValueError, match="leakage"):
        prepare_tracknet(root, tmp_path / "outputs", "dev", splits_path=splits)
    with pytest.raises(ValueError, match="positive integer"):
        prepare_tracknet(root, tmp_path / "outputs", "dev", splits_path=splits, limit=0)


def test_tracknet_limit_is_deterministic_and_does_not_hide_missing_games(tmp_path):
    root, splits = _tracknet_fixture(tmp_path)
    original = root / "game1" / "Clip2"
    earlier = root / "game1" / "Clip1"
    earlier.mkdir()
    for frame in original.glob("*.jpg"):
        (earlier / frame.name).touch()
    (earlier / "Label.csv").write_bytes((original / "Label.csv").read_bytes())
    first = prepare_tracknet(root, tmp_path / "outputs" / "first", "dev", splits_path=splits, limit=1)
    second = prepare_tracknet(root, tmp_path / "outputs" / "second", "dev", splits_path=splits, limit=1)
    first_case, = load_manifest(first)
    second_case, = load_manifest(second)
    assert first_case.clip_id == second_case.clip_id == "game1_Clip1"
    assert first_case.track.read_bytes() == second_case.track.read_bytes()
    splits.write_text("tracknet:\n  dev: [game1, game3]\n  eval: [game2]\n")
    with pytest.raises(FileNotFoundError, match="game3"):
        prepare_tracknet(root, tmp_path / "outputs" / "missing", "dev", splits_path=splits, limit=1)


def test_demo_is_deterministic_group_disjoint_and_physically_projected(tmp_path):
    first = prepare_demo(tmp_path / "outputs" / "first")
    second = prepare_demo(tmp_path / "outputs" / "second")
    cases = load_manifest(first)
    assert first.read_bytes() == second.read_bytes()
    assert (first.parent / "metadata.json").read_bytes() == (second.parent / "metadata.json").read_bytes()
    groups = {split: {case.group_id for case in cases if case.split == split} for split in ("dev", "eval")}
    assert all(groups.values()) and groups["dev"].isdisjoint(groups["eval"])
    metadata = json.loads((first.parent / "metadata.json").read_text())
    by_id = {case.clip_id: case for case in cases}
    for scene in metadata["scenes"]:
        camera = Camera(**{name: np.asarray(value) for name, value in scene["camera"].items()})
        positives, negatives = 0, 0
        for crop in scene["crops"]:
            case = by_id[crop["clip_id"]]
            track = BallTrack.load(case.track)
            reference = BounceReference.load(case.reference)
            assert case.group_id == scene["group_id"] and case.split == scene["split"]
            assert track.source == reference.source == "synthetic"
            assert case.track.read_bytes() == (second.parent / "tracks" / case.track.name).read_bytes()
            assert case.reference.read_bytes() == (second.parent / "references" / case.reference.name).read_bytes()
            times = crop["start_sec"] + np.arange(crop["n_frames"]) / track.fps
            positions = ball_positions(times, np.asarray(scene["start"]), np.asarray(scene["bounce_xy"]),
                                       scene["tb"], scene["e"], scene["mu"])
            projected, depth = camera.project(positions)
            np.testing.assert_allclose(track.df[["x_raw", "y_raw"]].to_numpy(), projected, atol=0.00051)
            assert (depth > 0).all()
            if reference.events:
                positives += 1
                event, = reference.events
                assert event.frame == pytest.approx((scene["tb"] - crop["start_sec"]) * track.fps)
                assert event.t_sec == pytest.approx(scene["tb"] - crop["start_sec"])
                assert not event.frame.is_integer()
                incoming_vz = (-scene["start"][2] - 0.5 * G * scene["tb"] ** 2) / scene["tb"] + G * scene["tb"]
                next_landing = scene["tb"] + 2 * scene["e"] * incoming_vz / G
                assert times[-1] < next_landing
            else:
                negatives += 1
                assert len(times) >= 12 and times[-1] < scene["tb"]
        assert positives and negatives


def test_preparation_refuses_existing_outputs(tmp_path):
    output = tmp_path / "outputs"
    prepare_demo(output)
    manifest_before = (output / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError, match="overwrite"):
        prepare_demo(output)
    assert (output / "manifest.json").read_bytes() == manifest_before




@pytest.mark.parametrize("existing_empty", [False, True])
def test_failed_preparation_publishes_nothing_and_can_retry(tmp_path, monkeypatch, existing_empty):
    root, splits = _tracknet_fixture(tmp_path)
    output = tmp_path / "outputs"
    if existing_empty:
        output.mkdir()
    original_save = BallTrack.save

    def save_then_fail(track, path):
        original_save(track, path)
        raise OSError("track write failed")

    with monkeypatch.context() as patch:
        patch.setattr(BallTrack, "save", save_then_fail)
        with pytest.raises(OSError, match="track write failed"):
            prepare_tracknet(root, output, "dev", fps=25, splits_path=splits)
    assert output.is_dir() == existing_empty
    if existing_empty:
        assert not list(output.iterdir())
    manifest = prepare_tracknet(root, output, "dev", fps=25, splits_path=splits)
    case, = load_manifest(manifest)
    track = BallTrack.load(case.track)
    assert track.df.loc[1:, "x_raw"].tolist() == [11, 47]
    assert [event.frame for event in BounceReference.load(case.reference).events] == [0, 2]
