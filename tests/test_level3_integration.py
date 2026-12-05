from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from level2.io_schema import track_from_labels
from level3.fit import detect_bounces_piecewise
from level3.integration import PairCase, align_pair, load_pair_manifest, save_pair_manifest


def _case(tmp_path, **changes):
    fields = dict(clip_id="game1_Clip11", tracker=tmp_path / "tracker.csv",
                  oracle=tmp_path / "oracle.csv", reference=tmp_path / "reference.json",
                  group_id="game1", split="dev", domain="real_video",
                  tracker_start_frame=0, oracle_start_frame=2, image_size=(1280, 720))
    fields.update(changes)
    return PairCase(**fields)


def _track(n, *, source="tracker", times=None, xy=None):
    if xy is None:
        xy = np.column_stack((100 + np.arange(n), 200 + 2 * np.arange(n)))
    labels = pd.DataFrame({"frame": np.arange(n), "x": xy[:, 0], "y": xy[:, 1]})
    track = track_from_labels("game1_Clip11", labels, 30.0, source=source)
    if times is not None:
        track.df["t_sec"] = np.asarray(times)
    return track


def _row(**changes):
    row = dict(clip_id="game1_Clip11", tracker="tracker.csv", oracle="oracle.csv",
               reference="reference.json", group_id="game1", split="dev",
               domain="real_video", tracker_start_frame=0, oracle_start_frame=2,
               image_size=[1280, 720])
    row.update(changes)
    return row


def _manifest(tmp_path, rows, **changes):
    payload = {"schema_version": "1.0", "cases": rows}
    payload.update(changes)
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_tracknet_suffix_aligns_full_frame_zero_tracker_to_original_two_through_315(tmp_path):
    tracker = _track(320, times=12 + np.arange(320) / 30)
    oracle = _track(314, source="ground_truth", times=0.125 + np.arange(314) / 30)
    pair = align_pair(_case(tmp_path), tracker, oracle)

    assert len(pair.tracker.df) == len(pair.oracle.df) == 314
    np.testing.assert_array_equal(pair.tracker.df["frame"], np.arange(314))
    np.testing.assert_array_equal(pair.tracker.df["x_raw"], tracker.df["x_raw"].iloc[2:316])
    np.testing.assert_allclose(pair.tracker.df["t_sec"], oracle.df["t_sec"], atol=1e-12)
    assert pair.alignment["original_start_frame"] == 2
    assert pair.alignment["original_end_frame"] == 315
    assert pair.alignment["n_frames"] == 314
    assert pair.alignment["tracker_slice_start"] == 2
    assert pair.alignment["tracker_time_origin_sec"] == pytest.approx(12 + 2 / 30)
    assert pair.alignment["oracle_time_origin_sec"] == 0.125
    assert pair.alignment["max_timestamp_difference_sec"] < 1e-12
    assert pair.alignment["timestamp_tolerance_sec"] == 0.002
    json.dumps(pair.alignment, allow_nan=False)


def test_explicit_already_cropped_tracker_origin_is_not_cropped_twice(tmp_path):
    oracle = _track(314, source="ground_truth", times=np.arange(314) / 30)
    xy = np.column_stack((102 + np.arange(314), 204 + 2 * np.arange(314)))
    tracker = _track(314, xy=xy, times=2 / 30 + np.arange(314) / 30)
    pair = align_pair(_case(tmp_path, tracker_start_frame=2), tracker, oracle)
    np.testing.assert_array_equal(pair.tracker.df["x_raw"], tracker.df["x_raw"])
    assert pair.alignment["tracker_slice_start"] == 0
    assert pair.alignment["original_end_frame"] == 315


def test_preserves_missing_predicted_ids_and_metadata_without_mutating_inputs(tmp_path):
    tracker = _track(9, times=20 + np.arange(9) / 30)
    oracle = _track(5, source="ground_truth", times=0.2 + np.arange(5) / 30)
    tracker.df.loc[3, ["x_raw", "y_raw"]] = np.nan
    tracker.df.loc[3, "state"] = "predicted"
    tracker.df.loc[3, "track_id"] = 11
    tracker.df.loc[4, ["x", "y", "x_raw", "y_raw"]] = np.nan
    tracker.df.loc[4, "state"] = "none"
    tracker.df.loc[4, "track_id"] = -1
    tracker.df.loc[5:6, "track_id"] = 12
    tracker.court_prior = True
    tracker.config_hash = "config-proof"
    tracker.git_commit = "producer-proof"
    tracker.df.index = np.arange(9) + 100
    tracker_before, oracle_before = tracker.df.copy(deep=True), oracle.df.copy(deep=True)
    tracker_meta, oracle_meta = tracker.meta(), oracle.meta()

    pair = align_pair(_case(tmp_path), tracker, oracle)
    expected = tracker_before.iloc[2:7].reset_index(drop=True)
    pd.testing.assert_frame_equal(pair.tracker.df.drop(columns=["frame", "t_sec"]),
                                  expected.drop(columns=["frame", "t_sec"]))
    assert pair.tracker.df["state"].tolist() == ["detected", "predicted", "none", "detected", "detected"]
    assert pair.tracker.df["track_id"].tolist() == [0, 11, -1, 12, 12]
    assert pair.tracker.raw_points()[0].tolist() == [0, 3, 4]
    assert pair.tracker.meta() == tracker_meta
    assert pair.oracle is oracle
    pd.testing.assert_frame_equal(tracker.df, tracker_before)
    pd.testing.assert_frame_equal(oracle.df, oracle_before)
    assert tracker.meta() == tracker_meta
    assert oracle.meta() == oracle_meta
    pair.tracker.df.loc[0, "x_raw"] = -500
    pd.testing.assert_frame_equal(tracker.df, tracker_before)


@pytest.mark.parametrize("tracker_start,n", [(0, 315), (3, 314), (0, 314), (100, 400)])
def test_refuses_partial_prefix_suffix_or_disjoint_reference_coverage(tmp_path, tracker_start, n):
    with pytest.raises(ValueError, match="entire oracle original-frame span"):
        align_pair(_case(tmp_path, tracker_start_frame=tracker_start), _track(n),
                   _track(314, source="ground_truth"))


@pytest.mark.parametrize("tracker_source,oracle_source,domain", [
    ("ground_truth", "ground_truth", "real_video"),
    ("synthetic", "synthetic", "synthetic_render"),
    ("tracker", "synthetic", "real_video"),
    ("tracker", "tracker", "synthetic_render"),
])
def test_rejects_source_or_domain_relabeling(tmp_path, tracker_source, oracle_source, domain):
    with pytest.raises(ValueError, match="source"):
        align_pair(_case(tmp_path, domain=domain), _track(8, source=tracker_source),
                   _track(4, source=oracle_source))


@pytest.mark.parametrize("source", ["synthetic", "ground_truth"])
def test_synthetic_render_accepts_known_render_positions_but_still_requires_tracker(tmp_path, source):
    pair = align_pair(_case(tmp_path, domain="synthetic_render"), _track(8),
                      _track(4, source=source))
    assert pair.oracle.source == source
    assert pair.tracker.source == "tracker"
    assert pair.alignment["domain"] == "synthetic_render"


@pytest.mark.parametrize("side", ["tracker", "oracle"])
def test_rejects_mismatched_clip_identity(tmp_path, side):
    tracker, oracle = _track(8), _track(4, source="ground_truth")
    {"tracker": tracker, "oracle": oracle}[side].clip_id = "other_clip"
    with pytest.raises(ValueError, match="clip IDs"):
        align_pair(_case(tmp_path), tracker, oracle)


@pytest.mark.parametrize("fps", [0, -30, float("nan"), float("inf"), 29.97, 30.0001])
@pytest.mark.parametrize("side", ["tracker", "oracle"])
def test_rejects_bad_or_different_fps(tmp_path, side, fps):
    tracker, oracle = _track(8), _track(4, source="ground_truth")
    {"tracker": tracker, "oracle": oracle}[side].fps = fps
    with pytest.raises(ValueError, match="fps"):
        align_pair(_case(tmp_path), tracker, oracle)


@pytest.mark.parametrize("side,index,value", [
    ("tracker", 0, -0.01), ("tracker", 7, float("nan")),
    ("tracker", 1, 0.0), ("oracle", 1, float("inf")),
    ("oracle", 2, 0.0),
])
def test_validates_entire_source_clock_not_only_retained_tracker_rows(tmp_path, side, index, value):
    tracker, oracle = _track(8), _track(4, source="ground_truth")
    {"tracker": tracker, "oracle": oracle}[side].df.loc[index, "t_sec"] = value
    with pytest.raises(ValueError, match="timestamps"):
        align_pair(_case(tmp_path), tracker, oracle)


def test_validates_source_table_before_discarding_unretained_prefix(tmp_path):
    tracker = _track(8)
    tracker.df.loc[0, "x_raw"] = np.nan
    with pytest.raises(ValueError, match="detected rows"):
        align_pair(_case(tmp_path), tracker, _track(4, source="ground_truth"))


@pytest.mark.parametrize("drift", [0.003, -0.003])
def test_rejects_clocks_that_disagree_after_independent_origin_rebase(tmp_path, drift):
    tracker = _track(8)
    tracker.df.loc[5:, "t_sec"] += drift
    with pytest.raises(ValueError, match="timestamp difference"):
        align_pair(_case(tmp_path), tracker, _track(4, source="ground_truth"))


def test_tolerance_permits_serialization_error_without_replacing_measured_intervals(tmp_path):
    tracker_times = 10 + np.arange(8) / 30
    tracker_times[3:] += 0.001
    oracle_times = 0.5 + np.arange(4) / 30
    pair = align_pair(_case(tmp_path), _track(8, times=tracker_times),
                      _track(4, source="ground_truth", times=oracle_times))
    expected = tracker_times[2:6] - tracker_times[2] + oracle_times[0]
    np.testing.assert_array_equal(pair.tracker.df["t_sec"], expected)
    np.testing.assert_allclose(np.diff(pair.tracker.df["t_sec"]), np.diff(tracker_times[2:6]), atol=1e-15)
    assert not np.array_equal(pair.tracker.df["t_sec"], oracle_times)
    assert pair.alignment["max_timestamp_difference_sec"] == pytest.approx(0.001)
    with pytest.raises(ValueError, match="timestamp difference"):
        align_pair(_case(tmp_path), _track(8, times=tracker_times),
                   _track(4, source="ground_truth", times=oracle_times), timestamp_tolerance_sec=0.0005)


@pytest.mark.parametrize("tolerance", [-0.001, float("nan"), float("inf"), True])
def test_rejects_invalid_timestamp_tolerance(tmp_path, tolerance):
    with pytest.raises(ValueError, match="timestamp_tolerance_sec"):
        align_pair(_case(tmp_path), _track(8), _track(4, source="ground_truth"), tolerance)


def test_fractional_fitted_contact_uses_aligned_irregular_clock_and_original_frame(tmp_path):
    relative_times = np.r_[0.0, np.cumsum(np.resize([0.031, 0.034, 0.035, 0.032], 36))]
    oracle_times = 0.4 + relative_times
    contact = float(np.interp(17.35, np.arange(37), oracle_times))
    d = oracle_times - contact
    before = d <= 0
    velocity = np.where(before[:, None], [120.0, 280.0], [150.0, -350.0])
    acceleration = np.where(before[:, None], [40.0, 140.0], [-20.0, 80.0])
    xy = [300.0, 400.0] + velocity * d[:, None] + 0.5 * acceleration * d[:, None] ** 2
    tracker = _track(39, xy=np.vstack(([50, 60], [55, 65], xy)),
                     times=np.r_[12.0, 12.033, 12.066 + relative_times])
    oracle = _track(37, source="ground_truth", xy=xy, times=oracle_times)
    pair = align_pair(_case(tmp_path), tracker, oracle)
    result = detect_bounces_piecewise(pair.tracker)

    assert result.source == "tracker"
    assert result.status == "bounce_detected"
    assert len(result.events) == 1
    event = result.events[0]
    assert event.frame == pytest.approx(17.35, abs=0.025)
    assert event.t_sec == pytest.approx(contact, abs=0.0006)
    assert event.frame + pair.alignment["original_start_frame"] == pytest.approx(19.35, abs=0.025)
    assert abs(event.t_sec - event.frame / result.fps) > 0.3


def test_manifest_parsing_does_not_open_tracks_references_or_unselected_missing_media(tmp_path, monkeypatch):
    path = _manifest(tmp_path, [
        _row(),
        _row(clip_id="game7_Clip2", group_id="game7", split="eval", tracker="absent/t.csv",
             oracle="absent/o.csv", reference="absent/r.json", frames_dir="absent/images",
             media_start_frame=0, provenance="absent/provenance.json"),
    ])
    real_open = Path.open

    def manifest_only_open(self, *args, **kwargs):
        if self.resolve() != path.resolve():
            raise AssertionError(f"manifest parser attempted to read {self}")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", manifest_only_open)
    cases = load_pair_manifest(path)
    assert [case.split for case in cases] == ["dev", "eval"]
    assert cases[1].tracker == tmp_path / "absent/t.csv"
    assert cases[1].frames_dir == tmp_path / "absent/images"
    assert cases[1].provenance == tmp_path / "absent/provenance.json"
    assert cases[1].media_start_frame == 0


def test_manifest_relative_paths_roundtrip_and_refuses_existing_output(tmp_path):
    case = _case(tmp_path, frames_dir=tmp_path / "images", media_start_frame=0,
                 provenance=tmp_path / "provenance.json")
    output = tmp_path / "nested" / "pairs.json"
    assert save_pair_manifest([case], output) == output
    row = json.loads(output.read_text())["cases"][0]
    assert row["tracker"] == "../tracker.csv"
    assert row["frames_dir"] == "../images"
    assert load_pair_manifest(output) == [case]
    before = output.read_bytes()
    with pytest.raises(FileExistsError):
        save_pair_manifest([case], output)
    assert output.read_bytes() == before


@pytest.mark.parametrize("rows,message", [
    ([_row(), _row()], "duplicate clip_id"),
    ([_row(), _row(clip_id="another_clip", split="eval")], "both dev and eval"),
])
def test_rejects_duplicate_clips_and_match_group_split_leakage_on_load_and_save(tmp_path, rows, message):
    with pytest.raises(ValueError, match=message):
        load_pair_manifest(_manifest(tmp_path, rows))
    cases = [_case(tmp_path, clip_id=row["clip_id"], split=row["split"]) for row in rows]
    with pytest.raises(ValueError, match=message):
        save_pair_manifest(cases, tmp_path / "not-written.json")


def test_same_match_can_have_multiple_clips_within_one_split(tmp_path):
    path = _manifest(tmp_path, [_row(), _row(clip_id="game1_Clip12")])
    assert [case.clip_id for case in load_pair_manifest(path)] == ["game1_Clip11", "game1_Clip12"]


@pytest.mark.parametrize("changes", [
    {"clip_id": "../escape"}, {"clip_id": "/absolute"}, {"clip_id": ".."},
    {"group_id": " "}, {"split": "test"}, {"domain": "video"},
    {"tracker_start_frame": -1}, {"oracle_start_frame": 2.5},
    {"tracker_start_frame": True}, {"oracle_start_frame": "2"},
    {"image_size": [1280, 0]}, {"image_size": [1280.0, 720]},
    {"image_size": [1280, True]}, {"image_size": [1280]},
    {"tracker": ""}, {"oracle": None}, {"reference": "bad\u0000name"},
    {"frames_dir": "images"}, {"video_path": "video.mp4"},
    {"frames_dir": "images", "video_path": "v.mp4", "media_start_frame": 0},
    {"frames_dir": "images", "media_start_frame": 1.5},
    {"video_path": "v.mp4", "media_start_frame": -1},
    {"provenance": 3}, {"tracker_start": 0},
])
def test_manifest_rejects_unsafe_paths_ids_and_ambiguous_or_invalid_anchors(tmp_path, changes):
    with pytest.raises(ValueError):
        load_pair_manifest(_manifest(tmp_path, [_row(**changes)]))


@pytest.mark.parametrize("payload", [
    {"schema_version": "0.9", "cases": []},
    {"schema_version": "1.0", "cases": {}},
    {"schema_version": "1.0", "cases": [None]},
    {"schema_version": "1.0", "cases": [{}]},
    {"schema_version": "1.0", "cases": [], "legacy": True},
])
def test_rejects_invalid_paired_manifest_schema(tmp_path, payload):
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_pair_manifest(path)


def test_direct_pair_case_validation_prevents_bypassing_manifest_constraints(tmp_path):
    case = _case(tmp_path)
    with pytest.raises(ValueError, match="media_start_frame"):
        replace(case, video_path=tmp_path / "video.mp4")
    with pytest.raises(ValueError, match="image_size"):
        replace(case, image_size=(1280, 0))
    with pytest.raises(ValueError, match="Path"):
        replace(case, tracker="tracker.csv")
