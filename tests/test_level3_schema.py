from __future__ import annotations

import json
from dataclasses import replace

import pytest

from level3.config import FitConfig, load_config
from level3.io_schema import (BounceEvent, BounceReference, BounceResult, FitDiagnostics,
                              ReferenceEvent, RESULT_SCHEMA_VERSION)


def _diagnostic():
    return FitDiagnostics(
        frame=4.25, t_sec=1.234, image_xy=(320.5, 240.25),
        velocity_before_px_s=(120.0, 200.0), velocity_after_px_s=(110.0, -200.0),
        window_start_sec=1.0, window_end_sec=1.5, n_before=6, n_after=7,
        smooth_loss=60.0, piecewise_loss=12.0, penalized_gain=33.0,
        smooth_rmse_px=2.5, piecewise_rmse_px=0.4, stability_span_frames=0.12,
        accepted=True, reason=None)


def test_result_roundtrip_preserves_fitted_time_and_measured_diagnostics(tmp_path):
    diagnostic = _diagnostic()
    event = BounceEvent(4.25, 1.234, diagnostic.image_xy, 400.125, 120.0)
    result = BounceResult("clip", 30, 12, "tracker", "bounce_detected", [event], n_detected=11,
                          method="piecewise_quadratic", fit_diagnostics=[diagnostic])
    path = result.save(tmp_path / "prediction.json")
    restored = BounceResult.load(path)
    assert restored.events == [event]
    assert restored.fit_diagnostics == [diagnostic]
    assert restored.schema_version == RESULT_SCHEMA_VERSION
    assert json.loads(path.read_text())["fit_diagnostics"][0]["stability_span_frames"] == 0.12


def test_result_cutover_does_not_change_reference_format(tmp_path):
    reference = BounceReference("clip", 30, 12, [ReferenceEvent(4.2, 0.14)],
                                "game1", "dev", "ground_truth")
    reference_path = reference.save(tmp_path / "reference.json")
    assert BounceReference.load(reference_path) == reference
    old_result = {"clip_id": "clip", "fps": 30, "n_frames": 12, "source": "tracker",
                  "status": "no_bounce", "schema_version": "1.0"}
    path = tmp_path / "old_prediction.json"
    path.write_text(json.dumps(old_result))
    with pytest.raises(ValueError, match="version"):
        BounceResult.load(path)


def test_accepted_fit_cannot_claim_unmeasured_stability():
    with pytest.raises(ValueError, match="measured stability"):
        replace(_diagnostic(), stability_span_frames=None)
    with pytest.raises(ValueError, match="no rejection reason"):
        replace(_diagnostic(), reason="unstable_contact_time")


@pytest.mark.parametrize("field,value", [("piecewise_loss", float("nan")),
                                         ("smooth_rmse_px", -1.0),
                                         ("stability_span_frames", float("inf")),
                                         ("t_sec", 2.0)])
def test_invalid_fit_diagnostics_are_not_serializable_answers(field, value):
    with pytest.raises(ValueError):
        replace(_diagnostic(), **{field: value})


def test_configuration_rejects_candidate_coverage_holes_and_invalid_noise(tmp_path):
    with pytest.raises(ValueError, match="holes"):
        FitConfig(candidate_stride=8)
    with pytest.raises(ValueError, match="positive"):
        FitConfig(sigma_px=0)
    path = tmp_path / "fit.yaml"
    path.write_text("fit:\n  sigma_px: 0.5\n  max_stability_frames: 0.3\n")
    settings = load_config(path)
    assert settings.fit.sigma_px == 0.5
    assert settings.fit.max_stability_frames == 0.3
