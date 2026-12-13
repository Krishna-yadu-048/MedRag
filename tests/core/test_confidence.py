from __future__ import annotations

import pytest

from src.core.confidence import (
    Calibration,
    calibration_path,
    confidence_label,
    load_calibration,
    resolve_abstain_threshold,
)


def _calibration(kind="default"):
    return Calibration(slope=8.0, intercept=-5.0, abstain_threshold=0.66, score_kind=kind,
                       fitted_on="dev", n_examples=20)


def test_calibration_round_trips_through_json(tmp_path):
    calibration = _calibration()
    calibration_path(tmp_path).write_text(calibration.to_json())

    assert load_calibration(tmp_path) == calibration
    assert load_calibration(tmp_path / "missing") is None


def test_probability_is_sigmoid_of_score():
    assert _calibration().probability(0.625) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("setting", "kind", "expected"),
    [
        (None, "default", 0.66),  # auto: calibrated value
        (0.0, "default", None),  # explicit off
        (0.5, "default", 0.5),  # explicit value wins
        (None, "hybrid", None),  # calibrated on another score scale
    ],
)
def test_resolve_abstain_threshold(setting, kind, expected):
    assert resolve_abstain_threshold(setting, _calibration(kind), "default") == expected


def test_confidence_label_bands_and_legacy_fallback():
    assert confidence_label(0.8, 8) == "high"
    assert confidence_label(0.6, 8) == "moderate"
    assert confidence_label(0.2, 8) == "low"
    assert confidence_label(None, 8) == "high"
    assert confidence_label(None, 1) == "low"


def test_abstain_threshold_env_parsing(monkeypatch):
    from src.core.settings import AppSettings

    monkeypatch.setenv("ABSTAIN_THRESHOLD", "auto")
    assert AppSettings.from_env().abstain_threshold is None
    monkeypatch.setenv("ABSTAIN_THRESHOLD", "0.62")
    assert AppSettings.from_env().abstain_threshold == 0.62


def test_calibration_is_ignored_for_another_embedding_model():
    from dataclasses import replace

    calibration = replace(_calibration(), embedding_model="BAAI/bge-small-en-v1.5")

    assert resolve_abstain_threshold(None, calibration, "default", "BAAI/bge-small-en-v1.5") == 0.66
    assert resolve_abstain_threshold(None, calibration, "default", "medrag/bge-ft") is None
