from __future__ import annotations

import numpy as np
import pytest

from eval.metrics.calibration import (
    aurc,
    auroc,
    best_threshold,
    brier_score,
    expected_calibration_error,
    fit_platt,
    risk_at_coverage,
    risk_coverage,
    selective_answering,
)


def test_ece_is_zero_for_perfectly_calibrated_bins():
    probs = [0.25] * 4 + [0.75] * 4
    labels = [1, 0, 0, 0] + [1, 1, 1, 0]
    assert expected_calibration_error(probs, labels) == pytest.approx(0.0)


def test_ece_and_brier_punish_overconfidence():
    probs = [0.9] * 10
    labels = [1] * 5 + [0] * 5
    assert expected_calibration_error(probs, labels) == pytest.approx(0.4)
    assert brier_score(probs, labels) == pytest.approx(0.5 * 0.01 + 0.5 * 0.81)


def test_auroc_perfect_random_and_undefined():
    assert auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert auroc([0.5, 0.5], [1, 0]) == 0.5
    assert auroc([0.5, 0.6], [1, 1]) is None


def test_risk_coverage_and_aurc():
    points = risk_coverage([0.9, 0.8, 0.3, 0.1], [1, 1, 0, 1])

    assert [p["risk"] for p in points] == [0.0, 0.0, pytest.approx(1 / 3), 0.25]
    assert risk_at_coverage(points, 0.5) == 0.0
    assert aurc([0.9, 0.8, 0.3, 0.1], [1, 1, 0, 1]) == pytest.approx(np.mean([0, 0, 1 / 3, 0.25]))


def test_fit_platt_learns_increasing_probability():
    rng = np.random.default_rng(0)
    scores = rng.uniform(0.3, 0.9, size=200)
    labels = (rng.uniform(size=200) < scores).astype(int)

    scaler = fit_platt(scores, labels)
    probs = scaler.predict([0.3, 0.6, 0.9])

    assert scaler.slope > 0
    assert probs[0] < probs[1] < probs[2]


def test_fit_platt_stays_finite_on_separable_data():
    scaler = fit_platt([0.2, 0.3, 0.8, 0.9], [0, 0, 1, 1])
    assert np.isfinite(scaler.slope) and np.isfinite(scaler.intercept)


def test_best_threshold_separates_classes():
    scores = [0.85, 0.8, 0.75, 0.55, 0.5, 0.45]
    should_answer = [1, 1, 1, 0, 0, 0]

    result = best_threshold(scores, should_answer)

    assert result["threshold"] == 0.75
    assert result["balanced_accuracy"] == 1.0
    behaviour = selective_answering(scores, should_answer, 0.75)
    assert behaviour == {
        "answer_rate_answerable": 1.0,
        "abstain_rate_unanswerable": 1.0,
        "balanced_accuracy": 1.0,
    }


def test_best_threshold_needs_both_classes():
    assert best_threshold([0.5, 0.6], [1, 1])["threshold"] is None
