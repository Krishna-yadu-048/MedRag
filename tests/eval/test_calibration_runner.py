from __future__ import annotations

import numpy as np
import pytest

from eval.runners.calibration import is_correct, run_calibration


def _case(i, split, category, top, correctness=None, abstained=False):
    return {
        "id": f"c{i}",
        "split": split,
        "category": category,
        "top_score": top,
        "abstained": abstained,
        "sources": ["[1] x"] * 8,
        "metrics": {} if correctness is None else {"correctness": correctness},
    }


def _record(abstain_threshold=0.0):
    rng = np.random.default_rng(1)
    cases = []
    for i in range(60):
        split = "dev" if i % 2 == 0 else "test"
        if i % 5 == 0:
            cases.append(_case(i, split, "unanswerable", float(rng.uniform(0.40, 0.62))))
        else:
            top = float(rng.uniform(0.6, 0.9))
            correct = 0.9 if rng.uniform() < (top - 0.45) * 2 else 0.2
            cases.append(_case(i, split, "answerable", top, correctness=correct))
    return {
        "label": "noabstain",
        "settings": {"abstain_threshold": abstain_threshold},
        "dataset": {"fingerprint": "abc"},
        "cases": cases,
    }


def test_run_calibration_fits_on_dev_and_reports_on_test():
    record, calibration = run_calibration(_record())

    assert calibration.slope > 0
    assert calibration.score_kind == "default"
    assert 0.4 < calibration.abstain_threshold <= 0.9
    test_behaviour = record["abstention"]["test"]
    assert test_behaviour["abstain_rate_unanswerable"] >= 0.5
    for name in ("legacy_label", "raw_top_score", "platt_scaled"):
        assert record["confidence"][name]["ece"]["mean"] is not None
    # The constant legacy label cannot rank answers.
    assert record["confidence"]["legacy_label"]["auroc"]["mean"] == 0.5


def test_run_calibration_requires_gate_off():
    with pytest.raises(ValueError, match="ABSTAIN_THRESHOLD=0"):
        run_calibration(_record(abstain_threshold=None))


def test_is_correct_rules():
    assert is_correct(_case(1, "dev", "answerable", 0.8, correctness=0.7)) == 1
    assert is_correct(_case(2, "dev", "answerable", 0.8, correctness=0.4)) == 0
    assert is_correct(_case(3, "dev", "answerable", 0.8, abstained=True)) == 0
    assert is_correct(_case(4, "dev", "unanswerable", 0.5)) == 0
    assert is_correct(_case(5, "dev", "unanswerable", 0.5, abstained=True)) is None
