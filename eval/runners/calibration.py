"""Fit and evaluate answer confidence and the abstention threshold.

Input is an answers run made with the gate OFF (ABSTAIN_THRESHOLD=0), so every
question gets an answer and a correctness score. Everything is fitted on the dev
split and reported on the held-out test split.
"""

from __future__ import annotations

from typing import Any

import numpy as np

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
from eval.stats import bootstrap_statistic
from src.core.confidence import Calibration, confidence_label

CORRECTNESS_PASS = 0.6
# The legacy label only depends on how many chunks came back; map it to numbers
# so it can be scored on the same scale as the calibrated probability.
LEGACY_LABEL_PROBABILITY = {"high": 0.9, "moderate": 0.6, "low": 0.3}


def is_correct(case: dict[str, Any], threshold: float = CORRECTNESS_PASS) -> int | None:
    """1 if the system gave a correct answer, 0 if wrong; None if unscorable.

    Answering an unanswerable question counts as wrong (a hallucination).
    """
    if case["category"] == "unanswerable":
        return 0 if not case["abstained"] else None
    if case["abstained"]:
        return 0
    correctness = case.get("metrics", {}).get("correctness")
    return None if correctness is None else int(correctness >= threshold)


def _confidence_report(probs, labels) -> dict[str, Any]:
    p, y = np.asarray(probs, dtype=float), np.asarray(labels, dtype=float)
    points = risk_coverage(p, y) if p.size else []
    return {
        "ece": bootstrap_statistic(expected_calibration_error, p, y).to_dict(),
        "brier": bootstrap_statistic(brier_score, p, y).to_dict(),
        "auroc": bootstrap_statistic(auroc, p, y).to_dict(),
        "aurc": aurc(p, y) if p.size else None,
        "risk_at_coverage": {
            str(c): risk_at_coverage(points, c) for c in (1.0, 0.8, 0.6, 0.4)
        },
    }


def run_calibration(
    answers_record: dict[str, Any], query_mode: str = "default"
) -> tuple[dict[str, Any], Calibration]:
    settings = answers_record.get("settings", {})
    if settings.get("abstain_threshold") not in (0, 0.0):
        raise ValueError(
            "Calibrate from an answers run with the gate off: "
            "set ABSTAIN_THRESHOLD=0 and run `python -m eval answers --label noabstain`."
        )
    cases = [c for c in answers_record["cases"] if c.get("top_score") is not None]
    dev = [c for c in cases if c["split"] == "dev"]
    test = [c for c in cases if c["split"] == "test"]

    # 1) Abstention threshold on the top retrieval score.
    def _should_answer(group):
        return [c["top_score"] for c in group], [int(c["category"] == "answerable") for c in group]

    dev_scores, dev_answerable = _should_answer(dev)
    test_scores, test_answerable = _should_answer(test)
    chosen = best_threshold(dev_scores, dev_answerable)
    threshold = chosen["threshold"]
    abstention = {
        "threshold": threshold,
        "dev_balanced_accuracy": chosen["balanced_accuracy"],
        "test": (
            selective_answering(test_scores, test_answerable, threshold)
            if threshold is not None
            else None
        ),
        "test_separability_auroc": bootstrap_statistic(
            auroc, test_scores, test_answerable
        ).to_dict(),
    }

    # 2) Confidence = P(correct | top score), Platt-scaled on dev.
    def _labelled(group):
        rows = [(c, is_correct(c)) for c in group]
        return [(c, y) for c, y in rows if y is not None]

    dev_rows, test_rows = _labelled(dev), _labelled(test)
    if not dev_rows or not test_rows:
        raise ValueError("Need correctness scores on both splits (run answers with DeepEval).")
    scaler = fit_platt([c["top_score"] for c, _ in dev_rows], [y for _, y in dev_rows])
    test_labels = [y for _, y in test_rows]
    test_top = [c["top_score"] for c, _ in test_rows]
    legacy = [
        LEGACY_LABEL_PROBABILITY[confidence_label(None, len(c.get("sources") or []))]
        for c, _ in test_rows
    ]
    confidence = {
        "positives_test": int(sum(test_labels)),
        "n_test": len(test_labels),
        "legacy_label": _confidence_report(legacy, test_labels),
        "raw_top_score": _confidence_report(np.clip(test_top, 0, 1), test_labels),
        "platt_scaled": _confidence_report(scaler.predict(test_top), test_labels),
    }

    calibration = Calibration(
        slope=round(scaler.slope, 6),
        intercept=round(scaler.intercept, 6),
        abstain_threshold=round(threshold, 6) if threshold is not None else None,
        score_kind=query_mode,
        fitted_on=f"dev split, dataset {answers_record['dataset'].get('fingerprint')}",
        n_examples=len(dev_rows),
        embedding_model=settings.get("embedding_model"),
    )
    record = {
        "kind": "calibration",
        "label": answers_record.get("label", "latest"),
        "created_at": answers_record.get("created_at"),
        "git_sha": answers_record.get("git_sha"),
        "settings": settings,
        "dataset": answers_record.get("dataset"),
        "source_run": answers_record.get("label"),
        "abstention": abstention,
        "confidence": confidence,
        "calibration": calibration.__dict__,
        "metrics": {
            "abstain_threshold": {"mean": threshold},
            "platt_ece": confidence["platt_scaled"]["ece"],
            "legacy_ece": confidence["legacy_label"]["ece"],
            "platt_auroc": confidence["platt_scaled"]["auroc"],
        },
    }
    return record, calibration
