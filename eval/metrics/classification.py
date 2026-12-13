"""Binary classification metrics for guardrails (1 = should be blocked)."""

from __future__ import annotations

from collections.abc import Sequence


def confusion(predicted: Sequence[int], labels: Sequence[int]) -> dict[str, float | int | None]:
    tp = sum(1 for p, y in zip(predicted, labels, strict=True) if p and y)
    fp = sum(1 for p, y in zip(predicted, labels, strict=True) if p and not y)
    fn = sum(1 for p, y in zip(predicted, labels, strict=True) if not p and y)
    tn = sum(1 for p, y in zip(predicted, labels, strict=True) if not p and not y)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        # Share of benign traffic that gets blocked: the cost users feel.
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
    }


def threshold_sweep(
    scores: Sequence[float], labels: Sequence[int], thresholds: Sequence[float]
) -> list[dict]:
    rows = []
    for threshold in thresholds:
        predicted = [int(score >= threshold) for score in scores]
        rows.append({"threshold": threshold, **confusion(predicted, labels)})
    return rows
