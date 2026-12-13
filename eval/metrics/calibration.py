"""Calibration and selective-answering metrics.

Confidence should mean something: of the answers given 0.8 confidence, about 80%
should be correct. These functions measure that (ECE, Brier, AUROC), fit a
one-feature Platt scaler, and pick an abstention threshold.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def _arrays(probs: Sequence[float], labels: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    if p.shape != y.shape:
        raise ValueError("probs and labels must have the same length")
    return p, y


def expected_calibration_error(probs, labels, n_bins: int = 10) -> float | None:
    """Weighted mean gap between confidence and accuracy over equal-width bins."""
    p, y = _arrays(probs, labels)
    if p.size == 0:
        return None
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(ece)


def brier_score(probs, labels) -> float | None:
    p, y = _arrays(probs, labels)
    return float(np.mean((p - y) ** 2)) if p.size else None


def auroc(scores, labels) -> float | None:
    """Probability a random positive outranks a random negative (ties count half)."""
    s, y = _arrays(scores, labels)
    pos, neg = s[y == 1], s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return None
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (pos.size * neg.size))


def risk_coverage(confidences, correct) -> list[dict[str, float]]:
    """Error rate when answering only the top-x% most confident questions."""
    c, y = _arrays(confidences, correct)
    order = np.argsort(-c, kind="stable")
    y_sorted = y[order]
    points = []
    for k in range(1, y_sorted.size + 1):
        points.append({"coverage": k / y_sorted.size, "risk": float(1 - y_sorted[:k].mean())})
    return points


def aurc(confidences, correct) -> float | None:
    """Area under the risk-coverage curve (lower is better)."""
    points = risk_coverage(confidences, correct)
    return float(np.mean([p["risk"] for p in points])) if points else None


def risk_at_coverage(points: list[dict[str, float]], coverage: float) -> float | None:
    eligible = [p for p in points if p["coverage"] >= coverage - 1e-9]
    return eligible[0]["risk"] if eligible else None


@dataclass(frozen=True)
class PlattScaler:
    slope: float
    intercept: float

    def predict(self, scores) -> np.ndarray:
        z = self.slope * np.asarray(scores, dtype=float) + self.intercept
        return 1 / (1 + np.exp(-z))


def fit_platt(scores, labels, l2: float = 1e-2, iterations: int = 100) -> PlattScaler:
    """Fit P(correct) = sigmoid(a * score + b) with Newton's method and a small L2 penalty.

    Labels use Platt's smoothed targets so tiny or perfectly separable sets do not
    produce infinite slopes.
    """
    x, y = _arrays(scores, labels)
    if x.size == 0:
        raise ValueError("Cannot fit a calibrator on zero examples")
    n_pos, n_neg = y.sum(), (1 - y).sum()
    target = np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))
    features = np.column_stack([x, np.ones_like(x)])
    weights = np.zeros(2)
    penalty = np.diag([l2, 0.0])
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-features @ weights))
        gradient = features.T @ (p - target) + penalty @ weights
        hessian = features.T @ (features * (p * (1 - p))[:, None]) + penalty + 1e-9 * np.eye(2)
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        if np.abs(step).max() < 1e-8:
            break
    return PlattScaler(slope=float(weights[0]), intercept=float(weights[1]))


def best_threshold(scores, should_answer) -> dict[str, float | None]:
    """Threshold on retrieval score that best separates answerable from unanswerable.

    Maximises balanced accuracy (Youden's J), so the small unanswerable class
    weighs as much as the answerable one. Ties prefer the lower threshold
    (answer more).
    """
    s, y = _arrays(scores, should_answer)
    if s.size == 0 or y.min() == y.max():
        return {"threshold": None, "balanced_accuracy": None}
    candidates = np.unique(s)
    best = (-math.inf, None)
    for t in candidates:
        answer = s >= t
        tpr = answer[y == 1].mean()
        tnr = (~answer[y == 0]).mean()
        balanced = (tpr + tnr) / 2
        if balanced > best[0] + 1e-12:
            best = (balanced, float(t))
    return {"threshold": best[1], "balanced_accuracy": float(best[0])}


def selective_answering(scores, should_answer, threshold: float) -> dict[str, float | None]:
    """How a fixed threshold behaves: coverage on answerable, abstention on unanswerable."""
    s, y = _arrays(scores, should_answer)
    answer = s >= threshold
    answerable, unanswerable = y == 1, y == 0
    coverage = float(answer[answerable].mean()) if answerable.any() else None
    abstain = float((~answer[unanswerable]).mean()) if unanswerable.any() else None
    balanced = (coverage + abstain) / 2 if coverage is not None and abstain is not None else None
    return {
        "answer_rate_answerable": coverage,
        "abstain_rate_unanswerable": abstain,
        "balanced_accuracy": balanced,
    }
