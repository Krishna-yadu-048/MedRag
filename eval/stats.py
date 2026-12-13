"""Bootstrap confidence intervals and paired significance tests.

A golden set of ~40 questions is small, so every headline number is reported with a
95% bootstrap interval, and two configurations are compared with a paired bootstrap
over the same questions instead of eyeballing two means.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

DEFAULT_RESAMPLES = 2000


@dataclass(frozen=True)
class MetricSummary:
    mean: float | None
    ci_low: float | None
    ci_high: float | None
    n: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PairedComparison:
    metric: str
    mean_a: float
    mean_b: float
    diff: float
    ci_low: float
    ci_high: float
    p_value: float
    n: int

    @property
    def significant(self) -> bool:
        return self.ci_low > 0 or self.ci_high < 0

    def to_dict(self) -> dict:
        return {**asdict(self), "significant": self.significant}


def _clean(values) -> np.ndarray:
    array = np.asarray([v for v in values if v is not None], dtype=float)
    return array[~np.isnan(array)]


def bootstrap_ci(
    values,
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = 0.95,
    seed: int = 0,
) -> MetricSummary:
    """Percentile bootstrap CI for the mean. ``None`` values are ignored."""
    data = _clean(values)
    if data.size == 0:
        return MetricSummary(mean=None, ci_low=None, ci_high=None, n=0)
    mean = float(data.mean())
    if data.size == 1:
        return MetricSummary(mean=mean, ci_low=mean, ci_high=mean, n=1)
    rng = np.random.default_rng(seed)
    samples = rng.choice(data, size=(n_resamples, data.size), replace=True).mean(axis=1)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(samples, [tail, 100 - tail])
    return MetricSummary(mean=mean, ci_low=float(low), ci_high=float(high), n=int(data.size))


def paired_bootstrap(
    metric: str,
    values_a,
    values_b,
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = 0.95,
    seed: int = 0,
) -> PairedComparison:
    """Compare B against A on the same questions (diff = B - A).

    Pairs where either side is ``None`` are dropped. The p-value is two-sided:
    how often the resampled difference lands on the other side of zero.
    """
    pairs = [(a, b) for a, b in zip(values_a, values_b, strict=True) if a is not None and b is not None]
    if not pairs:
        raise ValueError(f"No paired values for metric '{metric}'")
    a = np.asarray([p[0] for p in pairs], dtype=float)
    b = np.asarray([p[1] for p in pairs], dtype=float)
    diffs = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_resamples, diffs.size))
    resampled = diffs[idx].mean(axis=1)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(resampled, [tail, 100 - tail])
    observed = float(diffs.mean())
    if observed == 0:
        p_value = 1.0
    else:
        crossed = np.mean(resampled <= 0) if observed > 0 else np.mean(resampled >= 0)
        p_value = float(min(1.0, 2 * crossed))
    return PairedComparison(
        metric=metric,
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        diff=observed,
        ci_low=float(low),
        ci_high=float(high),
        p_value=p_value,
        n=int(diffs.size),
    )


def bootstrap_statistic(
    statistic,
    *columns,
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = 0.95,
    seed: int = 0,
) -> MetricSummary:
    """Bootstrap CI for any statistic over paired columns, e.g. AUROC(scores, labels).

    Resamples that make the statistic undefined (it returns None) are skipped.
    """
    arrays = [np.asarray(column, dtype=float) for column in columns]
    n = arrays[0].size if arrays else 0
    if n == 0:
        return MetricSummary(mean=None, ci_low=None, ci_high=None, n=0)
    point = statistic(*arrays)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        value = statistic(*[array[idx] for array in arrays])
        if value is not None:
            values.append(value)
    if point is None or not values:
        return MetricSummary(mean=point, ci_low=None, ci_high=None, n=n)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return MetricSummary(mean=float(point), ci_low=float(low), ci_high=float(high), n=n)
