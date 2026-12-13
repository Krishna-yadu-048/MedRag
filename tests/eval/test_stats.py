from __future__ import annotations

import pytest

from eval.stats import bootstrap_ci, paired_bootstrap


def test_bootstrap_ci_brackets_the_mean_and_ignores_none():
    summary = bootstrap_ci([1, 0, 1, 1, None, 0, 1, 1, 1, 0])

    assert summary.n == 9
    assert summary.mean == pytest.approx(6 / 9)
    assert summary.ci_low <= summary.mean <= summary.ci_high
    assert 0 <= summary.ci_low and summary.ci_high <= 1


def test_bootstrap_ci_handles_empty_and_single_values():
    assert bootstrap_ci([]).mean is None
    single = bootstrap_ci([0.5])
    assert (single.mean, single.ci_low, single.ci_high) == (0.5, 0.5, 0.5)


def test_bootstrap_ci_is_reproducible():
    values = [0.2, 0.4, 0.9, 0.7, 0.1, 0.8]
    assert bootstrap_ci(values) == bootstrap_ci(values)


def test_paired_bootstrap_detects_consistent_improvement():
    a = [0.0] * 20 + [1.0] * 10
    b = [1.0] * 25 + [0.0] * 5

    result = paired_bootstrap("hit@1", a, b)

    assert result.diff == pytest.approx(25 / 30 - 10 / 30)
    assert result.significant
    assert result.p_value < 0.05


def test_paired_bootstrap_reports_no_difference_for_identical_runs():
    values = [0.0, 1.0, 1.0, 0.0, 1.0]

    result = paired_bootstrap("mrr", values, values)

    assert result.diff == 0
    assert not result.significant
    assert result.p_value == 1.0


def test_paired_bootstrap_drops_incomplete_pairs_and_rejects_empty():
    result = paired_bootstrap("m", [1.0, None, 0.0], [1.0, 1.0, None])
    assert result.n == 1
    with pytest.raises(ValueError):
        paired_bootstrap("m", [None], [None])


def test_bootstrap_statistic_wraps_any_metric():
    from eval.metrics.calibration import auroc
    from eval.stats import bootstrap_statistic

    summary = bootstrap_statistic(auroc, [0.9, 0.8, 0.3, 0.2], [1, 1, 0, 0])

    assert summary.mean == 1.0 and summary.n == 4
    assert summary.ci_low is not None and summary.ci_high == 1.0
