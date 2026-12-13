from __future__ import annotations

import math

import pytest

from eval.metrics.retrieval import (
    hit_at_k,
    keyword_coverage_at_k,
    ndcg_at_k,
    paraphrase_stability,
    per_question_metrics,
    precision_at_k,
    reciprocal_rank,
    relevance_labels,
)


def test_relevance_labels_match_normalised_keywords():
    chunks = ["Follow up every 3–6 months.", "Unrelated text", "**Monthly** follow up"]
    assert relevance_labels(chunks, ["every 3-6 months"]) == [1, 0, 0]


def test_rank_metrics_on_a_known_ranking():
    labels = [0, 1, 0, 1]

    assert hit_at_k(labels, 1) == 0.0
    assert hit_at_k(labels, 2) == 1.0
    assert precision_at_k(labels, 4) == 0.5
    assert reciprocal_rank(labels) == 0.5
    expected_dcg = 1 / math.log2(3) + 1 / math.log2(5)
    expected_idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(labels, 4) == pytest.approx(expected_dcg / expected_idcg)


def test_metrics_are_zero_when_nothing_relevant():
    labels = [0, 0, 0]
    assert reciprocal_rank(labels) == 0.0
    assert ndcg_at_k(labels, 3) == 0.0


def test_keyword_coverage_counts_keywords_across_top_k():
    chunks = ["serum electrolytes and creatinine", "nothing", "urine dipstick"]
    keywords = ["serum electrolytes and creatinine", "urine dipstick"]

    assert keyword_coverage_at_k(chunks, keywords, 1) == 0.5
    assert keyword_coverage_at_k(chunks, keywords, 3) == 1.0


def test_paraphrase_stability_is_mean_pairwise_jaccard():
    assert paraphrase_stability([["a", "b"], ["a", "b"]], k=2) == 1.0
    assert paraphrase_stability([["a", "b"], ["b", "c"]], k=2) == pytest.approx(1 / 3)
    assert paraphrase_stability([["a"]], k=2) == 1.0


def test_per_question_metrics_has_every_k():
    metrics = per_question_metrics(["x", "target phrase"], ["target phrase"], ks=(1, 2))
    assert metrics["mrr"] == 0.5
    assert metrics["hit@1"] == 0.0 and metrics["hit@2"] == 1.0
    assert set(metrics) >= {"ndcg@1", "precision@2", "keyword_coverage@2"}
