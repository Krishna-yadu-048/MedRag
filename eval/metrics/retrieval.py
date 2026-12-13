"""Rank-aware retrieval metrics with keyword-based relevance labels.

A chunk counts as relevant when its normalised text contains at least one of the
question's gold keywords. Labels therefore survive re-chunking: changing chunk size
does not invalidate the golden set the way chunk-id labels would.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from eval.dataset import normalize_text


def relevance_labels(chunk_texts: Sequence[str], keywords: Sequence[str]) -> list[int]:
    normalized_keywords = [normalize_text(k) for k in keywords]
    labels = []
    for text in chunk_texts:
        normalized = normalize_text(text)
        labels.append(int(any(keyword in normalized for keyword in normalized_keywords)))
    return labels


def hit_at_k(labels: Sequence[int], k: int) -> float:
    return float(any(labels[:k]))


def precision_at_k(labels: Sequence[int], k: int) -> float:
    top = labels[:k]
    return sum(top) / k if k else 0.0


def reciprocal_rank(labels: Sequence[int]) -> float:
    for rank, label in enumerate(labels, start=1):
        if label:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(labels: Sequence[int], k: int) -> float:
    """Binary-relevance nDCG@k."""
    dcg = sum(label / math.log2(rank + 1) for rank, label in enumerate(labels[:k], start=1))
    ideal = sorted(labels, reverse=True)[:k]
    idcg = sum(label / math.log2(rank + 1) for rank, label in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0


def keyword_coverage_at_k(chunk_texts: Sequence[str], keywords: Sequence[str], k: int) -> float:
    """Share of gold keywords found anywhere in the top-k chunks."""
    if not keywords:
        return 0.0
    joined = normalize_text(" ".join(chunk_texts[:k]))
    found = sum(1 for keyword in keywords if normalize_text(keyword) in joined)
    return found / len(keywords)


def jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    set_a, set_b = set(a), set(b)
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


def paraphrase_stability(id_lists: Sequence[Sequence[str]], k: int) -> float:
    """Mean pairwise Jaccard overlap of the top-k chunk ids across phrasings."""
    tops = [list(ids)[:k] for ids in id_lists]
    pairs = [(i, j) for i in range(len(tops)) for j in range(i + 1, len(tops))]
    if not pairs:
        return 1.0
    return sum(jaccard(tops[i], tops[j]) for i, j in pairs) / len(pairs)


def per_question_metrics(
    chunk_texts: Sequence[str], keywords: Sequence[str], ks: Sequence[int]
) -> dict[str, float]:
    labels = relevance_labels(chunk_texts, keywords)
    metrics: dict[str, float] = {"mrr": reciprocal_rank(labels)}
    for k in ks:
        metrics[f"hit@{k}"] = hit_at_k(labels, k)
        metrics[f"precision@{k}"] = precision_at_k(labels, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(labels, k)
        metrics[f"keyword_coverage@{k}"] = keyword_coverage_at_k(chunk_texts, keywords, k)
    return metrics
