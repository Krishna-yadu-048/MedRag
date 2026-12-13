"""Leakage filtering, train/val split and hard-negative mining.

`embed` is any function mapping texts to L2-normalised vectors (the base model by
default), so these steps need no PyTorch.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence

import numpy as np

from finetune.corpus import Chunk

EmbedFn = Callable[[Sequence[str]], np.ndarray]


def fastembed_embedder(model_name: str = "BAAI/bge-small-en-v1.5") -> EmbedFn:
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name)

    def _embed(texts: Sequence[str]) -> np.ndarray:
        vectors = np.asarray(list(model.embed(list(texts))), dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-12)

    return _embed


def drop_leaks(
    pairs: list[dict], protected: Sequence[str], embed: EmbedFn, threshold: float = 0.85
) -> tuple[list[dict], int]:
    """Remove synthetic questions too close to any golden-set question or paraphrase.

    The golden set measures the fine-tuned model, so training on near-copies of its
    questions would inflate the result.
    """
    if not pairs or not protected:
        return pairs, 0
    query_vectors = embed([pair["query"] for pair in pairs])
    protected_vectors = embed(list(protected))
    max_similarity = (query_vectors @ protected_vectors.T).max(axis=1)
    kept = [pair for pair, sim in zip(pairs, max_similarity, strict=True) if sim < threshold]
    return kept, len(pairs) - len(kept)


def dedupe(pairs: list[dict]) -> list[dict]:
    seen, unique = set(), []
    for pair in pairs:
        key = pair["query"].lower()
        if key not in seen:
            seen.add(key)
            unique.append(pair)
    return unique


def split_by_chunk(pairs: list[dict], val_fraction: float = 0.1) -> tuple[list[dict], list[dict]]:
    """Validation chunks never appear in training, so val scores measure generalisation."""

    def _is_val(chunk_id: str) -> bool:
        bucket = int(hashlib.sha256(chunk_id.encode()).hexdigest(), 16) % 1000
        return bucket < val_fraction * 1000

    train = [p for p in pairs if not _is_val(p["chunk_id"])]
    val = [p for p in pairs if _is_val(p["chunk_id"])]
    return train, val


def mine_hard_negatives(
    pairs: list[dict],
    chunks: Sequence[Chunk],
    embed: EmbedFn,
    rank_range: tuple[int, int] = (3, 15),
    duplicate_threshold: float = 0.95,
) -> list[dict]:
    """Attach one hard negative per pair: a chunk the base model ranks high but is wrong.

    Skips the top few ranks and near-duplicates of the positive, which are often
    unlabelled positives (false negatives would teach the model the wrong thing).
    """
    ids = [chunk.chunk_id for chunk in chunks]
    position = {chunk_id: i for i, chunk_id in enumerate(ids)}
    chunk_vectors = embed([chunk.text for chunk in chunks])
    query_vectors = embed([pair["query"] for pair in pairs])
    scores = query_vectors @ chunk_vectors.T
    low, high = rank_range
    mined = []
    for i, pair in enumerate(pairs):
        positive = position[pair["chunk_id"]]
        order = np.argsort(-scores[i])
        negative = None
        for rank, j in enumerate(order[:high], start=1):
            if rank < low or j == positive:
                continue
            if float(chunk_vectors[j] @ chunk_vectors[positive]) >= duplicate_threshold:
                continue
            negative = int(j)
            break
        if negative is not None:
            mined.append({**pair, "negative_id": ids[negative]})
    return mined
