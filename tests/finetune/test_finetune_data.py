from __future__ import annotations

import hashlib
import json
import math
import re

import numpy as np

from finetune.corpus import Chunk, load_chunks
from finetune.prepare import dedupe, drop_leaks, mine_hard_negatives, split_by_chunk
from finetune.synth import generate_pairs


def _embed(texts):
    """Deterministic bag-of-words embedding, L2-normalised."""
    vectors = np.zeros((len(texts), 64), dtype=np.float32)
    for i, text in enumerate(texts):
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            vectors[i, int(hashlib.md5(token.encode()).hexdigest(), 16) % 64] += 1
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def test_load_chunks_reads_parse_cache_and_drops_boilerplate(tmp_path):
    cache = tmp_path / "parsed_cache"
    cache.mkdir()
    body = "WHO suggests monthly follow up after starting treatment until the target is reached. " * 6
    legal = "All rights reserved. Creative Commons licence. ISBN 978-92-4. " * 6
    (cache / "WHO_BP-abc.json").write_text(json.dumps([{"text": body}, {"text": legal}]))

    chunks = load_chunks(tmp_path, chunk_size=1024, chunk_overlap=100)

    texts = [c.text for c in chunks]
    assert any("monthly follow up" in t for t in texts)
    assert not any("All rights reserved" in t for t in texts)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_generate_pairs_keeps_valid_questions_and_survives_errors():
    chunks = [Chunk("c1", "text one", "s"), Chunk("c2", "text two", "s")]

    def fake(system_prompt, user_prompt):
        if "text two" in user_prompt:
            raise RuntimeError("API hiccup")
        return {"questions": ["How often is follow-up?", "x", "Another valid question?", "3rd?"]}

    pairs = generate_pairs(chunks, fake, per_chunk=3)

    assert pairs == [
        {"query": "How often is follow-up?", "chunk_id": "c1"},
        {"query": "Another valid question?", "chunk_id": "c1"},
    ]


def test_drop_leaks_removes_near_copies_of_golden_questions():
    pairs = [
        {"query": "How often should controlled patients be followed up", "chunk_id": "a"},
        {"query": "Which drugs are contraindicated in pregnancy", "chunk_id": "b"},
    ]
    golden = ["How often should patients with controlled blood pressure be reviewed?"]

    kept, dropped = drop_leaks(pairs, golden, _embed, threshold=0.5)

    assert dropped == 1 and kept == [pairs[1]]
    assert dedupe(pairs + [dict(pairs[0])]) == pairs


def test_split_by_chunk_never_shares_chunks():
    pairs = [{"query": f"q{i}", "chunk_id": f"chunk{i // 2}"} for i in range(400)]

    train, val = split_by_chunk(pairs, val_fraction=0.2)

    assert train and val and len(train) + len(val) == 400
    assert not {p["chunk_id"] for p in train} & {p["chunk_id"] for p in val}
    assert split_by_chunk(pairs, 0.2) == (train, val)


def test_hard_negatives_skip_top_ranks_and_the_positive():
    topics = ["pregnancy labetalol methyldopa", "monthly follow up target", "first line thiazide",
              "covid ace inhibitors", "disaster calcium channel", "lab tests creatinine",
              "nurses pharmacists prescribing", "single pill combination adherence"]
    chunks = [Chunk(f"c{i}", f"{t} passage text", "s") for i, t in enumerate(topics)]
    pairs = [{"query": "which medicines in pregnancy labetalol", "chunk_id": "c0"}]

    mined = mine_hard_negatives(pairs, chunks, _embed, rank_range=(3, 8))

    assert len(mined) == 1
    negative = mined[0]["negative_id"]
    scores = _embed([pairs[0]["query"]]) @ _embed([c.text for c in chunks]).T
    rank = int(np.where(np.argsort(-scores[0]) == int(negative[1:]))[0][0]) + 1
    assert negative != "c0" and rank >= 3 and not math.isnan(rank)
