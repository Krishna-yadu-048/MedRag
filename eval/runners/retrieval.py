"""Retrieval-only eval: no LLM calls, so it is free to run on every change."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from eval.dataset import GoldenItem
from eval.metrics.retrieval import paraphrase_stability, per_question_metrics
from eval.records import build_record, latency_summary, summarize

DEFAULT_KS = (1, 3, 5, 8)
STABILITY_K = 5


def _timed_retrieve(service: Any, question: str):
    started = time.perf_counter()
    chunks = service.retrieve(question)
    return chunks, (time.perf_counter() - started) * 1000


def run_retrieval_eval(
    service: Any,
    items: Sequence[GoldenItem],
    label: str = "latest",
    split: str = "all",
    ks: Sequence[int] = DEFAULT_KS,
    dataset_path: Path | None = None,
) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    for item in items:
        chunks, retrieval_ms = _timed_retrieve(service, item.query)
        texts = [chunk.text for chunk in chunks]
        ids = [chunk.node_id for chunk in chunks]
        case: dict[str, Any] = {
            "id": item.id,
            "category": item.category,
            "source": item.source,
            "topic": item.topic,
            "split": item.split,
            "top_score": chunks[0].score if chunks else None,
            "retrieval_ms": round(retrieval_ms, 2),
            "top_ids": ids,
            "metrics": {},
        }
        if item.answerable:
            case["metrics"] = per_question_metrics(texts, item.gold_keywords, ks)
            if item.paraphrases:
                id_lists = [ids] + [
                    [c.node_id for c in _timed_retrieve(service, p)[0]] for p in item.paraphrases
                ]
                case["metrics"][f"paraphrase_stability@{STABILITY_K}"] = paraphrase_stability(
                    id_lists, STABILITY_K
                )
        cases.append(case)

    answerable = [case for case in cases if case["category"] == "answerable"]
    by_source = {
        source: summarize([case for case in answerable if case["source"] == source])
        for source in sorted({case["source"] for case in answerable})
    }
    return build_record(
        kind="retrieval",
        label=label,
        settings=service.settings,
        dataset_path=dataset_path,
        split=split,
        cases=cases,
        metrics=summarize(answerable),
        extra={
            "by_source": by_source,
            "latency": latency_summary([case["retrieval_ms"] for case in cases]),
        },
    )
