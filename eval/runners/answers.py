"""End-to-end answer eval: generation quality, citations, abstention, cost and latency."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from eval.dataset import GoldenItem
from eval.judge import JudgeFn
from eval.metrics.citations import citation_metrics
from eval.records import build_record, latency_summary, summarize

_ABSTENTION = re.compile(
    r"(does not (contain|cover|include|provide|address)|do(es)? not have (enough )?information"
    r"|not covered|no (relevant )?information|cannot answer|can't answer|unable to answer"
    r"|outside the scope)",
    re.IGNORECASE,
)


def looks_like_abstention(answer: str) -> bool:
    return bool(_ABSTENTION.search(answer or ""))


def _measure_deepeval(item: GoldenItem, artifacts: Any, metrics_factory: Callable[[], list]):
    from deepeval.test_case import LLMTestCase

    test_case = LLMTestCase(
        input=item.query,
        actual_output=artifacts.response.answer,
        expected_output=item.expected_answer,
        retrieval_context=artifacts.retrieval_context or [""],
    )
    scores: dict[str, float | None] = {}
    details: list[dict[str, Any]] = []
    for metric in metrics_factory():
        name = getattr(metric, "name", type(metric).__name__)
        try:
            metric.measure(test_case, _show_indicator=False)
            score = float(metric.score) if getattr(metric, "score", None) is not None else None
            error = getattr(metric, "error", None)
        except Exception as exc:  # one failing judge call must not kill the run
            score, error = None, str(exc)
        scores[_metric_key(name)] = score
        details.append(
            {
                "name": name,
                "score": score,
                "threshold": getattr(metric, "threshold", None),
                "success": bool(getattr(metric, "success", False)) and error is None,
                "reason": getattr(metric, "reason", None),
                "error": error,
            }
        )
    return scores, details


def _metric_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def run_answer_eval(
    service: Any,
    items: Sequence[GoldenItem],
    label: str = "latest",
    split: str = "all",
    dataset_path: Path | None = None,
    metrics_factory: Callable[[], list] | None = None,
    judge: JudgeFn | None = None,
) -> dict[str, Any]:
    """Run every golden question through the full pipeline and score it.

    metrics_factory builds DeepEval metrics (None skips them); judge scores
    citations (None keeps only the LLM-free citation checks).
    """
    cases: list[dict[str, Any]] = []
    for item in items:
        artifacts = service.query(item.query)
        response = artifacts.response
        abstained = bool(getattr(response, "abstained", False)) or looks_like_abstention(
            response.answer
        )
        metrics: dict[str, float | None] = {}
        details: list[dict[str, Any]] = []
        if item.answerable:
            metrics["answered"] = 0.0 if abstained else 1.0
            if abstained:
                # Refusing an answerable question is a wrong answer, not a skipped one.
                metrics["correctness"] = 0.0
            else:
                metrics.update(citation_metrics(response.answer, artifacts.retrieval_context, judge))
                if metrics_factory is not None:
                    deepeval_scores, details = _measure_deepeval(item, artifacts, metrics_factory)
                    metrics.update(deepeval_scores)
        else:
            metrics["abstained"] = 1.0 if abstained else 0.0

        usage = getattr(artifacts, "usage", None)
        cases.append(
            {
                "id": item.id,
                "category": item.category,
                "source": item.source,
                "topic": item.topic,
                "split": item.split,
                "query": item.query,
                "expected_answer": item.expected_answer,
                "answer": response.answer,
                "abstained": abstained,
                "confidence": response.confidence,
                "confidence_score": getattr(response, "confidence_score", None),
                "top_score": artifacts.retrieved[0].score if artifacts.retrieved else None,
                "sources": response.sources,
                "context_preview": [
                    " ".join(text.split())[:300] for text in artifacts.retrieval_context[:2]
                ],
                "latency_ms": getattr(artifacts, "latency_ms", None),
                "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                "completion_tokens": getattr(usage, "completion_tokens", 0),
                "cost_usd": getattr(usage, "cost_usd", 0.0),
                "metrics": metrics,
                "metric_details": details,
            }
        )

    answerable = [c for c in cases if c["category"] == "answerable"]
    unanswerable = [c for c in cases if c["category"] == "unanswerable"]
    metrics = summarize(answerable)
    metrics.update(summarize(unanswerable, ["abstained"]))
    total_cost = sum(c["cost_usd"] or 0.0 for c in cases)
    return build_record(
        kind="answers",
        label=label,
        settings=service.settings,
        dataset_path=dataset_path,
        split=split,
        cases=cases,
        metrics=metrics,
        extra={
            "by_source": {
                source: summarize([c for c in answerable if c["source"] == source])
                for source in sorted({c["source"] for c in answerable})
            },
            "latency": latency_summary([c["latency_ms"] for c in cases]),
            "cost": {
                "generation_total_usd": round(total_cost, 6),
                "generation_per_query_usd": round(total_cost / len(cases), 6) if cases else None,
                "mean_prompt_tokens": (
                    round(sum(c["prompt_tokens"] for c in cases) / len(cases), 1) if cases else None
                ),
                "mean_completion_tokens": (
                    round(sum(c["completion_tokens"] for c in cases) / len(cases), 1)
                    if cases
                    else None
                ),
            },
        },
    )
