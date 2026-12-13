"""Run the golden-set answer eval for the API / UI and keep the latest result."""

from __future__ import annotations

import os
from pathlib import Path

from src.core.schemas import (
    EvalCaseResultResponse,
    EvalMetricResultResponse,
    EvalRunResponse,
    EvalSummaryResponse,
)
from src.core.service import RAGService


def _results_dir(service: RAGService) -> Path:
    return service.config.data_dir / "evals"


def _latest_results_path(service: RAGService) -> Path:
    return _results_dir(service) / f"{service.config.name}_latest.json"


def load_latest_eval_result(service: RAGService) -> EvalRunResponse | None:
    path = _latest_results_path(service)
    if not path.exists():
        return None
    return EvalRunResponse.model_validate_json(path.read_text())


def save_latest_eval_result(service: RAGService, result: EvalRunResponse) -> Path:
    path = _latest_results_path(service)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.model_dump_json(indent=2))
    return path


def _case_success(case: dict) -> bool:
    if case["category"] == "unanswerable":
        return bool(case["abstained"])
    if case["abstained"]:
        return False
    return all(detail["success"] for detail in case["metric_details"])


def record_to_response(record: dict, project: str, collection_name: str) -> EvalRunResponse:
    """Convert an eval run record (eval/records.py) into the API response model."""
    cases = []
    for case in record["cases"]:
        metric_rows = [EvalMetricResultResponse(**detail) for detail in case["metric_details"]]
        if not metric_rows:
            for name, value in case["metrics"].items():
                metric_rows.append(
                    EvalMetricResultResponse(
                        name=name, score=value, threshold=None, success=value == 1.0
                    )
                )
        cases.append(
            EvalCaseResultResponse(
                id=case["id"],
                query=case["query"],
                expected_answer=case["expected_answer"],
                actual_answer=case["answer"],
                sources=case["sources"],
                retrieval_context=case.get("context_preview", []),
                metrics=metric_rows,
                success=_case_success(case),
            )
        )
    passed = sum(1 for case in cases if case.success)
    started = record["created_at"]
    summary = EvalSummaryResponse(
        project=project,
        collection_name=collection_name,
        started_at=started,
        completed_at=record.get("completed_at", started),
        duration_seconds=record.get("duration_seconds", 0.0),
        dataset_size=len(cases),
        passed_cases=passed,
        failed_cases=len(cases) - passed,
        success_rate=round(passed / len(cases), 4) if cases else 0.0,
        success=passed == len(cases),
        metric_means={name: value["mean"] for name, value in record["metrics"].items()},
        latency_p95_ms=record.get("latency", {}).get("p95_ms"),
        cost_per_query_usd=record.get("cost", {}).get("generation_per_query_usd"),
    )
    return EvalRunResponse(summary=summary, cases=cases)


def run_medrag_eval(service: RAGService) -> EvalRunResponse:
    from datetime import UTC, datetime

    from eval.dataset import load_golden, select
    from eval.judge import openai_judge
    from eval.runners.answers import run_answer_eval
    from eval.shared.metrics import build_rag_metrics

    if not service.collection_ready():
        raise FileNotFoundError(
            f"Qdrant collection '{service.config.collection_name}' is missing. "
            "Run the indexing command first."
        )
    split = os.getenv("EVAL_SPLIT", "all")
    items = select(load_golden(service.config.golden_dataset_path), split=split)
    started = datetime.now(UTC)
    record = run_answer_eval(
        service,
        items,
        label="api",
        split=split,
        dataset_path=service.config.golden_dataset_path,
        metrics_factory=build_rag_metrics,
        judge=openai_judge(),
    )
    completed = datetime.now(UTC)
    record["completed_at"] = completed.isoformat(timespec="seconds")
    record["duration_seconds"] = round((completed - started).total_seconds(), 2)
    result = record_to_response(record, service.config.name, service.config.collection_name)
    save_latest_eval_result(service, result)
    return result
