from __future__ import annotations

import json
from pathlib import Path

import deepeval.metrics as deepeval_metrics

from eval.shared import metrics as shared_metrics
from eval.shared.metrics import build_rag_metrics
from src.core.base import MetadataField, ProjectConfig
from src.core.evals import load_latest_eval_result, run_medrag_eval
from src.core.schemas import QueryArtifacts, RAGResponse


class _FakeMetric:
    def __init__(self, name="internal", threshold=0.7, model=None, score=1.0, **kwargs):
        self.name = name
        self.threshold = threshold
        self.model = model
        self._score = score

    def measure(self, test_case, _show_indicator: bool = False):  # noqa: ANN001
        self.score = self._score
        self.success = self._score >= self.threshold
        self.reason = "Looks good."
        self.error = None


class _FakeService:
    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.settings = object()

    def collection_ready(self) -> bool:
        return True

    def query(self, question: str) -> QueryArtifacts:
        return QueryArtifacts(
            response=RAGResponse(
                answer=f"Answer for: {question} [1]",
                evidence="Evidence summary",
                sources=["[1] WHO: WHO_BP.pdf"],
                confidence="moderate",
                disclaimer="For educational purposes only.",
            ),
            retrieval_context=["Context snippet"],
        )


def _config(tmp_path: Path) -> ProjectConfig:
    return ProjectConfig(
        name="medrag",
        collection_name="medrag_collection_bge_small",
        system_prompt="prompt",
        disclaimer="disclaimer",
        data_dir=tmp_path / "data",
        metadata_fields=[MetadataField(name="source_org", type="str", description="org")],
        golden_dataset_path=tmp_path / "golden.json",
        safeguard_policy="policy",
    )


def _write_dataset(config: ProjectConfig) -> None:
    config.golden_dataset_path.write_text(
        json.dumps(
            [
                {
                    "id": "med_001",
                    "query": "What is the first-line treatment?",
                    "expected_answer": "Expected answer",
                    "gold_keywords": ["first-line"],
                }
            ]
        )
    )


def test_run_medrag_eval_persists_latest_results(monkeypatch, tmp_path: Path) -> None:
    config = _config(tmp_path)
    _write_dataset(config)
    service = _FakeService(config)
    monkeypatch.setattr(
        shared_metrics,
        "build_rag_metrics",
        lambda: [_FakeMetric("Groundedness"), _FakeMetric("Answer Relevance", score=0.8)],
    )
    monkeypatch.setattr("eval.judge.openai_judge", lambda: None)

    result = run_medrag_eval(service)
    latest = load_latest_eval_result(service)

    assert result.summary.success is True
    assert result.summary.dataset_size == 1
    assert [metric.name for metric in result.cases[0].metrics] == [
        "Groundedness",
        "Answer Relevance",
    ]
    assert result.summary.metric_means["groundedness"] == 1.0
    assert latest == result


def test_run_medrag_eval_marks_metric_errors_as_failed(monkeypatch, tmp_path: Path) -> None:
    config = _config(tmp_path)
    _write_dataset(config)

    class _Exploding(_FakeMetric):
        def measure(self, test_case, _show_indicator: bool = False):  # noqa: ANN001
            raise RuntimeError("metric exploded")

    monkeypatch.setattr(shared_metrics, "build_rag_metrics", lambda: [_Exploding("Groundedness")])
    monkeypatch.setattr("eval.judge.openai_judge", lambda: None)

    result = run_medrag_eval(_FakeService(config))

    assert result.summary.success is False
    assert result.cases[0].metrics[0].error == "metric exploded"


def test_build_rag_metrics_uses_requested_labels_and_judge(monkeypatch) -> None:
    for name in (
        "AnswerRelevancyMetric",
        "FaithfulnessMetric",
        "ContextualPrecisionMetric",
        "ContextualRecallMetric",
        "GEval",
    ):
        monkeypatch.setattr(deepeval_metrics, name, _FakeMetric)

    metrics = build_rag_metrics(model="judge-model")

    assert [metric.name for metric in metrics] == [
        "Answer Relevance",
        "Groundedness",
        "Context Precision",
        "Context Recall",
        "Correctness",
    ]
    assert {metric.model for metric in metrics} == {"judge-model"}
