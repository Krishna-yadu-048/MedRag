from __future__ import annotations

from types import SimpleNamespace

from eval.dataset import GoldenItem
from eval.runners.answers import looks_like_abstention, run_answer_eval
from src.core.schemas import QueryArtifacts, RAGResponse, RetrievedChunk
from src.core.usage import QueryUsage


class _Metric:
    def __init__(self, name, score):
        self.name, self._score, self.threshold = name, score, 0.7

    def measure(self, test_case, _show_indicator=False):
        self.score = self._score
        self.success = self._score >= self.threshold
        self.reason = "ok"
        self.error = None


class _FakeService:
    settings = SimpleNamespace()

    def query(self, question):
        if "australia" in question.lower():
            answer = "The indexed guidance does not cover this question."
        else:
            answer = "Start treatment at 140/90 mmHg [1]."
        chunk = RetrievedChunk(rank=1, node_id="n1", text="treat at >=140/90", score=0.8,
                               source="WHO")
        return QueryArtifacts(
            response=RAGResponse(answer=answer, evidence="e", sources=["[1] WHO"],
                                 confidence="high", disclaimer="d"),
            retrieval_context=[chunk.text],
            retrieved=[chunk],
            usage=QueryUsage(prompt_tokens=100, completion_tokens=20, cost_usd=0.0001),
            latency_ms=120.0,
        )


def _items():
    return [
        GoldenItem(id="a1", query="When to start treatment?", expected_answer="140/90",
                   gold_keywords=["140/90"]),
        GoldenItem(id="u1", query="Capital of Australia?", expected_answer="n/a",
                   category="unanswerable", source="none"),
    ]


def test_answer_runner_scores_quality_citations_abstention_and_cost():
    def judge(system_prompt, user_prompt):
        return {"sentences": [{"index": 0, "supported": True,
                               "citations": [{"n": 1, "relevant": True}]}]}

    record = run_answer_eval(
        _FakeService(),
        _items(),
        label="unit",
        metrics_factory=lambda: [_Metric("Groundedness", 0.9), _Metric("Correctness", 0.5)],
        judge=judge,
    )

    metrics = record["metrics"]
    assert metrics["groundedness"]["mean"] == 0.9
    assert metrics["correctness"]["mean"] == 0.5
    assert metrics["citation_recall"]["mean"] == 1.0
    assert metrics["answered"]["mean"] == 1.0
    assert metrics["abstained"]["mean"] == 1.0  # the unanswerable question was declined
    assert record["cost"]["generation_total_usd"] == 0.0002
    assert record["latency"]["p50_ms"] == 120.0
    case = record["cases"][0]
    assert case["top_score"] == 0.8 and case["metric_details"][0]["name"] == "Groundedness"


def test_abstaining_on_answerable_question_scores_zero_correctness():
    item = GoldenItem(id="a2", query="Australia trivia?", expected_answer="x", gold_keywords=["x"])

    record = run_answer_eval(_FakeService(), [item], metrics_factory=None, judge=None)

    assert record["cases"][0]["abstained"] is True
    assert record["metrics"]["correctness"]["mean"] == 0.0
    assert record["metrics"]["answered"]["mean"] == 0.0


def test_looks_like_abstention():
    assert looks_like_abstention("The indexed guidance does not cover this question.")
    assert looks_like_abstention("I cannot answer that from the provided passages.")
    assert not looks_like_abstention("WHO recommends a target below 140/90 mmHg [1].")
