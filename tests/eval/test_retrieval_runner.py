from __future__ import annotations

from types import SimpleNamespace

from eval.dataset import GoldenItem
from eval.records import load_record, save_record
from eval.runners.retrieval import run_retrieval_eval
from src.core.schemas import RetrievedChunk

CORPUS = {
    "start": "WHO recommends treatment at >=140/90 mmHg.",
    "follow": "Follow up every 3-6 months once controlled.",
    "other": "Unrelated passage about something else.",
}


class _FakeService:
    settings = SimpleNamespace()

    def retrieve(self, question: str):
        order = ["follow", "start", "other"] if "follow" in question.lower() else ["start", "other"]
        return [
            RetrievedChunk(rank=i, node_id=key, text=CORPUS[key], score=1 - i / 10, source="WHO")
            for i, key in enumerate(order, start=1)
        ]


def _items():
    return [
        GoldenItem(id="a1", query="When to start treatment?", expected_answer="x",
                   gold_keywords=[">=140/90"], split="dev"),
        GoldenItem(id="a2", query="How often to follow up?", expected_answer="x",
                   gold_keywords=["every 3-6 months"], paraphrases=["Follow-up interval?"]),
        GoldenItem(id="u1", query="Capital of Australia?", expected_answer="x",
                   category="unanswerable", source="none"),
    ]


def test_retrieval_runner_scores_answerable_items_only(tmp_path):
    record = run_retrieval_eval(_FakeService(), _items(), label="unit", ks=(1, 3))

    assert record["kind"] == "retrieval"
    assert record["metrics"]["hit@1"]["mean"] == 1.0
    assert record["metrics"]["mrr"]["n"] == 2
    unanswerable = next(case for case in record["cases"] if case["id"] == "u1")
    assert unanswerable["metrics"] == {} and unanswerable["top_score"] is not None
    a2 = next(case for case in record["cases"] if case["id"] == "a2")
    assert a2["metrics"]["paraphrase_stability@5"] == 1.0
    assert record["latency"]["p95_ms"] is not None
    assert set(record["by_source"]) == {"guideline"}

    path = save_record(record, results_dir=tmp_path)
    assert path.name == "retrieval-unit.json"
    assert load_record(path)["metrics"] == record["metrics"]
