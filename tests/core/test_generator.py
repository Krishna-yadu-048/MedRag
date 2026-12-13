from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.core import generator
from src.core.base import MetadataField, ProjectConfig
from src.core.retriever import source_label
from src.core.usage import QueryUsage


def _config(tmp_path) -> ProjectConfig:
    return ProjectConfig(
        name="medrag",
        collection_name="test_collection",
        system_prompt="You are a clinical guidelines assistant.",
        disclaimer="Educational only.",
        data_dir=tmp_path,
        metadata_fields=[MetadataField(name="source_org", type="str", description="org")],
        golden_dataset_path=tmp_path / "golden.json",
        safeguard_policy="policy",
    )


def _node(node_id: str, text: str, score: float, **metadata):
    node = SimpleNamespace(node_id=node_id, text=text, metadata=metadata)
    return SimpleNamespace(node=node, score=score)


class _FakeIndex:
    def __init__(self, nodes):
        self.nodes = nodes
        self.retriever_kwargs = None

    def as_retriever(self, **kwargs):
        self.retriever_kwargs = kwargs
        return SimpleNamespace(retrieve=lambda question: self.nodes)


class _FakeLLM:
    def __init__(self, content: str, counts: dict | None = None):
        self.content = content
        self.counts = counts or {}
        self.messages = None

    def chat(self, messages):
        self.messages = messages
        return SimpleNamespace(
            message=SimpleNamespace(content=self.content), additional_kwargs=self.counts
        )


@pytest.fixture
def nodes():
    return [
        _node("n1", "Thiazides, ACEis/ARBs and CCBs are first-line.", 0.82,
              source_org="WHO", source_file="WHO_BP.pdf"),
        _node("n2", "Follow up monthly until target.", 0.61,
              source_org="WHO", source_file="WHO_BP.pdf", page=17),
    ]


def test_answer_question_returns_trace_usage_and_numbered_sources(
    monkeypatch, tmp_path, nodes, make_settings
):
    llm = _FakeLLM("Use any of three classes [1].", {"prompt_tokens": 1000, "completion_tokens": 100})
    monkeypatch.setattr(generator, "_build_llm", lambda settings: llm)

    result = generator.answer_question(
        _FakeIndex(nodes), "First-line drugs?", _config(tmp_path), make_settings()
    )

    assert result.response.answer == "Use any of three classes [1]."
    assert result.response.sources == [
        "[1] WHO: WHO_BP.pdf",
        "[2] WHO: WHO_BP.pdf (page 17)",
    ]
    assert [chunk.rank for chunk in result.retrieved] == [1, 2]
    assert result.retrieved[0].score == pytest.approx(0.82)
    assert result.retrieval_context == [n.node.text for n in nodes]
    assert result.usage == QueryUsage(prompt_tokens=1000, completion_tokens=100, cost_usd=0.00021)
    assert result.latency_ms >= result.retrieval_ms >= 0
    user_prompt = llm.messages[1].content
    assert "[1] (WHO: WHO_BP.pdf)" in user_prompt and "Question: First-line drugs?" in user_prompt
    assert "[2]" in llm.messages[0].content  # citation rules are in the system prompt


def test_answer_question_skips_llm_when_nothing_is_retrieved(monkeypatch, tmp_path, make_settings):
    def _fail(settings):
        raise AssertionError("LLM must not be called without context")

    monkeypatch.setattr(generator, "_build_llm", _fail)

    result = generator.answer_question(_FakeIndex([]), "Anything?", _config(tmp_path), make_settings())

    assert result.response.answer == generator.NO_CONTEXT_ANSWER
    assert result.retrieved == []
    assert result.usage.total_tokens == 0


def test_hybrid_mode_passes_hybrid_retriever_kwargs(monkeypatch, tmp_path, nodes, make_settings):
    monkeypatch.setattr(generator, "_build_llm", lambda settings: _FakeLLM("ok"))
    index = _FakeIndex(nodes)

    generator.answer_question(
        index, "q?", _config(tmp_path), make_settings(query_mode="hybrid", hybrid_alpha=0.3)
    )

    assert index.retriever_kwargs["vector_store_query_mode"] == "hybrid"
    assert index.retriever_kwargs["alpha"] == 0.3


def test_source_label_handles_pubmed_and_seed_metadata():
    pubmed = {"source_org": "PubMed", "Title of this paper": "BP trial"}
    seed = {"source_org": "Bootstrap", "source_file": "bootstrap_seed"}

    assert source_label(pubmed) == "PubMed: BP trial"
    assert source_label(seed) == "Bootstrap: seed summary"


def test_query_usage_handles_missing_counts():
    assert QueryUsage.from_token_counts(None, 0.15, 0.6) == QueryUsage()


def _calibration(threshold=0.7, kind="default"):
    from src.core.confidence import Calibration

    return Calibration(slope=10.0, intercept=-6.0, abstain_threshold=threshold,
                       score_kind=kind, fitted_on="unit", n_examples=10)


def test_low_retrieval_score_abstains_without_calling_llm(monkeypatch, tmp_path, make_settings):
    def _fail(settings):
        raise AssertionError("LLM must not be called when abstaining")

    monkeypatch.setattr(generator, "_build_llm", _fail)
    weak = [_node("n1", "Unrelated text", 0.42, source_org="WHO", source_file="WHO_BP.pdf")]

    result = generator.answer_question(
        _FakeIndex(weak), "Capital of Australia?", _config(tmp_path), make_settings(),
        calibration=_calibration(threshold=0.7),
    )

    assert result.response.abstained is True
    assert result.response.answer == generator.NO_CONTEXT_ANSWER
    assert result.response.sources == [] and result.retrieval_context == []
    assert result.response.confidence == "low"
    assert result.retrieved[0].score == pytest.approx(0.42)  # still traced for evals


def test_calibrated_confidence_on_answered_question(monkeypatch, tmp_path, nodes, make_settings):
    monkeypatch.setattr(generator, "_build_llm", lambda settings: _FakeLLM("Answer [1]."))

    result = generator.answer_question(
        _FakeIndex(nodes), "First-line drugs?", _config(tmp_path), make_settings(),
        calibration=_calibration(threshold=0.7),
    )

    # sigmoid(10 * 0.82 - 6) = 0.900
    assert result.response.abstained is False
    assert result.response.confidence_score == pytest.approx(0.9002, abs=1e-4)
    assert result.response.confidence == "high"


def test_zero_threshold_disables_gate(monkeypatch, tmp_path, make_settings):
    monkeypatch.setattr(generator, "_build_llm", lambda settings: _FakeLLM("Answer."))
    weak = [_node("n1", "text", 0.1, source_org="WHO")]

    result = generator.answer_question(
        _FakeIndex(weak), "q?", _config(tmp_path), make_settings(abstain_threshold=0.0),
        calibration=_calibration(threshold=0.7),
    )

    assert result.response.abstained is False


def test_calibration_from_another_retrieval_mode_is_ignored(
    monkeypatch, tmp_path, make_settings
):
    monkeypatch.setattr(generator, "_build_llm", lambda settings: _FakeLLM("Answer."))
    weak = [_node("n1", "text", 0.1, source_org="WHO")]

    result = generator.answer_question(
        _FakeIndex(weak), "q?", _config(tmp_path), make_settings(),
        calibration=_calibration(threshold=0.7, kind="hybrid"),
    )

    assert result.response.abstained is False
    assert result.response.confidence_score is None
