from __future__ import annotations

import json

import pytest

from eval.metrics.citations import (
    citation_coverage,
    citation_metrics,
    citation_validity,
    split_cited_sentences,
)

ANSWER = (
    "WHO recommends three first-line classes [1]. Follow up monthly until target [2][3]. "
    "This is educational information."
)
PASSAGES = ["first-line classes text", "monthly follow up text", "unrelated text"]


def test_split_cited_sentences_extracts_markers():
    sentences = split_cited_sentences(ANSWER)

    assert [s.citations for s in sentences] == [[1], [2, 3], []]
    assert sentences[0].text == "WHO recommends three first-line classes ."


def test_trailing_marker_attaches_to_previous_sentence():
    sentences = split_cited_sentences("Target is below 140/90 mmHg. [4]")
    assert len(sentences) == 1 and sentences[0].citations == [4]


def test_coverage_and_validity_without_judge():
    sentences = split_cited_sentences("A claim [1]. Another claim [9]. No citation here.")

    assert citation_coverage(sentences) == pytest.approx(2 / 3)
    assert citation_validity(sentences, n_passages=3) == 0.5
    assert citation_validity(split_cited_sentences("No markers."), 3) is None


def test_judge_based_recall_and_precision():
    seen = {}

    def fake_judge(system_prompt, user_prompt):
        seen["payload"] = json.loads(user_prompt)
        return {
            "sentences": [
                {"index": 0, "supported": True, "citations": [{"n": 1, "relevant": True}]},
                {
                    "index": 1,
                    "supported": True,
                    "citations": [{"n": 2, "relevant": True}, {"n": 3, "relevant": False}],
                },
            ]
        }

    metrics = citation_metrics(ANSWER, PASSAGES, fake_judge)

    # 2 of 3 sentences supported (the uncited one counts against recall).
    assert metrics["citation_recall"] == pytest.approx(2 / 3)
    # 2 of 3 individual citations relevant.
    assert metrics["citation_precision"] == pytest.approx(2 / 3)
    assert metrics["citation_coverage"] == pytest.approx(2 / 3)
    assert set(seen["payload"]["sentences"][1]["cited_passages"]) == {"2", "3"}


def test_uncited_answer_scores_zero_recall_without_calling_judge():
    def judge(*_):
        raise AssertionError("judge should not be called")

    metrics = citation_metrics("A claim with no citation.", PASSAGES, judge)
    assert metrics["citation_recall"] == 0.0
    assert metrics["citation_precision"] is None
