"""Claim-level citation evaluation (ALCE-style) for answers with [n] markers.

For each sentence of an answer we check whether its cited passages support it
(citation recall) and whether each individual citation is relevant (citation
precision). Coverage and validity are computed without an LLM.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from eval.judge import JudgeFn

_CITATION = re.compile(r"\[(\d+)\]")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")

JUDGE_SYSTEM_PROMPT = (
    "You check citations in answers produced by a retrieval system. For each numbered "
    "sentence you get the passages it cites. Decide two things:\n"
    "1. supported: true if the cited passages, taken together, fully support the "
    "sentence's factual claims; false otherwise (including when nothing is cited).\n"
    "2. For each cited passage, relevant: true if that passage on its own supports at "
    "least part of the sentence.\n"
    'Return JSON only: {"sentences": [{"index": 0, "supported": true, '
    '"citations": [{"n": 1, "relevant": true}]}]}'
)


@dataclass(frozen=True)
class CitedSentence:
    text: str
    citations: list[int] = field(default_factory=list)


def split_cited_sentences(answer: str) -> list[CitedSentence]:
    sentences = []
    for raw in _SENTENCE_SPLIT.split(answer.strip()):
        raw = raw.strip()
        if not raw:
            continue
        numbers = [int(n) for n in _CITATION.findall(raw)]
        text = _CITATION.sub("", raw).strip()
        if len(text) < 3:
            # A trailing "[2]." on its own belongs to the previous sentence.
            if sentences and numbers:
                previous = sentences[-1]
                sentences[-1] = CitedSentence(previous.text, previous.citations + numbers)
            continue
        sentences.append(CitedSentence(text=text, citations=numbers))
    return sentences


def citation_coverage(sentences: Sequence[CitedSentence]) -> float | None:
    if not sentences:
        return None
    return sum(1 for s in sentences if s.citations) / len(sentences)


def citation_validity(sentences: Sequence[CitedSentence], n_passages: int) -> float | None:
    """Share of citation markers that point at a passage that was actually provided."""
    cited = [n for s in sentences for n in s.citations]
    if not cited:
        return None
    return sum(1 for n in cited if 1 <= n <= n_passages) / len(cited)


def judge_citations(
    sentences: Sequence[CitedSentence],
    passages: Sequence[str],
    judge: JudgeFn,
    max_passage_chars: int = 1500,
) -> dict[str, float | None]:
    """Citation recall/precision from one judge call per answer."""
    cited_sentences = [(i, s) for i, s in enumerate(sentences) if s.citations]
    if not cited_sentences:
        return {"citation_recall": 0.0 if sentences else None, "citation_precision": None}

    payload = []
    for i, sentence in cited_sentences:
        payload.append(
            {
                "index": i,
                "sentence": sentence.text,
                "cited_passages": {
                    str(n): " ".join(passages[n - 1].split())[:max_passage_chars]
                    for n in sorted(set(sentence.citations))
                    if 1 <= n <= len(passages)
                },
            }
        )
    verdict = judge(JUDGE_SYSTEM_PROMPT, json.dumps({"sentences": payload}, ensure_ascii=False))
    by_index = {int(item.get("index", -1)): item for item in verdict.get("sentences", [])}

    supported = 0
    relevant = 0
    total_citations = 0
    for i, sentence in cited_sentences:
        item = by_index.get(i, {})
        supported += int(bool(item.get("supported")))
        flags = {int(c.get("n", -1)): bool(c.get("relevant")) for c in item.get("citations", [])}
        for n in sorted(set(sentence.citations)):
            total_citations += 1
            relevant += int(flags.get(n, False))

    # Uncited sentences count as unsupported for recall.
    return {
        "citation_recall": supported / len(sentences),
        "citation_precision": relevant / total_citations if total_citations else None,
    }


def citation_metrics(
    answer: str, passages: Sequence[str], judge: JudgeFn | None
) -> dict[str, float | None]:
    sentences = split_cited_sentences(answer)
    metrics: dict[str, float | None] = {
        "citation_coverage": citation_coverage(sentences),
        "citation_validity": citation_validity(sentences, len(passages)),
    }
    if judge is not None:
        metrics.update(judge_citations(sentences, passages, judge))
    return metrics
