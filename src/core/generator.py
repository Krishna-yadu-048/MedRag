from __future__ import annotations

import time
from typing import Any

from src.core.base import ProjectConfig
from src.core.confidence import (
    Calibration,
    calibration_applies,
    confidence_label,
    resolve_abstain_threshold,
)
from src.core.retriever import retrieve_chunks
from src.core.schemas import QueryArtifacts, RAGResponse, RetrievedChunk
from src.core.settings import AppSettings
from src.core.telemetry import tracer
from src.core.usage import QueryUsage

CITATION_RULES = (
    "Each context passage is numbered like [1]. After every sentence that uses a passage, "
    "cite it with its number in square brackets, for example [2] or [1][3]. Cite only "
    "passages that support the sentence. If the passages do not contain the answer, say "
    "that the indexed guidance does not cover the question instead of guessing."
)

NO_CONTEXT_ANSWER = (
    "The indexed guidance does not cover this question closely enough to answer it reliably."
)


def _build_llm(settings: AppSettings):
    from llama_index.llms.openai import OpenAI

    return OpenAI(model=settings.openai_model, temperature=0.1)


def build_messages(question: str, chunks: list[RetrievedChunk], config: ProjectConfig):
    from llama_index.core.llms import ChatMessage

    passages = "\n\n".join(
        f"[{chunk.rank}] ({chunk.source})\n{' '.join(chunk.text.split())}" for chunk in chunks
    )
    user_prompt = (
        f"Context passages:\n{passages}\n\n"
        f"Question: {question}\n\n"
        "Answer in 2-4 sentences with citations."
    )
    return [
        ChatMessage(role="system", content=f"{config.system_prompt}\n\n{CITATION_RULES}"),
        ChatMessage(role="user", content=user_prompt),
    ]


def answer_question(
    index: Any,
    question: str,
    config: ProjectConfig,
    settings: AppSettings,
    calibration: Calibration | None = None,
) -> QueryArtifacts:
    started = time.perf_counter()
    with tracer.start_as_current_span("rag.retrieve") as span:
        chunks = retrieve_chunks(index, question, settings)
        span.set_attribute("rag.chunks", len(chunks))
        span.set_attribute("rag.query_mode", settings.query_mode)
        if chunks and chunks[0].score is not None:
            span.set_attribute("rag.top_score", chunks[0].score)
    retrieval_ms = (time.perf_counter() - started) * 1000

    top_score = chunks[0].score if chunks else None
    calibrated = calibration_applies(calibration, settings.query_mode, settings.embedding_model)
    probability = (
        round(calibration.probability(top_score), 4)
        if calibrated and top_score is not None
        else None
    )
    threshold = resolve_abstain_threshold(
        settings.abstain_threshold, calibration, settings.query_mode, settings.embedding_model
    )
    abstained = not chunks or (
        threshold is not None and (top_score is None or top_score < threshold)
    )

    trace_span = tracer.start_span("rag.decision")
    trace_span.set_attribute("rag.abstained", abstained)
    if probability is not None:
        trace_span.set_attribute("rag.confidence", probability)
    trace_span.end()

    if abstained:
        # Weak retrieval: decline without spending an LLM call on a likely guess.
        answer = NO_CONTEXT_ANSWER
        usage = QueryUsage()
    else:
        with tracer.start_as_current_span("rag.generate") as span:
            llm_response = _build_llm(settings).chat(build_messages(question, chunks, config))
            answer = (llm_response.message.content or "").strip()
            usage = QueryUsage.from_token_counts(
                getattr(llm_response, "additional_kwargs", None),
                settings.llm_price_input_per_1m,
                settings.llm_price_output_per_1m,
            )
            span.set_attribute("llm.model", settings.openai_model)
            span.set_attribute("llm.prompt_tokens", usage.prompt_tokens)
            span.set_attribute("llm.completion_tokens", usage.completion_tokens)
            span.set_attribute("llm.cost_usd", usage.cost_usd)

    return QueryArtifacts(
        response=RAGResponse(
            answer=answer,
            evidence=(
                "The closest passages scored below the answer threshold."
                if abstained and chunks
                else _build_evidence_summary(chunks)
            ),
            sources=[] if abstained else [f"[{chunk.rank}] {chunk.source}" for chunk in chunks],
            confidence="low" if abstained else confidence_label(probability, len(chunks)),
            confidence_score=probability,
            abstained=abstained,
            disclaimer=config.disclaimer,
        ),
        # Judges get the full text of every chunk the generator saw.
        retrieval_context=[] if abstained else [chunk.text for chunk in chunks if chunk.text],
        retrieved=chunks,
        usage=usage,
        retrieval_ms=round(retrieval_ms, 2),
        latency_ms=round((time.perf_counter() - started) * 1000, 2),
    )


def _build_evidence_summary(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "No supporting evidence was retrieved."
    snippets = [" ".join(chunk.text.split())[:500] for chunk in chunks[:2] if chunk.text]
    return " | ".join(snippets) if snippets else "Supporting evidence was retrieved."
