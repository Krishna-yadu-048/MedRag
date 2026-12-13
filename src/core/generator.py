from __future__ import annotations

import time
from typing import Any

from src.core.base import ProjectConfig
from src.core.retriever import retrieve_chunks
from src.core.schemas import QueryArtifacts, RAGResponse, RetrievedChunk
from src.core.settings import AppSettings
from src.core.usage import QueryUsage

CITATION_RULES = (
    "Each context passage is numbered like [1]. After every sentence that uses a passage, "
    "cite it with its number in square brackets, for example [2] or [1][3]. Cite only "
    "passages that support the sentence. If the passages do not contain the answer, say "
    "that the indexed guidance does not cover the question instead of guessing."
)

NO_CONTEXT_ANSWER = "The indexed guidance does not contain information to answer this question."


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
    index: Any, question: str, config: ProjectConfig, settings: AppSettings
) -> QueryArtifacts:
    started = time.perf_counter()
    chunks = retrieve_chunks(index, question, settings)
    retrieval_ms = (time.perf_counter() - started) * 1000

    if chunks:
        llm_response = _build_llm(settings).chat(build_messages(question, chunks, config))
        answer = (llm_response.message.content or "").strip()
        usage = QueryUsage.from_token_counts(
            getattr(llm_response, "additional_kwargs", None),
            settings.llm_price_input_per_1m,
            settings.llm_price_output_per_1m,
        )
    else:
        answer = NO_CONTEXT_ANSWER
        usage = QueryUsage()

    return QueryArtifacts(
        response=RAGResponse(
            answer=answer,
            evidence=_build_evidence_summary(chunks),
            sources=[f"[{chunk.rank}] {chunk.source}" for chunk in chunks],
            confidence=_infer_confidence(chunks),
            disclaimer=config.disclaimer,
        ),
        # Judges get the full text of every chunk the generator saw.
        retrieval_context=[chunk.text for chunk in chunks if chunk.text],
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


def _infer_confidence(chunks: list[RetrievedChunk]) -> str:
    count = len(chunks)
    if count >= 4:
        return "high"
    if count >= 2:
        return "moderate"
    return "low"
