from __future__ import annotations

from typing import Any

from src.core.schemas import RetrievedChunk
from src.core.settings import AppSettings

# PubmedReader stores the title under this key instead of "title".
_PUBMED_TITLE_KEY = "Title of this paper"


def build_retriever(index: Any, settings: AppSettings):
    retriever_kwargs: dict[str, Any] = {"similarity_top_k": settings.similarity_top_k}
    if settings.query_mode == "hybrid":
        retriever_kwargs.update(
            {
                "vector_store_query_mode": "hybrid",
                "sparse_top_k": settings.sparse_top_k,
                "alpha": settings.hybrid_alpha,
            }
        )
    return index.as_retriever(**retriever_kwargs)


def retrieve_chunks(index: Any, question: str, settings: AppSettings) -> list[RetrievedChunk]:
    """Retrieve the top-k chunks for a question, keeping their rank and score."""
    nodes = build_retriever(index, settings).retrieve(question)
    return [to_retrieved_chunk(rank, node) for rank, node in enumerate(nodes, start=1)]


def to_retrieved_chunk(rank: int, node_with_score: Any) -> RetrievedChunk:
    node = getattr(node_with_score, "node", None)
    metadata = dict(getattr(node, "metadata", {}) or {})
    text = getattr(node, "text", "") or ""
    score = getattr(node_with_score, "score", None)
    return RetrievedChunk(
        rank=rank,
        node_id=str(getattr(node, "node_id", "") or getattr(node, "id_", "") or rank),
        text=text,
        score=float(score) if score is not None else None,
        source=source_label(metadata),
        metadata=metadata,
    )


def source_label(metadata: dict[str, Any]) -> str:
    source_org = metadata.get("source_org") or metadata.get("source") or "Unknown source"
    source_file = (
        metadata.get("title")
        or metadata.get(_PUBMED_TITLE_KEY)
        or metadata.get("source_file")
        or "Unknown document"
    )
    if source_file == "bootstrap_seed":
        source_file = "seed summary"
    label = f"{source_org}: {source_file}"
    page = metadata.get("page") or metadata.get("page_label")
    if page is not None:
        label = f"{label} (page {page})"
    return label
