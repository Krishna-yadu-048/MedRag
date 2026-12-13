"""Rebuild the indexed chunks (same parser cache and splitter as the app) for training."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

BOILERPLATE_HINTS = (
    "all rights reserved",
    "creative commons",
    "isbn",
    "declaration of interest",
    "acknowledgements",
    "suggested citation",
)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    source: str


def _chunk_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_chunks(data_dir: Path, chunk_size: int, chunk_overlap: int, min_chars: int = 200):
    """Chunks from every parse-cache file plus the seed summaries, split like the indexer."""
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.schema import Document

    from src.projects.medrag.ingestor import MedRAGIngestor

    documents = []
    for path in sorted((Path(data_dir) / "parsed_cache").glob("*.json")):
        for entry in json.loads(path.read_text(encoding="utf-8")):
            documents.append(Document(text=entry["text"], metadata={"source": path.stem}))
    documents.extend(MedRAGIngestor(None)._load_bootstrap_documents())
    if not documents:
        raise FileNotFoundError(
            f"No parse cache in {data_dir}/parsed_cache. Build the index once first."
        )

    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: dict[str, Chunk] = {}
    for node in splitter.get_nodes_from_documents(documents):
        text = " ".join(node.get_content().split())
        if len(text) < min_chars:
            continue
        lowered = text.lower()
        if sum(hint in lowered for hint in BOILERPLATE_HINTS) >= 2:
            continue
        source = str(node.metadata.get("source") or node.metadata.get("title") or "")
        chunks.setdefault(_chunk_id(text), Chunk(_chunk_id(text), text, source))
    return list(chunks.values())
