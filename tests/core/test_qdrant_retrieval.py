"""End-to-end retrieval through the real LlamaIndex + Qdrant code path.

Uses Qdrant's in-memory mode and a tiny bag-of-words embedding, so it needs no
network, no API keys and no model download.
"""

from __future__ import annotations

import hashlib
import math
import re

import pytest
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import Document
from qdrant_client import QdrantClient

from src.core import indexer
from src.core.retriever import retrieve_chunks
from src.projects.medrag.config import MEDRAG_CONFIG

DIM = 64


class _HashEmbedding(BaseEmbedding):
    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * DIM
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            vector[int(hashlib.md5(token.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._vector(text)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)


@pytest.fixture
def in_memory_index(monkeypatch, make_settings):
    client = indexer.QdrantClientCompat(QdrantClient(":memory:"))
    monkeypatch.setattr(indexer, "build_qdrant_client", lambda settings: client)
    monkeypatch.setattr(indexer, "_build_embed_model", lambda settings: _HashEmbedding())
    docs = [
        Document(text="Follow up monthly after starting medication until target.",
                 metadata={"source_org": "WHO", "source_file": "WHO_BP.pdf"}),
        Document(text="Pregnancy: methyldopa and labetalol are preferred medicines.",
                 metadata={"source_org": "WHO", "source_file": "WHO_BP.pdf"}),
        Document(text="Metformin is first-line for type 2 diabetes.",
                 metadata={"source_org": "Bootstrap", "source_file": "bootstrap_seed"}),
    ]
    settings = make_settings(similarity_top_k=2)
    return indexer.build_index(docs, MEDRAG_CONFIG, settings), settings


def test_retrieve_chunks_returns_ranked_scored_chunks(in_memory_index):
    index, settings = in_memory_index

    chunks = retrieve_chunks(index, "preferred medicines in pregnancy labetalol", settings)

    assert [chunk.rank for chunk in chunks] == [1, 2]
    assert "labetalol" in chunks[0].text
    assert chunks[0].score is not None and chunks[0].score >= chunks[1].score
    assert chunks[0].source == "WHO: WHO_BP.pdf"
    assert chunks[0].node_id
