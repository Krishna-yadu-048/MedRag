from __future__ import annotations

import dataclasses
import os

import pytest

from src.core.settings import AppSettings

# Keep unit tests offline: no DeepEval usage pings.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

_BASE_SETTINGS = dict(
    active_project="medrag",
    qdrant_host="localhost",
    qdrant_port=6333,
    openai_model="gpt-4o-mini",
    embedding_model="BAAI/bge-small-en-v1.5",
    embedding_output_dimensionality=384,
    embedding_batch_size=16,
    chunk_size=1024,
    chunk_overlap=100,
    query_mode="default",
    similarity_top_k=8,
    sparse_top_k=8,
    hybrid_alpha=0.5,
    groq_api_key=None,
    groq_prompt_guard_model="meta-llama/llama-prompt-guard-2-86m",
    groq_safeguard_model="openai/gpt-oss-safeguard-20b",
    guardrail_timeout_seconds=2.0,
    prompt_guard_threshold=0.5,
)


@pytest.fixture
def make_settings():
    """Build AppSettings for tests without reading the environment."""

    def _make(**overrides) -> AppSettings:
        settings = AppSettings(**_BASE_SETTINGS)
        return dataclasses.replace(settings, **overrides)

    return _make
