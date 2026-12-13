import sys
import types

from src.core.indexer import _build_embed_model
from src.core.settings import AppSettings


class DummyFastEmbedEmbedding:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def test_build_embed_model_uses_fastembed(monkeypatch):
    fake_module = types.ModuleType("llama_index.embeddings.fastembed")
    fake_module.FastEmbedEmbedding = DummyFastEmbedEmbedding
    monkeypatch.setitem(sys.modules, "llama_index.embeddings.fastembed", fake_module)

    settings = AppSettings(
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

    embed_model = _build_embed_model(settings)

    assert isinstance(embed_model, DummyFastEmbedEmbedding)
    assert embed_model.kwargs["model_name"] == "BAAI/bge-small-en-v1.5"


class _RecordingVectorStore:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _patch_vector_store(monkeypatch):
    fake_module = types.ModuleType("llama_index.vector_stores.qdrant")
    fake_module.QdrantVectorStore = _RecordingVectorStore
    monkeypatch.setitem(sys.modules, "llama_index.vector_stores.qdrant", fake_module)
    monkeypatch.setattr("src.core.indexer.build_qdrant_client", lambda settings: object())


def test_vector_store_enables_sparse_vectors_for_hybrid_index(monkeypatch, make_settings):
    from src.core.indexer import _build_vector_store
    from src.projects.medrag.config import MEDRAG_CONFIG

    _patch_vector_store(monkeypatch)

    store = _build_vector_store(MEDRAG_CONFIG, make_settings(hybrid_index=True))

    assert store.kwargs["enable_hybrid"] is True
    assert store.kwargs["fastembed_sparse_model"] == "Qdrant/bm25"


def test_vector_store_is_dense_only_by_default(monkeypatch, make_settings):
    from src.core.indexer import _build_vector_store
    from src.projects.medrag.config import MEDRAG_CONFIG

    _patch_vector_store(monkeypatch)

    store = _build_vector_store(MEDRAG_CONFIG, make_settings())

    assert "enable_hybrid" not in store.kwargs


def test_hybrid_query_mode_turns_on_hybrid_index(monkeypatch):
    from src.core.settings import AppSettings

    monkeypatch.setenv("VECTOR_STORE_QUERY_MODE", "hybrid")
    monkeypatch.delenv("HYBRID_INDEX", raising=False)

    assert AppSettings.from_env().hybrid_index is True
