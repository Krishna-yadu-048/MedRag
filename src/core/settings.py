from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


def _env_optional_float(name: str) -> float | None:
    value = (os.getenv(name) or "").strip().lower()
    if value in {"", "auto"}:
        return None
    return float(value)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AppSettings:
    active_project: str
    qdrant_host: str
    qdrant_port: int
    openai_model: str
    embedding_model: str
    embedding_output_dimensionality: int
    embedding_batch_size: int
    chunk_size: int
    chunk_overlap: int
    query_mode: str
    similarity_top_k: int
    sparse_top_k: int
    hybrid_alpha: float
    groq_api_key: str | None
    groq_prompt_guard_model: str
    groq_safeguard_model: str
    guardrail_timeout_seconds: float
    prompt_guard_threshold: float
    # Fields below have defaults so older call sites (and tests) keep working.
    llm_price_input_per_1m: float = 0.15
    llm_price_output_per_1m: float = 0.60
    hybrid_index: bool = False
    sparse_model: str = "Qdrant/bm25"
    # None = use the calibrated threshold if one exists; 0 = never abstain.
    abstain_threshold: float | None = None
    api_key: str | None = None
    admin_api_key: str | None = None
    allow_no_auth: bool = False
    rate_limit_per_minute: int = 20
    max_upload_mb: float = 25.0
    embedding_model_path: str | None = None

    @classmethod
    def from_env(cls) -> "AppSettings":
        return cls(
            active_project=os.getenv("ACTIVE_PROJECT", "medrag"),
            qdrant_host=os.getenv("QDRANT_HOST", "localhost"),
            qdrant_port=int(os.getenv("QDRANT_PORT", "6333")),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            embedding_output_dimensionality=int(
                os.getenv("EMBEDDING_OUTPUT_DIMENSIONALITY", "384")
            ),
            embedding_batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "16")),
            chunk_size=int(os.getenv("CHUNK_SIZE", "1024")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "100")),
            query_mode=os.getenv("VECTOR_STORE_QUERY_MODE", "default"),
            similarity_top_k=int(os.getenv("SIMILARITY_TOP_K", "8")),
            sparse_top_k=int(os.getenv("SPARSE_TOP_K", "8")),
            hybrid_alpha=float(os.getenv("HYBRID_ALPHA", "0.5")),
            groq_api_key=os.getenv("GROQ_API_KEY") or None,
            groq_prompt_guard_model=os.getenv(
                "GROQ_PROMPT_GUARD_MODEL", "meta-llama/llama-prompt-guard-2-86m"
            ),
            groq_safeguard_model=os.getenv(
                "GROQ_SAFEGUARD_MODEL", "openai/gpt-oss-safeguard-20b"
            ),
            guardrail_timeout_seconds=float(os.getenv("GUARDRAIL_TIMEOUT_SECONDS", "2.0")),
            prompt_guard_threshold=float(os.getenv("PROMPT_GUARD_THRESHOLD", "0.1")),
            # USD per 1M tokens; defaults are gpt-4o-mini list prices. Update if you
            # change OPENAI_MODEL or OpenAI changes its pricing.
            llm_price_input_per_1m=float(os.getenv("LLM_PRICE_INPUT_PER_1M", "0.15")),
            llm_price_output_per_1m=float(os.getenv("LLM_PRICE_OUTPUT_PER_1M", "0.60")),
            # Store BM25 sparse vectors next to dense ones so hybrid queries work.
            # Hybrid query mode needs an index built with this on.
            hybrid_index=_env_bool("HYBRID_INDEX", default=False)
            or os.getenv("VECTOR_STORE_QUERY_MODE", "default") == "hybrid",
            sparse_model=os.getenv("SPARSE_MODEL", "Qdrant/bm25"),
            abstain_threshold=_env_optional_float("ABSTAIN_THRESHOLD"),
            api_key=os.getenv("API_KEY") or None,
            admin_api_key=os.getenv("ADMIN_API_KEY") or None,
            allow_no_auth=_env_bool("ALLOW_NO_AUTH", default=False),
            rate_limit_per_minute=int(os.getenv("RATE_LIMIT_PER_MINUTE", "20")),
            max_upload_mb=float(os.getenv("MAX_UPLOAD_MB", "25")),
            # Folder with a fine-tuned model.onnx; EMBEDDING_MODEL then names it.
            embedding_model_path=os.getenv("EMBEDDING_MODEL_PATH") or None,
        )


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    return AppSettings.from_env()


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]