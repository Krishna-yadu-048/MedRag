"""Embedding model loading: a stock FastEmbed model, or a fine-tuned ONNX export.

A fine-tuned model (see finetune/) is loaded from EMBEDDING_MODEL_PATH through
FastEmbed's custom-model support, so the API image needs no PyTorch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.core.settings import AppSettings

_REGISTERED: set[str] = set()


def register_local_model(model_name: str, dim: int) -> None:
    """Register a CLS-pooled, normalised BERT-style ONNX model (the bge family) once."""
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType

    if model_name in _REGISTERED:
        return
    builtin = {m["model"].lower() for m in TextEmbedding.list_supported_models()}
    if model_name.lower() in builtin:
        raise ValueError(
            f"EMBEDDING_MODEL '{model_name}' is a stock FastEmbed model. Give the fine-tuned "
            "model its own name, e.g. medrag/bge-small-finetuned."
        )
    TextEmbedding.add_custom_model(
        model=model_name,
        pooling=PoolingType.CLS,
        normalization=True,
        sources=ModelSource(hf=model_name),  # never downloaded: the local path wins
        dim=dim,
        model_file="model.onnx",
    )
    _REGISTERED.add(model_name)


def load_local_onnx_embedding(model_name: str, path: Path | str, dim: int, batch_size: int = 16):
    from llama_index.embeddings.fastembed import FastEmbedEmbedding

    model_dir = Path(path)
    if not (model_dir / "model.onnx").exists():
        raise FileNotFoundError(f"No model.onnx in {model_dir}. Run `python -m finetune export`.")
    register_local_model(model_name, dim)
    return FastEmbedEmbedding(
        model_name=model_name,
        embed_batch_size=batch_size,
        specific_model_path=str(model_dir),
    )


def build_embed_model(settings: AppSettings) -> Any:
    if settings.embedding_model_path:
        return load_local_onnx_embedding(
            settings.embedding_model,
            settings.embedding_model_path,
            settings.embedding_output_dimensionality,
            settings.embedding_batch_size,
        )

    from llama_index.embeddings.fastembed import FastEmbedEmbedding

    return FastEmbedEmbedding(
        model_name=settings.embedding_model,
        embed_batch_size=settings.embedding_batch_size,
    )
