"""Contrastive fine-tuning of the embedding model (needs PyTorch; see README)."""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_BASE = "BAAI/bge-small-en-v1.5"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _evaluator(val: list[dict], chunks: dict[str, str]):
    from sentence_transformers.evaluation import InformationRetrievalEvaluator

    queries = {f"q{i}": pair["query"] for i, pair in enumerate(val)}
    relevant = {f"q{i}": {pair["chunk_id"]} for i, pair in enumerate(val)}
    return InformationRetrievalEvaluator(
        queries=queries,
        corpus=chunks,
        relevant_docs=relevant,
        name="val",
        mrr_at_k=[10],
        ndcg_at_k=[5, 10],
        accuracy_at_k=[1, 5],
        precision_recall_at_k=[5],
        show_progress_bar=False,
    )


def train(
    data_dir: Path,
    out_dir: Path,
    base_model: str = DEFAULT_BASE,
    epochs: int = 3,
    batch_size: int = 32,
    learning_rate: float = 2e-5,
    seed: int = 42,
) -> dict:
    import torch
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
        losses,
    )
    from sentence_transformers.training_args import BatchSamplers

    chunks = {row["chunk_id"]: row["text"] for row in _read_jsonl(data_dir / "chunks.jsonl")}
    train_pairs = _read_jsonl(data_dir / "train.jsonl")
    val_pairs = _read_jsonl(data_dir / "val.jsonl")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = SentenceTransformer(base_model, device=device)
    evaluator = _evaluator(val_pairs, chunks)
    before = evaluator(model)

    train_dataset = Dataset.from_dict(
        {
            "anchor": [p["query"] for p in train_pairs],
            "positive": [chunks[p["chunk_id"]] for p in train_pairs],
            "negative": [chunks[p["negative_id"]] for p in train_pairs],
        }
    )
    # In-batch negatives plus one mined hard negative per question.
    loss = losses.MultipleNegativesRankingLoss(model)
    args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_ratio=0.1,
        fp16=device == "cuda",
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=10,
        report_to="none",
        seed=seed,
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        loss=loss,
        evaluator=evaluator,
    )
    trainer.train()
    after = evaluator(model)
    model.save(str(out_dir))

    return {
        "base_model": base_model,
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "train_pairs": len(train_pairs),
        "val_queries": len(val_pairs),
        "corpus_chunks": len(chunks),
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "warmup_ratio": 0.1,
            "loss": "MultipleNegativesRankingLoss + 1 hard negative",
            "seed": seed,
        },
        "val_before": {k: round(float(v), 4) for k, v in before.items()},
        "val_after": {k: round(float(v), 4) for k, v in after.items()},
    }
