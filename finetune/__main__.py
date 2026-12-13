"""Fine-tune the embedding model on synthetic questions from the indexed corpus.

    python -m finetune data      # synthetic pairs + leak filter + hard negatives (OpenAI)
    python -m finetune train     # contrastive fine-tuning (PyTorch, GPU recommended)
    python -m finetune export    # ONNX export + parity check against PyTorch
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
RESULTS_DIR = HERE / "results"
MODELS_DIR = HERE.parent / "models"


def _write_jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")


def cmd_data(args: argparse.Namespace) -> None:
    from eval.dataset import load_golden
    from finetune.corpus import load_chunks
    from finetune.prepare import (
        dedupe,
        drop_leaks,
        fastembed_embedder,
        mine_hard_negatives,
        split_by_chunk,
    )
    from finetune.synth import generate_pairs, openai_generator
    from src.core.settings import get_settings
    from src.projects.medrag.config import MEDRAG_CONFIG

    settings = get_settings()
    chunks = load_chunks(MEDRAG_CONFIG.data_dir, settings.chunk_size, settings.chunk_overlap)
    if args.limit:
        chunks = chunks[: args.limit]
    print(f"{len(chunks)} chunks")
    pairs = dedupe(generate_pairs(chunks, openai_generator(args.model), per_chunk=args.per_chunk))
    golden = load_golden(MEDRAG_CONFIG.golden_dataset_path)
    protected = [item.query for item in golden] + [p for item in golden for p in item.paraphrases]
    embed = fastembed_embedder(args.base)
    pairs, leaked = drop_leaks(pairs, protected, embed, threshold=args.leak_threshold)
    train, val = split_by_chunk(pairs, val_fraction=args.val_fraction)
    train = mine_hard_negatives(train, chunks, embed)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _write_jsonl(DATA_DIR / "chunks.jsonl", [c.__dict__ for c in chunks])
    _write_jsonl(DATA_DIR / "train.jsonl", train)
    _write_jsonl(DATA_DIR / "val.jsonl", val)
    stats = {
        "chunks": len(chunks),
        "generator_model": args.model,
        "pairs_after_dedupe": len(pairs) + leaked,
        "dropped_as_golden_leaks": leaked,
        "leak_threshold": args.leak_threshold,
        "train_pairs_with_hard_negative": len(train),
        "val_pairs": len(val),
    }
    (DATA_DIR / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


def cmd_train(args: argparse.Namespace) -> None:
    from finetune.train import train

    out_dir = Path(args.out)
    result = train(DATA_DIR, out_dir, base_model=args.base, epochs=args.epochs,
                   batch_size=args.batch_size, learning_rate=args.lr, seed=args.seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "train_metrics.json").write_text(json.dumps(result, indent=2) + "\n",
                                                   encoding="utf-8")
    for key in ("val_cosine_ndcg@10", "val_cosine_mrr@10", "val_cosine_accuracy@1"):
        print(f"  {key}: {result['val_before'].get(key)} -> {result['val_after'].get(key)}")
    print(f"Saved model to {out_dir}")


def cmd_export(args: argparse.Namespace) -> None:
    from finetune.export import export_onnx

    result = export_onnx(Path(args.model), Path(args.out))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "export.json").write_text(json.dumps(result, indent=2) + "\n",
                                            encoding="utf-8")
    print(json.dumps(result, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m finetune")
    sub = parser.add_subparsers(dest="command", required=True)

    data = sub.add_parser("data", help="Generate, filter and mine training pairs")
    data.add_argument("--model", default="gpt-4o-mini", help="Question generator")
    data.add_argument("--base", default="BAAI/bge-small-en-v1.5")
    data.add_argument("--per-chunk", type=int, default=3)
    data.add_argument("--leak-threshold", type=float, default=0.85)
    data.add_argument("--val-fraction", type=float, default=0.1)
    data.add_argument("--limit", type=int, default=0, help="Only the first N chunks")
    data.set_defaults(func=cmd_data)

    train = sub.add_parser("train", help="Fine-tune with in-batch + hard negatives")
    train.add_argument("--base", default="BAAI/bge-small-en-v1.5")
    train.add_argument("--out", default=str(MODELS_DIR / "bge-small-medrag"))
    train.add_argument("--epochs", type=int, default=3)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--lr", type=float, default=2e-5)
    train.add_argument("--seed", type=int, default=42)
    train.set_defaults(func=cmd_train)

    export = sub.add_parser("export", help="Export to ONNX for the app")
    export.add_argument("--model", default=str(MODELS_DIR / "bge-small-medrag"))
    export.add_argument("--out", default=str(MODELS_DIR / "bge-small-medrag-onnx"))
    export.set_defaults(func=cmd_export)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
