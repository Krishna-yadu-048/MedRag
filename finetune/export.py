"""Export the fine-tuned model to ONNX for FastEmbed, then check it matches PyTorch."""

from __future__ import annotations

import json
from pathlib import Path

PARITY_TEXTS = (
    "What blood pressure target does WHO recommend for people with diabetes?",
    "Long-acting dihydropyridine calcium channel blockers are suitable without testing.",
)


def export_onnx(model_dir: Path, out_dir: Path) -> dict:
    import torch
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(model_dir), device="cpu")
    transformer = model[0].auto_model.eval()
    tokenizer = model.tokenizer

    class _LastHiddenState(torch.nn.Module):
        """Return a plain tensor so the ONNX graph has one well-defined output."""

        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.inner(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            ).last_hidden_state
    out_dir.mkdir(parents=True, exist_ok=True)

    sample = tokenizer(list(PARITY_TEXTS), padding=True, return_tensors="pt")
    names = ["input_ids", "attention_mask", "token_type_ids"]
    axes = {name: {0: "batch", 1: "sequence"} for name in [*names, "last_hidden_state"]}
    with torch.no_grad():
        torch.onnx.export(
            _LastHiddenState(transformer),
            tuple(sample[name] for name in names),
            str(out_dir / "model.onnx"),
            input_names=names,
            output_names=["last_hidden_state"],
            dynamic_axes=axes,
            opset_version=17,
            dynamo=False,
        )
    # FastEmbed needs the tokenizer and config files next to model.onnx.
    tokenizer.save_pretrained(str(out_dir))
    transformer.config.save_pretrained(str(out_dir))

    reference = model.encode(list(PARITY_TEXTS), normalize_embeddings=True)
    return {"onnx_dir": str(out_dir), "parity": check_parity(out_dir, reference)}


def check_parity(onnx_dir: Path, reference, model_name: str = "medrag/bge-small-finetuned"):
    """Embed through the app's own loader and compare with the PyTorch vectors."""
    import numpy as np

    from src.core.embeddings import load_local_onnx_embedding

    embedder = load_local_onnx_embedding(model_name, onnx_dir, dim=int(reference.shape[1]))
    vectors = np.asarray(embedder.get_text_embedding_batch(list(PARITY_TEXTS)))
    cosines = (vectors * reference).sum(axis=1)
    result = {"min_cosine": round(float(cosines.min()), 6)}
    result["ok"] = result["min_cosine"] > 0.999
    if not result["ok"]:
        raise RuntimeError(f"ONNX export does not match PyTorch: {json.dumps(result)}")
    return result
