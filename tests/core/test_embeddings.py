"""Load a fine-tuned-style ONNX model through FastEmbed, offline.

Builds a tiny BERT-shaped ONNX graph (embedding lookup only) and a word-level tokenizer,
so the real loading path (custom model registration, local path, CLS pooling,
normalisation) runs without downloads or PyTorch.
"""

from __future__ import annotations

import json

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from src.core import embeddings

DIM = 8
VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "blood", "pressure", "target", "pregnancy",
         "labetalol", "metformin"]


def _write_tiny_model(model_dir):
    rng = np.random.default_rng(0)
    table = rng.normal(size=(len(VOCAB), DIM)).astype(np.float32)
    names = ["input_ids", "attention_mask", "token_type_ids"]
    inputs = [helper.make_tensor_value_info(n, TensorProto.INT64, ["batch", "seq"]) for n in names]
    output = helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT,
                                           ["batch", "seq", DIM])
    graph = helper.make_graph(
        [helper.make_node("Gather", ["table", "input_ids"], ["last_hidden_state"], axis=0)],
        "tiny-bert", inputs, [output], initializer=[numpy_helper.from_array(table, "table")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, model_dir / "model.onnx")

    tokenizer = Tokenizer(models.WordLevel({t: i for i, t in enumerate(VOCAB)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    tokenizer.save(str(model_dir / "tokenizer.json"))
    (model_dir / "config.json").write_text(json.dumps({"pad_token_id": 0}))
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"model_max_length": 32, "pad_token": "[PAD]"})
    )
    (model_dir / "special_tokens_map.json").write_text(
        json.dumps({"cls_token": "[CLS]", "sep_token": "[SEP]", "pad_token": "[PAD]",
                    "unk_token": "[UNK]"})
    )
    return table


def test_build_embed_model_loads_local_onnx_with_cls_pooling(tmp_path, make_settings):
    table = _write_tiny_model(tmp_path)
    settings = make_settings(
        embedding_model="medrag/test-tiny",
        embedding_model_path=str(tmp_path),
        embedding_output_dimensionality=DIM,
    )

    model = embeddings.build_embed_model(settings)
    vector = np.asarray(model.get_text_embedding("blood pressure target"))

    expected = table[VOCAB.index("[CLS]")] / np.linalg.norm(table[VOCAB.index("[CLS]")])
    assert vector.shape == (DIM,)
    assert np.allclose(vector, expected, atol=1e-5)  # CLS pooling + L2 normalisation


def test_stock_model_name_is_rejected_for_local_weights(tmp_path, make_settings):
    _write_tiny_model(tmp_path)
    settings = make_settings(embedding_model_path=str(tmp_path))  # name stays bge-small

    with pytest.raises(ValueError, match="stock FastEmbed model"):
        embeddings.build_embed_model(settings)


def test_missing_onnx_file_is_a_clear_error(tmp_path, make_settings):
    settings = make_settings(embedding_model="medrag/other", embedding_model_path=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="finetune export"):
        embeddings.build_embed_model(settings)
