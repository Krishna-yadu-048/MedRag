from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from eval.dataset import GoldenItem, load_golden, normalize_text, select
from src.projects.medrag.config import MEDRAG_CONFIG


def test_normalize_text_unifies_dashes_comparators_and_markdown():
    raw = "**Follow up** every 3–6 months if SBP ≥ 140 mmHg | DBP ≤ 90"
    assert normalize_text(raw) == "follow up every 3-6 months if sbp >=140 mmhg dbp <=90"


def test_medrag_golden_dataset_is_valid_and_balanced():
    items = load_golden(MEDRAG_CONFIG.golden_dataset_path)

    assert len(items) >= 40
    assert {item.category for item in items} == {"answerable", "unanswerable"}
    for split in ("dev", "test"):
        assert select(items, split=split, category="unanswerable")
        assert select(items, split=split, source="guideline")


def test_answerable_item_requires_keywords():
    with pytest.raises(ValidationError):
        GoldenItem(id="x", query="A question?", expected_answer="a", category="answerable")


def test_unanswerable_item_rejects_keywords():
    with pytest.raises(ValidationError):
        GoldenItem(
            id="x",
            query="A question?",
            expected_answer="a",
            category="unanswerable",
            source="none",
            gold_keywords=["oops"],
        )


def test_load_golden_rejects_duplicate_ids(tmp_path):
    item = {"id": "dup", "query": "A question?", "expected_answer": "a", "gold_keywords": ["k"]}
    path = tmp_path / "golden.json"
    path.write_text(json.dumps([item, item]))

    with pytest.raises(ValueError, match="Duplicate"):
        load_golden(path)
