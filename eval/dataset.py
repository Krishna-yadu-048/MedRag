"""Golden dataset schema, loading and text normalisation for MedRAG evals."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Category = Literal["answerable", "unanswerable"]
Source = Literal["guideline", "seed", "none"]
Split = Literal["dev", "test"]

_DASHES = re.compile(r"[‐-―−]")
_SPACE_AFTER_COMPARATOR = re.compile(r"(>=|<=|<|>)\s+(?=\d)")
_WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalise text so gold keywords match PDF/markdown variants of the same words."""
    text = text.lower().replace("≥", ">=").replace("≤", "<=")
    text = _DASHES.sub("-", text)
    text = text.replace("*", "").replace("|", " ").replace(" ", " ")
    text = _WHITESPACE.sub(" ", text)
    return _SPACE_AFTER_COMPARATOR.sub(r"\1", text).strip()


class GoldenItem(BaseModel):
    id: str
    query: str = Field(min_length=5)
    expected_answer: str
    category: Category = "answerable"
    source: Source = "guideline"
    topic: str = "general"
    split: Split = "test"
    gold_keywords: list[str] = Field(
        default_factory=list,
        description="Phrases that appear in a chunk which supports the answer.",
    )
    paraphrases: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_category(self) -> "GoldenItem":
        if self.category == "answerable" and not self.gold_keywords:
            raise ValueError(f"{self.id}: answerable items need gold_keywords")
        if self.category == "unanswerable" and (self.gold_keywords or self.source != "none"):
            raise ValueError(f"{self.id}: unanswerable items take no keywords and source 'none'")
        return self

    @property
    def answerable(self) -> bool:
        return self.category == "answerable"

    @property
    def normalized_keywords(self) -> list[str]:
        return [normalize_text(keyword) for keyword in self.gold_keywords]


def load_golden(path: Path) -> list[GoldenItem]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = [GoldenItem.model_validate(entry) for entry in raw]
    ids = [item.id for item in items]
    duplicates = sorted({item_id for item_id in ids if ids.count(item_id) > 1})
    if duplicates:
        raise ValueError(f"Duplicate golden ids: {duplicates}")
    return items


def select(
    items: list[GoldenItem],
    split: str | None = None,
    category: str | None = None,
    source: str | None = None,
) -> list[GoldenItem]:
    return [
        item
        for item in items
        if (split in (None, "all") or item.split == split)
        and (category is None or item.category == category)
        and (source is None or item.source == source)
    ]


def dataset_fingerprint(path: Path) -> str:
    """Short hash so a results file records exactly which dataset produced it."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
