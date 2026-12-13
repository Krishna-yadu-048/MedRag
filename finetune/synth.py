"""Synthetic question generation: an LLM writes questions each chunk answers."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Any

from finetune.corpus import Chunk

SYSTEM_PROMPT = (
    "You write retrieval training data for a clinical guideline search engine. Given one "
    "passage, write questions that a clinician, nurse or student might ask and that the "
    "passage answers on its own. Use your own wording instead of copying phrases from the "
    "passage, and vary the style (short keyword-like, full question, scenario). If the "
    "passage is boilerplate (licence text, contributor lists, references, table of "
    "contents), return no questions. Respond with JSON only: {\"questions\": [\"...\"]}"
)

GenerateFn = Callable[[str, str], dict[str, Any]]


def openai_generator(model: str = "gpt-4o-mini") -> GenerateFn:
    from openai import OpenAI

    client = OpenAI()

    def _generate(system_prompt: str, user_prompt: str) -> dict[str, Any]:
        response = client.chat.completions.create(
            model=model,
            temperature=0.7,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return json.loads(response.choices[0].message.content or "{}")

    return _generate


def generate_pairs(
    chunks: Iterable[Chunk], generate: GenerateFn, per_chunk: int = 2
) -> list[dict[str, str]]:
    pairs = []
    for chunk in chunks:
        prompt = f"Write up to {per_chunk} questions.\n\nPassage:\n{chunk.text}"
        try:
            questions = generate(SYSTEM_PROMPT, prompt).get("questions", [])
        except Exception:  # one bad response should not stop a long run
            continue
        for question in questions[:per_chunk]:
            question = " ".join(str(question).split())
            if 10 <= len(question) <= 300:
                pairs.append({"query": question, "chunk_id": chunk.chunk_id})
    return pairs
