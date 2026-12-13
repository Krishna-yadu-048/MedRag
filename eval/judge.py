"""Minimal JSON-returning LLM judge used by the citation and abstention metrics."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any

DEFAULT_JUDGE_MODEL = "gpt-4.1-mini"

# A judge takes (system_prompt, user_prompt) and returns parsed JSON.
JudgeFn = Callable[[str, str], dict[str, Any]]


def judge_model() -> str:
    # A different model from the generator (gpt-4o-mini) reduces self-preference bias.
    return os.getenv("EVAL_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)


def openai_judge(model: str | None = None) -> JudgeFn:
    from openai import OpenAI

    client = OpenAI()
    chosen = model or judge_model()

    def _judge(system_prompt: str, user_prompt: str) -> dict[str, Any]:
        response = client.chat.completions.create(
            model=chosen,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return json.loads(response.choices[0].message.content or "{}")

    return _judge
