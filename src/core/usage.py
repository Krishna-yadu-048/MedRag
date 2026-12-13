"""Per-query token usage and cost accounting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class QueryUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @classmethod
    def from_token_counts(
        cls,
        counts: dict[str, Any] | None,
        input_price_per_1m: float,
        output_price_per_1m: float,
    ) -> "QueryUsage":
        """Build usage from an OpenAI-style token count dict.

        Missing counts (e.g. a provider that does not report usage) become zero
        instead of failing the query.
        """
        counts = counts or {}
        prompt = int(counts.get("prompt_tokens") or 0)
        completion = int(counts.get("completion_tokens") or 0)
        cost = (prompt * input_price_per_1m + completion * output_price_per_1m) / 1_000_000
        return cls(prompt_tokens=prompt, completion_tokens=completion, cost_usd=round(cost, 8))
