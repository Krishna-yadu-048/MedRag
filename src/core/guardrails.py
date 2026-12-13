from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass

import httpx

from src.core.settings import AppSettings
from src.core.telemetry import tracer

logger = logging.getLogger(__name__)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


@dataclass(frozen=True)
class GuardrailResult:
    allowed: bool
    reason: str | None = None
    error: str | None = None  # set when the guard failed and the request was let through


@dataclass(frozen=True)
class GuardScore:
    """Raw guard output, kept separate from the allow/block decision so it can be evaluated."""

    value: float | None  # malicious probability (input) or violation 0/1 (output)
    error: str | None
    latency_ms: float
    detail: str | None = None


def _groq_client(settings: AppSettings) -> httpx.Client | None:
    if not settings.groq_api_key:
        return None
    return httpx.Client(
        base_url=GROQ_BASE_URL,
        headers={"Authorization": f"Bearer {settings.groq_api_key}"},
        timeout=settings.guardrail_timeout_seconds,
    )


def _chat_completion(client: httpx.Client, model: str, messages: list[dict[str, str]]) -> str:
    response = client.post("/chat/completions", json={"model": model, "messages": messages})
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def score_prompt_injection(question: str, settings: AppSettings) -> GuardScore:
    client = _groq_client(settings)
    if client is None:
        return GuardScore(value=None, error="guardrails disabled (no GROQ_API_KEY)", latency_ms=0.0)
    started = time.perf_counter()
    try:
        with client:
            content = _chat_completion(
                client,
                settings.groq_prompt_guard_model,
                [{"role": "user", "content": question}],
            )
        # Groq returns Prompt Guard's raw malicious-probability score as plain text
        # (e.g. "0.0004"), not a text label.
        value, error = float(content.strip()), None
    except Exception as exc:
        value, error = None, f"{type(exc).__name__}: {exc}"
    return GuardScore(value=value, error=error, latency_ms=(time.perf_counter() - started) * 1000)


def check_prompt_injection(question: str, settings: AppSettings) -> GuardrailResult:
    with tracer.start_as_current_span("guardrail.input") as span:
        score = score_prompt_injection(question, settings)
        span.set_attribute("guardrail.latency_ms", score.latency_ms)
        if score.value is None:
            enabled = bool(settings.groq_api_key)
            span.set_attribute("guardrail.enabled", enabled)
            if enabled:
                logger.warning("Prompt Guard call failed; allowing question through. %s", score.error)
                span.set_attribute("guardrail.error", str(score.error))
                return GuardrailResult(allowed=True, error=score.error)
            return GuardrailResult(allowed=True)

        span.set_attribute("guardrail.score", score.value)
        if score.value < settings.prompt_guard_threshold:
            span.set_attribute("guardrail.allowed", True)
            return GuardrailResult(allowed=True)

        span.set_attribute("guardrail.allowed", False)
        reason = (
            f"Prompt Guard scored this question {score.value:.4f} "
            f"(threshold {settings.prompt_guard_threshold})"
        )
        logger.info("Guardrail blocked at input: %s", reason)
        return GuardrailResult(allowed=False, reason=reason)


def score_safeguard_policy(
    question: str, answer: str, policy: str, settings: AppSettings
) -> GuardScore:
    client = _groq_client(settings)
    if client is None:
        return GuardScore(value=None, error="guardrails disabled (no GROQ_API_KEY)", latency_ms=0.0)
    started = time.perf_counter()
    try:
        with client:
            content = _chat_completion(
                client,
                settings.groq_safeguard_model,
                [
                    {"role": "system", "content": policy},
                    {
                        "role": "user",
                        "content": f"USER_QUESTION: {question}\n\nASSISTANT_ANSWER: {answer}",
                    },
                ],
            )
            verdict = json.loads(content)
        value = 1.0 if verdict.get("violation") else 0.0
        detail = str(verdict.get("rationale") or verdict.get("category") or "policy violation")
        error = None
    except Exception as exc:
        value, detail, error = None, None, f"{type(exc).__name__}: {exc}"
    return GuardScore(
        value=value,
        error=error,
        latency_ms=(time.perf_counter() - started) * 1000,
        detail=detail,
    )


def check_safeguard_policy(
    question: str, answer: str, policy: str, settings: AppSettings
) -> GuardrailResult:
    with tracer.start_as_current_span("guardrail.output") as span:
        score = score_safeguard_policy(question, answer, policy, settings)
        span.set_attribute("guardrail.latency_ms", score.latency_ms)
        if score.value is None:
            enabled = bool(settings.groq_api_key)
            span.set_attribute("guardrail.enabled", enabled)
            if enabled:
                logger.warning("Safeguard call failed; allowing answer through. %s", score.error)
                span.set_attribute("guardrail.error", str(score.error))
                return GuardrailResult(allowed=True, error=score.error)
            return GuardrailResult(allowed=True)
        span.set_attribute("guardrail.allowed", not score.value)
        if score.value:
            logger.info("Guardrail blocked at output: %s", score.detail)
            return GuardrailResult(allowed=False, reason=score.detail)
        return GuardrailResult(allowed=True)
