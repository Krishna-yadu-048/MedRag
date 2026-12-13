"""Prometheus metrics for the API. Scraped from /metrics (aggregates only, no question text)."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 13, 20, 30, 60)
SCORE_BUCKETS = (0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0)

REQUESTS = Counter(
    "medrag_http_requests_total", "HTTP requests by route and status", ["route", "status"]
)
REQUEST_LATENCY = Histogram(
    "medrag_http_request_seconds", "HTTP request latency", ["route"], buckets=LATENCY_BUCKETS
)
STAGE_LATENCY = Histogram(
    "medrag_query_stage_seconds",
    "Time spent in each query stage (retrieve, generate, guard_input, guard_output)",
    ["stage"],
    buckets=LATENCY_BUCKETS,
)
QUERIES = Counter("medrag_queries_total", "Answered /query requests by outcome", ["outcome"])
GUARDRAIL_BLOCKS = Counter("medrag_guardrail_blocks_total", "Blocked requests", ["stage"])
GUARDRAIL_ERRORS = Counter(
    "medrag_guardrail_errors_total", "Guard calls that failed and let traffic through", ["stage"]
)
LLM_TOKENS = Counter("medrag_llm_tokens_total", "Generation tokens", ["kind"])
LLM_COST = Counter("medrag_llm_cost_usd_total", "Estimated generation cost in USD")
TOP_SCORE = Histogram(
    "medrag_top_retrieval_score",
    "Score of the best retrieved chunk; a drift signal for the question mix",
    buckets=SCORE_BUCKETS,
)
CONFIDENCE = Histogram(
    "medrag_confidence_score", "Calibrated answer confidence", buckets=SCORE_BUCKETS
)


def record_query(artifacts) -> None:
    """Record everything a finished query tells us."""
    response = artifacts.response
    QUERIES.labels(outcome="abstained" if response.abstained else "answered").inc()
    STAGE_LATENCY.labels(stage="retrieve").observe(artifacts.retrieval_ms / 1000)
    if not response.abstained:
        generate_ms = max(0.0, artifacts.latency_ms - artifacts.retrieval_ms)
        STAGE_LATENCY.labels(stage="generate").observe(generate_ms / 1000)
    if artifacts.retrieved and artifacts.retrieved[0].score is not None:
        TOP_SCORE.observe(artifacts.retrieved[0].score)
    if response.confidence_score is not None:
        CONFIDENCE.observe(response.confidence_score)
    LLM_TOKENS.labels(kind="prompt").inc(artifacts.usage.prompt_tokens)
    LLM_TOKENS.labels(kind="completion").inc(artifacts.usage.completion_tokens)
    LLM_COST.inc(artifacts.usage.cost_usd)


def render_metrics() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
