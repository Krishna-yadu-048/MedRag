"""Tracing and structured logging.

Spans are always created (cheap no-ops without an exporter) and are exported over
OTLP/HTTP only when OTEL_EXPORTER_OTLP_ENDPOINT is set, e.g. http://jaeger:4318.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace

SERVICE_NAME = "medrag-api"
_configured = False

tracer = trace.get_tracer("medrag")


def setup_tracing(service_name: str = SERVICE_NAME) -> bool:
    """Install an exporting tracer provider once. Returns True if spans are exported."""
    global _configured
    if _configured:
        return bool(os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"))
    _configured = True
    if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return False

    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(
        resource=Resource.create({"service.name": os.getenv("OTEL_SERVICE_NAME", service_name)})
    )
    # The exporter reads OTEL_EXPORTER_OTLP_ENDPOINT and appends /v1/traces.
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    return True


def current_trace_id() -> str | None:
    context = trace.get_current_span().get_span_context()
    return format(context.trace_id, "032x") if context.is_valid else None


class JsonFormatter(logging.Formatter):
    """One JSON object per line; extra fields passed via `extra={"fields": {...}}`."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}) or {})
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging() -> None:
    """LOG_FORMAT=json (default) or text. Safe to call more than once."""
    root = logging.getLogger()
    if any(getattr(handler, "_medrag", False) for handler in root.handlers):
        return
    handler = logging.StreamHandler(sys.stdout)
    handler._medrag = True  # type: ignore[attr-defined]
    if os.getenv("LOG_FORMAT", "json").lower() == "json":
        handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    root.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
