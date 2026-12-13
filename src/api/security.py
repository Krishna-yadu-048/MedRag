"""API keys, per-client rate limiting and upload checks.

Two keys:
- API_KEY: clients (the Streamlit UI) use it for read and query routes.
- ADMIN_API_KEY: required for routes that change the corpus or spend money on
  evals and guardrail tests. The UI never stores it; an operator types it in.
"""

from __future__ import annotations

import hmac
import math
import threading
import time
from collections import deque

from fastapi import Depends, HTTPException, Request
from fastapi.security import APIKeyHeader

from src.core.settings import AppSettings, get_settings

API_KEY_HEADER = "X-API-Key"
END_USER_HEADER = "X-End-User"
PDF_MAGIC = b"%PDF-"

_api_key_header = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)


def check_auth_configured(settings: AppSettings) -> None:
    """Refuse to start an unauthenticated API unless that was chosen on purpose."""
    if settings.allow_no_auth:
        return
    missing = [
        name
        for name, value in (
            ("API_KEY", settings.api_key),
            ("ADMIN_API_KEY", settings.admin_api_key),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            f"{', '.join(missing)} not set. Set them, or ALLOW_NO_AUTH=true for local development."
        )


def _matches(provided: str | None, expected: str | None) -> bool:
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode(), expected.encode())


def require_client_key(
    provided: str | None = Depends(_api_key_header),
    settings: AppSettings = Depends(get_settings),
) -> None:
    if settings.allow_no_auth and not settings.api_key:
        return
    # The admin key can do anything a client can.
    if _matches(provided, settings.api_key) or _matches(provided, settings.admin_api_key):
        return
    raise HTTPException(status_code=401, detail="Missing or invalid API key")


def require_admin_key(
    provided: str | None = Depends(_api_key_header),
    settings: AppSettings = Depends(get_settings),
) -> None:
    if settings.allow_no_auth and not settings.admin_api_key:
        return
    if _matches(provided, settings.admin_api_key):
        return
    raise HTTPException(status_code=403, detail="Admin API key required")


class RateLimiter:
    """Sliding-window limiter: at most `limit` requests per `window` seconds per client."""

    def __init__(self, window_seconds: float = 60.0, clock=time.monotonic):
        self.window = window_seconds
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, client_id: str, limit: int) -> float | None:
        """Record a hit; return seconds to wait if over the limit, else None."""
        if limit <= 0:
            return None
        now = self._clock()
        with self._lock:
            hits = self._hits.setdefault(client_id, deque())
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= limit:
                return max(0.0, self.window - (now - hits[0]))
            hits.append(now)
            if len(self._hits) > 10_000:  # drop idle clients so memory stays bounded
                for key in [k for k, v in self._hits.items() if not v]:
                    del self._hits[key]
            return None

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


query_limiter = RateLimiter()


def client_id(request: Request) -> str:
    """Rate-limit identity: the UI's per-session id if sent, else the caller's address.

    The end-user header is only reachable by callers that already passed the key check,
    because this runs after `require_client_key`.
    """
    end_user = (request.headers.get(END_USER_HEADER) or "").strip()[:64]
    if end_user:
        return f"user:{end_user}"
    return f"ip:{request.client.host if request.client else 'unknown'}"


def rate_limit_query(
    request: Request,
    _: None = Depends(require_client_key),
    settings: AppSettings = Depends(get_settings),
) -> None:
    wait = query_limiter.check(client_id(request), settings.rate_limit_per_minute)
    if wait is not None:
        raise HTTPException(
            status_code=429,
            detail="Too many requests; slow down.",
            headers={"Retry-After": str(max(1, math.ceil(wait)))},
        )


def validate_pdf_upload(filename: str, content: bytes, max_mb: float) -> None:
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are accepted.")
    if len(content) > max_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File is larger than {max_mb:g} MB.")
    if not content.startswith(PDF_MAGIC):
        raise HTTPException(status_code=400, detail="File content is not a PDF.")
