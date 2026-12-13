from __future__ import annotations

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.api import security
from src.api.security import RateLimiter, check_auth_configured, validate_pdf_upload
from src.core.schemas import QueryArtifacts, RAGResponse
from src.core.settings import get_settings

CLIENT_KEY = "client-key"
ADMIN_KEY = "admin-key"


@pytest.fixture
def api(monkeypatch, make_settings):
    import src.api.main as main

    settings = make_settings(api_key=CLIENT_KEY, admin_api_key=ADMIN_KEY, rate_limit_per_minute=3)
    main.app.dependency_overrides[get_settings] = lambda: settings
    security.query_limiter.reset()
    monkeypatch.setattr(main.service, "settings", settings)
    monkeypatch.setattr(
        main.service,
        "query",
        lambda question: QueryArtifacts(
            response=RAGResponse(answer="ok [1]", evidence="e", sources=["[1] WHO"],
                                 confidence="high", disclaimer="d"),
            retrieval_context=["c"],
        ),
    )
    monkeypatch.setattr(main.service, "build_index", lambda: 3)
    monkeypatch.setattr(main.service, "collection_ready", lambda: True)
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()
    security.query_limiter.reset()


QUESTION = {"question": "What is first-line therapy?"}


def test_query_requires_a_key(api):
    assert api.post("/query", json=QUESTION).status_code == 401
    assert api.post("/query", json=QUESTION, headers={"X-API-Key": "wrong"}).status_code == 401
    assert api.post("/query", json=QUESTION, headers={"X-API-Key": CLIENT_KEY}).status_code == 200


def test_admin_routes_reject_the_client_key(api):
    client = {"X-API-Key": CLIENT_KEY}
    admin = {"X-API-Key": ADMIN_KEY}

    assert api.post("/sources/reindex", headers=client).status_code == 403
    assert api.post("/evals/medrag/run", headers=client).status_code == 403
    assert api.post("/guardrails/test-input", json=QUESTION, headers=client).status_code == 403
    assert api.delete("/sources/x.pdf", headers=client).status_code == 403
    assert api.post("/sources/reindex", headers=admin).status_code == 200


def test_admin_key_also_works_on_client_routes(api):
    assert api.post("/query", json=QUESTION, headers={"X-API-Key": ADMIN_KEY}).status_code == 200


def test_health_stays_open_for_load_balancer_checks(api):
    assert api.get("/health").status_code == 200


def test_query_is_rate_limited_per_end_user(api):
    headers = {"X-API-Key": CLIENT_KEY, "X-End-User": "session-a"}
    codes = [api.post("/query", json=QUESTION, headers=headers).status_code for _ in range(4)]

    assert codes == [200, 200, 200, 429]
    blocked = api.post("/query", json=QUESTION, headers=headers)
    assert int(blocked.headers["Retry-After"]) >= 1
    other_user = {"X-API-Key": CLIENT_KEY, "X-End-User": "session-b"}
    assert api.post("/query", json=QUESTION, headers=other_user).status_code == 200


def test_upload_rejects_non_pdf_content(api):
    files = {"file": ("fake.pdf", b"MZ not a pdf", "application/pdf")}
    response = api.post("/sources/upload", files=files, headers={"X-API-Key": ADMIN_KEY})
    assert response.status_code == 400


def test_check_auth_configured(make_settings):
    with pytest.raises(RuntimeError, match="API_KEY, ADMIN_API_KEY"):
        check_auth_configured(make_settings())
    check_auth_configured(make_settings(allow_no_auth=True))
    check_auth_configured(make_settings(api_key="a", admin_api_key="b"))


def test_no_auth_mode_only_when_keys_are_absent(make_settings):
    open_settings = make_settings(allow_no_auth=True)
    security.require_client_key(provided=None, settings=open_settings)
    security.require_admin_key(provided=None, settings=open_settings)
    keyed = make_settings(allow_no_auth=True, api_key="k", admin_api_key="a")
    with pytest.raises(HTTPException):
        security.require_client_key(provided=None, settings=keyed)


def test_rate_limiter_sliding_window():
    now = [0.0]
    limiter = RateLimiter(window_seconds=60, clock=lambda: now[0])

    assert limiter.check("a", 2) is None
    assert limiter.check("a", 2) is None
    assert limiter.check("a", 2) == pytest.approx(60)
    now[0] = 61
    assert limiter.check("a", 2) is None
    assert limiter.check("b", 0) is None  # 0 disables the limit


def test_validate_pdf_upload():
    validate_pdf_upload("a.pdf", b"%PDF-1.7 ...", max_mb=1)
    for name, content, code in [
        ("a.txt", b"%PDF-1.7", 400),
        ("a.pdf", b"hello", 400),
        ("a.pdf", b"%PDF-" + b"0" * (2 * 1024 * 1024), 413),
    ]:
        with pytest.raises(HTTPException) as exc:
            validate_pdf_upload(name, content, max_mb=1)
        assert exc.value.status_code == code
