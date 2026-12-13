from __future__ import annotations

import logging
import os
import re
import time
import uuid
from threading import RLock

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile

from src.core.schemas import (
    EvalRunResponse,
    GuardrailInputTestRequest,
    GuardrailOutputTestRequest,
    GuardrailStatusResponse,
    GuardrailTestResponse,
    HealthResponse,
    PubMedQuerySummaryResponse,
    PubMedStatusResponse,
    QueryRequest,
    RAGResponse,
    ReindexResponse,
    SourceFileResponse,
    SourceListResponse,
    SourceMutationResponse,
)
from src.api.security import (
    check_auth_configured,
    rate_limit_query,
    require_admin_key,
    require_client_key,
    validate_pdf_upload,
)
from src.core.evals import load_latest_eval_result, run_medrag_eval
from src.core import metrics
from src.core.guardrails import check_prompt_injection, check_safeguard_policy
from src.core.service import RAGService
from src.core.settings import get_settings
from src.core.source_manager import SourceManager
from src.core.telemetry import current_trace_id, setup_logging, setup_tracing, tracer


setup_logging()
setup_tracing()
logger = logging.getLogger(__name__)
request_logger = logging.getLogger("medrag.requests")
settings = get_settings()
service = RAGService.from_project_name(settings.active_project, settings=settings)
source_manager = SourceManager(service.config)
service_lock = RLock()

app = FastAPI(title="RAG Toolkit API")
CLIENT = [Depends(require_client_key)]
ADMIN = [Depends(require_admin_key)]


@app.on_event("startup")
def check_auth() -> None:
    check_auth_configured(get_settings())


_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_QUIET_ROUTES = {"/metrics", "/health"}


@app.middleware("http")
async def observe_requests(request: Request, call_next):
    """Request id, a server span, Prometheus metrics and one JSON log line per request."""
    incoming = request.headers.get("X-Request-ID", "")
    request_id = incoming if _REQUEST_ID.match(incoming) else uuid.uuid4().hex
    request.state.log_fields = {}
    started = time.perf_counter()
    status = 500
    with tracer.start_as_current_span(f"{request.method} {request.url.path}") as span:
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            route = getattr(request.scope.get("route"), "path", "unmatched")
            elapsed = time.perf_counter() - started
            span.update_name(f"{request.method} {route}")
            span.set_attribute("http.route", route)
            span.set_attribute("http.status_code", status)
            span.set_attribute("medrag.request_id", request_id)
            metrics.REQUESTS.labels(route=route, status=str(status)).inc()
            metrics.REQUEST_LATENCY.labels(route=route).observe(elapsed)
            if route not in _QUIET_ROUTES:
                request_logger.info(
                    "request",
                    extra={
                        "fields": {
                            "request_id": request_id,
                            "trace_id": current_trace_id(),
                            "method": request.method,
                            "route": route,
                            "status": status,
                            "latency_ms": round(elapsed * 1000, 1),
                            **request.state.log_fields,
                        }
                    },
                )
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics() -> Response:
    # Aggregates only (no questions, answers or keys), for the internal Prometheus scrape.
    content, media_type = metrics.render_metrics()
    return Response(content=content, media_type=media_type)


@app.on_event("startup")
def warm_query_stack() -> None:
    if not service.collection_ready():
        return
    try:
        service.ensure_index_loaded()
        logger.info("MedRAG query stack warmed for collection '%s'.", service.config.collection_name)
    except Exception:
        logger.exception("Failed to warm MedRAG query stack during startup.")



@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        project=service.config.name,
        collection_name=service.config.collection_name,
        collection_ready=service.collection_ready(),
    )




def _pubmed_status_payload() -> PubMedStatusResponse:
    ingestor = service.definition.ingestor_cls(service.config)
    configured_queries = list(getattr(ingestor, "pubmed_queries", ()))
    configured_query_limit = int(os.getenv("PUBMED_QUERY_LIMIT", "1"))
    default_max_results = int(getattr(ingestor, "pubmed_max_results", 5))
    configured_max_results = int(os.getenv("PUBMED_MAX_RESULTS", str(default_max_results)))
    status = source_manager.pubmed_status(
        settings=service.settings,
        collection_name=service.config.collection_name,
        configured_queries=configured_queries,
        configured_query_limit=configured_query_limit,
        configured_max_results=configured_max_results,
    )
    return PubMedStatusResponse(
        enabled=status.enabled,
        configured_queries=status.configured_queries,
        configured_query_limit=status.configured_query_limit,
        configured_max_results=status.configured_max_results,
        indexed_query_summaries=[
            PubMedQuerySummaryResponse.model_validate(summary.__dict__)
            for summary in status.indexed_query_summaries
        ],
        indexed_document_count=status.indexed_document_count,
        indexed_chunk_count=status.indexed_chunk_count,
    )


@app.get("/sources", response_model=SourceListResponse, dependencies=CLIENT)
def list_sources() -> SourceListResponse:
    return SourceListResponse(
        sources=[SourceFileResponse.model_validate(record.__dict__) for record in source_manager.list_sources()],
        pubmed=_pubmed_status_payload(),
    )

@app.post("/sources/upload", response_model=SourceMutationResponse, dependencies=ADMIN)
async def upload_source(file: UploadFile = File(...)) -> SourceMutationResponse:
    try:
        content = await file.read()
        validate_pdf_upload(file.filename or "", content, service.settings.max_upload_mb)
        record = source_manager.save_source(file.filename or "", content)
        return SourceMutationResponse(
            message=f"Uploaded '{record.name}'. Rebuild the index to make it queryable.",
            source=SourceFileResponse.model_validate(record.__dict__),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete(
    "/sources/{filename}", response_model=SourceMutationResponse, dependencies=ADMIN
)
def delete_source(filename: str) -> SourceMutationResponse:
    try:
        source_manager.delete_source(filename)
        return SourceMutationResponse(
            message=f"Deleted '{filename}'. Rebuild the index to remove it from retrieval."
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/sources/reindex", response_model=ReindexResponse, dependencies=ADMIN)
def reindex_sources() -> ReindexResponse:
    try:
        with service_lock:
            service.index = None
            indexed_documents = service.build_index()
        return ReindexResponse(
            message=f"Rebuilt collection '{service.config.collection_name}'.",
            indexed_documents=indexed_documents,
            source_count=len(source_manager.list_sources()),
            collection_name=service.config.collection_name,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc



@app.post("/query", response_model=RAGResponse, dependencies=[Depends(rate_limit_query)])
def query(payload: QueryRequest, request: Request) -> RAGResponse:
    # Question text is never logged: it can contain personal health information.
    fields = request.state.log_fields

    started = time.perf_counter()
    input_check = check_prompt_injection(payload.question, service.settings)
    metrics.STAGE_LATENCY.labels(stage="guard_input").observe(time.perf_counter() - started)
    _record_guard("input", input_check, fields)
    if not input_check.allowed:
        raise HTTPException(
            status_code=422, detail=f"Blocked by guardrail (input): {input_check.reason}"
        )

    try:
        with service_lock:
            result = service.query(payload.question)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    metrics.record_query(result)
    fields.update(
        {
            "top_score": result.retrieved[0].score if result.retrieved else None,
            "abstained": result.response.abstained,
            "confidence": result.response.confidence_score,
            "retrieval_ms": result.retrieval_ms,
            "prompt_tokens": result.usage.prompt_tokens,
            "completion_tokens": result.usage.completion_tokens,
            "cost_usd": result.usage.cost_usd,
        }
    )

    started = time.perf_counter()
    output_check = check_safeguard_policy(
        payload.question, result.response.answer, service.config.safeguard_policy, service.settings
    )
    metrics.STAGE_LATENCY.labels(stage="guard_output").observe(time.perf_counter() - started)
    _record_guard("output", output_check, fields)
    if not output_check.allowed:
        raise HTTPException(
            status_code=422, detail=f"Blocked by guardrail (output): {output_check.reason}"
        )

    return result.response


def _record_guard(stage: str, check, fields: dict) -> None:
    if check.error:
        metrics.GUARDRAIL_ERRORS.labels(stage=stage).inc()
        fields[f"guard_{stage}"] = "error"
    elif not check.allowed:
        metrics.GUARDRAIL_BLOCKS.labels(stage=stage).inc()
        fields[f"guard_{stage}"] = "blocked"
    else:
        fields[f"guard_{stage}"] = "allowed"


@app.get("/guardrails/status", response_model=GuardrailStatusResponse, dependencies=CLIENT)
def guardrail_status() -> GuardrailStatusResponse:
    return GuardrailStatusResponse(
        enabled=bool(service.settings.groq_api_key),
        prompt_guard_model=service.settings.groq_prompt_guard_model,
        safeguard_model=service.settings.groq_safeguard_model,
        prompt_guard_threshold=service.settings.prompt_guard_threshold,
    )


@app.post("/guardrails/test-input", response_model=GuardrailTestResponse, dependencies=ADMIN)
def test_input_guardrail(payload: GuardrailInputTestRequest) -> GuardrailTestResponse:
    result = check_prompt_injection(payload.question, service.settings)
    return GuardrailTestResponse(allowed=result.allowed, reason=result.reason)


@app.post("/guardrails/test-output", response_model=GuardrailTestResponse, dependencies=ADMIN)
def test_output_guardrail(payload: GuardrailOutputTestRequest) -> GuardrailTestResponse:
    result = check_safeguard_policy(
        payload.question, payload.answer, service.config.safeguard_policy, service.settings
    )
    return GuardrailTestResponse(allowed=result.allowed, reason=result.reason)


@app.post("/evals/medrag/run", response_model=EvalRunResponse, dependencies=ADMIN)
def run_medrag_eval_endpoint() -> EvalRunResponse:
    try:
        with service_lock:
            return run_medrag_eval(service)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc



@app.get("/evals/medrag/latest", response_model=EvalRunResponse, dependencies=CLIENT)
def latest_medrag_eval() -> EvalRunResponse:
    result = load_latest_eval_result(service)
    if result is None:
        raise HTTPException(status_code=404, detail="No local MedRAG eval results are available yet.")
    return result
