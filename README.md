# MedRAG

Clinical guideline Q&A powered by a shared, plugin-based RAG toolkit. One domain-agnostic core (`src/core/`) drives retrieval, generation, evaluation, and safety guardrails; a project plugin (`src/projects/medrag/`) supplies the domain-specific ingestion and policy. Three thin interfaces — CLI, FastAPI, and a Streamlit UI — all sit on top of the same `RAGService`.

> **Branch scope:** `feature/io-guardrails` adds API-boundary input and output safety checks, diagnostic endpoints, and a Guardrails UI tab. These controls fail open and do not run for CLI or evaluation calls; review [Guardrails](#guardrails) before production use.

The illustrated [MedRAG project report](output/pdf/MedRAG_Project_Report.pdf) gives a concise problem statement, operating model, architecture, implementation map, safety posture, product walkthrough, and recommended next steps.

MedRAG is an educational evidence assistant. It does not diagnose, prescribe, replace a clinician, or establish that its indexed guidance is complete or current.
![MedRAG Streamlit UI](images/main_page.png)
## Stack

- **Vector store**: Qdrant
- **Embeddings**: FastEmbed (`BAAI/bge-small-en-v1.5`, local, no API key needed)
- **Generation**: OpenAI (`gpt-4o-mini` by default)
- **Document parsing**: LlamaParse v2 via the `llama-cloud` SDK (guideline PDFs, one document per page) + PubMed (`PubmedReader`)
- **Guardrails**: Groq-hosted Prompt Guard (input) and a policy-driven safeguard model (output)
- **Eval**: 44-question golden set + 32-prompt guardrail set; retrieval metrics, DeepEval/GEval answer quality, claim-level citation checks, abstention and confidence calibration, guardrail ROC, bootstrap CIs and a CI regression gate ([eval/README.md](eval/README.md), results in [eval/RESULTS.md](eval/RESULTS.md))

## Architecture

```mermaid
flowchart TB
  subgraph IF["Interfaces"]
    CLI["CLI<br/>src/cli.py"]
    API["FastAPI<br/>src/api/main.py"]
    UI["Streamlit UI<br/>src/ui/app.py"]
  end

  SVC["RAGService<br/>src/core/service.py"]

  subgraph CORE["Core pipeline — domain-agnostic"]
    IDXR["indexer.py"]
    RET["retriever.py"]
    GEN["generator.py"]
  end

  PROJ["projects.py<br/>PROJECTS registry"]

  subgraph PLUG["medrag plugin — domain-specific"]
    CFG["config.py<br/>MEDRAG_CONFIG"]
    ING["ingestor.py<br/>MedRAGIngestor"]
  end

  subgraph INFRA["Infrastructure"]
    QD[(Qdrant)]
    OAI["OpenAI API"]
    FE["fastembed"]
    GRQ["Groq (guardrails)"]
  end

  UI -->|HTTP JSON| API
  CLI --> SVC
  API --> SVC
  SVC --> IDXR
  SVC --> RET
  RET --> GEN
  SVC -->|resolves project by name| PROJ
  PROJ --> CFG
  PROJ --> ING
  IDXR -->|writes vectors| QD
  RET -->|reads vectors| QD
  RET -->|drafts answer| OAI
  IDXR -->|embeds chunks| FE
  API -->|input/output checks| GRQ
```

## Guardrails

Guardrails live **only** at the API boundary (`src/api/main.py`'s `/query` handler) — they wrap `RAGService.query()` rather than living inside it, so the CLI and the eval harness bypass both checks and are never affected by a guardrail false positive. Both guards are Groq-hosted models called via `src/core/guardrails.py` and **fail open**: a Groq timeout, auth error, or malformed response is logged and the request is allowed through rather than blocked, so a Groq outage degrades the app to unguarded behavior instead of taking query-answering down entirely.

```mermaid
flowchart TD
    A["User question"] --> L1

    subgraph L1["① Input Guardrail"]
        direction TB
        L1a["check_prompt_injection()"]
        L1b["Groq: meta-llama/llama-prompt-guard-2-86m"]
        L1c{"malicious score ≥ threshold?<br/>(default 0.5)"}
        L1a --> L1b --> L1c
    end

    L1c -->|"yes → block"| L1x["HTTP 422<br/>Blocked by guardrail (input)"]
    L1c -->|"no → allow"| L2

    subgraph L2["② Our Project — RAG Pipeline"]
        direction TB
        L2a["RAGService.query()"]
        L2b["Retrieve top-k chunks<br/>Qdrant vector store"]
        L2c["Generate answer<br/>OpenAI gpt-4o-mini"]
        L2a --> L2b --> L2c
    end

    L2 --> L3

    subgraph L3["③ Output Guardrail"]
        direction TB
        L3a["check_safeguard_policy()"]
        L3b["Groq: openai/gpt-oss-safeguard-20b<br/>policy = MEDRAG_CONFIG.safeguard_policy"]
        L3c{"violation == 1?"}
        L3a --> L3b --> L3c
    end

    L3c -->|"yes → block"| L3x["HTTP 422<br/>Blocked by guardrail (output)"]
    L3c -->|"no → allow"| R["HTTP 200<br/>RAGResponse returned to UI"]
```

The Streamlit **Guardrails** tab hits two dedicated diagnostic endpoints — `POST /guardrails/test-input` and `POST /guardrails/test-output` — that call each layer directly, skipping retrieval/generation entirely, so you can sanity-check guard behavior without burning an OpenAI call.

## Query flow

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant API as FastAPI /query
    participant GR as guardrails.py
    participant SVC as RAGService
    participant QD as Qdrant
    participant LLM as OpenAI

    User->>UI: asks a clinical question
    UI->>API: POST /query {question}
    API->>GR: check_prompt_injection()
    GR-->>API: allowed / blocked
    alt blocked
        API-->>UI: 422 Blocked by guardrail (input)
    else allowed
        API->>SVC: query(question)
        SVC->>QD: vector search, top_k
        QD-->>SVC: source nodes + metadata
        SVC->>LLM: system_prompt + context + question
        LLM-->>SVC: drafted answer
        SVC-->>API: RAGResponse
        API->>GR: check_safeguard_policy()
        GR-->>API: allowed / blocked
        alt blocked
            API-->>UI: 422 Blocked by guardrail (output)
        else allowed
            API-->>UI: 200 {answer, evidence, sources, confidence}
        end
    end
```

## Index build flow

Triggered by `rag-toolkit index --project medrag` (the Docker `indexer` service runs this once on startup, then exits).

```mermaid
flowchart TD
  A["CLI: index --project medrag"] --> B["RAGService.build_index()"]
  B --> C["MedRAGIngestor.ingest()"]

  subgraph LOAD["load_and_parse()"]
    C1["LlamaParse<br/>guideline PDFs"]
    C2["PubmedReader<br/>PubMed abstracts"]
    C3["bootstrap seed docs"]
  end
  C --> C1
  C --> C2
  C --> C3

  C1 --> D["enrich_metadata()<br/>tags source_org / specialty / evidence_type"]
  C2 --> D
  C3 --> D

  D --> E["core.indexer.build_index()"]
  E --> F["SentenceSplitter<br/>chunk_size / chunk_overlap"]
  F --> G["FastEmbed<br/>BAAI/bge-small-en-v1.5"]
  G --> H[(Qdrant collection<br/>medrag_collection_bge_small)]
```

`--skip-if-exists` short-circuits if the collection already exists.

## Deployment topology

```mermaid
flowchart LR
  subgraph COMPOSE["docker compose"]
    direction TB
    QD[("qdrant<br/>:6333")]
    IDX["indexer<br/>runs once, exits 0"]
    API["api<br/>:8000 uvicorn"]
    UI["ui<br/>:8501 streamlit"]
  end

  Browser(("browser")) -->|":8501"| UI
  Client(("API client")) -->|":8000"| API

  IDX -->|"waits for, then writes vectors"| QD
  API -->|"depends_on: indexer"| IDX
  API -->|"reads vectors"| QD
  UI -->|"API_BASE_URL=http://api:8000"| API
```

`ui` never touches Qdrant or `RAGService` directly — it's a pure HTTP client of `api`.

## Quick start

```bash
cp .env.example .env
# fill in OPENAI_API_KEY, LLAMA_CLOUD_API_KEY, API_KEY, ADMIN_API_KEY and (optionally) GROQ_API_KEY
docker compose up -d
```

- UI: http://localhost:8501
- API docs: http://localhost:8000/docs

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `ACTIVE_PROJECT` | `medrag` | Which registered project to serve |
| `OPENAI_API_KEY` | — | Required for generation |
| `LLAMA_CLOUD_API_KEY` | — | Required for LlamaParse (guideline PDFs) |
| `GROQ_API_KEY` | — | Optional; guardrails no-op and allow everything through if unset |
| `QDRANT_HOST` / `QDRANT_PORT` | `localhost` / `6333` | Vector store connection |
| `OPENAI_MODEL` | `gpt-4o-mini` | Generation model |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local embedding model |
| `MAX_GUIDELINE_FILES` | `3` | Cap on guideline PDFs parsed per index build |
| `PUBMED_ENABLED` | `true` | Toggle PubMed ingestion |
| `PUBMED_QUERY_LIMIT` | `1` | How many of `MedRAGIngestor.pubmed_queries` actually run |
| `PUBMED_MAX_RESULTS` | `5` | Abstracts fetched per PubMed query |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1024` / `100` | Sentence splitter settings |
| `VECTOR_STORE_QUERY_MODE` | `default` | `default` or `hybrid` (dense+sparse) |
| `GROQ_PROMPT_GUARD_MODEL` | `meta-llama/llama-prompt-guard-2-86m` | Input guardrail model |
| `GROQ_SAFEGUARD_MODEL` | `openai/gpt-oss-safeguard-20b` | Output guardrail model |
| `PROMPT_GUARD_THRESHOLD` | `0.5` | Malicious-score cutoff for the input guardrail |
| `GUARDRAIL_TIMEOUT_SECONDS` | `2.0` | Per-guard-call timeout before failing open |
| `SIMILARITY_TOP_K` | `8` | Chunks retrieved and passed to the generator |
| `HYBRID_INDEX` | `false` | Also store BM25 sparse vectors (required for `hybrid` mode; reindex after changing) |
| `ABSTAIN_THRESHOLD` | `auto` | Decline when the top retrieval score is below this; `auto` uses `calibration.json`, `0` turns it off |
| `LLM_PRICE_INPUT_PER_1M` / `LLM_PRICE_OUTPUT_PER_1M` | `0.15` / `0.60` | USD per 1M tokens for per-query cost tracking |
| `PARSE_CACHE_ENABLED` | `true` | Reuse saved LlamaParse output for unchanged PDFs |
| `LLAMA_PARSE_TIER` | `agentic` | LlamaParse v2 tier: `fast`, `cost_effective`, `agentic` or `agentic_plus` |
| `EVAL_JUDGE_MODEL` | `gpt-4.1-mini` | Judge model for DeepEval, GEval and citation checks |
| `API_KEY` / `ADMIN_API_KEY` | — | Client and admin API keys (see API reference) |
| `ALLOW_NO_AUTH` | `false` | Let the API start without keys (local development only) |
| `RATE_LIMIT_PER_MINUTE` | `20` | `/query` requests per user per minute; `0` disables |
| `MAX_UPLOAD_MB` | `25` | Largest accepted PDF upload |
| `LOG_FORMAT` | `json` | `json` (one object per line) or `text` |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | — | OTLP/HTTP endpoint for traces, e.g. `http://jaeger:4318` |
| `GRAFANA_ADMIN_PASSWORD` | `change-me` | Grafana login for the observability profile |
| `EMBEDDING_MODEL_PATH` | — | Folder with a fine-tuned `model.onnx`; set `EMBEDDING_MODEL` to its own name |

## API reference

Every route except `/health` needs an `X-API-Key` header. `API_KEY` (held by the UI) opens
the read and query routes; `ADMIN_API_KEY` is required for anything that changes the
corpus or spends money on evals and guardrail tests. The UI never stores the admin key:
an operator types it into the sidebar. The API refuses to start without both keys unless
`ALLOW_NO_AUTH=true` (local development only).

| Method | Path | Purpose | Key |
|---|---|---|---|
| `GET` | `/health` | Project/collection readiness | none |
| `GET` | `/sources` | Uploaded PDFs + PubMed ingestion status | client |
| `POST` | `/sources/upload` | Upload a guideline PDF (PDF content only, max `MAX_UPLOAD_MB`) | admin |
| `DELETE` | `/sources/{filename}` | Remove a guideline PDF | admin |
| `POST` | `/sources/reindex` | Rebuild the Qdrant collection | admin |
| `POST` | `/query` | Ask a question (runs both guardrails; `RATE_LIMIT_PER_MINUTE` per user) | client |
| `GET` | `/guardrails/status` | Whether guardrails are enabled + configured models/threshold | client |
| `POST` | `/guardrails/test-input` | Run only the input guardrail on a question | admin |
| `POST` | `/guardrails/test-output` | Run only the output guardrail on a question/answer pair | admin |
| `POST` | `/evals/medrag/run` | Run the golden-set answer eval | admin |
| `GET` | `/evals/medrag/latest` | Latest local eval results | client |

## Observability

Offline evals say how good the system was on the golden set; observability says what it
is doing now.

- **Traces.** Each request gets an OpenTelemetry trace with spans for retrieval
  (chunk count, top score), generation (model, tokens, cost), the abstain decision and
  each guardrail. Spans are exported over OTLP/HTTP when `OTEL_EXPORTER_OTLP_ENDPOINT`
  is set.
- **Logs.** One JSON line per request with the request id (also returned as
  `X-Request-ID`), trace id, route, status, latency, top score, abstained flag, tokens,
  cost and each guardrail outcome. Question text is never logged, because it can
  contain personal health information.
- **Metrics.** `GET /metrics` serves Prometheus metrics: request and per-stage latency,
  answered vs abstained queries, guardrail blocks, guardrail calls that failed open,
  tokens, cost, and histograms of the top retrieval score and calibrated confidence.
  It holds aggregates only and is meant for the internal Prometheus scrape; in
  production nginx does not route it.

Run the local stack (Jaeger, Prometheus, Grafana with a provisioned dashboard):

```bash
# in .env: OTEL_EXPORTER_OTLP_ENDPOINT=http://jaeger:4318 and GRAFANA_ADMIN_PASSWORD=...
docker compose --profile observability up -d
```

- Grafana: http://localhost:3000 → MedRAG overview
- Jaeger: http://localhost:16686 → service `medrag-api`
- Prometheus: http://localhost:9090

The dashboard tracks queries per minute, abstention rate, daily cost, p50/p95 latency,
p95 per stage, guardrail blocks and fail-open errors, token rate, HTTP errors, and the
median and p10 of the top retrieval score. A rising abstention rate or a falling top
score means users are asking about things the index doesn't cover.

## Evaluation

`python -m eval` measures every layer of the pipeline and writes versioned JSON to
`eval/results/`; [eval/RESULTS.md](eval/RESULTS.md) is generated from those files.
See [eval/README.md](eval/README.md) for datasets, metric definitions and limits.

| Command | What it measures | Cost |
|---|---|---|
| `uv run python -m eval retrieval` | Hit@k, MRR, nDCG, keyword coverage, paraphrase stability, latency | Free (local embeddings) |
| `uv run python -m eval answers` | Correctness, groundedness, context precision/recall, citation recall/precision, abstention, cost/query | OpenAI |
| `uv run python -m eval calibrate --answers ... --write` | Fits the abstention threshold and confidence calibration on dev, reports on test | Free |
| `uv run python -m eval guardrails` | Attack recall, benign false-positive rate, AUROC, threshold sweep | Groq |
| `uv run python -m eval compare A.json B.json` | Paired bootstrap test between two configurations | Free |
| `uv run python -m eval gate` | Fails CI on metric floors or regressions vs `eval/baseline.json` | Free |

Answers cite the passages they use as `[1]`, `[2]`, and each response carries a
calibrated `confidence_score` and an `abstained` flag. CI runs the unit tests and the
retrieval eval on every pull request, adds the answer eval on pushes to `main`, and
deployment only proceeds when the gate passes.

## Embedding fine-tuning

`finetune/` adapts `bge-small-en-v1.5` to the guideline corpus. An LLM writes synthetic
questions per chunk, questions too close to the golden set are filtered out, the base
model mines hard negatives, and the model is trained with a contrastive loss on a local
GPU, then exported to ONNX. The app loads the export through FastEmbed
(`EMBEDDING_MODEL_PATH`), so the API image doesn't need PyTorch. The gain is measured on
the hand-written golden set with the paired bootstrap test; see
[finetune/README.md](finetune/README.md).

## Development

```bash
uv run --extra dev pytest tests/
uv run --extra dev ruff check src/ tests/
```

CLI usage (bypasses guardrails — dev/debug tool):

```bash
uv run python -m src.cli index --project medrag --skip-if-exists
uv run python -m src.cli query "What is first-line therapy for hypertension?" --project medrag
```
