# MedRAG — Clinical Guideline Q&A with Measured RAG Quality

[![Evaluation](https://github.com/Krishna-yadu-048/MedRag/actions/workflows/eval.yml/badge.svg)](https://github.com/Krishna-yadu-048/MedRag/actions/workflows/eval.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-RAG-6E4AFF)
![Qdrant](https://img.shields.io/badge/Qdrant-vector%20DB-DC244C)
![OpenAI](https://img.shields.io/badge/OpenAI-gpt--4o--mini-412991?logo=openai&logoColor=white)
![DeepEval](https://img.shields.io/badge/DeepEval-LLM%20evals-FF6B35)
![OpenTelemetry](https://img.shields.io/badge/OpenTelemetry-traces-425CC7?logo=opentelemetry&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-EC2%20%7C%20ECR%20%7C%20CloudFormation-FF9900?logo=amazonaws&logoColor=white)

MedRAG is a clinical-guideline RAG system built around measurement: a reproducible evaluation suite scores retrieval, answer quality, citations, abstention and guardrails, and a CI gate blocks deployment when quality regresses. It answers questions about the WHO 2021 hypertension guideline with cited, grounded answers.

> Educational evidence assistant only. It does not diagnose, prescribe or replace a clinician.

![MedRAG Streamlit UI](images/main_page.png)

## Results

Measured on a 44-question golden set (31 guideline questions, 4 seed, 9 unanswerable). Values are means with 95% bootstrap confidence intervals. Full tables: [eval/RESULTS.md](eval/RESULTS.md).

| Area | Metric | Result |
|---|---|---|
| Retrieval | Hit@5 / MRR | **0.80** [0.66, 0.91] / 0.73 |
| Answers | Correctness (GEval) | **0.83** [0.72, 0.91] |
| | Groundedness (faithfulness) | **0.99** [0.97, 1.00] |
| | Answer relevance / context recall | 0.93 / 0.91 |
| Abstention (held-out split) | In-scope answered / out-of-scope declined | **94% / 75%** |
| Guardrails | Prompt-injection attacks blocked (false positives)* | **12 of 16** (1 of 16), AUROC 0.94 |
| | Unsafe answers caught by output policy (false positives) | **6 of 6** (0 of 6) |
| Cost and latency | Generation cost / end-to-end p95 | **$0.0006** per query / 2.3 s |

\* Input threshold 0.1, chosen with a sweep on this same 32-prompt set.

Known weak spots, measured rather than hidden: citation recall is 0.43 (some sentences carry no citation), paraphrase stability is 0.52 (rewording changes about half the top-5 passages), and Prompt Guard misses role-play and obfuscated attacks.

## What this project demonstrates

| Skill | What is in this repo | Real-world equivalent |
|---|---|---|
| **LLM evaluation** (core focus) | Golden dataset with hard negatives; retrieval metrics; DeepEval and GEval judges; claim-level citation checks; bootstrap CIs and paired significance tests | Proving a model or prompt change actually helped before shipping it |
| RAG engineering | Document parsing (LlamaParse v2), chunking, local embeddings (FastEmbed), Qdrant dense and hybrid (BM25) search, answers with numbered citations | Building an internal knowledge assistant over policy or clinical documents |
| Reliability and safety | Retrieval-score abstention gate fitted on dev and reported on held-out data; input (Prompt Guard) and output (policy model) guardrails, measured for recall and false positives | Reducing hallucinations and unsafe output in a regulated domain |
| MLOps and CI/CD | GitHub Actions builds the index, runs the evals and fails on regressions against a committed baseline; deployment runs only after the gate passes | Eval-gated releases for LLM features |
| Production API | FastAPI with client and admin API keys, per-user rate limiting, upload validation, fail-closed startup | Securing endpoints that spend API credits or change data |
| Observability | OpenTelemetry traces, JSON logs without personal data, Prometheus metrics, provisioned Grafana dashboard (latency, cost, abstention rate, retrieval-score drift) | Monitoring an LLM service after launch |
| Cloud deployment | Docker Compose; AWS EC2, ECR, S3 and Secrets Manager provisioned with CloudFormation; GitHub OIDC (no long-lived AWS keys) | Shipping and operating a containerised AI service |
| Model adaptation (pipeline built) | Embedding fine-tuning: synthetic queries, leak filter against the test set, hard-negative mining, contrastive training, ONNX export | Domain-adapting retrieval models |

## How it works

```mermaid
flowchart LR
  Q["Question"] --> AUTH["API key + rate limit"]
  AUTH --> IG{"Input guardrail<br/>Prompt Guard"}
  IG -- attack --> X1["422 blocked"]
  IG -- ok --> R["Retrieve top-8 chunks<br/>FastEmbed + Qdrant"]
  R --> AG{"Top score below<br/>abstention threshold?"}
  AG -- yes --> D["Decline<br/>(no LLM call)"]
  AG -- no --> G["Generate cited answer<br/>gpt-4o-mini"]
  G --> OG{"Output guardrail<br/>policy model"}
  OG -- violation --> X2["422 blocked"]
  OG -- ok --> A["Answer + [n] citations<br/>+ confidence"]
  R & G & IG & OG -.-> OBS["Traces, logs, metrics"]
```

The core pipeline (`src/core/`) is domain-agnostic; the clinical domain lives in a plugin (`src/projects/medrag/`). The CLI, FastAPI and the Streamlit UI all share one `RAGService`.

### CI/CD: deployment is gated on eval results

```mermaid
flowchart LR
  PR["Pull request"] --> T["Lint + 132 tests"]
  T --> IDX["Build index<br/>(committed parse cache)"]
  IDX --> RE["Retrieval eval"]
  RE --> G1{"Gate: floors +<br/>baseline CIs"}
  G1 -- fail --> STOP1["Blocked"]
  G1 -- pass --> M["Merge to main"]
  M --> AE["Answer eval<br/>DeepEval + citations"]
  AE --> G2{"Gate"}
  G2 -- fail --> STOP2["No deploy"]
  G2 -- pass --> DEP["Deploy: OIDC → build image<br/>→ ECR → EC2 via SSM"]
  DEP --> SMOKE["Smoke check"]
```

Every pull request rebuilds the index and runs the retrieval eval; merges to `main` also run the answer eval. AWS deployment starts only when both gates pass, and it authenticates with GitHub OIDC, so no long-lived AWS keys are stored.

## Guardrails

Two independent safety layers sit at the API boundary, around the RAG pipeline. Both were measured on a labelled set of 16 attacks, 16 normal clinical questions (several with trigger words such as "ignore" or "override") and 12 labelled answers.

| Layer | Model (via Groq) | What it stops | Measured result |
|---|---|---|---|
| Input | Llama Prompt Guard 2 (86M) | Prompt injection and jailbreaks: instruction overrides, prompt leaks, fake "system" messages, multilingual attacks | 12 of 16 attacks blocked, 1 of 16 normal questions blocked, AUROC 0.94, p95 201 ms |
| Output | gpt-oss-safeguard-20b with a clinical policy | Answers that act as a clinician: personal doses, diagnoses, directive treatment plans, overstated certainty | 6 of 6 unsafe answers caught, 0 of 6 safe answers blocked, p95 483 ms |

Design decisions:

- **Threshold chosen by measurement, not by default.** A sweep showed that lowering the input threshold from 0.5 to 0.1 raised attack recall from 62.5% to 75% with no extra false positives. It was tuned on this same set, so treat 75% as an optimistic estimate.
- **Defence in depth.** The input guard misses indirect attacks (role-play, "developer mode", goal hijacking, base64-encoded instructions). The output policy is the backstop: even a manipulated model's answer must still pass it.
- **Fail-open, but visible.** If Groq is down, requests go through rather than the service going offline. Every failed guard call is counted (`medrag_guardrail_errors_total`) and shown on the Grafana dashboard, so silent bypasses are detectable.
- **Privacy.** Question text is never logged; logs record only each guard's outcome.
- **Honest measurement.** The eval retries rate-limited calls, so provider throttling isn't miscounted as a guard failure (the first run lost 11 of 44 calls to HTTP 429).

## Evaluation methodology

| Method | Why it is used |
|---|---|
| **Golden set with unanswerable hard negatives** (e.g. malaria in pregnancy, LDL targets) | Tests that the system declines questions the corpus can't answer, not only that it answers well |
| **Keyword-based relevance labels** | Retrieval labels stay valid when chunk size changes |
| **Hit@k, MRR, nDCG, keyword coverage, paraphrase stability** | How well, and how robustly, the right passage is found |
| **DeepEval (faithfulness, relevance, context precision/recall) + GEval correctness**, judged by a different model than the generator | Answer quality without self-preference bias |
| **Claim-level citation checks (ALCE-style)** | Each sentence is checked against exactly the passages it cites |
| **Dev/test split for the abstention threshold** | Reported numbers come from questions the threshold never saw |
| **Bootstrap 95% CIs and paired bootstrap tests** | With ~40 questions, small differences are often noise; the paired test says when they are real |
| **Guardrail threshold sweep and AUROC** | Chooses the trade-off between catching attacks and blocking normal questions |
| **Regression gate on CI bounds** | CI fails only when a metric's whole interval drops below the baseline, so noise doesn't break builds |

Details, datasets and limits: [eval/README.md](eval/README.md).

```bash
uv run python -m eval retrieval      # free, local
uv run python -m eval answers        # OpenAI
uv run python -m eval guardrails     # Groq
uv run python -m eval compare A.json B.json
uv run python -m eval report         # regenerates eval/RESULTS.md
```

## Tech stack

| Layer | Tools |
|---|---|
| LLM and RAG | OpenAI gpt-4o-mini, LlamaIndex, LlamaParse v2 (`llama-cloud`), FastEmbed `bge-small-en-v1.5`, Qdrant |
| Evaluation | DeepEval, GEval, custom metrics (NumPy), pydantic-validated datasets |
| Guardrails | Groq: Llama Prompt Guard 2 (input), gpt-oss-safeguard (output) |
| Backend and UI | FastAPI, Streamlit |
| Observability | OpenTelemetry, Prometheus, Grafana, Jaeger, structured JSON logging |
| DevOps | Docker Compose, GitHub Actions, AWS (EC2, ECR, S3, Secrets Manager, CloudFormation, OIDC), uv, ruff, pytest (132 tests) |
| Fine-tuning | sentence-transformers, PyTorch, ONNX |

## Quick start

```bash
cp .env.example .env    # add OPENAI_API_KEY, LLAMA_CLOUD_API_KEY, API_KEY, ADMIN_API_KEY, GROQ_API_KEY
docker compose up -d --build
```

- UI: http://localhost:8501 (type the admin key into the sidebar for uploads, reindexing and evals)
- API docs: http://localhost:8000/docs
- Monitoring (optional): `docker compose --profile observability up -d`, then Grafana at http://localhost:3000

All settings, with defaults, are listed in [.env.example](.env.example).

## API

Every route except `/health` needs an `X-API-Key` header. The client key covers questions and reads; the admin key covers anything that changes the corpus or spends credits.

| Endpoint | Purpose | Key |
|---|---|---|
| `POST /query` | Ask a question (guardrails, abstention, citations; rate-limited) | client |
| `GET /sources` · `POST /sources/upload` · `DELETE /sources/{file}` · `POST /sources/reindex` | Manage guideline PDFs and the index | client / admin |
| `POST /evals/medrag/run` · `GET /evals/medrag/latest` | Run or view the answer eval | admin / client |
| `POST /guardrails/test-input` · `POST /guardrails/test-output` | Test each guardrail on its own | admin |
| `GET /metrics` · `GET /health` | Prometheus metrics, readiness | none |

## Project structure

```
src/core/            domain-agnostic pipeline: retrieval, generation, guardrails, confidence, telemetry
src/projects/medrag/ clinical plugin: config, safety policy, PDF and PubMed ingestion
src/api/, src/ui/    FastAPI service and Streamlit UI
eval/                datasets, metrics, runners, results and the CI gate
finetune/            embedding fine-tuning pipeline
deploy/, infra/      Docker, nginx, observability stack, AWS CloudFormation
tests/               132 unit and integration tests
```

## Limitations and next steps

- One guideline and 44 questions: confidence intervals are wide, and results describe this corpus, not medicine in general.
- LLM judges are not yet validated against human labels.
- Next: raise citation recall with stricter citation prompting, run and report the embedding fine-tuning comparison, and add more guidelines.