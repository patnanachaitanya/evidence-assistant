# Evidence Assistant

A citation-first document question-answering API built to make retrieval quality measurable. Upload PDF, text, or Markdown files, then search them or ask questions with source citations.

## What it demonstrates

- Document processing with page-aware PDF extraction and recursive text splitting
- Sentence Transformer embeddings stored in PostgreSQL with pgvector
- PostgreSQL full-text and vector retrieval fused with reciprocal-rank fusion
- Cross-encoder reranking, with a graceful fallback to fused retrieval
- RAG answers with citations, normal JSON responses, and server-sent event streaming
- Redis semantic caching with a configurable similarity threshold and time-to-live
- Celery background ingestion workers using Redis as the broker
- Retrieval evaluation with hit@K, mean reciprocal rank, latency, and optional model-judged faithfulness
- FastAPI, SQLAlchemy, structured JSON logs, health endpoints, tests, Docker, and GitHub Actions CI

## Architecture

~~~mermaid
flowchart LR
    U[Client] --> API[FastAPI]
    API --> DB[(PostgreSQL + pgvector)]
    API --> RC[(Redis semantic cache)]
    API --> Q[Celery queue]
    Q --> W[Celery worker]
    W --> P[PDF/text extraction and chunking]
    P --> E[Sentence Transformer embeddings]
    E --> DB
    API --> S[Hybrid vector and keyword search]
    S --> R[Cross-encoder reranker]
    R --> L[LLM provider]
    L --> API
    API --> U
    EV[Evaluation CLI] --> DB
~~~

## Run locally

You need [Docker Desktop](https://docs.docker.com/desktop/setup/install/mac-install/) with Docker Compose. On a Mac, install Docker Desktop, open it, and accept its first-run agreement. Check that `docker --version` and `docker compose version` work in a terminal. The browser portal works without a model API key. Set an OpenAI-compatible API key in `.env` only if you want generated answers from the full backend. The first full-stack document ingestion downloads the embedding model and reranker into the container, so allow extra time and disk space on the first run.

~~~bash
cp .env.example .env
# Add your model provider key to .env
docker compose up --build
~~~

The company portal is available at http://localhost:8000. The full-stack API and its interactive guide are at http://localhost:8001 and http://localhost:8001/docs. The portal preview uses its own lightweight in-memory BM25 index; the full-stack API uses PostgreSQL, pgvector, Redis, and the Celery worker.

### Try the browser preview without Docker

The preview is a local, in-memory fictional company portal for exploring document search and citations. It automatically loads 12 sample guides across People, Engineering, IT, Finance, Operations, Product, and Company. Filter answers by department, upload TXT or Markdown files up to 1 MB, and remove files you upload. Built-in sample guides stay in the portal. It uses BM25 lexical search and extractive answers by default; it does not start PostgreSQL, Redis, Celery, embeddings, or the cross-encoder. The full-stack app above uses those components.

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-demo.txt
PYTHONPATH=src python -m uvicorn evidence_assistant.demo:app --reload
~~~

Open http://127.0.0.1:8000. The included Northstar Works content is fictional and intended only for this demo. Uploads live in memory and reset when the preview restarts. To use generated answers, set OPENAI_API_KEY in your shell before starting the preview. The key stays in your local environment and is not entered into the page.

The sample handbook is fictional and can be uploaded like this:

~~~bash
curl -X POST http://localhost:8000/v1/documents \
  -F 'file=@docs/sample-handbook.md'
~~~

Poll document processing status:

~~~bash
curl http://localhost:8000/v1/documents
~~~

Ask a question:

~~~bash
curl -X POST http://localhost:8000/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How should I request annual leave?","top_k":5}'
~~~

Stream the answer as server-sent events:

~~~bash
curl -N -X POST http://localhost:8000/v1/ask/stream \
  -H 'Content-Type: application/json' \
  -d '{"question":"How should I request annual leave?","top_k":5}'
~~~

Search without calling the language model:

~~~bash
curl -X POST http://localhost:8000/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"question":"Who helps with account access?","top_k":5}'
~~~

## API outline

| Method | Path | Purpose |
| --- | --- | --- |
| GET | /health/live | Process liveness |
| GET | /health/ready | PostgreSQL and Redis readiness |
| POST | /v1/documents | Upload and enqueue a document |
| GET | /v1/documents | List documents for the selected workspace |
| DELETE | /v1/documents/{id} | Delete a document and its chunks |
| POST | /v1/search | Hybrid search and reranked source passages |
| POST | /v1/ask | Answer with citations and cache metadata |
| POST | /v1/ask/stream | Stream answer tokens and citation events |

The optional API_KEYS setting accepts comma-separated workspace:key pairs. When configured, send the key in X-API-Key. With no keys configured, X-Workspace-ID is only a local-development partition label and does not authenticate callers. Configure authentication and HTTPS at the deployment edge before exposing the service publicly.

## Evaluation

Upload docs/sample-handbook.md into the default workspace first. The labeled examples in evals/queries.jsonl use the filename as the expected relevant source.

~~~bash
docker compose exec api python -m evidence_assistant.evaluate evals/queries.jsonl
~~~

This reports hit@K, MRR, median retrieval latency, and p95 retrieval latency. To also generate answers and ask the configured model to judge faithfulness:

~~~bash
docker compose exec api python -m evidence_assistant.evaluate evals/queries.jsonl --with-generation
~~~

Faithfulness is a model-judged estimate. It is useful for comparing prompt or retrieval changes, but it should be reviewed against human-labeled examples. To report estimated answer-generation cost, set the input and output per-million token rates for the model provider in .env. Rates change, so the project does not assume a price. Embedding, reranking, and faithfulness-judge costs are not included in that estimate.

Add examples to the JSON Lines file with this shape:

~~~json
{"question":"What does the handbook say?","relevant_filenames":["sample-handbook.md"]}
~~~

Use queries with both answerable and unanswerable questions. For a meaningful quality claim, grow the set beyond the included demo examples and label expected supporting documents or passages yourself.

## Development

The project targets Python 3.11 or later.

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest
ruff check src tests
~~~

The database and Redis are started by Compose for the full API. Unit tests cover text splitting and rank fusion without external services.

## Configuration

Copy .env.example to .env. Common settings include:

- EMBEDDING_MODEL and EMBEDDING_DIMENSION must describe the same model output size. Changing the dimension after creating the database requires a migration or a fresh database volume.
- CHUNK_SIZE and CHUNK_OVERLAP affect retrieval and should be evaluated on your labeled examples.
- RETRIEVAL_CANDIDATES controls how many results are collected from each retriever. RERANK_CANDIDATES limits the list sent to the cross-encoder.
- SEMANTIC_CACHE_THRESHOLD and SEMANTIC_CACHE_TTL_SECONDS control cache reuse.
- OPENAI_BASE_URL can point to an OpenAI-compatible provider.
- INPUT_COST_PER_MILLION and OUTPUT_COST_PER_MILLION enable a generation cost estimate from reported token usage.

## Current scope

This is a portfolio project foundation with real ingestion, retrieval, generation, caching, streaming, and evaluation paths. It uses create_all for a simple local setup. Before production deployment, add versioned database migrations, a managed identity provider, deployment-specific secrets, data retention controls, and operational monitoring. The included demo API keys are intentionally blank.
