import hmac
import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import aiofiles
import redis
import structlog
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy import select, text
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from evidence_assistant.db import engine, get_session, initialize_database
from evidence_assistant.llm import answer as generate_answer
from evidence_assistant.llm import stream_answer as generate_stream
from evidence_assistant.logging_config import configure_logging
from evidence_assistant.models import Document
from evidence_assistant.schemas import AskRequest, AskResponse, Citation, DocumentOut
from evidence_assistant.services.cache import SemanticCache
from evidence_assistant.services.embeddings import embed_query
from evidence_assistant.services.retrieval import RetrievedChunk, search_chunks
from evidence_assistant.settings import get_settings
from evidence_assistant.worker import ingest_document_task

settings = get_settings()
configure_logging(settings.log_level)
logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    initialize_database()
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    yield
    engine.dispose()


app = FastAPI(
    title="Evidence Assistant",
    description="Citation-first document question answering with measurable retrieval quality.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context(request, call_next):
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))[:128]
    structlog.contextvars.bind_contextvars(request_id=request_id)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        structlog.contextvars.clear_contextvars()


def workspace_header(
    x_workspace_id: str = Header(default="default", min_length=1, max_length=120),
    x_api_key: str | None = Header(default=None),
):
    configured = {}
    for entry in settings.api_keys.split(","):
        if ":" in entry:
            workspace, secret = entry.split(":", 1)
            if workspace and secret:
                configured[secret] = workspace
    if not configured:
        return x_workspace_id
    for secret, workspace in configured.items():
        if x_api_key and hmac.compare_digest(x_api_key, secret):
            return workspace
    raise HTTPException(status_code=401, detail="A valid X-API-Key is required.")


def _citation(chunk: RetrievedChunk) -> Citation:
    return Citation(
        document_id=chunk.document_id,
        filename=chunk.filename,
        page_number=chunk.page_number,
        excerpt=chunk.content[:360],
    )


async def _cache_get(workspace_id: str, question: str, query_vector: list[float] | None = None):
    try:
        return await run_in_threadpool(SemanticCache().get, workspace_id, question, query_vector)
    except Exception:
        logger.exception("semantic_cache_read_failed")
        return None


async def _cache_put(
    workspace_id: str,
    question: str,
    response: dict,
    query_vector: list[float] | None = None,
) -> None:
    try:
        await run_in_threadpool(SemanticCache().put, workspace_id, question, response, query_vector)
    except Exception:
        logger.exception("semantic_cache_write_failed")


@app.get("/health/live", tags=["health"])
def liveness():
    return {"status": "ok"}


@app.get("/health/ready", tags=["health"])
def readiness():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        redis.Redis.from_url(settings.redis_url).ping()
    except Exception as exc:
        logger.warning("readiness_check_failed", error=str(exc))
        raise HTTPException(
            status_code=503, detail="A required dependency is unavailable."
        ) from exc
    return {"status": "ready"}


@app.post("/v1/documents", response_model=DocumentOut, status_code=202, tags=["documents"])
async def upload_document(
    file: UploadFile = File(...),
    workspace_id: str = Depends(workspace_header),
    session: Session = Depends(get_session),
):
    filename = Path(file.filename or "upload").name
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".txt", ".md"}:
        raise HTTPException(status_code=415, detail="Supported formats are PDF, TXT, and MD.")
    document_id = str(uuid.uuid4())
    target = Path(settings.upload_dir) / f"{document_id}{suffix}"
    size = 0
    try:
        async with aiofiles.open(target, "wb") as output:
            while block := await file.read(1024 * 1024):
                size += len(block)
                if size > settings.max_upload_bytes:
                    raise HTTPException(status_code=413, detail="The uploaded file is too large.")
                await output.write(block)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    document = Document(
        id=document_id,
        workspace_id=workspace_id,
        filename=filename,
        content_type=file.content_type or "application/octet-stream",
        storage_path=str(target),
    )
    await run_in_threadpool(session.add, document)
    try:
        await run_in_threadpool(session.commit)
        await run_in_threadpool(ingest_document_task.delay, document_id)
    except Exception as exc:
        await run_in_threadpool(session.rollback)
        target.unlink(missing_ok=True)
        saved = await run_in_threadpool(session.get, Document, document_id)
        if saved is not None:
            saved.status = "failed"
            saved.error_message = "Could not queue document processing."
            await run_in_threadpool(session.commit)
        logger.exception("document_enqueue_failed", document_id=document_id)
        raise HTTPException(status_code=503, detail="Could not queue document processing.") from exc
    logger.info("document_accepted", document_id=document_id, workspace_id=workspace_id)
    return DocumentOut(id=document.id, filename=document.filename, status=document.status)


@app.get("/v1/documents", response_model=list[DocumentOut], tags=["documents"])
def list_documents(
    workspace_id: str = Depends(workspace_header), session: Session = Depends(get_session)
):
    documents = session.scalars(
        select(Document)
        .where(Document.workspace_id == workspace_id)
        .order_by(Document.created_at.desc())
    ).all()
    return [
        DocumentOut(
            id=item.id,
            filename=item.filename,
            status=item.status,
            error_message=item.error_message,
        )
        for item in documents
    ]


@app.delete("/v1/documents/{document_id}", status_code=204, tags=["documents"])
def delete_document(
    document_id: str,
    workspace_id: str = Depends(workspace_header),
    session: Session = Depends(get_session),
):
    document = session.scalar(
        select(Document).where(Document.id == document_id, Document.workspace_id == workspace_id)
    )
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    Path(document.storage_path).unlink(missing_ok=True)
    session.delete(document)
    session.commit()
    return None


@app.post("/v1/search", tags=["retrieval"])
def search(
    request: AskRequest,
    workspace_id: str = Depends(workspace_header),
    session: Session = Depends(get_session),
):
    started = time.perf_counter()
    try:
        chunks = search_chunks(session, workspace_id, request.question, request.top_k)
    except Exception as exc:
        logger.exception("retrieval_failed", workspace_id=workspace_id)
        raise HTTPException(status_code=503, detail="Search is temporarily unavailable.") from exc
    return {
        "results": [_citation(chunk).model_dump() | {"score": chunk.score} for chunk in chunks],
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
    }


@app.post("/v1/ask", response_model=AskResponse, tags=["answers"])
async def ask(
    request: AskRequest,
    workspace_id: str = Depends(workspace_header),
    session: Session = Depends(get_session),
):
    started = time.perf_counter()
    try:
        query_vector = await run_in_threadpool(embed_query, request.question)
        cached = await _cache_get(workspace_id, request.question, query_vector)
        if cached:
            return AskResponse(
                **cached, cached=True, latency_ms=round((time.perf_counter() - started) * 1000, 2)
            )
        chunks = await run_in_threadpool(
            search_chunks,
            session,
            workspace_id,
            request.question,
            request.top_k,
            query_vector,
        )
        result, cost = await generate_answer(request.question, chunks)
        body = {
            "answer": result,
            "citations": [_citation(chunk).model_dump() for chunk in chunks],
            "estimated_cost_usd": cost,
        }
        await _cache_put(workspace_id, request.question, body, query_vector)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("answer_generation_failed", workspace_id=workspace_id)
        raise HTTPException(
            status_code=503, detail="Answer generation is temporarily unavailable."
        ) from exc
    return AskResponse(
        **body,
        cached=False,
        latency_ms=round((time.perf_counter() - started) * 1000, 2),
    )


@app.post("/v1/ask/stream", tags=["answers"])
async def ask_stream(
    request: AskRequest,
    workspace_id: str = Depends(workspace_header),
    session: Session = Depends(get_session),
):
    started = time.perf_counter()
    try:
        query_vector = await run_in_threadpool(embed_query, request.question)
        cached = await _cache_get(workspace_id, request.question, query_vector)
        if cached:

            async def cached_events() -> AsyncIterator[str]:
                cached_response = {
                    **cached,
                    "cached": True,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                }
                yield f"event: cached\ndata: {json.dumps(cached_response)}\n\n"
                yield "event: done\ndata: {}\n\n"

            return StreamingResponse(cached_events(), media_type="text/event-stream")
        chunks = await run_in_threadpool(
            search_chunks,
            session,
            workspace_id,
            request.question,
            request.top_k,
            query_vector,
        )
    except Exception as exc:
        logger.exception("stream_setup_failed", workspace_id=workspace_id)
        raise HTTPException(status_code=503, detail="Could not prepare the answer stream.") from exc

    async def events() -> AsyncIterator[str]:
        answer_parts: list[str] = []
        estimated_cost = None
        try:
            async for token, cost in generate_stream(request.question, chunks):
                if token:
                    answer_parts.append(token)
                    yield f"event: token\ndata: {json.dumps({'text': token})}\n\n"
                if cost is not None:
                    estimated_cost = cost
            citation_data = [_citation(chunk).model_dump() for chunk in chunks]
            yield f"event: citations\ndata: {json.dumps(citation_data)}\n\n"
            response = {
                "answer": "".join(answer_parts),
                "citations": citation_data,
                "estimated_cost_usd": estimated_cost,
            }
            await _cache_put(workspace_id, request.question, response, query_vector)
            yield (
                "event: metrics\ndata: "
                + json.dumps(
                    {
                        "estimated_cost_usd": estimated_cost,
                        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                    }
                )
                + "\n\n"
            )
            yield "event: done\ndata: {}\n\n"
        except Exception:
            logger.exception("answer_stream_failed", workspace_id=workspace_id)
            yield f"event: error\ndata: {json.dumps({'detail': 'Answer stream failed.'})}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
