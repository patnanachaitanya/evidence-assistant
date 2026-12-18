from dataclasses import dataclass
from functools import lru_cache

import structlog
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from evidence_assistant.models import Chunk, Document
from evidence_assistant.services.embeddings import embed_query
from evidence_assistant.services.ranking import reciprocal_rank_fusion
from evidence_assistant.settings import get_settings

logger = structlog.get_logger(__name__)


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    page_number: int | None
    content: str
    score: float


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(get_settings().reranker_model)


def search_chunks(
    session: Session,
    workspace_id: str,
    question: str,
    top_k: int,
    query_vector: list[float] | None = None,
) -> list[RetrievedChunk]:
    settings = get_settings()
    query_vector = query_vector or embed_query(question)
    limit = settings.retrieval_candidates
    base_filter = Chunk.workspace_id == workspace_id

    vector_distance = Chunk.embedding.cosine_distance(query_vector).label("rank_score")
    vector_rows = session.execute(
        select(Chunk, Document.filename, vector_distance)
        .join(Document, Document.id == Chunk.document_id)
        .where(base_filter, Document.status == "ready")
        .order_by(vector_distance)
        .limit(limit)
    ).all()

    text_rank = func.ts_rank_cd(
        func.to_tsvector("english", Chunk.content),
        func.plainto_tsquery("english", question),
    ).label("rank_score")
    text_rows = session.execute(
        select(Chunk, Document.filename, text_rank)
        .join(Document, Document.id == Chunk.document_id)
        .where(
            base_filter,
            Document.status == "ready",
            func.to_tsvector("english", Chunk.content).op("@@")(
                func.plainto_tsquery("english", question)
            ),
        )
        .order_by(text_rank.desc())
        .limit(limit)
    ).all()

    filename_by_id = {chunk.id: filename for chunk, filename, _ in [*vector_rows, *text_rows]}
    fused = reciprocal_rank_fusion(
        [
            [(chunk, chunk.id, float(score)) for chunk, _filename, score in vector_rows],
            [(chunk, chunk.id, float(score)) for chunk, _filename, score in text_rows],
        ]
    )
    fused = [(chunk, filename_by_id[chunk_id], score) for chunk, chunk_id, score in fused]
    candidates = fused[: max(settings.rerank_candidates, top_k)]
    if not candidates:
        return []
    try:
        scores = _reranker().predict(
            [(question, chunk.content) for chunk, _, _ in candidates],
            show_progress_bar=False,
        )
        ranked = sorted(
            zip(candidates, scores, strict=True),
            key=lambda pair: float(pair[1]),
            reverse=True,
        )[:top_k]
        return [
            RetrievedChunk(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=filename,
                page_number=chunk.page_number,
                content=chunk.content,
                score=float(score),
            )
            for (chunk, filename, _), score in ranked
        ]
    except Exception:
        logger.exception("reranker_unavailable_using_fused_ranking")
        return [
            RetrievedChunk(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=filename,
                page_number=chunk.page_number,
                content=chunk.content,
                score=score,
            )
            for chunk, filename, score in candidates[:top_k]
        ]
