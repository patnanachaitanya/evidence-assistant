from pathlib import Path

import structlog
from sqlalchemy import delete

from evidence_assistant.db import SessionLocal, initialize_database
from evidence_assistant.models import Chunk, Document
from evidence_assistant.services.documents import extract_pages, split_pages
from evidence_assistant.services.embeddings import embed_texts

logger = structlog.get_logger(__name__)


def ingest_document(document_id: str) -> None:
    initialize_database()
    with SessionLocal() as session:
        document = session.get(Document, document_id)
        if document is None:
            logger.warning("ingestion_document_missing", document_id=document_id)
            return
        document.status = "processing"
        document.error_message = None
        session.commit()
        try:
            pieces = split_pages(extract_pages(document.storage_path))
            if not pieces:
                raise ValueError("No readable text was found in the document.")
            vectors = embed_texts([piece for _, piece in pieces])
            session.execute(delete(Chunk).where(Chunk.document_id == document_id))
            session.add_all(
                [
                    Chunk(
                        document_id=document.id,
                        workspace_id=document.workspace_id,
                        ordinal=index,
                        content=content,
                        page_number=page,
                        embedding=vector,
                    )
                    for index, ((page, content), vector) in enumerate(
                        zip(pieces, vectors, strict=True)
                    )
                ]
            )
            document.status = "ready"
            session.commit()
            logger.info(
                "document_ingested",
                document_id=document.id,
                chunk_count=len(pieces),
            )
        except Exception:
            session.rollback()
            document = session.get(Document, document_id)
            if document is not None:
                document.status = "failed"
                document.error_message = (
                    "Could not process this file. Check that it contains readable text "
                    "and is a supported format. See worker logs for details."
                )
                session.commit()
            logger.exception("document_ingestion_failed", document_id=document_id)
        finally:
            Path(document.storage_path).unlink(missing_ok=True)
