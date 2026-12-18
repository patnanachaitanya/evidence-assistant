from celery import Celery
from celery.signals import worker_process_init

from evidence_assistant.services.ingestion import ingest_document
from evidence_assistant.settings import get_settings

settings = get_settings()
celery_app = Celery(
    "evidence_assistant",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["evidence_assistant.worker"],
)


@worker_process_init.connect
def dispose_parent_database_connections(**_kwargs) -> None:
    from evidence_assistant.db import engine

    engine.dispose(close=False)


celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
)


@celery_app.task(
    bind=True,
    name="evidence_assistant.ingest_document",
    autoretry_for=(OSError, TimeoutError),
    retry_backoff=True,
    retry_kwargs={"max_retries": 3},
)
def ingest_document_task(self, document_id: str) -> None:
    ingest_document(document_id)
