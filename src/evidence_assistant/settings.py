from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    database_url: str = "postgresql+psycopg://assistant:assistant@localhost:5432/assistant"
    redis_url: str = "redis://localhost:6379/0"
    openai_api_key: str = ""
    openai_base_url: str | None = None
    chat_model: str = "gpt-4o-mini"
    input_cost_per_million: float | None = None
    output_cost_per_million: float | None = None
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    upload_dir: str = "./data/uploads"
    max_upload_bytes: int = 20_000_000
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_candidates: int = 20
    rerank_candidates: int = 6
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    semantic_cache_threshold: float = 0.94
    semantic_cache_ttl_seconds: int = 3600
    api_keys: str = ""
    log_level: str = "INFO"

    @field_validator("api_keys")
    @classmethod
    def validate_api_keys(cls, value: str) -> str:
        if not value.strip():
            return ""
        for entry in value.split(","):
            workspace, separator, secret = entry.strip().partition(":")
            if not separator or not workspace or not secret:
                raise ValueError("API_KEYS entries must use workspace:key format.")
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
