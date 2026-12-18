from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    id: str
    filename: str
    status: str
    error_message: str | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=10)


class Citation(BaseModel):
    document_id: str
    filename: str
    page_number: int | None
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    cached: bool = False
    latency_ms: float
    estimated_cost_usd: float | None = None
