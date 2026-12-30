from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.config import settings

DocType = Literal["text", "table", "image"]


def _not_blank(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("must not be blank")
    return value


# ------------------------------------------------------------- requests
class _RetrievalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")      # reject unknown fields

    doc_id: str | None = None
    top_k: int = Field(default=settings.default_top_k, ge=1, le=settings.max_top_k)
    type: DocType | None = None


class AskRequest(_RetrievalRequest):
    question: str = Field(max_length=2000)

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, v: str) -> str:
        return _not_blank(v)


class SearchRequest(_RetrievalRequest):
    query: str = Field(max_length=2000)

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, v: str) -> str:
        return _not_blank(v)


# ------------------------------------------------------------- responses
class Timings(BaseModel):
    embedding_ms: float | None = None
    retrieval_ms: float | None = None
    llm_ms: float | None = None
    total_ms: float | None = None


class Source(BaseModel):
    chunk_id: str
    filename: str
    page: int
    type: DocType
    similarity: float
    image_path: str | None = None
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    timings_ms: Timings


class SearchHit(BaseModel):
    chunk_id: str
    filename: str
    page: int
    type: DocType
    similarity: float
    text: str


class SearchResponse(BaseModel):
    results: list[SearchHit]
    timings_ms: Timings


class UploadResponse(BaseModel):
    filename: str
    doc_id: str
    duplicate: bool
    message: str | None = None
    chunks: int | None = None
    text: int | None = None
    table: int | None = None
    image: int | None = None


class UpdateResponse(BaseModel):
    doc_id: str
    updated: bool
    filename: str | None = None
    message: str | None = None
    chunks: int | None = None
    text: int | None = None
    table: int | None = None
    image: int | None = None


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    pages: int
    chunks: int


class DocumentsResponse(BaseModel):
    documents: list[DocumentInfo]


class DeleteResponse(BaseModel):
    deleted: str
    chunks_removed: int


class SummaryResponse(BaseModel):
    doc_id: str
    summary: str


class HealthResponse(BaseModel):
    status: str