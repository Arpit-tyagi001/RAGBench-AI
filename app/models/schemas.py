from dataclasses import dataclass
from pydantic import BaseModel, Field
from typing import Literal

# ---------- internal data types ----------
@dataclass
class Chunk:
    chunk_id: int
    text: str
    source: str
    page: int


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


# ---------- API request/response types ----------
class AskRequest(BaseModel):
    question: str = Field(..., max_length=1000)
    top_k: int = Field(5, ge=1, le=20)
    mode: Literal["semantic", "bm25", "hybrid"] | None = None


class SourceOut(BaseModel):
    chunk_id: int
    source: str
    page: int
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut]


class UploadResponse(BaseModel):
    filename: str
    chunks_created: int