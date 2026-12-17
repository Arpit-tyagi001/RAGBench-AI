from typing import Any, Literal
from pydantic import BaseModel, Field

class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)

class RetrievedPassage(BaseModel):
    chunk: Chunk
    score: float
    rank: int = Field(ge=1)
    retriever_type: Literal["dense", "bm25", "hybrid"]

class AnswerWithCitations(BaseModel):
    answer: str
    cited_chunk_ids: list[str] = Field(default_factory=list)
    is_refusal: bool = False
    