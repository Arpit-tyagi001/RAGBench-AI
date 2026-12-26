import hashlib
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

class MetadataFilter(BaseModel):
    doc_ids: Optional[List[str]] = None
    category: Optional[str] = None
    tenant_id: Optional[str] = None

    def to_filter_hash(self) -> str:
        payload = self.model_dump_json(exclude_none=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
  
class StreamChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    filters: Optional[MetadataFilter] = None
    use_cache: bool = True

class SSEEvent(BaseModel):
    event: Literal["meta", "token", "citations", "done", "error"]
    data: Dict[str, Any] = Field(default_factory=dict)

    def to_sse_wire(self) -> str:
        return f"event: {self.event}\ndata: {self.model_dump_json()}\n\n"


class CachedAnswer(BaseModel):
    question: str
    embedding: List[float]
    answer: str
    citations: List[str] = Field(default_factory=list)
    filter_hash: str


class LLMResilienceConfig(BaseModel):
    primary_model: str = "llama-3.3-70b-versatile"
    fallback_model: str = "llama-3.1-8b-instant"
    timeout_seconds: float = Field(default=15.0, gt=0.0)
    max_retries: int = Field(default=3, ge=1, le=5)
    base_delay: float = Field(default=1.0, gt=0.0)


class HybridSearchHit(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    score: float
    metadata: Dict[str, Any] = Field(default_factory=dict)