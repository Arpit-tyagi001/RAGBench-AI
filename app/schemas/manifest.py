from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class PipelineConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunking_strategy: Literal["fixed", "recursive_token", "parent_child"] = "recursive_token"
    chunk_size: int = Field(default=200, gt=0)
    chunk_overlap: int = Field(default=40, ge=0)
    parent_chunk_size: int = Field(default=500, gt=0)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    retriever_type: Literal["dense", "bm25", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1)
    use_reranker: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = Field(default=15, ge=1)
    llm_model: str = "openai/gpt-oss-20b"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    prompt_version: str = "v1"

    @model_validator(mode="after")
    def validate_config(self) -> "PipelineConfig":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.chunking_strategy == "parent_child" and self.parent_chunk_size <= self.chunk_size:
            raise ValueError("parent_chunk_size must be larger than chunk_size")
        return self


class RunManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    dataset_version: str
    config: PipelineConfig
    notes: str = ""