from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field, ConfigDict, model_validator

class PipelineConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    chunk_size: int = Field(default=500, gt=0)
    chunk_overlap: int = Field(default=50, ge=0)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    retriever_type: Literal["dense", "bm25", "hybrid"] = "hybrid"
    top_k : int = Field(default = 5, ge=1)
    llm_model: str = "llama-3.1-8b-instant"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    prompt_version: str = "v1"

    @model_validator(model="after")
    def validate_overlap(self) -> "PipelineConfig":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk overlap must be smaller than chunk_size")
        return self

class RunManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    dataset_version: str
    config: PipelineConfig
    notes: str = ""


