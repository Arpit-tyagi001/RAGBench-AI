from datetime import timezone, datetime
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

class RetrievalMetrics(BaseModel):
    k: int = Field(..., ge=1, description="Cutoff rank K evaluated")
    precision_at_k: float = Field(..., ge=0.0, le=1.0)
    recall_at_k: float = Field(..., ge=0.0, le=1.0)
    mrr: float = Field(..., ge=0.0, le=1.0)
    ndcg_at_k: float = Field(..., ge=0.0, le=1.0)

class RagasMetrics(BaseModel):
    faithfulness: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    answer_relevancy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    context_precision: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    context_recall: Optional[float] = Field(default=None, ge=0.0, le=1.0)

class CitationClaimCheck(BaseModel):
    claim: str
    cited_chunk_id: str
    verdict: Literal["supported", "contradicted", "not_mentioned"]
    reason: str

class PointwiseJudgeScore(BaseModel):
    faithfulness_score: int = Field(..., ge=1, le=5)
    correctness_score: int = Field(..., ge=1, le=5)
    reasoning: str
    citation_checks: List[CitationClaimCheck] = Field(default_factory=list)
    citation_precision: float = Field(default=0.0, ge=0.0, le=1.0)


class PairwiseComparisonResult(BaseModel):
    question_id: str
    run_a_id: str
    run_b_id: str
    pass_1_winner: Literal["A", "B", "tie"]
    pass_2_winner: Literal["A", "B", "tie"]
    final_winner: Literal["A", "B", "tie"]
    position_bias_detected: bool
    reasoning: str


class QuestionEvalResult(BaseModel):
    question_id: str
    category: str = "general"
    retrieval: Optional[RetrievalMetrics] = None
    ragas: Optional[RagasMetrics] = None
    judge: Optional[PointwiseJudgeScore] = None
    refusal_correct: bool
    citation_syntax_valid: bool


class RunMetricsReport(BaseModel):
    run_id: str
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    total_questions: int = Field(..., ge=0)
    macro_averages: Dict[str, Optional[float]] = Field(default_factory=dict)
    by_category: Dict[str, Dict[str, Optional[float]]] = Field(default_factory=dict)
    per_question: List[QuestionEvalResult] = Field(default_factory=list)
    