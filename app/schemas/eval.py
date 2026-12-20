from typing import Literal
from pydantic import BaseModel, Field
from app.schemas.contracts import AnswerWithCitations, RetrievedPassage

class EvalQuestion(BaseModel):
    question_id: str
    split: Literal["dev", "eval"]
    category: Literal["exact_term", "paraphrase", "multi_passage", "unanswerable"]
    question: str
    expected_answer: str
    expected_doc_ids: list[str] = Field(default_factory=list)
    should_refuse: bool = False

class QuestionTrace(BaseModel):
    question_id: str
    split: Literal["dev", "eval"]
    category: Literal["exact_term", "paraphrase", "multi_passage", "unanswerable"]
    question: str
    retrieved_passages: list[RetrievedPassage] = Field(default_factory=list)
    answer: AnswerWithCitations | None = None
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0
    error: str | None = None




