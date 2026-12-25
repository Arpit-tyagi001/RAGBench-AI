from typing import Any, List, Optional
from app.schemas.metrics import RagasMetrics


class RagasAdapter:
    def __init__(self, llm: Optional[Any] = None, embeddings: Optional[Any] = None) -> None:
        self.llm = llm
        self.embeddings = embeddings

    def is_available(self) -> bool:
        try:
            import ragas  # noqa: F401
            import datasets  # noqa: F401
            return True
        except ImportError:
            return False

    def evaluate_batch(
        self,
        questions: List[str],
        answers: List[str],
        contexts: List[List[str]],
        ground_truths: List[str],
    ) -> List[RagasMetrics]:
        if not questions:
            return []
        if not self.is_available():
            return [RagasMetrics() for _ in questions]

        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )

        dataset = Dataset.from_dict(
            {
                "question": questions,
                "answer": answers,
                "contexts": contexts,
                "ground_truth": ground_truths,
            }
        )
        result = evaluate(
            dataset=dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            llm=self.llm,
            embeddings=self.embeddings,
        )
        df = result.to_pandas()

        outputs: List[RagasMetrics] = []
        for _, row in df.iterrows():
            outputs.append(
                RagasMetrics(
                    faithfulness=self._safe_float(row.get("faithfulness")),
                    answer_relevancy=self._safe_float(row.get("answer_relevancy")),
                    context_precision=self._safe_float(row.get("context_precision")),
                    context_recall=self._safe_float(row.get("context_recall")),
                )
            )
        return outputs

    @staticmethod
    def _safe_float(value: Any) -> Optional[float]:
        if value is None:
            return None
        try:
            num = float(value)
            if num != num:  # NaN check
                return None
            return round(max(0.0, min(1.0, num)), 4)
        except (TypeError, ValueError):
            return None