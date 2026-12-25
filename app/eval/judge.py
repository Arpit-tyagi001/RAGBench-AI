
import json
import os
import re
import time
from typing import Any, Dict, List, Literal, Optional
from groq import Groq
from app.schemas.metrics import (
    CitationClaimCheck,
    PairwiseComparisonResult,
    PointwiseJudgeScore,
)


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


class LLMJudge:
    def __init__(
        self,
        model: str = "llama-3.3-70b-versatile",
        client: Optional[Any] = None,
        max_retries: int = 3,
        base_delay: float = 1.5,
    ) -> None:
        self.model = model
        self.client = client or Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.max_retries = max_retries
        self.base_delay = base_delay

    def _call_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                content = response.choices[0].message.content or "{}"
                return json.loads(_strip_json_fences(content))
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries - 1:
                    time.sleep(self.base_delay * (2**attempt))
        raise RuntimeError(f"LLMJudge failed after {self.max_retries} attempts: {last_err}")

    def score_pointwise(
        self,
        question: str,
        contexts: List[str],
        answer: str,
        ground_truth: str,
    ) -> PointwiseJudgeScore:
        system_prompt = (
            "You are a strict RAG evaluator. Score faithfulness (1-5) against CONTEXTS "
            "and correctness (1-5) against GROUND_TRUTH. Return ONLY JSON with keys: "
            '{"reasoning": str, "faithfulness_score": int, "correctness_score": int}.'
        )
        user_prompt = (
            f"QUESTION:\n{question}\n\n"
            f"CONTEXTS:\n{json.dumps(contexts)}\n\n"
            f"GROUND_TRUTH:\n{ground_truth}\n\n"
            f"ANSWER:\n{answer}"
        )
        data = self._call_json(system_prompt, user_prompt)
        return PointwiseJudgeScore(
            faithfulness_score=int(data["faithfulness_score"]),
            correctness_score=int(data["correctness_score"]),
            reasoning=str(data.get("reasoning", "")),
        )

    def verify_citations(
        self,
        answer: str,
        cited_chunks: Dict[str, str],
    ) -> List[CitationClaimCheck]:
        if not cited_chunks:
            return []
        system_prompt = (
            "Extract each cited claim from ANSWER and verify if the cited chunk supports it. "
            'Return ONLY JSON: {"checks": [{"claim": str, "cited_chunk_id": str, '
            '"verdict": "supported"|"contradicted"|"not_mentioned", "reason": str}]}.'
        )
        user_prompt = (
            f"ANSWER:\n{answer}\n\n"
            f"CITED_CHUNKS:\n{json.dumps(cited_chunks)}"
        )
        data = self._call_json(system_prompt, user_prompt)
        return [CitationClaimCheck(**item) for item in data.get("checks", [])]

    def _single_pairwise_pass(
        self,
        question: str,
        ground_truth: str,
        first_answer: str,
        second_answer: str,
    ) -> Dict[str, str]:
        system_prompt = (
            "Compare Answer 1 and Answer 2 against GROUND_TRUTH for accuracy and completeness. "
            'Return ONLY JSON: {"winner": "1"|"2"|"tie", "reasoning": str}.'
        )
        user_prompt = (
            f"QUESTION:\n{question}\n\n"
            f"GROUND_TRUTH:\n{ground_truth}\n\n"
            f"ANSWER 1:\n{first_answer}\n\n"
            f"ANSWER 2:\n{second_answer}"
        )
        return self._call_json(system_prompt, user_prompt)

    def compare_pairwise(
        self,
        question_id: str,
        question: str,
        ground_truth: str,
        run_a_id: str,
        answer_a: str,
        run_b_id: str,
        answer_b: str,
    ) -> PairwiseComparisonResult:
        pass_1 = self._single_pairwise_pass(question, ground_truth, answer_a, answer_b)
        pass_2 = self._single_pairwise_pass(question, ground_truth, answer_b, answer_a)

        map_p1: Dict[str, Literal["A", "B", "tie"]] = {"1": "A", "2": "B", "tie": "tie"}
        map_p2: Dict[str, Literal["A", "B", "tie"]] = {"1": "B", "2": "A", "tie": "tie"}

        w1 = map_p1.get(str(pass_1.get("winner", "tie")), "tie")
        w2 = map_p2.get(str(pass_2.get("winner", "tie")), "tie")

        if w1 == w2:
            final_winner: Literal["A", "B", "tie"] = w1
            bias_detected = False
        else:
            final_winner = "tie"
            bias_detected = True

        combined_reason = f"Pass 1: {pass_1.get('reasoning', '')} | Pass 2: {pass_2.get('reasoning', '')}"
        return PairwiseComparisonResult(
            question_id=question_id,
            run_a_id=run_a_id,
            run_b_id=run_b_id,
            pass_1_winner=w1,
            pass_2_winner=w2,
            final_winner=final_winner,
            position_bias_detected=bias_detected,
            reasoning=combined_reason,
        )