import json
from types import SimpleNamespace
from app.eval.judge import LLMJudge
from app.eval.ragas_adapter import RagasAdapter


class FakeGroqClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        content = self._responses.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


def test_pointwise_judge_strips_fences_and_parses():
    fake_json = '```json\n{"reasoning": "Accurate.", "faithfulness_score": 5, "correctness_score": 4}\n```'
    judge = LLMJudge(client=FakeGroqClient([fake_json]))
    score = judge.score_pointwise("Q?", ["ctx"], "Ans", "GT")

    assert score.faithfulness_score == 5
    assert score.correctness_score == 4
    assert score.reasoning == "Accurate."


def test_pairwise_judge_consistent_win():
    # Pass 1: (A, B) -> "1" means A. Pass 2: (B, A) -> "2" means A.
    responses = [
        json.dumps({"winner": "1", "reasoning": "First is better"}),
        json.dumps({"winner": "2", "reasoning": "Second is better"}),
    ]
    judge = LLMJudge(client=FakeGroqClient(responses))
    res = judge.compare_pairwise("q1", "Q?", "GT", "run_a", "Ans A", "run_b", "Ans B")

    assert res.pass_1_winner == "A"
    assert res.pass_2_winner == "A"
    assert res.final_winner == "A"
    assert res.position_bias_detected is False


def test_pairwise_judge_detects_position_bias():
    # Pass 1: (A, B) -> "1" means A. Pass 2: (B, A) -> "1" means B (judge always picked position 1!).
    responses = [
        json.dumps({"winner": "1", "reasoning": "First is better"}),
        json.dumps({"winner": "1", "reasoning": "First is better"}),
    ]
    judge = LLMJudge(client=FakeGroqClient(responses))
    res = judge.compare_pairwise("q1", "Q?", "GT", "run_a", "Ans A", "run_b", "Ans B")

    assert res.pass_1_winner == "A"
    assert res.pass_2_winner == "B"
    assert res.final_winner == "tie"
    assert res.position_bias_detected is True


def test_ragas_adapter_safe_float_handles_nan_and_bounds():
    assert RagasAdapter._safe_float(float("nan")) is None
    assert RagasAdapter._safe_float(1.0002) == 1.0
    assert RagasAdapter._safe_float(-0.05) == 0.0
    assert RagasAdapter._safe_float(0.84567) == 0.8457