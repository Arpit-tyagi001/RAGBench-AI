import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.eval.deterministic import (
    check_citation_syntax,
    check_refusal_accuracy,
    evaluate_retrieval,
)
from app.eval.judge import LLMJudge
from app.eval.ragas_adapter import RagasAdapter
from app.observability.langfuse_client import LangfuseObserver
from app.schemas.metrics import (
    PointwiseJudgeScore,
    QuestionEvalResult,
    RunMetricsReport,
)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _mean(values: List[float]) -> Optional[float]:
    return round(sum(values) / len(values), 4) if values else None


class RunEvaluator:
    def __init__(
        self,
        judge: Optional[LLMJudge] = None,
        ragas: Optional[RagasAdapter] = None,
        observer: Optional[LangfuseObserver] = None,
        k: int = 5,
    ) -> None:
        self.judge = judge
        self.ragas = ragas or RagasAdapter()
        self.observer = observer or LangfuseObserver()
        self.k = k

    def evaluate_run(
        self,
        run_id: str,
        traces_path: Path,
        golden_path: Path,
        output_path: Optional[Path] = None,
        run_ragas: bool = False,
        run_judge: bool = False,
    ) -> RunMetricsReport:
        golden_by_id = {row["question_id"]: row for row in _load_jsonl(golden_path)}
        traces = _load_jsonl(traces_path)

        results: List[QuestionEvalResult] = []
        ragas_indices: List[int] = []
        ragas_q: List[str] = []
        ragas_a: List[str] = []
        ragas_ctx: List[List[str]] = []
        ragas_gt: List[str] = []

        for trace in traces:
            qid = trace["question_id"]
            if qid not in golden_by_id:
                continue
            golden = golden_by_id[qid]
            should_refuse = bool(golden.get("should_refuse", False))
            refused = bool(trace.get("refused", False))

            retrieved_chunks = trace.get("retrieved_chunks", [])
            retrieved_ids = [
                c.get("doc_id") or c.get("chunk_id", "") for c in retrieved_chunks
            ]
            retrieved_chunk_ids = [c.get("chunk_id", "") for c in retrieved_chunks]
            expected_ids = golden.get("expected_doc_ids", [])

            retrieval_metrics = evaluate_retrieval(
                retrieved_ids=retrieved_ids,
                relevant_ids=expected_ids,
                k=self.k,
                should_refuse=should_refuse,
            )
            refusal_ok = check_refusal_accuracy(refused=refused, should_refuse=should_refuse)
            cited_ids = trace.get("citations", [])
            citation_ok = check_citation_syntax(
                cited_ids=cited_ids,
                retrieved_ids=retrieved_chunk_ids,
                refused=refused,
            )

            judge_score: Optional[PointwiseJudgeScore] = None
            if run_judge and self.judge is not None and not should_refuse:
                contexts = [c.get("text", "") for c in retrieved_chunks]
                answer = trace.get("generated_answer", "")
                gt = golden.get("ground_truth_answer", "")
                judge_score = self.judge.score_pointwise(
                    question=golden["question"],
                    contexts=contexts,
                    answer=answer,
                    ground_truth=gt,
                )
                cited_map = {
                    c["chunk_id"]: c.get("text", "")
                    for c in retrieved_chunks
                    if c.get("chunk_id") in set(cited_ids)
                }
                checks = self.judge.verify_citations(answer=answer, cited_chunks=cited_map)
                supported = sum(1 for ch in checks if ch.verdict == "supported")
                judge_score.citation_checks = checks
                judge_score.citation_precision = (
                    round(supported / len(checks), 4) if checks else 0.0
                )

            if run_ragas and not should_refuse:
                ragas_indices.append(len(results))
                ragas_q.append(golden["question"])
                ragas_a.append(trace.get("generated_answer", ""))
                ragas_ctx.append([c.get("text", "") for c in retrieved_chunks])
                ragas_gt.append(golden.get("ground_truth_answer", ""))

            results.append(
                QuestionEvalResult(
                    question_id=qid,
                    category=golden.get("category", "general"),
                    retrieval=retrieval_metrics,
                    judge=judge_score,
                    refusal_correct=refusal_ok,
                    citation_syntax_valid=citation_ok,
                )
            )

        if run_ragas and ragas_q:
            ragas_scores = self.ragas.evaluate_batch(ragas_q, ragas_a, ragas_ctx, ragas_gt)
            for idx, r_score in zip(ragas_indices, ragas_scores):
                results[idx].ragas = r_score

        for res in results:
            self.observer.log_eval_scores(
                run_id=run_id,
                question_id=res.question_id,
                scores={
                    "recall_at_k": res.retrieval.recall_at_k if res.retrieval else None,
                    "mrr": res.retrieval.mrr if res.retrieval else None,
                    "ndcg_at_k": res.retrieval.ndcg_at_k if res.retrieval else None,
                    "refusal_correct": 1.0 if res.refusal_correct else 0.0,
                    "judge_faithfulness": float(res.judge.faithfulness_score) if res.judge else None,
                    "ragas_faithfulness": res.ragas.faithfulness if res.ragas else None,
                },
            )
        self.observer.flush()

        macro = self._aggregate(results)
        grouped: Dict[str, List[QuestionEvalResult]] = defaultdict(list)
        for res in results:
            grouped[res.category].append(res)
        by_category = {cat: self._aggregate(items) for cat, items in grouped.items()}

        report = RunMetricsReport(
            run_id=run_id,
            total_questions=len(results),
            macro_averages=macro,
            by_category=by_category,
            per_question=results,
        )

        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

        return report

    @staticmethod
    def _aggregate(items: List[QuestionEvalResult]) -> Dict[str, Optional[float]]:
        buckets: Dict[str, List[float]] = defaultdict(list)
        for item in items:
            buckets["refusal_accuracy"].append(1.0 if item.refusal_correct else 0.0)
            buckets["citation_syntax_rate"].append(1.0 if item.citation_syntax_valid else 0.0)
            if item.retrieval:
                buckets["precision_at_k"].append(item.retrieval.precision_at_k)
                buckets["recall_at_k"].append(item.retrieval.recall_at_k)
                buckets["mrr"].append(item.retrieval.mrr)
                buckets["ndcg_at_k"].append(item.retrieval.ndcg_at_k)
            if item.judge:
                buckets["judge_faithfulness"].append(float(item.judge.faithfulness_score))
                buckets["judge_correctness"].append(float(item.judge.correctness_score))
                buckets["citation_precision"].append(item.judge.citation_precision)
            if item.ragas:
                if item.ragas.faithfulness is not None:
                    buckets["ragas_faithfulness"].append(item.ragas.faithfulness)
                if item.ragas.answer_relevancy is not None:
                    buckets["ragas_answer_relevancy"].append(item.ragas.answer_relevancy)
        return {name: _mean(vals) for name, vals in buckets.items()}