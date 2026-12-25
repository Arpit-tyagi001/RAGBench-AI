import json
from pathlib import Path
from app.eval.evaluator import RunEvaluator
from app.observability.langfuse_client import LangfuseObserver


def test_langfuse_observer_noop_without_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    obs = LangfuseObserver()
    assert obs.enabled is False
    obs.log_eval_scores("run_1", "q_1", {"recall_at_k": 1.0})
    obs.flush()


def test_run_evaluator_end_to_end_layer1(tmp_path: Path):
    golden_path = tmp_path / "golden_v1.jsonl"
    traces_path = tmp_path / "traces.jsonl"
    out_path = tmp_path / "metrics.json"

    golden_rows = [
        {
            "question_id": "q_1",
            "category": "single_hop",
            "question": "What is FAISS?",
            "ground_truth_answer": "A vector similarity search library.",
            "expected_doc_ids": ["doc_a"],
            "should_refuse": False,
        },
        {
            "question_id": "q_2",
            "category": "unanswerable",
            "question": "What is the CEO's favorite food?",
            "ground_truth_answer": None,
            "expected_doc_ids": [],
            "should_refuse": True,
        },
    ]
    trace_rows = [
        {
            "question_id": "q_1",
            "retrieved_chunks": [
                {"doc_id": "doc_a", "chunk_id": "c_1", "text": "FAISS is a vector search library."}
            ],
            "generated_answer": "FAISS is a vector search library [c_1].",
            "citations": ["c_1"],
            "refused": False,
        },
        {
            "question_id": "q_2",
            "retrieved_chunks": [
                {"doc_id": "doc_a", "chunk_id": "c_1", "text": "FAISS is a vector search library."}
            ],
            "generated_answer": "I cannot answer this based on the provided documents.",
            "citations": [],
            "refused": True,
        },
    ]

    golden_path.write_text("\n".join(json.dumps(r) for r in golden_rows), encoding="utf-8")
    traces_path.write_text("\n".join(json.dumps(r) for r in trace_rows), encoding="utf-8")

    evaluator = RunEvaluator(k=5)
    report = evaluator.evaluate_run(
        run_id="run_test_01",
        traces_path=traces_path,
        golden_path=golden_path,
        output_path=out_path,
        run_ragas=False,
        run_judge=False,
    )

    assert out_path.exists()
    assert report.total_questions == 2
    assert report.macro_averages["recall_at_k"] == 1.0
    assert report.macro_averages["refusal_accuracy"] == 1.0
    assert report.macro_averages["citation_syntax_rate"] == 1.0
    assert "single_hop" in report.by_category
    assert "unanswerable" in report.by_category