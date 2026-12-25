import pytest
from app.eval.deterministic import (
    check_citation_syntax,
    check_refusal_accuracy,
    evaluate_retrieval,
)


def test_retrieval_metrics_standard_case():
    retrieved = ["doc_9", "doc_2", "doc_7", "doc_5", "doc_1"]
    relevant = ["doc_2", "doc_5"]
    res = evaluate_retrieval(retrieved, relevant, k=5)

    assert res is not None
    assert res.precision_at_k == 0.4
    assert res.recall_at_k == 1.0
    assert res.mrr == 0.5
    assert 0.65 < res.ndcg_at_k < 0.70  # DCG = 1/log2(3) + 1/log2(5), IDCG = 1 + 1/log2(3)


def test_retrieval_metrics_unanswerable_returns_none():
    assert evaluate_retrieval(["doc_1"], [], k=5, should_refuse=True) is None


def test_refusal_and_citation_syntax():
    assert check_refusal_accuracy(refused=True, should_refuse=True) is True
    assert check_refusal_accuracy(refused=False, should_refuse=True) is False
    assert check_citation_syntax(["c1"], ["c1", "c2"], refused=False) is True
    assert check_citation_syntax(["c99"], ["c1", "c2"], refused=False) is False
    assert check_citation_syntax([], ["c1"], refused=True) is True