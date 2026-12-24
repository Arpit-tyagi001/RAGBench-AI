from pathlib import Path
from typing import Any
from app.schemas.eval import QuestionTrace
from app.schemas.manifest import RunManifest


def _load_run(run_dir: str | Path) -> tuple[RunManifest, dict[str, QuestionTrace]]:
    path = Path(run_dir)
    manifest = RunManifest.model_validate_json((path / "manifest.json").read_text(encoding="utf-8"))

    traces: dict[str, QuestionTrace] = {}
    raw_lines = (path / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    for line in raw_lines:
        if not line.strip():
            continue
        trace = QuestionTrace.model_validate_json(line)
        traces[trace.question_id] = trace

    return manifest, traces


def _summarize(traces: dict[str, QuestionTrace]) -> dict[str, Any]:
    items = list(traces.values())
    n = len(items) or 1
    return {
        "total_questions": len(items),
        "errors": sum(1 for t in items if t.error is not None),
        "refusals": sum(1 for t in items if t.answer and t.answer.is_refusal),
        "avg_retrieval_ms": round(sum(t.retrieval_ms for t in items) / n, 2),
        "avg_generation_ms": round(sum(t.generation_ms for t in items) / n, 2),
        "avg_total_ms": round(sum(t.total_ms for t in items) / n, 2),
    }


def compare_runs(run_a_dir: str | Path, run_b_dir: str | Path) -> dict[str, Any]:
    manifest_a, traces_a = _load_run(run_a_dir)
    manifest_b, traces_b = _load_run(run_b_dir)

    cfg_a = manifest_a.config.model_dump()
    cfg_b = manifest_b.config.model_dump()
    config_diff = {
        key: {"run_a": cfg_a[key], "run_b": cfg_b[key]}
        for key in cfg_a
        if cfg_a[key] != cfg_b[key]
    }

    shared_ids = sorted(set(traces_a.keys()) & set(traces_b.keys()))
    question_diffs: list[dict[str, Any]] = []

    for qid in shared_ids:
        ta, tb = traces_a[qid], traces_b[qid]
        docs_a = [p.chunk.doc_id for p in ta.retrieved_passages]
        docs_b = [p.chunk.doc_id for p in tb.retrieved_passages]
        ref_a = ta.answer.is_refusal if ta.answer else None
        ref_b = tb.answer.is_refusal if tb.answer else None

        if docs_a != docs_b or ref_a != ref_b or ta.error != tb.error:
            question_diffs.append(
                {
                    "question_id": qid,
                    "docs_a": docs_a,
                    "docs_b": docs_b,
                    "refusal_a": ref_a,
                    "refusal_b": ref_b,
                    "error_a": ta.error,
                    "error_b": tb.error,
                }
            )

    return {
        "run_a_id": manifest_a.run_id,
        "run_b_id": manifest_b.run_id,
        "config_diff": config_diff,
        "summary_a": _summarize(traces_a),
        "summary_b": _summarize(traces_b),
        "question_diffs": question_diffs,
    }


def format_comparison(report: dict[str, Any]) -> str:
    lines = [
        f"=== Run Comparison: {report['run_a_id']} (A) vs {report['run_b_id']} (B) ===",
        "\n[Config Diff]",
    ]
    if not report["config_diff"]:
        lines.append("  No config differences.")
    else:
        for k, v in report["config_diff"].items():
            lines.append(f"  - {k}: {v['run_a']} -> {v['run_b']}")

    sa, sb = report["summary_a"], report["summary_b"]
    lines.append("\n[Summary Diff]")
    for metric in ["total_questions", "errors", "refusals", "avg_retrieval_ms", "avg_generation_ms", "avg_total_ms"]:
        lines.append(f"  - {metric}: {sa[metric]} -> {sb[metric]}")

    lines.append(f"\n[Per-Question Diffs ({len(report['question_diffs'])} changed)]")
    for d in report["question_diffs"]:
        lines.append(
            f"  - {d['question_id']}: docs {d['docs_a']} -> {d['docs_b']} | "
            f"refusal {d['refusal_a']} -> {d['refusal_b']} | err {d['error_a']} -> {d['error_b']}"
        )

    return "\n".join(lines)