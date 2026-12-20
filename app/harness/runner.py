from pathlib import Path
import time
from typing import Literal
from app.core.run_manager import create_run
from app.harness.dataset import load_dataset
from app.pipeline.factory import build_pipeline
from app.schemas.eval import QuestionTrace
from app.schemas.manifest import PipelineConfig, RunManifest


def run_harness(
    config: PipelineConfig,
    dataset_path: str | Path,
    dataset_version: str,
    index_dir: str | Path,
    split: Literal["dev", "eval", "all"] = "dev",
    notes: str = "",
    base_runs_dir: str = "runs",
) -> tuple[RunManifest, Path, list[QuestionTrace]]:
    manifest, run_dir = create_run(
        config=config,
        dataset_version=dataset_version,
        notes=notes,
        base_dir=base_runs_dir,
    )

    questions = load_dataset(dataset_path=dataset_path, split=split)
    pipeline = build_pipeline(config=config)
    pipeline.load_index(index_dir=index_dir)

    traces: list[QuestionTrace] = []
    traces_path = run_dir / "traces.jsonl"

    with open(traces_path, "w", encoding="utf-8") as f:
        for q in questions:
            total_start = time.perf_counter()
            passages = []
            answer = None
            retrieval_ms = 0.0
            generation_ms = 0.0
            error_msg = None

            try:
                ret_start = time.perf_counter()
                passages = pipeline.retriever.retrieve(q.question)
                retrieval_ms = (time.perf_counter() - ret_start) * 1000

                gen_start = time.perf_counter()
                answer = pipeline.generator.generate(q.question, passages)
                generation_ms = (time.perf_counter() - gen_start) * 1000
            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {exc}"

            total_ms = (time.perf_counter() - total_start) * 1000

            trace = QuestionTrace(
                question_id=q.question_id,
                split=q.split,
                category=q.category,
                question=q.question,
                retrieved_passages=passages,
                answer=answer,
                retrieval_ms=round(retrieval_ms, 2),
                generation_ms=round(generation_ms, 2),
                total_ms=round(total_ms, 2),
                error=error_msg,
            )

            traces.append(trace)
            f.write(trace.model_dump_json() + "\n")
            f.flush()

    return manifest, run_dir, traces

    