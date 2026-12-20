from pathlib import Path
from typing import Literal
from app.schemas.eval import EvalQuestion


def load_dataset(
    dataset_path: str | Path,
    split: Literal["dev", "eval", "all"] = "all",
) -> list[EvalQuestion]:
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    questions: list[EvalQuestion] = []
    raw_lines = path.read_text(encoding="utf-8").splitlines()

    for line in raw_lines:
        if not line.strip():
            continue
        item = EvalQuestion.model_validate_json(line)
        if split == "all" or item.split == split:
            questions.append(item)

    return questions