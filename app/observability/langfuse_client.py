import os
from typing import Any, Dict, Optional


class LangfuseObserver:
    def __init__(self) -> None:
        public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
        secret_key = os.getenv("LANGFUSE_SECRET_KEY")
        host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
        self._client: Optional[Any] = None
        self.enabled: bool = False

        if public_key and secret_key:
            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=public_key,
                    secret_key=secret_key,
                    host=host,
                )
                self.enabled = True
            except ImportError:
                self.enabled = False

    def log_eval_scores(
        self,
        run_id: str,
        question_id: str,
        scores: Dict[str, Optional[float]],
    ) -> None:
        if not self.enabled or self._client is None:
            return

        trace = self._client.trace(
            name="ragbench_eval",
            metadata={"run_id": run_id, "question_id": question_id},
        )
        for metric_name, value in scores.items():
            if value is not None:
                trace.score(name=metric_name, value=float(value))

    def flush(self) -> None:
        if self.enabled and self._client is not None:
            self._client.flush()