import asyncio
import os
import random
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
from groq import AsyncGroq

from app.schemas.production import LLMResilienceConfig


class ResilientLLMClient:
    def __init__(
        self,
        config: Optional[LLMResilienceConfig] = None,
        client: Optional[Any] = None,
    ) -> None:
        self.config = config or LLMResilienceConfig()
        self.client = client or AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))

    async def _open_stream_with_retry(
        self,
        model: str,
        messages: List[Dict[str, str]],
    ) -> Any:
        last_err: Optional[Exception] = None
        for attempt in range(self.config.max_retries):
            try:
                return await asyncio.wait_for(
                    self.client.chat.completions.create(
                        model=model,
                        messages=messages,
                        temperature=0.1,
                        stream=True,
                    ),
                    timeout=self.config.timeout_seconds,
                )
            except Exception as exc:
                last_err = exc
                if attempt < self.config.max_retries - 1:
                    delay = self.config.base_delay * (2**attempt)
                    jitter = random.uniform(0.0, 0.25)
                    await asyncio.sleep(delay + jitter)
        raise RuntimeError(f"Model {model} failed after {self.config.max_retries} attempts: {last_err}")

    async def stream_answer(
        self,
        messages: List[Dict[str, str]],
    ) -> AsyncIterator[Tuple[str, str]]:
        models_to_try = [self.config.primary_model, self.config.fallback_model]
        last_err: Optional[Exception] = None

        for model in models_to_try:
            try:
                stream = await self._open_stream_with_retry(model=model, messages=messages)
                async for chunk in stream:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        yield delta, model
                return
            except Exception as exc:
                last_err = exc
                continue

        raise RuntimeError(f"All models failed: {last_err}")