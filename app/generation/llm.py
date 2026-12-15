from openai import OpenAI

from app.core.config import settings
from app.core.exceptions import LLMError


class LLMClient:
    def __init__(self):
        self.client = OpenAI(
            api_key=settings.groq_api_key or "missing",
            base_url="https://api.groq.com/openai/v1",
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if not settings.groq_api_key:
            raise LLMError("GROQ_API_KEY is not set in .env")
        try:
            resp = self.client.chat.completions.create(
                model=settings.groq_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            raise LLMError(f"LLM call failed: {e}") from e