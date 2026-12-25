import os
from groq import Groq
from app.schemas.contracts import AnswerWithCitations, RetrievedPassage

SYSTEM_PROMPT_V1 = """You are a strict, accurate RAG assistant.
Answer the user's question using ONLY the provided context chunks.
Rules:
1. If the answer is in the context, answer clearly, list ONLY the exact provided chunk IDs you used in "cited_chunk_ids", and set "is_refusal" to false.
2. If the context does not contain enough information to answer, refuse politely, set "cited_chunk_ids" to [], and set "is_refusal" to true.
Return ONLY valid JSON matching these keys:
{"answer": "string", "cited_chunk_ids": [], "is_refusal": false}"""


class AnswerGenerator:
    def __init__(
        self,
        model: str = "openai/gpt-oss-20b",
        temperature: float = 0.0,
        prompt_version: str = "v1",
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.prompt_version = prompt_version
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    def generate(self, query: str, passages: list[RetrievedPassage]) -> AnswerWithCitations:
        if not passages:
            return AnswerWithCitations(
                answer="I do not have enough information in the knowledge base to answer this question.",
                cited_chunk_ids=[],
                is_refusal=True,
            )

        context_blocks = [f"[{p.chunk.chunk_id}]: {p.chunk.text}" for p in passages]
        context_text = "\n\n".join(context_blocks)
        user_prompt = f"Context:\n{context_text}\n\nQuestion: {query}"

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_V1},
                {"role": "user", "content": user_prompt},
            ],
        )

        raw_content = response.choices[0].message.content or "{}"
        parsed = AnswerWithCitations.model_validate_json(raw_content)
        return self._validate_output(parsed, passages)

    def _validate_output(
        self,
        result: AnswerWithCitations,
        passages: list[RetrievedPassage],
    ) -> AnswerWithCitations:
        valid_ids = {p.chunk.chunk_id for p in passages}
        filtered_ids = [cid for cid in result.cited_chunk_ids if cid in valid_ids]

        is_refusal = result.is_refusal
        lowered = result.answer.lower()
        refusal_markers = (
            "don't have enough information",
            "do not have",
            "don't have that information",
            "not in the",
        )
        if not is_refusal and not filtered_ids and any(m in lowered for m in refusal_markers):
            is_refusal = True

        if is_refusal:
            filtered_ids = []

        return AnswerWithCitations(
            answer=result.answer,
            cited_chunk_ids=filtered_ids,
            is_refusal=is_refusal,
        )
