import asyncio
import re
from typing import Any, AsyncIterator, Callable, List, Optional, Sequence
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.cache.redis_cache import RedisRateLimiter, RedisSemanticCache
from app.llm.resilient_client import ResilientLLMClient
from app.schemas.production import (
    CachedAnswer,
    HybridSearchHit,
    MetadataFilter,
    SSEEvent,
    StreamChatRequest,
)


def _extract_valid_citations(answer: str, valid_chunk_ids: Sequence[str]) -> List[str]:
    valid_set = set(valid_chunk_ids)
    found = re.findall(r"\[([A-Za-z0-9_\-]+)\]", answer)
    seen = set()
    ordered: List[str] = []
    for cid in found:
        if cid in valid_set and cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered


def create_streaming_router(
    embed_fn: Callable[[str], List[float]],
    store: Any,
    llm_client: ResilientLLMClient,
    cache: Optional[RedisSemanticCache] = None,
    rate_limiter: Optional[RedisRateLimiter] = None,
    rerank_fn: Optional[Callable[[str, List[HybridSearchHit], int], List[HybridSearchHit]]] = None,
) -> APIRouter:
    router = APIRouter()
    sem_cache = cache or RedisSemanticCache(client=None)
    limiter = rate_limiter or RedisRateLimiter(client=None)

    @router.post("/chat/stream")
    async def chat_stream(payload: StreamChatRequest, request: Request) -> StreamingResponse:
        client_ip = request.client.host if request.client else "unknown"
        allowed, retry_after = limiter.is_allowed(client_ip)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please retry later.",
                headers={"Retry-After": str(retry_after)},
            )

        active_filter = payload.filters or MetadataFilter()
        filter_hash = active_filter.to_filter_hash()
        query_vec = await asyncio.to_thread(embed_fn, payload.question)

        async def event_generator() -> AsyncIterator[str]:
            try:
                if payload.use_cache:
                    cached = sem_cache.get(query_vec, filter_hash=filter_hash)
                    if cached is not None:
                        entry, similarity = cached
                        yield SSEEvent(
                            event="meta",
                            data={"cache_hit": True, "similarity": similarity},
                        ).to_sse_wire()
                        yield SSEEvent(
                            event="token",
                            data={"text": entry.answer},
                        ).to_sse_wire()
                        yield SSEEvent(
                            event="citations",
                            data={"citations": entry.citations},
                        ).to_sse_wire()
                        yield SSEEvent(
                            event="done",
                            data={"model": "cache"},
                        ).to_sse_wire()
                        return

                hits: List[HybridSearchHit] = await asyncio.to_thread(
                    store.search,
                    payload.question,
                    query_vec,
                    payload.top_k,
                    payload.filters,
                )
                if rerank_fn is not None and hits:
                    hits = await asyncio.to_thread(rerank_fn, payload.question, hits, payload.top_k)

                yield SSEEvent(
                    event="meta",
                    data={"cache_hit": False, "chunks": len(hits)},
                ).to_sse_wire()

                context_block = "\n".join(f"[{h.chunk_id}] {h.text}" for h in hits)
                messages = [
                    {
                        "role": "system",
                        "content": (
                            "Answer ONLY from the provided context and cite chunk IDs in "
                            "brackets like [c_1]. If the context is insufficient, refuse clearly."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"CONTEXT:\n{context_block}\n\nQUESTION:\n{payload.question}",
                    },
                ]

                tokens: List[str] = []
                model_used = llm_client.config.primary_model
                async for token, model_name in llm_client.stream_answer(messages):
                    tokens.append(token)
                    model_used = model_name
                    yield SSEEvent(event="token", data={"text": token}).to_sse_wire()

                full_answer = "".join(tokens)
                valid_citations = _extract_valid_citations(
                    full_answer, [h.chunk_id for h in hits]
                )
                yield SSEEvent(
                    event="citations",
                    data={"citations": valid_citations},
                ).to_sse_wire()

                if payload.use_cache and full_answer.strip():
                    sem_cache.set(
                        CachedAnswer(
                            question=payload.question,
                            embedding=query_vec,
                            answer=full_answer,
                            citations=valid_citations,
                            filter_hash=filter_hash,
                        )
                    )

                yield SSEEvent(event="done", data={"model": model_used}).to_sse_wire()
            except Exception as exc:
                yield SSEEvent(event="error", data={"message": str(exc)}).to_sse_wire()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router