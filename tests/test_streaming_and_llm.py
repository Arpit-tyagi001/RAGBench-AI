import asyncio
import fnmatch
from types import SimpleNamespace
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.streaming import create_streaming_router
from app.cache.redis_cache import RedisRateLimiter, RedisSemanticCache
from app.llm.resilient_client import ResilientLLMClient
from app.schemas.production import LLMResilienceConfig
from app.storage.qdrant_store import QdrantHybridStore


class FakeAsyncStream:
    def __init__(self, tokens):
        self._tokens = list(tokens)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._tokens:
            raise StopAsyncIteration
        tok = self._tokens.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=tok))]
        )


class FakeAsyncGroq:
    def __init__(self, fail_models=None, tokens=None):
        self.fail_models = set(fail_models or [])
        self.tokens = tokens or ["FAISS ", "is fast [c_1]."]
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    async def _create(self, model, **kwargs):
        if model in self.fail_models:
            raise RuntimeError(f"Simulated 503 on {model}")
        return FakeAsyncStream(self.tokens)


class FakeRedis:
    def __init__(self):
        self.store = {}
        self.ttls = {}

    def setex(self, name, time, value):
        self.store[name] = value
        self.ttls[name] = time

    def get(self, name):
        return self.store.get(name)

    def scan_iter(self, match="*"):
        for key in list(self.store.keys()):
            if fnmatch.fnmatch(key, match):
                yield key

    def incr(self, name):
        val = int(self.store.get(name, 0)) + 1
        self.store[name] = val
        return val

    def expire(self, name, seconds):
        self.ttls[name] = seconds

    def ttl(self, name):
        return self.ttls.get(name, -1)


def test_resilient_client_falls_back_on_primary_failure():
    cfg = LLMResilienceConfig(
        primary_model="primary-70b",
        fallback_model="fallback-8b",
        max_retries=2,
        base_delay=0.01,
    )
    fake_groq = FakeAsyncGroq(fail_models={"primary-70b"}, tokens=["Hello ", "world"])
    client = ResilientLLMClient(config=cfg, client=fake_groq)

    async def collect():
        return [item async for item in client.stream_answer([{"role": "user", "content": "hi"}])]

    chunks = asyncio.run(collect())
    assert chunks == [("Hello ", "fallback-8b"), ("world", "fallback-8b")]


def test_chat_stream_sse_cache_hit_and_rate_limit():
    store = QdrantHybridStore(collection_name="stream_test", vector_size=3)
    store.upsert_chunks(
        [{"chunk_id": "c_1", "doc_id": "d_1", "text": "FAISS is fast."}],
        [[1.0, 0.0, 0.0]],
    )
    fake_redis = FakeRedis()
    cache = RedisSemanticCache(client=fake_redis, similarity_threshold=0.92)
    limiter = RedisRateLimiter(client=fake_redis, max_requests=2, window_seconds=60)
    llm = ResilientLLMClient(
        config=LLMResilienceConfig(base_delay=0.01),
        client=FakeAsyncGroq(tokens=["FAISS ", "is fast [c_1]."]),
    )

    app = FastAPI()
    app.include_router(
        create_streaming_router(
            embed_fn=lambda q: [1.0, 0.0, 0.0],
            store=store,
            llm_client=llm,
            cache=cache,
            rate_limiter=limiter,
        )
    )
    test_client = TestClient(app)

    # 1st request -> Cache MISS, streams tokens + citations
    r1 = test_client.post("/chat/stream", json={"question": "What is FAISS?"})
    assert r1.status_code == 200
    assert '"cache_hit":false' in r1.text
    assert '"citations":["c_1"]' in r1.text

    # 2nd request -> Cache HIT
    r2 = test_client.post("/chat/stream", json={"question": "Explain FAISS"})
    assert r2.status_code == 200
    assert '"cache_hit":true' in r2.text
    assert '"model":"cache"' in r2.text

    # 3rd request -> Rate limited (max_requests=2)
    r3 = test_client.post("/chat/stream", json={"question": "One more"})
    assert r3.status_code == 429
    assert "Retry-After" in r3.headers