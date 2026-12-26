import fnmatch
from app.cache.redis_cache import RedisRateLimiter, RedisSemanticCache
from app.schemas.production import CachedAnswer, MetadataFilter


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


def test_semantic_cache_hit_miss_and_tenant_isolation():
    fake = FakeRedis()
    cache = RedisSemanticCache(client=fake, similarity_threshold=0.92, ttl_seconds=300)

    hash_a = MetadataFilter(tenant_id="team_a").to_filter_hash()
    hash_b = MetadataFilter(tenant_id="team_b").to_filter_hash()

    entry = CachedAnswer(
        question="How does FAISS work?",
        embedding=[1.0, 0.0, 0.0],
        answer="FAISS performs fast vector similarity search.",
        citations=["c_1"],
        filter_hash=hash_a,
    )
    assert cache.set(entry) is True

    # Near-identical vector + same tenant -> HIT
    hit = cache.get([0.99, 0.1, 0.0], filter_hash=hash_a)
    assert hit is not None
    cached_ans, score = hit
    assert cached_ans.answer == entry.answer
    assert score >= 0.92

    # Unrelated vector + same tenant -> MISS
    assert cache.get([0.0, 1.0, 0.0], filter_hash=hash_a) is None

    # Identical vector + DIFFERENT tenant -> MUST MISS (no cross-tenant leak!)
    assert cache.get([1.0, 0.0, 0.0], filter_hash=hash_b) is None


def test_rate_limiter_enforces_limit_and_returns_retry_after():
    fake = FakeRedis()
    limiter = RedisRateLimiter(client=fake, max_requests=2, window_seconds=60)

    assert limiter.is_allowed("127.0.0.1") == (True, 0)
    assert limiter.is_allowed("127.0.0.1") == (True, 0)

    allowed, retry_after = limiter.is_allowed("127.0.0.1")
    assert allowed is False
    assert retry_after == 60


def test_cache_and_rate_limiter_fail_open_without_redis():
    cache = RedisSemanticCache(client=None)
    limiter = RedisRateLimiter(client=None)

    assert cache.get([1.0, 0.0], "abc") is None
    assert limiter.is_allowed("127.0.0.1") == (True, 0)