import math
import time
import uuid
from typing import Any, Optional, Sequence, Tuple

from app.schemas.production import CachedAnswer


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _create_redis_client(redis_url: Optional[str]) -> Optional[Any]:
    if not redis_url:
        return None
    try:
        import redis

        return redis.Redis.from_url(redis_url, decode_responses=True)
    except Exception:
        return None


class RedisSemanticCache:
    def __init__(
        self,
        redis_url: Optional[str] = None,
        client: Optional[Any] = None,
        similarity_threshold: float = 0.92,
        ttl_seconds: int = 3600,
    ) -> None:
        self.client = client if client is not None else _create_redis_client(redis_url)
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds

    def get(
        self,
        query_embedding: Sequence[float],
        filter_hash: str,
    ) -> Optional[Tuple[CachedAnswer, float]]:
        if self.client is None:
            return None

        pattern = f"semcache:{filter_hash}:*"
        best_match: Optional[CachedAnswer] = None
        best_score: float = -1.0

        try:
            for key in self.client.scan_iter(match=pattern):
                raw = self.client.get(key)
                if not raw:
                    continue
                entry = CachedAnswer.model_validate_json(raw)
                score = cosine_similarity(query_embedding, entry.embedding)
                if score > best_score:
                    best_score = score
                    best_match = entry
        except Exception:
            return None

        if best_match is not None and best_score >= self.similarity_threshold:
            return best_match, round(best_score, 4)
        return None

    def set(self, entry: CachedAnswer) -> bool:
        if self.client is None:
            return False

        key = f"semcache:{entry.filter_hash}:{uuid.uuid4().hex[:12]}"
        try:
            self.client.setex(
                name=key,
                time=self.ttl_seconds,
                value=entry.model_dump_json(),
            )
            return True
        except Exception:
            return False


class RedisRateLimiter:
    def __init__(
        self,
        redis_url: Optional[str] = None,
        client: Optional[Any] = None,
        max_requests: int = 20,
        window_seconds: int = 60,
    ) -> None:
        self.client = client if client is not None else _create_redis_client(redis_url)
        self.max_requests = max_requests
        self.window_seconds = window_seconds

    def is_allowed(self, client_key: str) -> Tuple[bool, int]:
        if self.client is None:
            return True, 0

        window_bucket = int(time.time() // self.window_seconds)
        key = f"rl:{client_key}:{window_bucket}"

        try:
            current_count = int(self.client.incr(key))
            if current_count == 1:
                self.client.expire(key, self.window_seconds)

            if current_count > self.max_requests:
                ttl = int(self.client.ttl(key))
                retry_after = ttl if ttl > 0 else self.window_seconds
                return False, retry_after

            return True, 0
        except Exception:
            return True, 0