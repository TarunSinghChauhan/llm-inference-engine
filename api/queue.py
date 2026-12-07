"""
queue.py
Lightweight Redis-backed queue so we can observe queue depth / wait time
under load — this is what feeds the p50/p99 dashboard later.
"""

import os
import time
import json
import uuid
import redis.asyncio as redis

DEFAULT_REDIS_URL = "redis://localhost:6379/0"
REDIS_URL = DEFAULT_REDIS_URL  # kept for existing imports
QUEUE_KEY = "inference:queue_depth"


class RequestQueue:
    def __init__(self, redis_url: str | None = None):
        # The REDIS_URL environment variable wins over the localhost default. Inside
        # docker-compose Redis is the host "redis", so a hard-coded localhost URL meant
        # every /generate failed there as soon as it touched the queue.
        self._redis_url = redis_url or os.getenv("REDIS_URL", DEFAULT_REDIS_URL)
        self._client: redis.Redis | None = None

    async def connect(self):
        self._client = redis.from_url(self._redis_url, decode_responses=True)

    async def track_start(self) -> str:
        """Call when a request enters the handler. Returns a request id
        used to compute wait/serve time later."""
        req_id = str(uuid.uuid4())
        await self._client.incr(QUEUE_KEY)
        try:
            await self._client.hset(f"inference:req:{req_id}", mapping={
                "start_ts": time.time(),
            })
        except Exception:
            # The caller treats a failed start as "not tracked" and will never call track_end or
            # track_abort, so give the slot back here or the depth counter leaks one.
            try:
                await self._client.decr(QUEUE_KEY)
            except Exception:
                pass
            raise
        return req_id

    async def track_end(self, req_id: str) -> float:
        """Call when generation completes. Returns total latency in ms
        and logs it to a rolling list Redis stores for the dashboard."""
        await self._client.decr(QUEUE_KEY)
        data = await self._client.hgetall(f"inference:req:{req_id}")
        start_ts = float(data.get("start_ts", time.time()))
        latency_ms = (time.time() - start_ts) * 1000

        await self._client.lpush("inference:latencies", json.dumps({
            "req_id": req_id,
            "latency_ms": latency_ms,
            "ts": time.time(),
        }))
        await self._client.ltrim("inference:latencies", 0, 9999)  # keep last 10k
        await self._client.delete(f"inference:req:{req_id}")
        return latency_ms

    async def track_abort(self, req_id: str) -> None:
        """Release a request that failed or was cancelled before track_end.

        Without this the depth counter stays incremented forever, so the queue-depth
        metric drifts upward with every failed request.
        """
        await self._client.decr(QUEUE_KEY)
        await self._client.delete(f"inference:req:{req_id}")

    async def current_depth(self) -> int:
        depth = await self._client.get(QUEUE_KEY)
        return int(depth) if depth else 0

    async def recent_latencies(self, n: int = 500) -> list[float]:
        raw = await self._client.lrange("inference:latencies", 0, n - 1)
        return [json.loads(r)["latency_ms"] for r in raw]


queue = RequestQueue()
