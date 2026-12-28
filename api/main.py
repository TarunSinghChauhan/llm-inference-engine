"""
main.py
FastAPI entrypoint. Loads the model once at startup, exposes /generate
and /metrics. No external API calls — everything runs on local weights.
"""

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager, suppress
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from engine.serving.model_loader import engine
from engine.serving.batcher import RequestBatcher
from api.queue import queue

# Micro-batching scheduler — see engine/serving/batcher.py module docstring
# for exactly what this does and does not give us on this CPU backend.
batcher = RequestBatcher(engine, max_batch_size=8, max_wait_ms=50)

logger = logging.getLogger(__name__)

# Only bounds the cost of tokenizing a request. The real limit is the context window, checked in
# tokens below; a prompt that fits n_ctx is a few characters per token, so this is far above it.
MAX_PROMPT_CHARS = max(65_536, engine.config.n_ctx * 16)

MAX_PROMPTS_PER_REQUEST = 32
DEFAULT_MAX_PROMPTS_IN_FLIGHT = 128

# Prompts accepted by /generate that have not finished yet (queued or being generated). The model
# runs one prompt at a time, so nothing bounded how long a burst of requests could queue behind it:
# every client waited until its own timeout and the batcher's queue and futures grew without limit.
# Only touched from the event loop with no await between the check and the update.
_prompts_in_flight = 0


def _max_prompts_in_flight() -> int:
    """MAX_PROMPTS_IN_FLIGHT (default 128). Never below one full request, or a request with the
    maximum number of prompts could never be accepted."""
    try:
        value = int(os.getenv("MAX_PROMPTS_IN_FLIGHT", DEFAULT_MAX_PROMPTS_IN_FLIGHT))
    except ValueError:
        value = DEFAULT_MAX_PROMPTS_IN_FLIGHT
    return max(MAX_PROMPTS_PER_REQUEST, value)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: load model + connect redis once
    engine.load()
    await queue.connect()
    batcher.start()
    yield
    # Shutdown
    await batcher.stop()


app = FastAPI(title="Local Inference Engine", lifespan=lifespan)


class GenerateRequest(BaseModel):
    prompts: list[Annotated[str, Field(max_length=MAX_PROMPT_CHARS)]] = Field(
        ..., min_length=1, max_length=MAX_PROMPTS_PER_REQUEST,
        description="One or more prompts — batched automatically",
    )
    max_tokens: int = Field(256, ge=1, le=4096)
    temperature: float = Field(0.7, ge=0.0, le=2.0)


class GenerateResponse(BaseModel):
    completions: list[str]
    latency_ms: float
    # None when the Redis queue tracker could not be reached for this request.
    queue_depth_at_request: int | None
    # One entry per completion: "stop" when the model finished on its own, "length" when the text
    # was cut off (max_tokens reached, or the context window filled up first), None if unknown.
    # Without it a truncated answer looked exactly like a complete one.
    finish_reasons: list[str | None]


async def _prompts_over_context(prompts: list[str]) -> dict[int, int]:
    """{index: token count} for prompts that alone fill the context window.

    llama.cpp raises "Requested tokens exceed context window" for those, which used to reach the
    client as a bare 500 after the request had already taken a queue slot. If the tokenizer is not
    usable the check is skipped and generation reports its own error as before.
    """
    n_ctx = engine.config.n_ctx
    try:
        counts = await asyncio.to_thread(lambda: [engine.count_tokens(p) for p in prompts])
    except Exception as exc:
        logger.warning("prompt length check skipped: %s: %s", type(exc).__name__, exc)
        return {}
    return {i: n for i, n in enumerate(counts) if n >= n_ctx}


async def _telemetry(call, what: str):
    """Await a queue-tracking call; None (and a warning) if Redis is unavailable.

    The queue only feeds the dashboard. A Redis error used to fail /generate with a 500 even
    when the model had already produced the completions (track_end runs after generation).
    """
    try:
        return await call
    except Exception as exc:
        logger.warning("queue tracking unavailable (%s): %s: %s", what, type(exc).__name__, exc)
        return None


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    too_long = await _prompts_over_context(req.prompts)
    if too_long:
        detail = ", ".join(f"prompt {i} has {n} tokens" for i, n in too_long.items())
        raise HTTPException(
            status_code=422,
            detail=f"{detail}; the context window is {engine.config.n_ctx} tokens, so a prompt must be shorter",
        )

    # Refuse early, before taking a queue slot, when the server already has as much work as the
    # limit allows: a quick 503 lets the client back off instead of waiting out a long queue.
    global _prompts_in_flight
    n_prompts = len(req.prompts)
    limit = _max_prompts_in_flight()
    if _prompts_in_flight + n_prompts > limit:
        raise HTTPException(
            status_code=503,
            detail=(f"Server is busy: {_prompts_in_flight} prompts are already queued or running "
                    f"(limit {limit}); retry shortly"),
            headers={"Retry-After": "5"},
        )
    _prompts_in_flight += n_prompts
    try:
        return await _serve(req)
    finally:
        # Also runs when generation fails or the client disconnects (cancellation).
        _prompts_in_flight -= n_prompts


async def _serve(req: GenerateRequest) -> GenerateResponse:
    queue_depth = await _telemetry(queue.current_depth(), "depth")
    req_id = await _telemetry(queue.track_start(), "start")
    started = time.perf_counter()

    # Each prompt is submitted independently to the batcher — if other
    # requests are in flight at the same moment, they'll be grouped into
    # the same dispatch window (see batcher.py).
    submissions = [
        asyncio.ensure_future(batcher.submit(p, max_tokens=req.max_tokens, temperature=req.temperature))
        for p in req.prompts
    ]
    try:
        completions = await asyncio.gather(*submissions)
    except BaseException:
        # gather() re-raises the first failure but leaves the other prompts running; their
        # results go nowhere, so cancel them (the batcher then skips any not yet started).
        for task in submissions:
            task.cancel()
        with suppress(BaseException):
            await asyncio.gather(*submissions, return_exceptions=True)
        # Generation failed or the client went away (cancellation): give the slot back,
        # otherwise the queue-depth counter leaks one per failed request.
        if req_id is not None:
            with suppress(Exception):
                await queue.track_abort(req_id)
        raise
    completions = list(completions)

    # Prefer the tracker's figure; if it is unavailable, report the time measured here rather
    # than failing a request that has already been served.
    latency_ms = await _telemetry(queue.track_end(req_id), "end") if req_id is not None else None
    if latency_ms is None:
        latency_ms = (time.perf_counter() - started) * 1000

    return GenerateResponse(
        completions=completions,
        finish_reasons=[getattr(c, "finish_reason", None) for c in completions],
        latency_ms=latency_ms,
        queue_depth_at_request=queue_depth,
    )


@app.get("/metrics")
async def metrics():
    """Feeds the dashboard — raw recent latencies for p50/p95/p99 calc."""
    latencies = await queue.recent_latencies()
    depth = await queue.current_depth()
    return {
        "queue_depth": depth,
        "sample_size": len(latencies),
        "recent_latencies_ms": latencies,
    }


@app.get("/health")
async def health():
    return {"status": "ok", "model": engine.config.model_name}