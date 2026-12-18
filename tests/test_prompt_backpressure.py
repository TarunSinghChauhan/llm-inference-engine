"""/generate refuses new work with a 503 once too many prompts are already queued or running."""
import asyncio
import sys
from unittest.mock import AsyncMock, MagicMock, patch

sys.modules.setdefault("llama_cpp", MagicMock())

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import api.main as main_module
from api.main import GenerateRequest


@pytest.fixture(autouse=True)
def _patched(monkeypatch):
    monkeypatch.setenv("MAX_PROMPTS_IN_FLIGHT", "40")   # lowest effective value is 32
    monkeypatch.setattr(main_module, "_prompts_in_flight", 0)
    with patch.object(main_module, "_prompts_over_context", AsyncMock(return_value={})), \
         patch.object(main_module.queue, "current_depth", AsyncMock(return_value=0)), \
         patch.object(main_module.queue, "track_start", AsyncMock(return_value="r")) as start, \
         patch.object(main_module.queue, "track_end", AsyncMock(return_value=1.0)), \
         patch.object(main_module.queue, "track_abort", AsyncMock()):
        yield start


def _req(n):
    return GenerateRequest(prompts=[f"p{i}" for i in range(n)])


class Gate:
    """A batcher.submit stand-in that keeps every prompt 'in generation' until released."""
    def __init__(self):
        self.event = asyncio.Event()
        self.started = 0

    async def __call__(self, prompt, max_tokens, temperature):
        self.started += 1
        await self.event.wait()
        return "ok"


async def _until(predicate):
    for _ in range(200):
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition never became true")


@pytest.mark.asyncio
async def test_a_request_over_the_limit_gets_503_without_taking_a_queue_slot(_patched):
    gate = Gate()
    with patch.object(main_module.batcher, "submit", gate):
        first = asyncio.create_task(main_module.generate(_req(32)))
        await _until(lambda: gate.started == 32)
        _patched.reset_mock()
        with pytest.raises(HTTPException) as exc:
            await main_module.generate(_req(9))          # 32 + 9 > 40
        assert exc.value.status_code == 503
        assert exc.value.headers["Retry-After"] == "5"
        assert "limit 40" in exc.value.detail
        _patched.assert_not_called()                      # no queue slot was taken
        assert gate.started == 32                         # nothing extra was submitted
        gate.event.set()
        assert len((await first).completions) == 32


@pytest.mark.asyncio
async def test_requests_that_fit_exactly_are_accepted():
    gate = Gate()
    with patch.object(main_module.batcher, "submit", gate):
        a = asyncio.create_task(main_module.generate(_req(32)))
        await _until(lambda: gate.started == 32)
        b = asyncio.create_task(main_module.generate(_req(8)))   # 32 + 8 == 40
        await _until(lambda: gate.started == 40)
        assert main_module._prompts_in_flight == 40
        gate.event.set()
        await asyncio.gather(a, b)
    assert main_module._prompts_in_flight == 0


@pytest.mark.asyncio
async def test_slots_are_released_when_a_request_finishes():
    with patch.object(main_module.batcher, "submit", AsyncMock(return_value="ok")):
        for _ in range(5):                                # 5 x 32 would exceed 40 if they leaked
            await main_module.generate(_req(32))
    assert main_module._prompts_in_flight == 0


@pytest.mark.asyncio
async def test_slots_are_released_when_generation_fails():
    with patch.object(main_module.batcher, "submit", AsyncMock(side_effect=RuntimeError("boom"))):
        for _ in range(3):
            with pytest.raises(RuntimeError):
                await main_module.generate(_req(32))
    assert main_module._prompts_in_flight == 0


@pytest.mark.asyncio
async def test_slots_are_released_when_the_client_disconnects():
    gate = Gate()
    with patch.object(main_module.batcher, "submit", gate):
        task = asyncio.create_task(main_module.generate(_req(32)))
        await _until(lambda: gate.started == 32)
        assert main_module._prompts_in_flight == 32
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert main_module._prompts_in_flight == 0


def test_the_limit_is_never_below_one_full_request(monkeypatch):
    monkeypatch.setenv("MAX_PROMPTS_IN_FLIGHT", "1")
    assert main_module._max_prompts_in_flight() == main_module.MAX_PROMPTS_PER_REQUEST
    monkeypatch.setenv("MAX_PROMPTS_IN_FLIGHT", "not a number")
    assert main_module._max_prompts_in_flight() == main_module.DEFAULT_MAX_PROMPTS_IN_FLIGHT
    monkeypatch.delenv("MAX_PROMPTS_IN_FLIGHT")
    assert main_module._max_prompts_in_flight() == main_module.DEFAULT_MAX_PROMPTS_IN_FLIGHT


def test_http_response_is_503_with_retry_after(monkeypatch):
    monkeypatch.setattr(main_module, "_prompts_in_flight", 40)
    with patch.object(main_module.engine, "load", MagicMock()), \
         patch.object(main_module.queue, "connect", AsyncMock()), \
         patch.object(main_module.batcher, "start", MagicMock()), \
         patch.object(main_module.batcher, "stop", AsyncMock()), \
         patch.object(main_module.batcher, "submit", AsyncMock(return_value="ok")) as submit:
        with TestClient(main_module.app) as c:
            resp = c.post("/generate", json={"prompts": ["hi"]})
    assert resp.status_code == 503
    assert resp.headers["retry-after"] == "5"
    submit.assert_not_called()


def test_prompt_cap_per_request_is_unchanged():
    with pytest.raises(Exception):
        GenerateRequest(prompts=["x"] * 33)
    assert len(GenerateRequest(prompts=["x"] * 32).prompts) == 32
