"""Work nobody is waiting for must not be run on the model."""
import asyncio
import sys
import threading
from unittest.mock import AsyncMock, MagicMock, patch

sys.modules.setdefault("llama_cpp", MagicMock())

import pytest
from fastapi.testclient import TestClient

import api.main as main_module
from engine.serving.batcher import RequestBatcher


class RecordingEngine:
    def __init__(self, gate=None):
        self.calls = []
        self.gate = gate

    def generate(self, prompts, max_tokens, temperature):
        self.calls.append((list(prompts), max_tokens))
        if self.gate is not None:
            self.gate.wait(5)
        return [f"ok:{p}" for p in prompts]


@pytest.mark.asyncio
async def test_a_request_cancelled_before_dispatch_is_not_generated():
    engine = RecordingEngine()
    b = RequestBatcher(engine, max_batch_size=8, max_wait_ms=150)
    b.start()
    try:
        gone = asyncio.create_task(b.submit("nobody is waiting"))
        kept = asyncio.create_task(b.submit("still wanted"))
        await asyncio.sleep(0.02)   # both queued, window not yet elapsed
        gone.cancel()
        assert await asyncio.wait_for(kept, 5) == "ok:still wanted"
    finally:
        await b.stop()
    assert [p for prompts, _ in engine.calls for p in prompts] == ["still wanted"]


@pytest.mark.asyncio
async def test_a_batch_whose_requests_were_all_cancelled_makes_no_engine_call():
    engine = RecordingEngine()
    b = RequestBatcher(engine, max_batch_size=8, max_wait_ms=100)
    b.start()
    try:
        t = asyncio.create_task(b.submit("gone"))
        await asyncio.sleep(0.02)
        t.cancel()
        await asyncio.sleep(0.25)
    finally:
        await b.stop()
    assert engine.calls == []


@pytest.mark.asyncio
async def test_a_request_cancelled_while_an_earlier_group_runs_is_skipped():
    gate = threading.Event()
    engine = RecordingEngine(gate)
    b = RequestBatcher(engine, max_batch_size=8, max_wait_ms=20)
    b.start()
    try:
        first = asyncio.create_task(b.submit("first", max_tokens=10))
        second = asyncio.create_task(b.submit("second", max_tokens=20))   # different group
        for _ in range(100):
            await asyncio.sleep(0.01)
            if engine.calls:
                break
        assert engine.calls and engine.calls[0][0] == ["first"]   # group 1 is running, held at the gate
        second.cancel()
        gate.set()
        assert await asyncio.wait_for(first, 5) == "ok:first"
        await asyncio.sleep(0.1)
    finally:
        gate.set()
        await b.stop()
    assert [p for prompts, _ in engine.calls for p in prompts] == ["first"]


@pytest.fixture
def client():
    with patch.object(main_module.engine, "load", MagicMock()), \
         patch.object(main_module.queue, "connect", AsyncMock()), \
         patch.object(main_module.batcher, "start", MagicMock()), \
         patch.object(main_module.batcher, "stop", AsyncMock()), \
         patch.object(main_module, "_prompts_over_context", AsyncMock(return_value={})), \
         patch.object(main_module.queue, "current_depth", AsyncMock(return_value=0)), \
         patch.object(main_module.queue, "track_start", AsyncMock(return_value="r")), \
         patch.object(main_module.queue, "track_abort", AsyncMock()), \
         patch.object(main_module.queue, "track_end", AsyncMock(return_value=1.0)):
        with TestClient(main_module.app, raise_server_exceptions=False) as c:
            yield c


def test_when_one_prompt_fails_the_others_are_cancelled(client):
    cancelled = threading.Event()

    async def submit(prompt, max_tokens, temperature):
        if prompt == "bad":
            raise ValueError("boom")
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "never"

    with patch.object(main_module.batcher, "submit", side_effect=submit):
        resp = client.post("/generate", json={"prompts": ["bad", "slow one", "slow two"]})
    assert resp.status_code == 500
    assert cancelled.wait(2), "the other prompts were left running after the request failed"


def test_success_still_returns_every_completion_in_order(client):
    async def submit(prompt, max_tokens, temperature):
        return prompt.upper()

    with patch.object(main_module.batcher, "submit", side_effect=submit):
        resp = client.post("/generate", json={"prompts": ["a", "b", "c"]})
    assert resp.status_code == 200
    assert resp.json()["completions"] == ["A", "B", "C"]
