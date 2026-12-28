"""A client can tell a completion that was cut off from one that finished."""
import asyncio
import json
import sys
from unittest.mock import AsyncMock, MagicMock, patch

sys.modules.setdefault("llama_cpp", MagicMock())

import pytest
from fastapi.testclient import TestClient

import api.main as main_module
from engine.serving.batcher import RequestBatcher
from engine.serving.model_loader import Completion, EngineConfig, InferenceEngine


@pytest.fixture
def client():
    with patch.object(main_module.engine, "load", MagicMock()), \
         patch.object(main_module.queue, "connect", AsyncMock()), \
         patch.object(main_module.batcher, "start", MagicMock()), \
         patch.object(main_module.batcher, "stop", AsyncMock()), \
         patch.object(main_module, "_prompts_over_context", AsyncMock(return_value={})), \
         patch.object(main_module.queue, "current_depth", AsyncMock(return_value=0)), \
         patch.object(main_module.queue, "track_start", AsyncMock(return_value="r")), \
         patch.object(main_module.queue, "track_end", AsyncMock(return_value=1.0)):
        with TestClient(main_module.app) as c:
            yield c


def test_engine_keeps_llama_cpps_finish_reason():
    engine = InferenceEngine(config=EngineConfig())
    fake_llm = MagicMock()
    fake_llm.side_effect = [
        {"choices": [{"text": "cut off mid", "finish_reason": "length"}]},
        {"choices": [{"text": "a whole answer.", "finish_reason": "stop"}]},
        {"choices": [{"text": "no reason given"}]},
    ]
    engine._llm = fake_llm

    results = engine.generate(prompts=["a", "b", "c"])

    assert results == ["cut off mid", "a whole answer.", "no reason given"]
    assert [r.finish_reason for r in results] == ["length", "stop", None]


def test_a_completion_is_still_plain_text():
    c = Completion("hello", "stop")
    assert isinstance(c, str) and c == "hello" and len(c) == 5
    assert json.dumps({"t": c}) == '{"t": "hello"}'


def test_generate_response_reports_one_reason_per_completion(client):
    submit = AsyncMock(side_effect=[Completion("cut", "length"), Completion("done", "stop")])
    with patch.object(main_module.batcher, "submit", submit):
        body = client.post("/generate", json={"prompts": ["p1", "p2"]}).json()
    assert body["completions"] == ["cut", "done"]
    assert body["finish_reasons"] == ["length", "stop"]


def test_a_plain_string_from_the_backend_is_an_unknown_reason_not_an_error(client):
    with patch.object(main_module.batcher, "submit", AsyncMock(return_value="plain")):
        body = client.post("/generate", json={"prompts": ["p"]}).json()
    assert body["completions"] == ["plain"]
    assert body["finish_reasons"] == [None]


def test_the_reason_survives_the_batcher():
    class FakeEngine:
        def generate(self, prompts, max_tokens, temperature):
            return [Completion(f"out:{p}", "length" if p == "long" else "stop") for p in prompts]

    async def run():
        batcher = RequestBatcher(FakeEngine(), max_batch_size=4, max_wait_ms=5)
        batcher.start()
        try:
            return await asyncio.gather(batcher.submit("long"), batcher.submit("short"))
        finally:
            await batcher.stop()

    long_out, short_out = asyncio.run(run())
    assert (long_out, long_out.finish_reason) == ("out:long", "length")
    assert (short_out, short_out.finish_reason) == ("out:short", "stop")
