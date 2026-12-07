"""Redis trouble in the queue tracker must not fail (or lose) a request that can be served."""
import sys
from unittest.mock import AsyncMock, MagicMock, patch

sys.modules.setdefault("llama_cpp", MagicMock())

import pytest
from fastapi.testclient import TestClient

import api.main as main_module
from api.queue import RequestQueue


@pytest.fixture
def client():
    with patch.object(main_module.engine, "load", MagicMock()), \
         patch.object(main_module.queue, "connect", AsyncMock()), \
         patch.object(main_module.batcher, "start", MagicMock()), \
         patch.object(main_module.batcher, "stop", AsyncMock()), \
         patch.object(main_module, "_prompts_over_context", AsyncMock(return_value={})):
        with TestClient(main_module.app) as c:
            yield c


def _queue(depth=None, start=None, end=None):
    def mk(value):
        return AsyncMock(side_effect=value) if isinstance(value, BaseException) else AsyncMock(return_value=value)
    return (
        patch.object(main_module.queue, "current_depth", mk(depth if depth is not None else 2)),
        patch.object(main_module.queue, "track_start", mk(start if start is not None else "req-1")),
        patch.object(main_module.queue, "track_end", mk(end if end is not None else 9.5)),
        patch.object(main_module.queue, "track_abort", AsyncMock()),
    )


def _post(client):
    with patch.object(main_module.batcher, "submit", AsyncMock(return_value="done")):
        return client.post("/generate", json={"prompts": ["hi"]})


def test_normal_path_is_unchanged(client):
    a, b, c, d = _queue()
    with a, b, c, d:
        body = _post(client).json()
    assert body["latency_ms"] == 9.5 and body["queue_depth_at_request"] == 2


def test_redis_down_at_track_end_still_returns_the_completions(client):
    a, b, c, d = _queue(end=ConnectionError("redis gone"))
    with a, b, c, d:
        resp = _post(client)
    assert resp.status_code == 200
    body = resp.json()
    assert body["completions"] == ["done"]
    assert body["latency_ms"] >= 0


def test_redis_down_at_start_still_generates_and_reports_unknown_depth(client):
    a, b, c, d = _queue(depth=ConnectionError("redis gone"), start=ConnectionError("redis gone"))
    with a, b as start, c as end, d as abort:
        resp = _post(client)
    assert resp.status_code == 200
    body = resp.json()
    assert body["completions"] == ["done"]
    assert body["queue_depth_at_request"] is None
    end.assert_not_awaited()      # never tracked, so nothing to end
    abort.assert_not_awaited()


def test_an_untracked_request_that_fails_generation_does_not_abort_a_slot(client):
    a, b, c, d = _queue(start=ConnectionError("redis gone"))
    with a, b, c, d as abort, \
         patch.object(main_module.batcher, "submit", AsyncMock(side_effect=RuntimeError("engine down"))):
        with pytest.raises(RuntimeError, match="engine down"):
            client.post("/generate", json={"prompts": ["hi"]})
    abort.assert_not_awaited()


@pytest.mark.asyncio
async def test_track_start_releases_the_slot_when_storing_the_request_fails():
    q = RequestQueue()
    q._client = AsyncMock()
    q._client.hset.side_effect = ConnectionError("redis gone")
    with pytest.raises(ConnectionError):
        await q.track_start()
    q._client.incr.assert_awaited_once_with("inference:queue_depth")
    q._client.decr.assert_awaited_once_with("inference:queue_depth")
