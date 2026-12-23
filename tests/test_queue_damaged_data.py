"""Missing or damaged queue data must not become fake measurements or break /metrics."""
import asyncio
import json
import sys
import time
from unittest.mock import AsyncMock, MagicMock, patch

sys.modules.setdefault("llama_cpp", MagicMock())

import pytest
from fastapi.testclient import TestClient

import api.main as main_module
from api.queue import RequestQueue


def make_queue(**client_values):
    q = RequestQueue()
    q._client = AsyncMock()
    for name, value in client_values.items():
        getattr(q._client, name).return_value = value
    return q


# ---- track_end ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("stored", [{}, {"start_ts": "not a number"}, {"start_ts": ""}, {"other": "1"}])
async def test_a_lost_start_time_is_unknown_not_zero_and_is_not_recorded(stored):
    q = make_queue(hgetall=stored)
    assert await q.track_end("abc") is None
    q._client.lpush.assert_not_awaited()
    q._client.ltrim.assert_not_awaited()
    q._client.decr.assert_awaited_once()                  # the slot is still released
    q._client.delete.assert_awaited_once_with("inference:req:abc")


@pytest.mark.asyncio
async def test_a_known_start_time_is_still_recorded():
    q = make_queue(hgetall={"start_ts": str(time.time() - 0.5)})
    latency = await q.track_end("abc")
    assert 450 <= latency < 2000
    sample = json.loads(q._client.lpush.call_args.args[1])
    assert sample["req_id"] == "abc" and sample["latency_ms"] == latency


def test_generate_reports_its_own_timing_when_the_start_time_was_lost():
    q = make_queue(get="0", hgetall={})
    q._client.hset.return_value = 1

    async def slow_submit(prompt, max_tokens, temperature):
        await asyncio.sleep(0.15)
        return "ok"

    with patch.object(main_module, "queue", q), \
         patch.object(main_module, "_prompts_over_context", AsyncMock(return_value={})), \
         patch.object(main_module.batcher, "submit", slow_submit), \
         patch.object(main_module.engine, "load", MagicMock()), \
         patch.object(main_module.queue, "connect", AsyncMock()), \
         patch.object(main_module.batcher, "start", MagicMock()), \
         patch.object(main_module.batcher, "stop", AsyncMock()):
        with TestClient(main_module.app) as c:
            resp = c.post("/generate", json={"prompts": ["hi"]})
    assert resp.status_code == 200
    assert resp.json()["latency_ms"] >= 140          # measured locally, not ~0
    q._client.lpush.assert_not_awaited()             # and no fake sample was stored


# ---- recent_latencies ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_damaged_latency_entries_are_skipped():
    good = lambda v: json.dumps({"req_id": "x", "latency_ms": v, "ts": 1.0})
    raw = [
        good(10.5), "{truncated", "", "null", "[1, 2]", json.dumps({"req_id": "no latency"}),
        json.dumps({"latency_ms": "slow"}), good(float("nan")), good(float("inf")), good(-4.0),
        good(20.0), json.dumps({"latency_ms": "7.5"}),
    ]
    q = make_queue(lrange=raw)
    assert await q.recent_latencies() == [10.5, 20.0, 7.5]


@pytest.mark.asyncio
async def test_valid_entries_keep_their_order():
    raw = [json.dumps({"latency_ms": v}) for v in (3.0, 1.0, 2.0)]
    assert await make_queue(lrange=raw).recent_latencies() == [3.0, 1.0, 2.0]


def test_metrics_endpoint_survives_a_damaged_entry():
    q = make_queue(get="2", lrange=[json.dumps({"latency_ms": 5.0}), "{broken", json.dumps({"latency_ms": 9.0})])
    with patch.object(main_module, "queue", q):
        resp = TestClient(main_module.app).get("/metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert body["recent_latencies_ms"] == [5.0, 9.0] and body["sample_size"] == 2
    assert body["queue_depth"] == 2


# ---- current_depth -----------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("stored,expected", [("7", 7), ("0", 0), ("-3", 0), (None, 0), ("", 0), ("abc", 0), ("2.5", 0)])
async def test_depth_is_never_negative_or_an_error(stored, expected):
    assert await make_queue(get=stored).current_depth() == expected
