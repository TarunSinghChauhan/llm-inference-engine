"""Prompts that cannot fit the context window get a 422 before they take a queue slot."""
import sys
from unittest.mock import AsyncMock, MagicMock, patch

sys.modules.setdefault("llama_cpp", MagicMock())

import pytest
from fastapi.testclient import TestClient

import api.main as main_module
from engine.serving.model_loader import InferenceEngine

N_CTX = main_module.engine.config.n_ctx


@pytest.fixture
def client():
    with patch.object(main_module.engine, "load", MagicMock()), \
         patch.object(main_module.queue, "connect", AsyncMock()), \
         patch.object(main_module.batcher, "start", MagicMock()), \
         patch.object(main_module.batcher, "stop", AsyncMock()):
        with TestClient(main_module.app) as c:
            yield c


def queue_patches():
    return (
        patch.object(main_module.queue, "current_depth", AsyncMock(return_value=0)),
        patch.object(main_module.queue, "track_start", AsyncMock(return_value="req-1")),
        patch.object(main_module.queue, "track_end", AsyncMock(return_value=1.0)),
        patch.object(main_module.queue, "track_abort", AsyncMock()),
    )


def token_counter(table):
    """count_tokens stub: the number of tokens is looked up by prompt text (default 5)."""
    return patch.object(main_module.engine, "count_tokens", side_effect=lambda text: table.get(text, 5))


# ── the guard ───────────────────────────────────────────────────────────────────

def test_a_prompt_longer_than_the_context_is_a_422_and_never_reaches_the_queue(client):
    p1, p2, p3, p4 = queue_patches()
    with p1, p2 as track_start, p3, p4, token_counter({"huge": N_CTX + 10}), \
         patch.object(main_module.batcher, "submit", AsyncMock(return_value="x")) as submit:
        resp = client.post("/generate", json={"prompts": ["huge"]})
    assert resp.status_code == 422
    assert f"prompt 0 has {N_CTX + 10} tokens" in resp.json()["detail"]
    assert str(N_CTX) in resp.json()["detail"]
    track_start.assert_not_awaited()
    submit.assert_not_awaited()


def test_a_prompt_of_exactly_n_ctx_tokens_is_refused_because_llama_cpp_refuses_it(client):
    p1, p2, p3, p4 = queue_patches()
    with p1, p2, p3, p4, token_counter({"edge": N_CTX}):
        assert client.post("/generate", json={"prompts": ["edge"]}).status_code == 422


def test_one_token_under_the_limit_is_accepted(client):
    p1, p2, p3, p4 = queue_patches()
    with p1, p2, p3, p4, token_counter({"ok": N_CTX - 1}), \
         patch.object(main_module.batcher, "submit", AsyncMock(return_value="done")):
        resp = client.post("/generate", json={"prompts": ["ok"]})
    assert resp.status_code == 200 and resp.json()["completions"] == ["done"]


def test_every_oversized_prompt_is_named_and_good_neighbours_are_not(client):
    p1, p2, p3, p4 = queue_patches()
    table = {"a": N_CTX + 1, "b": 10, "c": N_CTX + 99}
    with p1, p2, p3, p4, token_counter(table):
        resp = client.post("/generate", json={"prompts": ["a", "b", "c"]})
    detail = resp.json()["detail"]
    assert resp.status_code == 422
    assert "prompt 0 has" in detail and "prompt 2 has" in detail and "prompt 1" not in detail


def test_normal_requests_are_unchanged(client):
    p1, p2, p3, p4 = queue_patches()
    with p1, p2, p3, p4, token_counter({}), \
         patch.object(main_module.batcher, "submit", AsyncMock(return_value="hello")):
        resp = client.post("/generate", json={"prompts": ["hi", "there"], "max_tokens": 8})
    assert resp.status_code == 200
    assert resp.json()["completions"] == ["hello", "hello"]


def test_if_the_tokenizer_is_unavailable_the_check_is_skipped_not_fatal(client):
    p1, p2, p3, p4 = queue_patches()
    with p1, p2, p3, p4, \
         patch.object(main_module.engine, "count_tokens", side_effect=RuntimeError("Engine not loaded")), \
         patch.object(main_module.batcher, "submit", AsyncMock(return_value="done")):
        resp = client.post("/generate", json={"prompts": ["hi"]})
    assert resp.status_code == 200


# ── the cheap character bound ────────────────────────────────────────────────────

def test_absurdly_long_text_is_rejected_by_validation_before_tokenizing(client):
    with patch.object(main_module.engine, "count_tokens") as count:
        resp = client.post("/generate", json={"prompts": ["x" * (main_module.MAX_PROMPT_CHARS + 1)]})
    assert resp.status_code == 422
    count.assert_not_called()


def test_the_character_bound_is_far_above_what_fits_the_context():
    assert main_module.MAX_PROMPT_CHARS >= N_CTX * 16


# ── InferenceEngine.count_tokens ─────────────────────────────────────────────────

def test_count_tokens_uses_the_model_tokenizer_with_bos():
    eng = InferenceEngine()
    eng._llm = MagicMock()
    eng._llm.tokenize.return_value = [1, 2, 3, 4]
    assert eng.count_tokens("héllo") == 4
    eng._llm.tokenize.assert_called_once_with("héllo".encode("utf-8"), add_bos=True)


def test_count_tokens_before_the_model_is_loaded_raises():
    with pytest.raises(RuntimeError, match="not loaded"):
        InferenceEngine().count_tokens("hi")
