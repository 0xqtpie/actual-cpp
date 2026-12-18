"""Chat contracts against an approved model: a public Gemma 4 E2B GGUF by default, or OAICOMPAT_MODEL_PATH."""

import os
from pathlib import Path

import pytest

from utils import ServerProcess

DEFAULT_MODEL_HF_REPO = "ggml-org/gemma-4-E2B-it-GGUF:Q4_0"


@pytest.fixture(scope="module", autouse=True)
def do_something():
    """Override the shared preset prefetch; this module selects one model explicitly."""
    yield


@pytest.fixture
def chat_server():
    server = ServerProcess()
    if not server.external_server:
        configured = os.environ.get("OAICOMPAT_MODEL_PATH")
        if configured:
            path = Path(configured)
            name = path.name.lower()
            approved = ("gemma" in name and "4" in name and "e2b" in name) or (
                "qwen3.8" in name and "27b" in name
            )
            if not path.is_file() or not approved:
                pytest.fail("The chat fixture requires Gemma4 E2B or Qwen3.8 27B.")
            server.model_file = str(path)
        else:
            # downloaded once into LLAMA_CACHE (2.8 GB)
            server.model_hf_repo = DEFAULT_MODEL_HF_REPO
        server.model_alias = "approved-fixture"
        server.jinja = True  # the chat templates of both models need it
        server.n_ctx = 4096
    server.start(timeout_seconds=600)
    models = server.make_request("GET", "/v1/models")
    assert models.status_code == 200
    assert models.body["data"], "The approved daemon must expose its loaded model."
    yield server, models.body["data"][0]["id"]
    server.stop()


def request_body(model):
    return {
        "model": model,
        "messages": [{"role": "user", "content": "What is two plus three?"}],
        "max_tokens": 32,
        "temperature": 0.0,
        "seed": 42,
    }


def complete(server, body):
    response = server.make_request("POST", "/v1/chat/completions", data=body)
    assert response.status_code == 200
    assert len(response.body["choices"]) == 1
    choice = response.body["choices"][0]
    assert choice["message"]["role"] == "assistant"
    assert choice["finish_reason"] in {"stop", "length"}
    text = choice["message"].get("content") or choice["message"].get("reasoning_content")
    assert isinstance(text, str) and text
    usage = response.body["usage"]
    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] > 0
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    return choice


def test_chat_response_contract(chat_server):
    server, model = chat_server
    complete(server, request_body(model))


def test_chat_stream_matches_fresh_response(chat_server):
    server, model = chat_server
    body = request_body(model)
    expected = complete(server, body)
    pieces = {"content": [], "reasoning_content": []}
    finish_reason = None
    for event in server.make_stream_request(
        "POST", "/v1/chat/completions", data={**body, "stream": True}
    ):
        for choice in event.get("choices", []):
            assert choice["index"] == 0
            delta = choice.get("delta", {})
            for key in pieces:
                if delta.get(key) is not None:
                    pieces[key].append(delta[key])
            if choice.get("finish_reason") is not None:
                finish_reason = choice["finish_reason"]
    assert finish_reason == expected["finish_reason"]
    for key, parts in pieces.items():
        assert "".join(parts) == (expected["message"].get(key) or "")
