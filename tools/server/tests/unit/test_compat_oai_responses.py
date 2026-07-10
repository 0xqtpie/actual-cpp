import pytest
from openai import OpenAI
from utils import *

server: ServerProcess

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()

def test_responses_with_openai_library():
    global server
    server.start()
    client = OpenAI(api_key="dummy", base_url=f"http://{server.server_host}:{server.server_port}/v1")
    res = client.responses.create(
        model="gpt-4.1",
        input=[
            {"role": "system", "content": "Book"},
            {"role": "user", "content": "What is the best book"},
        ],
        max_output_tokens=8,
        temperature=0.8,
    )
    assert res.id.startswith("resp_")
    assert res.output[0].id is not None
    assert res.output[0].id.startswith("msg_")
    assert match_regex("(Suddenly)+", res.output_text)

def test_responses_stream_with_openai_library():
    global server
    server.start()
    client = OpenAI(api_key="dummy", base_url=f"http://{server.server_host}:{server.server_port}/v1")
    stream = client.responses.create(
        model="gpt-4.1",
        input=[
            {"role": "system", "content": "Book"},
            {"role": "user", "content": "What is the best book"},
        ],
        max_output_tokens=8,
        temperature=0.8,
        stream=True,
    )

    gathered_text = ''
    resp_id = ''
    msg_id = ''
    for r in stream:
        if r.type == "response.created":
            assert r.response.id.startswith("resp_")
            resp_id = r.response.id
        if r.type == "response.in_progress":
            assert r.response.id == resp_id
        if r.type == "response.output_item.added":
            assert r.item.id is not None
            assert r.item.id.startswith("msg_")
            msg_id = r.item.id
        if (r.type == "response.content_part.added" or
            r.type == "response.output_text.delta" or
            r.type == "response.output_text.done" or
            r.type == "response.content_part.done"):
            assert r.item_id == msg_id
        if r.type == "response.output_item.done":
            assert r.item.id == msg_id

        if r.type == "response.output_text.delta":
            gathered_text += r.delta
        if r.type == "response.completed":
            assert r.response.id.startswith("resp_")
            assert r.response.output[0].id is not None
            assert r.response.output[0].id.startswith("msg_")
            assert gathered_text == r.response.output_text
            assert match_regex("(Suddenly)+", r.response.output_text)

# raw base64 of an MP4 ftyp box header — stands in for video bytes; the test
# model is text-only so the request must fail at the modality gate, not at the
# Responses conversion whitelist (which previously rejected input_video with 400)
FAKE_VIDEO_B64 = "AAAAIGZ0eXBpc29tAAAAAGlzb21pc28yYXZjMW1wNDE="

def test_responses_input_video_passes_conversion_fails_modality_gate():
    """input_video must survive the Responses->chat conversion; on a text-only
    model it fails at the media gate with a video-specific error, proving the
    part reached the parser instead of dying at the type whitelist."""
    global server
    server.start()
    res = server.make_request("POST", "/v1/responses", data={
        "model": "gpt-4.1",
        "max_output_tokens": 8,
        "input": [
            {"role": "user", "content": [
                {"type": "input_text", "text": "Describe this video."},
                {"type": "input_video", "input_video": {"data": FAKE_VIDEO_B64, "format": "mp4"}},
            ]},
        ],
    })
    body = str(res.body)
    assert "must be one of" not in body  # the old whitelist rejection
    # two valid gates can reject this depending on the surface under test:
    # the engine parser ("video input is not supported - hint: ...") or the
    # daemon's request-side capability gate (code unsupported_feature,
    # "...does not report video support")
    assert "video" in body
    assert "not supported" in body or "unsupported" in body or "video support" in body

def test_responses_input_video_missing_payload_rejected():
    global server
    server.start()
    res = server.make_request("POST", "/v1/responses", data={
        "model": "gpt-4.1",
        "max_output_tokens": 8,
        "input": [
            {"role": "user", "content": [
                {"type": "input_video", "data": FAKE_VIDEO_B64},
            ]},
        ],
    })
    assert "'input_video' (object) is required" in str(res.body)

def test_responses_input_video_without_data_or_url_rejected():
    global server
    server.start()
    res = server.make_request("POST", "/v1/responses", data={
        "model": "gpt-4.1",
        "max_output_tokens": 8,
        "input": [
            {"role": "user", "content": [
                {"type": "input_video", "input_video": {"format": "mp4"}},
            ]},
        ],
    })
    assert "'input_video' requires a string 'data' (raw base64) or 'url'" in str(res.body)

def test_responses_stream_with_llama_telemetry():
    global server
    server.n_ctx = 256
    server.n_batch = 32
    server.n_slots = 1
    server.start()

    saw_progress = False
    saw_delta_timings = False
    completed = None

    res = server.make_stream_request("POST", "/responses", data={
        "input": "This is a test" * 10,
        "max_output_tokens": 8,
        "temperature": 0.8,
        "stream": True,
        "timings_per_token": True,
        "return_progress": True,
    })

    for data in res:
        if "prompt_progress" in data:
            assert data["type"] == "response.in_progress"
            assert data["prompt_progress"]["total"] > 0
            assert data["prompt_progress"]["processed"] >= data["prompt_progress"]["cache"]
            saw_progress = True
        if "timings" in data:
            assert "prompt_per_second" in data["timings"]
            assert "predicted_per_second" in data["timings"]
            if data["type"] == "response.output_text.delta":
                saw_delta_timings = True
        if data["type"] == "response.completed":
            completed = data

    assert saw_progress
    assert saw_delta_timings
    assert completed is not None
    assert "usage" in completed["response"]
    assert "timings" in completed
