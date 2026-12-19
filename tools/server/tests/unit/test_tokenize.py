import pytest
from utils import *

pytestmark = pytest.mark.reuse_server

server = ServerPreset.tinytext()


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinytext()


def test_tokenize_detokenize():
    global server
    server.start()
    # tokenize
    content = "What is the capital of France ?"
    res_tok = server.make_request("POST", "/tokenize", data={
        "content": content
    })
    assert res_tok.status_code == 200
    assert len(res_tok.body["tokens"]) > 5
    # detokenize
    res_detok = server.make_request("POST", "/detokenize", data={
        "tokens": res_tok.body["tokens"],
    })
    assert res_detok.status_code == 200
    assert res_detok.body["content"].strip() == content


def test_tokenize_with_bos():
    global server
    server.start()
    # tokenize
    content = "What is the capital of France ?"
    res_plain = server.make_request("POST", "/tokenize", data={
        "content": content,
    })
    assert res_plain.status_code == 200
    res_tok = server.make_request("POST", "/tokenize", data={
        "content": content,
        "add_special": True,
    })
    assert res_tok.status_code == 200
    # the BOS id depends on the model: with add_special there is one token more, in front
    assert res_tok.body["tokens"][1:] == res_plain.body["tokens"]
    assert res_tok.body["tokens"][0] not in res_plain.body["tokens"]


def test_tokenize_with_pieces():
    global server
    server.start()
    # tokenize
    content = "This is a test string with unicode 媽 and emoji 🤗"
    res_tok = server.make_request("POST", "/tokenize", data={
        "content": content,
        "with_pieces": True,
    })
    assert res_tok.status_code == 200
    for token in res_tok.body["tokens"]:
        assert "id" in token
        assert token["id"] > 0
        assert "piece" in token
        assert len(token["piece"]) > 0
