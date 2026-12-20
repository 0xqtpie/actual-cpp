"""gguf_embed_tokenizer.py: adding a model's tokenizer.json to an existing GGUF, and --check.

Needs hf tokenizers and transformers (skipped without them). The loader is stood in for by a script, since these
tests have no llama.cpp build: what the real loader does with the keys is tests/toks-fixtures/embedded*.
"""

import hashlib
import json
import os
import stat
import struct
import subprocess
import sys

import numpy as np
import pytest

tokenizers = pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

import gguf  # noqa: E402
from gguf import hf_tokenizer_json  # noqa: E402
from gguf.scripts import gguf_embed_tokenizer as tool  # noqa: E402

SCRIPT = os.path.join(os.path.dirname(tool.__file__), "gguf_embed_tokenizer.py")
CORPUS = list(hf_tokenizer_json.CANARY_PROBES) + list(hf_tokenizer_json.GUARD_TEXTS) + [
    "the quick brown fox jumps over the lazy dog", "tokenizers split text into tokens"]


def make_model_dir(path, tokenizer_class="PreTrainedTokenizerFast"):
    """A tiny byte-level BPE model directory: tokenizer.json and a tokenizer_config.json transformers loads."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>"], show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(CORPUS, trainer)
    os.makedirs(path, exist_ok=True)
    tk.save(os.path.join(path, "tokenizer.json"))
    with open(os.path.join(path, "tokenizer_config.json"), "w") as f:
        json.dump({"tokenizer_class": tokenizer_class, "eos_token": "<|endoftext|>"}, f)
    return json.load(open(os.path.join(path, "tokenizer.json")))


def vocab_of(tokenizer):
    tokens = [""] * len(tokenizer["model"]["vocab"])
    for text, token_id in tokenizer["model"]["vocab"].items():
        tokens[token_id] = text
    types = [int(gguf.TokenType.NORMAL)] * len(tokens)
    for added in tokenizer["added_tokens"]:
        types[added["id"]] = int(gguf.TokenType.CONTROL)
    return tokens, types


def write_gguf(path, tokens, types, model="gpt2", tensors=True, alignment=None, extra=None):
    w = gguf.GGUFWriter(path, arch="test")
    if alignment:
        w.add_custom_alignment(alignment)
    w.add_tokenizer_model(model)
    w.add_tokenizer_pre("gpt-2")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_string("general.name", "tiny \u2581 model")
    w.add_array("test.floats", [0.5, 1.5, -2.0])
    for key, value in (extra or {}).items():
        w.add_uint16(key, value)
    if tensors:
        rng = np.random.default_rng(7)
        w.add_tensor("a.weight", rng.standard_normal((33, 7)).astype(np.float32))
        w.add_tensor("b.bias", rng.integers(-128, 127, 1001).astype(np.int8))
        w.add_tensor("c.weight", rng.standard_normal((5, 5, 3)).astype(np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def fake_loader(tmp_path, verdict):
    """A stand-in for llama-tokenize that prints what the fork's loader logs."""
    lines = {
        "embedded": "I init_toks_embedded: tokenizer backend = toks 0.0 (scalar, embedded tokenizer.json, byte-level bpe)",
        "refused": "W init_toks_embedded: embedded tokenizer.json not used (toks refused the embedded tokenizer.json: x)\n"
                   "I print_info: tokenizer backend     = native",
        "upstream": "[1, 2]",
    }[verdict]
    path = tmp_path / f"llama-tokenize-{verdict}"
    path.write_text("#!/bin/sh\ncat <<'EOF'\n" + lines + "\nEOF\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def run(*args):
    return subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True)


@pytest.fixture
def model(tmp_path):
    model_dir = str(tmp_path / "model")
    tokenizer = make_model_dir(model_dir)
    tokens, types = vocab_of(tokenizer)
    return {"dir": model_dir, "tokenizer": tokenizer, "tokens": tokens, "types": types}


@pytest.mark.parametrize("alignment", [None, 64, 4096])
def test_embed_keeps_every_other_byte(tmp_path, model, alignment):
    path = str(tmp_path / "m.gguf")
    write_gguf(path, model["tokens"], model["types"], alignment=alignment)
    before = gguf.GGUFReader(path)
    old_kv = {k: b"".join(bytes(p) for p in f.parts) for k, f in before.fields.items() if not k.startswith("GGUF.")}
    old_tensors = [(t.name, t.tensor_type, list(t.shape), bytes(t.data), t.data_offset % before.alignment)
                   for t in before.tensors]
    old_data = open(path, "rb").read()[before.data_offset:]
    del before

    r = run(path, "--model-dir", model["dir"], "--no-load-check", "--verify-data", "full")
    assert r.returncode == 0, r.stderr

    after = gguf.GGUFReader(path)
    assert after.alignment == (alignment or 32)
    assert after.data_offset % after.alignment == 0
    new_kv = {k: b"".join(bytes(p) for p in f.parts) for k, f in after.fields.items() if not k.startswith("GGUF.")}
    for key, raw in old_kv.items():
        assert new_kv[key] == raw, key
    assert list(new_kv)[:len(old_kv)] == list(old_kv)
    assert list(new_kv)[len(old_kv):] == list(tool.HF_KEYS)
    assert [(t.name, t.tensor_type, list(t.shape), bytes(t.data), t.data_offset % after.alignment)
            for t in after.tensors] == old_tensors
    assert open(path, "rb").read()[after.data_offset:] == old_data

    data = open(os.path.join(model["dir"], "tokenizer.json"), "rb").read()
    assert after.fields[gguf.Keys.Tokenizer.HF_JSON].contents().encode() == data
    texts, ids, _ = hf_tokenizer_json.record_canary(data)
    assert after.fields[gguf.Keys.Tokenizer.HF_CANARY_TEXTS].contents() == texts
    assert after.fields[gguf.Keys.Tokenizer.HF_CANARY_IDS].contents() == ids
    assert "tokenizer.json" in after.fields[gguf.Keys.Tokenizer.HF_CANARY_SOURCE].contents()
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".embed-tmp")]


def test_same_keys_as_the_converter_writes(tmp_path, model):
    path = str(tmp_path / "m.gguf")
    write_gguf(path, model["tokens"], model["types"], tensors=False)
    assert run(path, "--model-dir", model["dir"], "--no-load-check").returncode == 0
    chosen = hf_tokenizer_json.choose_embedding(model["dir"])
    ref = str(tmp_path / "ref.gguf")
    w = gguf.GGUFWriter(ref, arch="")
    w.kv_data[0].clear()
    hf_tokenizer_json.add_to_writer(w, chosen.data, chosen.texts, chosen.ids, chosen.source)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.close()
    with tool.Opened(ref) as a, tool.Opened(path) as b:
        want = a.map[a.layout.kv_start:a.layout.infos_start]
        assert b.map[b.layout.by_key[tool.HF_KEYS[0]].start:b.layout.infos_start] == want


def test_idempotent_and_force(tmp_path, model):
    path = str(tmp_path / "m.gguf")
    write_gguf(path, model["tokens"], model["types"])
    assert run(path, "--model-dir", model["dir"], "--no-load-check").returncode == 0
    once = sha(path)
    r = run(path, "--model-dir", model["dir"], "--no-load-check")
    assert r.returncode == 0 and "nothing to do" in r.stderr and sha(path) == once

    # other content under the keys: refused without --force, replaced with it
    other = str(tmp_path / "other.gguf")
    with tool.Opened(path) as g:
        data = g.get(gguf.Keys.Tokenizer.HF_JSON).encode()
        texts, ids = g.get(gguf.Keys.Tokenizer.HF_CANARY_TEXTS), g.get(gguf.Keys.Tokenizer.HF_CANARY_IDS)
        added = tool.encode_hf_keys(data, texts, ids, "somebody else")
        tmp, _ = tool.rewrite(g, other, added, tool.HF_KEYS, "full")
    tool.replace(tmp, other)
    stale = sha(other)
    r = run(other, "--model-dir", model["dir"], "--no-load-check")
    assert r.returncode == 1 and "--force" in r.stderr and sha(other) == stale
    assert run(other, "--model-dir", model["dir"], "--no-load-check", "--force").returncode == 0
    assert sha(other) == once


def test_refuses_without_a_loader_unless_told(tmp_path, model):
    path = str(tmp_path / "m.gguf")
    write_gguf(path, model["tokens"], model["types"])
    before = sha(path)
    env = {k: v for k, v in os.environ.items() if k != "LLAMA_TOKENIZE"}
    env["PATH"] = str(tmp_path)
    r = subprocess.run([sys.executable, SCRIPT, path, "--model-dir", model["dir"]], capture_output=True, text=True, env=env)
    assert r.returncode == 1 and "--no-load-check" in r.stderr and sha(path) == before


@pytest.mark.skipif(os.name == "nt", reason="the stand-in loader is a shell script")
def test_loader_decides(tmp_path, model):
    path = str(tmp_path / "m.gguf")
    write_gguf(path, model["tokens"], model["types"])
    before = sha(path)
    r = run(path, "--model-dir", model["dir"], "--llama-tokenize", fake_loader(tmp_path, "refused"))
    assert r.returncode == 1 and "toks refused the embedded tokenizer.json" in r.stderr and sha(path) == before
    r = run(path, "--model-dir", model["dir"], "--llama-tokenize", fake_loader(tmp_path, "upstream"))
    assert r.returncode == 1 and "does not report a tokenizer backend" in r.stderr and sha(path) == before
    r = run(path, "--model-dir", model["dir"], "--llama-tokenize", fake_loader(tmp_path, "embedded"))
    assert r.returncode == 0 and sha(path) != before

    r = run("--check", "--json", path, "--llama-tokenize", fake_loader(tmp_path, "embedded"))
    report = json.loads(r.stdout)[0]
    assert report["loader"]["embedded"] and report["embedded_route_refusal"] is None
    r = run("--check", "--json", path, "--llama-tokenize", fake_loader(tmp_path, "refused"))
    report = json.loads(r.stdout)[0]
    assert not report["loader"]["embedded"] and "toks refused" in report["reason"]


def test_refuses_a_vocab_the_file_does_not_describe(tmp_path, model):
    cases = {}
    renamed = list(model["tokens"])
    renamed[300] = "zzzz"
    cases["token 300 is"] = (renamed, model["types"], "gpt2")
    retyped = list(model["types"])
    retyped[300] = int(gguf.TokenType.CONTROL)
    cases["is not an added token"] = (model["tokens"], retyped, "gpt2")
    cases["beyond the GGUF's"] = (model["tokens"][:-1], model["types"][:-1], "gpt2")
    cases["does not serve that vocab type"] = (model["tokens"], model["types"], "rwkv")
    for reason, (tokens, types, kind) in cases.items():
        path = str(tmp_path / "bad.gguf")
        write_gguf(path, tokens, types, model=kind)
        before = sha(path)
        r = run(path, "--model-dir", model["dir"], "--no-load-check")
        assert r.returncode == 1 and reason in r.stderr, (reason, r.stderr)
        assert sha(path) == before
        assert not [f for f in os.listdir(tmp_path) if f.endswith(".embed-tmp")]


def test_refuses_when_transformers_disagrees_with_the_file(tmp_path, model):
    # a tokenizer.json whose file says one thing and whose loaded tokenizer another: here the file is edited after
    # the reference is fixed, by handing choose_embedding a reference that lower-cases
    path = str(tmp_path / "m.gguf")
    write_gguf(path, model["tokens"], model["types"])

    class Lowering:
        is_fast = False

        def __init__(self, inner):
            self.inner = inner

        def encode(self, text, add_special_tokens=False):
            return self.inner.encode(text.lower(), add_special_tokens=add_special_tokens)

    import transformers
    real = transformers.AutoTokenizer.from_pretrained
    transformers.AutoTokenizer.from_pretrained = lambda *a, **k: Lowering(real(*a, **k))
    try:
        with pytest.raises(hf_tokenizer_json.NotEmbedded, match="returns other ids"):
            hf_tokenizer_json.choose_embedding(model["dir"])
    finally:
        transformers.AutoTokenizer.from_pretrained = real
    assert hf_tokenizer_json.choose_embedding(model["dir"]).origin == "tokenizer.json"


def test_split_gguf_rewrites_only_its_first_part(tmp_path, model):
    first = str(tmp_path / "m-00001-of-00002.gguf")
    second = str(tmp_path / "m-00002-of-00002.gguf")
    write_gguf(first, model["tokens"], model["types"], extra={"split.no": 0, "split.count": 2, "split.tensors.count": 6})
    write_gguf(second, [], [], extra={"split.no": 1, "split.count": 2, "split.tensors.count": 6})
    untouched = sha(second)
    r = run(second, "--model-dir", model["dir"], "--no-load-check")
    assert r.returncode == 0, r.stderr
    assert "parts 2 to 2 are unchanged" in r.stderr and sha(second) == untouched
    with tool.Opened(first) as g:
        assert g.get("split.count") == 2 and gguf.Keys.Tokenizer.HF_JSON in g.layout.by_key
    report = json.loads(run("--check", "--json", second).stdout)[0]
    assert report["metadata_in"] == first and report["split_parts"] == 2 and report["embedded_tokenizer_json"]

    lone = str(tmp_path / "renamed.gguf")
    os.rename(second, lone)
    r = run(lone, "--model-dir", model["dir"], "--no-load-check")
    assert r.returncode == 1 and "does not say where part 1 is" in r.stderr


def test_check_reports_backend_and_reason(tmp_path, model):
    plain = str(tmp_path / "plain.gguf")
    write_gguf(plain, model["tokens"], model["types"])
    report = json.loads(run("--check", "--json", plain).stdout)[0]
    assert report["embedded_tokenizer_json"] is None and "no tokenizer.huggingface.json" in report["reason"]
    assert "rebuilt" in report["backend"]

    embedded = str(tmp_path / "embedded.gguf")
    assert run(plain, "--model-dir", model["dir"], "--no-load-check", "--out", embedded).returncode == 0
    assert json.loads(run("--check", "--json", plain).stdout)[0]["embedded_tokenizer_json"] is None
    report = json.loads(run("--check", "--json", embedded).stdout)[0]
    assert report["embedded_route_refusal"] is None and "embedded tokenizer.json" in report["backend"]
    assert report["canary"] == "hf tokenizers reproduces the recorded ids"

    # one recorded id changed: the canary no longer holds
    wrong = str(tmp_path / "wrong.gguf")
    with tool.Opened(embedded) as g:
        ids = g.get(gguf.Keys.Tokenizer.HF_CANARY_IDS)
        ids[1] ^= 1
        added = tool.encode_hf_keys(g.get(gguf.Keys.Tokenizer.HF_JSON).encode(), g.get(gguf.Keys.Tokenizer.HF_CANARY_TEXTS),
                                    ids, "edited")
        tmp, _ = tool.rewrite(g, wrong, added, tool.HF_KEYS, "full")
    tool.replace(tmp, wrong)
    report = json.loads(run("--check", "--json", wrong).stdout)[0]
    assert "recorded in the GGUF on probe 0" in report["embedded_route_refusal"]
    assert run("--check", str(tmp_path / "missing.gguf")).returncode == 1


def test_scanner_refuses_what_it_cannot_guarantee(tmp_path):
    big = tmp_path / "big-endian.gguf"
    big.write_bytes(b"GGUF" + struct.pack(">IQQ", 3, 0, 0))
    with pytest.raises(tool.Refused, match="big-endian"):
        tool.Opened(str(big))
    cut = tmp_path / "cut.gguf"
    cut.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 5) + b"\x08\0\0\0")
    with pytest.raises(tool.Refused, match="truncated"):
        tool.Opened(str(cut))
    other = tmp_path / "other.bin"
    other.write_bytes(b"\0" * 64)
    with pytest.raises(tool.Refused, match="not a GGUF"):
        tool.Opened(str(other))


def test_vocab_refusal_matches_the_loaders_rewrites(model):
    data = json.dumps(model["tokenizer"]).encode()
    tokens, types = list(model["tokens"]), list(model["types"])
    assert hf_tokenizer_json.vocab_refusal("gpt2", tokens, types, data) is None
    tokens[310] = "[PAD310]"  # converter filler stands for whatever the tokenizer has at the id
    assert hf_tokenizer_json.vocab_refusal("gpt2", tokens, types, data) is None
    assert "NUL byte" in str(hf_tokenizer_json.vocab_refusal("gpt2", tokens, types, data + b"\0"))
    twice = data.replace(b'"model":', b'"model":{},"model":', 1)
    assert "repeats" in str(hf_tokenizer_json.vocab_refusal("gpt2", tokens, types, twice))

    # WordPiece: the GGUF spells "##ing" as "ing" and "the" as "\u2581the"
    wp = {"added_tokens": [{"id": 0, "content": "[UNK]", "special": True}],
          "model": {"type": "WordPiece", "vocab": {"[UNK]": 0, "the": 1, "##ing": 2}}}
    wp_data = json.dumps(wp).encode()
    assert hf_tokenizer_json.vocab_refusal("bert", ["[UNK]", "\u2581the", "ing"], [3, 1, 1], wp_data) is None
    assert "token 2 is" in str(hf_tokenizer_json.vocab_refusal("bert", ["[UNK]", "\u2581the", "\u2581ing"], [3, 1, 1], wp_data))
    assert "token 1 is" in str(hf_tokenizer_json.vocab_refusal("gpt2", ["[UNK]", "\u2581the", "ing"], [3, 1, 1], wp_data))

    # sentencepiece: a byte token may be spelled as the byte itself in the file (Gemma's tab)
    sp = {"added_tokens": [{"id": 0, "content": "<unk>", "special": True}], "model": {"type": "BPE", "vocab": {"<unk>": 0, "\t": 1, "<0x0A>": 2}}}
    sp_data = json.dumps(sp).encode()
    assert hf_tokenizer_json.vocab_refusal("llama", ["<unk>", "<0x09>", "<0x0A>"], [2, 6, 6], sp_data) is None
    assert "token 1 is" in str(hf_tokenizer_json.vocab_refusal("llama", ["<unk>", "<0x0B>", "<0x0A>"], [2, 6, 6], sp_data))
    assert "token 1 is" in str(hf_tokenizer_json.vocab_refusal("gpt2", ["<unk>", "<0x09>", "<0x0A>"], [2, 6, 6], sp_data))
