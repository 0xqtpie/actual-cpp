"""Freeze the embedded-route challenge: llama_tokenize's expected ids for vocab-only GGUFs that embed their model's
tokenizer.json (tokenizer.huggingface.json), from Hugging Face tokenizers on that same file.

usage: make_embedded_challenge.py <repo root> <hf files dir> <out dir> <test-tokenizer-toks-embed binary> [<families>]

<families> is another families.json, for trying vocabs that are not part of the frozen challenge.

<hf files dir> holds each family's tokenizer.json at <repo with / as _>/tokenizer.json, fetched at the revision
families.json names. Run it in an environment pinned to the reference version (README.md).

For each family in families.json this writes:
  tokenizers/<name>.tar.xz   the tokenizer.json, unchanged (its sha256 is in MANIFEST.json)
  canary/<name>.gguf         the canary keys the converter records for this vocab, written by the converter's own
                             code (gguf-py/gguf/hf_tokenizer_json.py)
  expected/<name>_<mode>.bin the ids, for the corpus: the v1 challenge's corpus plus EXTRA_TEXTS

Modes, as llama_tokenize(add_special, parse_special):
  plain          (false, true)   hf encode(add_special_tokens=False). No rule: must be identical.
  nonspecial     (false, false)  rule R2-gguf-special-labels: hf with each added token's special flag set from the
                                 token type llama.cpp ends up with after loading the GGUF (USER_DEFINED not special;
                                 CONTROL, UNKNOWN, UNUSED special), encode_special_tokens=True. The types come from
                                 the test GGUF itself, built and loaded here (test-tokenizer-toks-embed --types).
  llama_default  (true, true)    rule R1-llama-bos-eos: plain wrapped in the BOS / EOS / SEP llama.cpp adds for the
                                 vocab type and the GGUF's add_bos / add_eos.
A family's "retype" entries change token types in the test GGUF (tests/test-tokenizer-toks-embed.cpp applies the same
edits), so R2 has flags to rewrite on a small vocab.
"""

import hashlib
import io
import json
import lzma
import os
import struct
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = "0.23.2"
RULES = {
    "R2-gguf-special-labels": "llama_tokenize(parse_special=false) matches only USER_DEFINED added tokens; expected ids "
                              "are hf tokenizers with each added token's special flag set from the token type llama.cpp "
                              "ends up with for the GGUF (USER_DEFINED not special; CONTROL, UNKNOWN, UNUSED special), "
                              "encode_special_tokens=True",
    "R1-llama-bos-eos": "llama_tokenize(add_special=true) adds BOS / EOS / SEP as llama.cpp does for the vocab type and "
                        "the GGUF's add_bos/add_eos instead of running the hf post-processor; expected ids are the "
                        "plain hf ids wrapped accordingly",
}

# special tokens of the families inside and beside text, and what their normalizers and models treat specially
EXTRA_TEXTS = [
    "<|endoftext|>",
    "a<|endoftext|>b <|endoftext|> c",
    "[CLS] hello [SEP] world [MASK] [PAD] [UNK]",
    "x[MASK]y [mask] [ MASK ]",
    "<s>Hello</s> world <unk>",
    "Hello <s> world",
    "<s> Hello</s><s>world",
    "<|user|>\nHi<|end|>\n<|assistant|>\nHello<|end|>",
    "<|system|> spaced <|end|> out <|endoftext|>",
    "translate English to German: </s> <pad> <extra_id_0> and <extra_id_99><unk>",
    "H\u00e9llo W\u00f6rld \u00c0\u00c9\u00ce\u00d5\u00dc na\u00efve caf\u00e9",
    "\uff21\uff22\uff23 fullwidth \uff46\uff55\uff4c\uff4c",
    "\u4f60\u597d\uff0c\u4e16\u754c\uff01\u4e2d\u6587\u6d4b\u8bd5 \u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8 \ud55c\uad6d\uc5b4",
    "  leading and trailing  ",
    "tabs\tand\nnewlines\r\n mixed",
    "unaffable unwanted supercalifragilisticexpialidocious pneumonoultramicroscopicsilicovolcanoconiosis",
    "",
    " ",
    "\n",
    "e\u0301 combining n\u0303 \u00f1",
    "x" * 300,
    "zero\u200bwidth no\u00a0break ideographic\u3000space",
    "UPPER lower MiXeD 123 4.5e6 #hashtag @mention don't can't",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_texts(path):
    d = open(path, "rb").read()
    n = struct.unpack_from("<I", d, 0)[0]
    off, out = 4, []
    for _ in range(n):
        ln = struct.unpack_from("<I", d, off)[0]
        off += 4
        out.append(d[off:off + ln])
        off += ln
    return out


def write_ids(path, rows):
    with open(path, "wb") as f:
        for ids in rows:
            f.write(struct.pack("<I", len(ids)))
            f.write(struct.pack(f"<{len(ids)}I", *ids))


def gguf_facts(gguf, path):
    r = gguf.GGUFReader(path)

    def field(k):
        f = r.fields.get(k)
        return None if f is None else f.contents()

    model = field("tokenizer.ggml.model")
    # llama.cpp's defaults for the vocab type (src/llama-vocab.cpp), then the GGUF's own keys
    bos, eos, sep = {"llama": (1, 2, None), "bert": (101, None, 102), "t5": (None, 1, None)}.get(model, (None, None, None))
    add_bos, add_eos = {"llama": (True, False), "bert": (True, False), "t5": (False, True)}.get(model, (False, False))

    def over(default, key):
        v = field(key)
        return default if v is None else v

    return {
        "model": model,
        "types": [int(t) for t in field("tokenizer.ggml.token_type")],
        "tokens": list(field("tokenizer.ggml.tokens")),
        "add_bos": bool(over(add_bos, "tokenizer.ggml.add_bos_token")),
        "add_eos": bool(over(add_eos, "tokenizer.ggml.add_eos_token")),
        "bos": over(bos, "tokenizer.ggml.bos_token_id"),
        "eos": over(eos, "tokenizer.ggml.eos_token_id"),
        "sep": over(sep, "tokenizer.ggml.seperator_token_id"),
    }


def wrap(facts, ids):
    if facts["model"] == "bert":  # [CLS] ids [SEP], whatever add_bos says
        return [facts["bos"]] + ids + [facts["sep"]]
    return ([facts["bos"]] if facts["add_bos"] else []) + ids + ([facts["eos"]] if facts["add_eos"] else [])


def write_tar_xz(path, name, data):
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        info.mode = 0o644
        tar.addfile(info, io.BytesIO(data))
    with open(path, "wb") as f:
        f.write(lzma.compress(raw.getvalue(), preset=9 | lzma.PRESET_EXTREME))


def main():
    root, hf_dir, out, embed = sys.argv[1:5]
    sys.path.insert(0, os.path.join(root, "gguf-py"))
    import gguf
    import tokenizers
    from gguf import hf_tokenizer_json

    if tokenizers.__version__ != REFERENCE:
        sys.exit(f"the reference is tokenizers {REFERENCE}, this is {tokenizers.__version__}")
    if os.path.exists(out):
        sys.exit(f"{out} exists: a frozen challenge is never rewritten in place")

    v1 = os.path.join(root, "tests", "toks-fixtures", "v1", "corpus.bin")
    texts = read_texts(v1) + [t.encode("utf-8") for t in EXTRA_TEXTS]
    families_path = sys.argv[5] if len(sys.argv) > 5 else os.path.join(HERE, "families.json")
    spec = json.load(open(families_path))

    for sub in ("expected", "canary", "tokenizers"):
        os.makedirs(os.path.join(out, sub))
    with open(os.path.join(out, "corpus.bin"), "wb") as f:
        f.write(struct.pack("<I", len(texts)))
        for t in texts:
            f.write(struct.pack("<I", len(t)))
            f.write(t)

    families = []
    packed = {}
    for fam in spec["families"]:
        name = fam["name"]
        gguf_path = os.path.join(root, "models", fam["gguf"])
        repo, rev = fam["source"].split("@")
        data = open(os.path.join(hf_dir, repo.replace("/", "_"), "tokenizer.json"), "rb").read()
        facts = gguf_facts(gguf, gguf_path)

        canary_texts, canary_ids, source = hf_tokenizer_json.record_canary(data)
        canary_rel = f"canary/{fam['tokenizer']}.gguf"
        if not os.path.exists(os.path.join(out, canary_rel)):
            writer = gguf.GGUFWriter(os.path.join(out, canary_rel), arch="")
            writer.kv_data[0].clear()
            writer.add_key_value(gguf.Keys.Tokenizer.HF_CANARY_TEXTS, canary_texts, gguf.GGUFValueType.ARRAY,
                                 sub_type=gguf.GGUFValueType.STRING)
            writer.add_key_value(gguf.Keys.Tokenizer.HF_CANARY_IDS, canary_ids, gguf.GGUFValueType.ARRAY,
                                 sub_type=gguf.GGUFValueType.INT32)
            writer.add_key_value(gguf.Keys.Tokenizer.HF_CANARY_SOURCE, source, gguf.GGUFValueType.STRING)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.close()

        # the types llama.cpp ends up with for the test GGUF, the family's edits applied
        with tempfile.TemporaryDirectory() as tmp:
            json_path = os.path.join(tmp, "tokenizer.json")
            test_gguf = os.path.join(tmp, "vocab.gguf")
            open(json_path, "wb").write(data)
            edits = [f"retype:{e['id']}:{e['type']}" for e in fam.get("retype", [])]
            subprocess.run([embed, gguf_path, json_path, os.path.join(out, canary_rel), test_gguf] + edits, check=True)
            types = [int(x) for x in subprocess.run([embed, "--types", test_gguf], check=True, capture_output=True,
                                                    text=True).stdout.split()]
        retyped_at_load = sum(1 for a, b in zip(types, facts["types"]) if a != b) - len(fam.get("retype", []))

        tk, parsed, flips = hf_tokenizer_json.llama_tokenizer(data, types, facts["tokens"])
        hf, _, _ = hf_tokenizer_json.llama_tokenizer(data, [])
        strs = [t.decode("utf-8") for t in texts]
        plain = [hf_tokenizer_json.encode(tk, t, True) for t in strs]
        r2 = [hf_tokenizer_json.encode(tk, t, False) for t in strs]
        r1 = [wrap(facts, p) for p in plain]
        hf_nonspecial = [hf_tokenizer_json.encode(hf, t, False) for t in strs]
        hf.encode_special_tokens = False
        hf_default = [hf.encode(t).ids for t in strs]

        files = {}
        for mode, rows in (("plain", plain), ("nonspecial", r2), ("llama_default", r1)):
            rel = f"expected/{name}_{mode}.bin"
            write_ids(os.path.join(out, rel), rows)
            files[mode] = {"file": rel, "sha256": sha256(os.path.join(out, rel))}

        tok_sha = hashlib.sha256(data).hexdigest()
        tok_rel = packed.get(tok_sha)
        if tok_rel is None:
            tok_rel = packed[tok_sha] = f"tokenizers/{fam['tokenizer']}.tar.xz"
            write_tar_xz(os.path.join(out, tok_rel), "tokenizer.json", data)

        n_r2 = sum(1 for a, b in zip(r2, hf_nonspecial) if a != b)
        n_r1 = sum(1 for a, b in zip(r1, hf_default) if a != b)
        model_type = parsed["model"].get("type") or ("Unigram" if isinstance(parsed["model"]["vocab"], list) else "BPE")
        print(f"{name}: {model_type} for tokenizer.ggml.model {facts['model']}; R2 flips {flips}, "
              f"changes {n_r2} texts; R1 changes {n_r1} texts vs hf's post-processor; llama.cpp retypes "
              f"{retyped_at_load} tokens at load", flush=True)
        families.append({
            "name": name, "tokenizer_ggml_model": facts["model"], "hf_model_type": model_type,
            "gguf": fam["gguf"], "gguf_sha256": sha256(gguf_path), "retype": fam.get("retype", []),
            "tokens_retyped_by_llama_at_load": retyped_at_load,
            "hf_tokenizer_source": fam["source"], "hf_tokenizer_sha256": tok_sha,
            "hf_tokenizer_file": tok_rel, "canary": canary_rel, "expected": files,
            "rules": {
                "nonspecial": {"rule": "R2-gguf-special-labels", "flips_special_on": flips, "texts_changed_vs_hf": n_r2},
                "llama_default": {"rule": "R1-llama-bos-eos", "add_bos": facts["add_bos"], "add_eos": facts["add_eos"],
                                  "texts_changed_vs_hf_post_processor": n_r1},
            },
        })

    manifest = {
        "challenge": "aci-cpp-toks-embedded-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reference": {"engine": "huggingface tokenizers", "version": tokenizers.__version__},
        "generator": {"script": os.path.basename(__file__), "sha256": sha256(__file__),
                      "families": "families.json", "families_sha256": sha256(families_path)},
        "modes": {"plain": [False, True], "nonspecial": [False, False], "llama_default": [True, True]},
        "rules": RULES,
        "allowlist": "the two rules above, each frozen as its own expected ids; any other difference fails",
        "corpus": {"file": "corpus.bin", "sha256": sha256(os.path.join(out, "corpus.bin")), "texts": len(texts),
                   "from": "tests/toks-fixtures/v1/corpus.bin plus EXTRA_TEXTS", "v1_sha256": sha256(v1)},
        "families": families,
    }
    with open(os.path.join(out, "MANIFEST.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    rels = ["MANIFEST.json", "corpus.bin"]
    for sub in ("canary", "expected", "tokenizers"):
        rels += sorted(f"{sub}/{x}" for x in os.listdir(os.path.join(out, sub)))
    with open(os.path.join(out, "SHA256SUMS"), "w") as fh:
        for rel in rels:
            fh.write(f"{sha256(os.path.join(out, rel))}  {rel}\n")
    print(f"{manifest['challenge']}: {len(texts)} texts, root {sha256(os.path.join(out, 'SHA256SUMS'))}")


if __name__ == "__main__":
    main()
