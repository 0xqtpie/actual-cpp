"""Build the frozen toks challenge for the Laya (modern-bert) vocab (tests/toks-fixtures/laya).

Texts: every text of the pinned in-repo challenge corpora (toks-fixtures/v1 and toks-fixtures/families), deduplicated
in order. Expected ids: Hugging Face tokenizers 0.23.2 on each family's pinned tokenizer.json, with the same two rules
as tests/toks-fixtures/v1 (R1-llama-bos-eos, R2-gguf-special-labels).

usage: make_aci_challenge.py <tests dir> <out dir> <name>:<vocab gguf>:<hf tokenizer.json> ...
"""

import hashlib
import json
import os
import struct
import sys
import time

import gguf
from tokenizers import Tokenizer

CONTROL, USER_DEFINED, UNKNOWN = 3, 4, 2
# llama-vocab.cpp (the gpt-oss rule) re-types these as USER_DEFINED at load, whatever the GGUF says
FORCED_USER_DEFINED = ("<|channel|>", "<|message|>", "<|start|>", "<|constrain|>")
CORPORA = {
    "toks-fixtures/v1": None,
    "toks-fixtures/families": None,
}  # pinned in-repo corpora, read in this order
# Laya-specific texts: the lstrip <mask> token after whitespace, decision prompts, space and newline runs
EXTRA_TEXTS = [
    "<p>HTML <b>tags</b></p> <mask> question: Which option fits best?",
    "choose   <mask>  then\t<mask>\n<mask>",
    "  leading and   inner   spaces  ",
    "\n\n\n\t\tindented\n    block\r\n",
    "{\"state\": {\"inventory\": [\"sword\", \"shield\"], \"hp\": 42}, \"questions\": []}",
    "Bonjour le monde ! \u0645\u0631\u062d\u0628\u0627 \u4f60\u597d\uff0c\u4e16\u754c \U0001f642\U0001f44d\U0001f3fd score question: rate 1-5",
]
RULES = {
    "R2-gguf-special-labels": "llama_tokenize(parse_special=false) matches only USER_DEFINED added tokens; expected ids "
                              "are hf tokenizers 0.23.2 with each added token's special flag set from the GGUF token "
                              "type as llama-vocab resolves it (CONTROL/UNKNOWN special, USER_DEFINED not, the gpt-oss "
                              "tokens forced USER_DEFINED), encode_special_tokens=True",
    "R1-llama-bos-eos": "llama_tokenize(add_special=true) adds BOS/EOS per the GGUF's add_bos/add_eos instead of the hf "
                        "post-processor; expected ids are the plain hf ids wrapped accordingly",
}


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


def gguf_facts(path):
    r = gguf.GGUFReader(path)

    def field(k):
        f = r.fields.get(k)
        return None if f is None else f.contents()

    return {
        "types": [USER_DEFINED if tok in FORCED_USER_DEFINED else int(ty)
                  for tok, ty in zip(field("tokenizer.ggml.tokens"), field("tokenizer.ggml.token_type"))],
        "add_bos": bool(field("tokenizer.ggml.add_bos_token")),
        "add_eos": bool(field("tokenizer.ggml.add_eos_token")),
        "bos": field("tokenizer.ggml.bos_token_id"),
        "eos": field("tokenizer.ggml.eos_token_id"),
        "pre": field("tokenizer.ggml.pre") or "",
    }


def main():
    tests, out = sys.argv[1], sys.argv[2]
    if os.path.exists(out):
        sys.exit(f"{out} exists: a frozen challenge is never rewritten in place")

    texts, seen, sources = [], set(), {}
    for corpus in CORPORA:
        path = os.path.join(tests, corpus, "corpus.bin")
        sources[corpus] = {"corpus_sha256": sha256(path), "root": sha256(os.path.join(tests, corpus, "SHA256SUMS"))}
        for t in read_texts(path):
            if t not in seen:
                seen.add(t)
                texts.append(t)
    for extra in EXTRA_TEXTS:
        t = extra.encode("utf-8")
        if t not in seen:
            seen.add(t)
            texts.append(t)
    decoded = [t.decode("utf-8") for t in texts]

    fams = []
    for spec in sys.argv[3:]:
        name, gguf_path, tok_path = spec.split(":")
        facts = gguf_facts(gguf_path)
        hf_json = json.load(open(tok_path))
        plain_tk = Tokenizer.from_str(json.dumps(hf_json))
        rule = json.loads(json.dumps(hf_json))
        flips = []
        for a in rule["added_tokens"]:
            ty = facts["types"][a["id"]] if a["id"] < len(facts["types"]) else None
            want = None if ty is None else (ty in (CONTROL, UNKNOWN))
            if ty in (CONTROL, UNKNOWN, USER_DEFINED) and want != a["special"]:
                flips.append(a["content"])
                a["special"] = want
        r2_tk = Tokenizer.from_str(json.dumps(rule))
        r2_tk.encode_special_tokens = True
        plain = [plain_tk.encode(t, add_special_tokens=False).ids for t in decoded]
        r2 = [r2_tk.encode(t, add_special_tokens=False).ids for t in decoded]
        bos = [facts["bos"]] if facts["add_bos"] else []
        eos = [facts["eos"]] if facts["add_eos"] else []
        r1 = [bos + p + eos for p in plain]
        fams.append({"name": name, "gguf": gguf_path, "tok": tok_path, "facts": facts, "flips": flips,
                     "rows": {"plain": plain, "nonspecial": r2, "llama_default": r1}, "bos": bos, "eos": eos})
        print(f"{name}: pre {facts['pre']}, R2 flips {len(flips)}, R1 bos={bos} eos={eos}", flush=True)

    os.makedirs(os.path.join(out, "expected"))
    with open(os.path.join(out, "corpus.bin"), "wb") as f:
        f.write(struct.pack("<I", len(texts)))
        for t in texts:
            f.write(struct.pack("<I", len(t)))
            f.write(t)
    families = []
    for f in fams:
        files = {}
        for mode, rows in f["rows"].items():
            rel = f"expected/{f['name']}_{mode}.bin"
            write_ids(os.path.join(out, rel), rows)
            files[mode] = {"file": rel, "sha256": sha256(os.path.join(out, rel))}
        families.append({
            "name": f["name"], "pre": f["facts"]["pre"], "gguf": os.path.basename(f["gguf"]),
            "gguf_sha256": sha256(f["gguf"]), "hf_tokenizer_sha256": sha256(f["tok"]),
            "expected": files,
            "rules": {
                "nonspecial": {"rule": "R2-gguf-special-labels", "flips_special_on": f["flips"]},
                "llama_default": {"rule": "R1-llama-bos-eos", "add_bos": bool(f["bos"]), "add_eos": bool(f["eos"])},
            },
        })
    manifest = {
        "challenge": "aci-cpp-toks-laya",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "derived_from": {"corpora": sources, "texts": len(texts)},
        "reference": {"engine": "huggingface tokenizers", "version": "0.23.2"},
        "generator": {"script": os.path.basename(__file__), "sha256": sha256(__file__)},
        "modes": {"plain": [False, True], "nonspecial": [False, False], "llama_default": [True, True]},
        "rules": RULES,
        "allowlist": "the two rules above, each frozen as its own expected ids; any other difference fails",
        "corpus": {"file": "corpus.bin", "sha256": sha256(os.path.join(out, "corpus.bin"))},
        "families": families,
    }
    with open(os.path.join(out, "MANIFEST.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    rels = ["MANIFEST.json", "corpus.bin"] + sorted(f"expected/{x}" for x in os.listdir(os.path.join(out, "expected")))
    with open(os.path.join(out, "SHA256SUMS"), "w") as fh:
        for rel in rels:
            fh.write(f"{sha256(os.path.join(out, rel))}  {rel}\n")
    print(f"{manifest['challenge']}: {len(texts)} texts, root {sha256(os.path.join(out, 'SHA256SUMS'))}")


if __name__ == "__main__":
    main()
