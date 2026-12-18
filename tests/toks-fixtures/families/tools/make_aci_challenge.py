"""Build the CI subset challenge for the NEW toks families, from the frozen v1 corpus plus the scratch hfext2
expectations, using the same subset rule as tests/toks-fixtures/v1/tools/make_aci_challenge.py.

usage: make_subset.py <v1 dir> <hfext2 dir> <out dir> <name>:<gguf>:<hf tokenizer file> ...
"""

import hashlib
import json
import os
import struct
import sys
import time
import unicodedata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "gguf-py"))
import gguf  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

CACHE = os.path.expanduser("~/.cache/toks/tokenizers")
CONTROL, USER_DEFINED, UNKNOWN = 3, 4, 2
RULES = {
    "R2-gguf-special-labels": "llama_tokenize(parse_special=false) matches only USER_DEFINED added tokens; expected ids "
                              "are hf tokenizers 0.23.2 with each added token's special flag set from the GGUF token "
                              "type (CONTROL/UNKNOWN special, USER_DEFINED not), encode_special_tokens=True",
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


def read_ids(path, n):
    d = open(path, "rb").read()
    off, out = 0, []
    for _ in range(n):
        k = struct.unpack_from("<I", d, off)[0]
        off += 4
        out.append(list(struct.unpack_from(f"<{k}I", d, off)))
        off += 4 * k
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

    types = [int(t) for t in field("tokenizer.ggml.token_type")]
    return {
        "types": types,
        "add_bos": bool(field("tokenizer.ggml.add_bos_token")),
        "add_eos": bool(field("tokenizer.ggml.add_eos_token")),
        "bos": field("tokenizer.ggml.bos_token_id"),
        "eos": field("tokenizer.ggml.eos_token_id"),
        "pre": field("tokenizer.ggml.pre") or "",
    }


def main():
    args = sys.argv[1:]
    v1, hfext, out = args[0], args[1], args[2]
    v1_root = "0e0789a0380f581110cdd9e2a7222f15bedbe5fd183f2aa27cda16480d848cb0"
    if sha256(os.path.join(v1, "SHA256SUMS")) != v1_root:
        sys.exit("v1 challenge root mismatch")
    if os.path.exists(out):
        sys.exit(f"{out} exists: a frozen challenge is never rewritten in place")
    texts = read_texts(os.path.join(v1, "corpus.bin"))
    n = len(texts)

    fams = []
    for spec in args[3:]:
        name, gguf_path, tok_file = spec.split(":")
        facts = gguf_facts(gguf_path)
        hf_json = json.load(open(os.path.join(CACHE, tok_file)))
        rule = json.loads(json.dumps(hf_json))
        flips = []
        for a in rule["added_tokens"]:
            ty = facts["types"][a["id"]] if a["id"] < len(facts["types"]) else None
            want = None if ty is None else (ty in (CONTROL, UNKNOWN))
            if ty in (CONTROL, UNKNOWN, USER_DEFINED) and want != a["special"]:
                flips.append(a["content"])
                a["special"] = want
        tk = Tokenizer.from_str(json.dumps(rule))
        tk.encode_special_tokens = True
        plain = read_ids(os.path.join(hfext, f"hf_{name}_plain.bin"), n)
        hf_nonspecial = read_ids(os.path.join(hfext, f"hf_{name}_nonspecial.bin"), n)
        r2 = [tk.encode(t.decode("utf-8"), add_special_tokens=False).ids for t in texts]
        bos = [facts["bos"]] if facts["add_bos"] else []
        eos = [facts["eos"]] if facts["add_eos"] else []
        # llama.cpp forces add_bos=true for the llama-bpe pre (llama-vocab.cpp), overriding the GGUF's absent key
        if facts["pre"] == "llama-bpe" and not facts["add_bos"]:
            bos = [facts["bos"]]
        r1 = [bos + p + eos for p in plain]
        hf_default = read_ids(os.path.join(hfext, f"hf_{name}_default.bin"), n)
        fams.append({"name": name, "gguf": gguf_path, "tok_file": tok_file, "facts": facts, "flips": flips,
                     "plain": plain, "r2": r2, "r1": r1,
                     "r2_changes": [i for i in range(n) if r2[i] != hf_nonspecial[i]],
                     "r1_changes": [i for i in range(n) if r1[i] != hf_default[i]]})
        print(f"{name}: R2 flips {flips}, changes {len(fams[-1]['r2_changes'])} texts; "
              f"R1 bos={bos} eos={eos}, changes {len(fams[-1]['r1_changes'])} texts", flush=True)

    keep = list(range(n))
    # the same --subset rule as make_aci_challenge.py
    ruled = set()
    for f in fams:
        changed = [i for i in f["r2_changes"] if len(texts[i]) <= 4096]
        ruled.update(changed if len(changed) <= 20 else changed[::10])
    short = {i for i in range(n) if len(texts[i]) <= 512}
    nfc = [i for i in range(n) if not unicodedata.is_normalized("NFC", texts[i].decode("utf-8"))]
    nfc_keep = set([i for i in nfc if len(texts[i]) <= 1024][::32]) | {
        i for i in nfc if 1024 < len(texts[i]) <= 4096}
    other = [i for i in range(n) if i not in ruled and i not in set(nfc) and len(texts[i]) <= 4096]
    other_keep = set([i for i in other if i in short][::64]) | set([i for i in other if i not in short][::96])
    keep = sorted(ruled | nfc_keep | other_keep)

    os.makedirs(os.path.join(out, "expected"))
    with open(os.path.join(out, "corpus.bin"), "wb") as f:
        f.write(struct.pack("<I", len(keep)))
        for i in keep:
            f.write(struct.pack("<I", len(texts[i])))
            f.write(texts[i])
    families = []
    for f in fams:
        files = {}
        for mode, rows in (("plain", f["plain"]), ("nonspecial", f["r2"]), ("llama_default", f["r1"])):
            rel = f"expected/{f['name']}_{mode}.bin"
            write_ids(os.path.join(out, rel), [rows[i] for i in keep])
            files[mode] = {"file": rel, "sha256": sha256(os.path.join(out, rel))}
        families.append({
            "name": f["name"], "pre": f["facts"]["pre"], "gguf": os.path.basename(f["gguf"]),
            "gguf_sha256": sha256(f["gguf"]), "hf_tokenizer_file": f["tok_file"],
            "hf_tokenizer_sha256": sha256(os.path.join(CACHE, f["tok_file"])),
            "expected": files,
            "rules": {
                "nonspecial": {"rule": "R2-gguf-special-labels", "flips_special_on": f["flips"],
                               "texts_changed_vs_hf": len([i for i in keep if i in set(f["r2_changes"])])},
                "llama_default": {"rule": "R1-llama-bos-eos", "add_bos": bool(bos),
                                  "add_eos": bool(eos),
                                  "texts_changed_vs_hf": len([i for i in keep if i in set(f["r1_changes"])])},
            },
        })
    manifest = {
        "challenge": "aci-cpp-toks-v1-ci-subset",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "derived_from": {"challenge": "toks-hf-equivalence-v1", "root": v1_root, "texts_kept": len(keep), "of": n},
        "reference": {"engine": "huggingface tokenizers", "version": "0.23.2"},
        "generator": {"script": os.path.basename(__file__), "sha256": sha256(__file__),
                      "note": "same rules, corpus and --subset rule as aci-cpp-toks-v1; new families only"},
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
    print(f"{manifest['challenge']}: {len(keep)} texts, root {sha256(os.path.join(out, 'SHA256SUMS'))}")


if __name__ == "__main__":
    main()
