#!/usr/bin/env python3
"""Take tokenizer families from a Hugging Face repo to a verified toks family, without hand-written table entries.

For each (pre-name, hf repo, revision) this script

  1. downloads the repo's tokenizer files at a pinned revision (unauthenticated; a 401/403 is recorded as gated),
  2. writes the vocab-only GGUF with the tree's converter (convert_hf_to_gguf.py --vocab-only --no-tokenizer-json),
  3. writes the family's k_families row into src/llama-toks.cpp, builds, reads the vocab fingerprint the build logs,
     writes the k_verified row, builds again and reads what the load says: toks refused, canary disagreement, or toks,
  4. judges llama_tokenize on a candidate challenge against Hugging Face tokenizers 0.23.2 on the repo's own
     tokenizer.json (plain, nonspecial and llama_default modes, whole and in 1 KiB parts), and
  5. with --land, keeps only the families that match exactly: their rows stay in src/llama-toks.cpp and a new frozen
     challenge directory is written next to this script's parent (a frozen challenge is never rewritten in place).

Nothing is relaxed for a family that does not match: it is reported in the result matrix with the reason (toks's own
diagnostic, or a minimized failing text) and its rows are removed again.

usage:
  toks_family.py vocabs --specs <challenge>/tools/specs.json --check <challenge>/VOCAB_SHA256SUMS --work <dir>
                        --converter-python <python> [--converter-python <fallback python>]
  toks_family.py survey --specs <specs.json> --work <dir> --out <matrix.json> [--converter-python <python>]
                        [--converter-python <fallback python>] [--build <build dir>] [--land <challenge name>] [--jobs 8]

specs.json is a list of {"pre": ..., "repo": "org/name" | null, "revision": <sha or branch, default main>,
"vocab": <existing vocab gguf relative to the tree, optional>, "name": <challenge family name, default pre>,
"gguf_pre": <the vocab's tokenizer.ggml.pre when it is not the pre-name>, "replaces_pre": <k_families row to drop>,
"config_repo": <model repo whose config.json to use with a tokenizer-only repo>, "reverify": <true to judge again a
family that is already served, with the row it has; "row" to write its row again, with its added-token facts>,
"note": ...}. "pre" names the spec's download and its vocab file (ggml-vocab-<pre>.gguf); a second vocab of a
pre-tokenizer name that already has one (a sibling model) takes a name of its own there and gives the name in
"gguf_pre". Rarely needed: "tokenizer_dir": <a directory of the repo that holds the tokenizer files, kept at that
path>, "placeholders": [<names of weight files the converter only checks for the presence of, created empty>],
"converted_pre": <the pre-tokenizer name the converter writes, when the vocab is to carry a name other converter
versions wrote for the same tokenizer: tokenizer.ggml.pre is then rewritten to "gguf_pre" (default "pre"), or dropped
when that is empty>, "tokenizer_config": {<members to set in the downloaded tokenizer_config.json, for a repo whose
file the converter refuses and tells the user to edit>}, "converter_args": [<more convert_hf_to_gguf.py arguments>],
"reference": "loaded" for a model whose tokenizer_config.json adds added tokens, or changes their flags, that its
tokenizer.json does not have: the reference is then the tokenizer transformers loads (loaded_reference below).
Run it with a Python
that has tokenizers==0.23.2 (the reference); --converter-python is a Python with the converter's requirements
(requirements/requirements-convert_hf_to_gguf.txt). A second --converter-python is tried when the first fails, for
repos whose tokenizer_config.json the pinned transformers cannot load; the matrix records which one wrote each vocab.

Vocab GGUFs are written to <work>/vocabs with a SHA256SUMS manifest; they are not added to the tree.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request

# the tree this script is in: tests/toks-fixtures/tools, or the copy a challenge keeps in its own tools directory
TREE = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(TREE, "convert_hf_to_gguf.py")):
    if os.path.dirname(TREE) == TREE:
        sys.exit("this script must be inside the source tree")
    TREE = os.path.dirname(TREE)
sys.path.insert(0, os.path.join(TREE, "gguf-py"))

REFERENCE_VERSION = "0.23.2"
USER_AGENT = "toks-family-generator"
HF = "https://huggingface.co"
# top-level files a vocab-only conversion can need; code files are never downloaded
FETCH = ("tokenizer.json", "tokenizer_config.json", "config.json", "special_tokens_map.json", "added_tokens.json",
         "vocab.json", "merges.txt", "generation_config.json", "chat_template.jinja", "chat_template.json",
         "tokenizer.model", "vocab.txt", "tekken.json", "params.json")
MAX_FILE = 96 << 20
MAX_TEMPLATE = 48 << 10  # a larger template (a precompiled charsmap) does not belong in a source table

NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE = 1, 2, 3, 4, 5, 6
# llama-vocab.cpp (the gpt-oss rule) re-types these as USER_DEFINED at load, whatever the GGUF says
FORCED_USER_DEFINED = ("<|channel|>", "<|message|>", "<|start|>", "<|constrain|>")
# llama-vocab.cpp k_toks_probes
PROBES = (
    "Hello world",
    " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
    "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
    "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
    "    indented\n\tline  with   spaces\n\n\n",
    "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
)
RULES = {
    "R2-gguf-special-labels": "llama_tokenize(parse_special=false) matches only USER_DEFINED added tokens; expected ids "
                              "are hf tokenizers 0.23.2 with each added token's special flag set from the GGUF token "
                              "type as llama-vocab resolves it (CONTROL/UNKNOWN special, USER_DEFINED not, the gpt-oss "
                              "tokens forced USER_DEFINED, control-looking tokens forced CONTROL unless the GGUF types "
                              "them USER_DEFINED, <|end|> forced USER_DEFINED in a vocab that also has <|return|> and "
                              "<|call|> or <|calls|> and <|flush|>), "
                              "encode_special_tokens=True",
    "R1-llama-bos-eos": "llama_tokenize(add_special=true) adds BOS/EOS per the GGUF's add_bos/add_eos, or llama-vocab's "
                        "default for the pre-tokenizer when the GGUF has no such key, instead of the hf post-processor; "
                        "expected ids are the plain hf ids wrapped accordingly",
}
MODES = {"plain": [False, True], "nonspecial": [False, False], "llama_default": [True, True]}


def log(*a):
    print(*a, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# 1. download

def http(url, dest=None):
    """-> (status, bytes or None). No credentials and no identifying headers are sent."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if dest is None:
                    return r.status, r.read()
                n = 0
                with open(dest + ".part", "wb") as f:
                    for b in iter(lambda: r.read(1 << 20), b""):
                        n += len(b)
                        if n > MAX_FILE:
                            os.remove(dest + ".part")
                            return 413, None
                        f.write(b)
                os.replace(dest + ".part", dest)
                return r.status, None
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(5 * (attempt + 1))
                continue
            return e.code, None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt < 3:
                time.sleep(5 * (attempt + 1))
                continue
            return 0, str(e).encode()
    return 0, None


def tokenizer_json(work, spec):
    return os.path.join(work, "src", spec["pre"], spec.get("tokenizer_dir", ""), "tokenizer.json")


def fetch(work, spec):
    """Download the family's tokenizer files into <work>/src/<pre>. -> row fields (status set only on failure)."""
    pre, repo = spec["pre"], spec.get("repo")
    row = {"repo": repo, "revision": None, "tokenizer_json_sha256": None}
    if not repo:
        row.update(status="no-source-repo", detail=spec.get("note", ""))
        return row
    src = os.path.join(work, "src", pre)
    done = os.path.join(src, "SOURCE.json")
    layout = {k: spec[k] for k in ("tokenizer_dir", "placeholders", "tokenizer_config") if spec.get(k)}
    if os.path.exists(done):
        saved = json.load(open(done))
        if saved.get("repo") == repo and spec.get("revision", "main") in (saved.get("asked"), saved["row"].get("revision")) \
                and saved.get("config_repo") == spec.get("config_repo") and saved.get("layout", {}) == layout \
                and spec.get("config_revision") in (None, saved["row"].get("config_revision")):
            return saved["row"]
    shutil.rmtree(src, ignore_errors=True)
    os.makedirs(src)

    code, body = http(f"{HF}/api/models/{repo}/revision/{spec.get('revision', 'main')}")
    if code in (401, 403):
        row.update(status="gated", detail=f"model info: http {code} (the repo is private, gated or does not exist)")
    elif code != 200:
        row.update(status="no-source-repo", detail=f"model info: http {code}")
    else:
        info = json.loads(body)
        row["revision"] = info["sha"]
        files = [s["rfilename"] for s in info.get("siblings", [])]
        sub = spec.get("tokenizer_dir")
        if sub:
            # the tokenizer files are in a directory of the repo and stay there; config.json comes from the root
            os.makedirs(os.path.join(src, sub))
            names = [f"{sub}/{n}" for n in FETCH if f"{sub}/{n}" in files] + [n for n in ("config.json", "generation_config.json") if n in files]
        else:
            names = [n for n in FETCH if n in files]
        if (f"{sub}/tokenizer.json" if sub else "tokenizer.json") not in files:
            row.update(status="no-tokenizer-json",
                       detail="tokenizer files in the repo: " + ", ".join(sorted(
                           f for f in files if any(k in f.lower() for k in ("token", "vocab", "merges", "tekken", "spiece")))))
        else:
            for name in names:
                code, _ = http(f"{HF}/{repo}/resolve/{info['sha']}/{name}", os.path.join(src, name))
                if code in (401, 403):
                    row.update(status="gated", detail=f"{name}: http {code}" + (f" (gated: {info.get('gated')})" if info.get("gated") else ""))
                    break
                if code != 200:
                    if name.endswith("tokenizer.json"):
                        row.update(status="no-tokenizer-json", detail=f"{name}: http {code}")
                        break
                    log(f"  {pre}: {name}: http {code}, skipped")
            if "status" not in row and spec.get("config_repo"):
                # a tokenizer-only repo: the converter needs the config.json of a model that uses the tokenizer
                code, body = http(f"{HF}/api/models/{spec['config_repo']}/revision/{spec.get('config_revision', 'main')}")
                rev = json.loads(body)["sha"] if code == 200 else None
                if rev:
                    code, _ = http(f"{HF}/{spec['config_repo']}/resolve/{rev}/config.json", os.path.join(src, "config.json"))
                if code != 200:
                    row.update(status="gated" if code in (401, 403) else "no-source-repo",
                               detail=f"config.json of {spec['config_repo']}: http {code}")
                else:
                    row.update(config_repo=spec["config_repo"], config_revision=rev)
            if "status" not in row:
                row["tokenizer_json_sha256"] = sha256(tokenizer_json(work, spec))
                if spec.get("tokenizer_config"):
                    path = os.path.join(src, spec.get("tokenizer_dir", ""), "tokenizer_config.json")
                    config = json.load(open(path, encoding="utf-8"))
                    config.update(spec["tokenizer_config"])
                    json.dump(config, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
                for name in spec.get("placeholders", []):
                    # a weight file whose presence selects the converter's model class; a vocab-only run never opens it
                    if name not in files:
                        row.update(status="no-source-repo", detail=f"the repo has no {name}")
                    open(os.path.join(src, os.path.basename(name)), "wb").close()
    json.dump({"repo": repo, "asked": spec.get("revision", "main"), "config_repo": spec.get("config_repo"), "layout": layout,
               "row": row}, open(done, "w"), indent=1)
    return row


# ---------------------------------------------------------------------------------------------------------------------
# 2. vocab-only GGUF

def python_env(python):
    p = subprocess.run([python, "-c", "import transformers, tokenizers; print('transformers', transformers.__version__, "
                                      "'tokenizers', tokenizers.__version__)"], capture_output=True, text=True)
    return p.stdout.strip() or "unknown"


def convert(work, spec, pythons):
    """Try each converter Python in turn. -> (gguf path, None, env) or (None, error text of the first Python, env)."""
    if spec.get("vocab"):
        return os.path.join(TREE, spec["vocab"]), None, None
    first = None
    for python in pythons:
        out, err = convert_with(work, spec, python)
        if out:
            return out, None, python_env(python)
        first = first or (err, python_env(python))
    return None, first[0], first[1]


def rewrite_pre(path, pre):
    """Replace tokenizer.ggml.pre in a vocab-only GGUF, keeping every other key and the key order. An empty pre drops
    the key: converters older than the pre-tokenizer names wrote none."""
    import gguf
    r = gguf.GGUFReader(path)
    w = gguf.GGUFWriter(path + ".tmp", arch=r.fields["general.architecture"].contents(), endianess=r.endianess)
    for name, f in r.fields.items():
        if name == "general.architecture" or name.startswith("GGUF.") or (name == "tokenizer.ggml.pre" and not pre):
            continue
        ty = f.types[0]
        sub = f.types[-1] if ty == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(name, pre if name == "tokenizer.ggml.pre" else f.contents(), ty, sub_type=sub)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.close()
    os.replace(path + ".tmp", path)


def convert_with(work, spec, python):
    pre = spec["pre"]
    src = os.path.join(work, "src", pre)
    out = os.path.join(work, "vocabs", f"ggml-vocab-{pre}.gguf")
    tag = hashlib.sha256(python.encode()).hexdigest()[:8]
    logf = os.path.join(work, "src", pre, f"convert-{tag}.log")
    okf = os.path.join(work, "src", pre, "convert.ok")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fresh = lambda p: os.path.exists(p) and os.path.getmtime(p) >= os.path.getmtime(os.path.join(src, "SOURCE.json"))  # noqa: E731
    if fresh(out) and fresh(okf):
        return (out, None) if open(okf).read() == python else (None, "converted by another Python")
    if fresh(logf) and not fresh(okf):
        return None, open(logf + ".err").read()
    if os.path.exists(out):
        os.remove(out)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    # --no-tokenizer-json: these vocabs are for the rebuilt route, which serves GGUFs without an embedded tokenizer.json
    p = subprocess.run([python, os.path.join(TREE, "convert_hf_to_gguf.py"), src, "--outfile", out, "--vocab-only",
                        "--no-tokenizer-json"] + spec.get("converter_args", []),
                       cwd=TREE, env=env, capture_output=True, text=True, timeout=1800)
    open(logf, "w").write(p.stdout + p.stderr)
    if p.returncode != 0 or not os.path.exists(out):
        lines = [ln for ln in (p.stdout + p.stderr).splitlines() if ln.strip()]
        at = next((i for i in range(len(lines) - 1, -1, -1) if re.match(r"^\w*(Error|Exception)\b|^ERROR", lines[i].strip())), len(lines) - 1)
        err = lines[at].strip() if lines else "no output"
        if err in ("AssertionError", "KeyError", "ValueError"):
            # a bare exception: the source line that raised it
            err += ": " + next((ln.strip() for ln in reversed(lines[:at]) if ln.strip(" ^~")), "")
        if os.path.exists(out):
            os.remove(out)
        open(logf + ".err", "w").write(err[:600])
        return None, err[:600]
    if spec.get("converted_pre"):
        if gguf_facts(out)["pre"] != spec["converted_pre"]:
            err = f"the converter names this tokenizer '{gguf_facts(out)['pre']}', not '{spec['converted_pre']}'"
            os.remove(out)
            open(logf + ".err", "w").write(err)
            return None, err
        rewrite_pre(out, spec.get("gguf_pre", spec["pre"]))
    open(okf, "w").write(python)
    return out, None


def gguf_facts(path):
    import gguf
    r = gguf.GGUFReader(path)

    def field(k):
        f = r.fields.get(k)
        return None if f is None else f.contents()

    return {
        "tokens": field("tokenizer.ggml.tokens"),
        "types": [int(t) for t in field("tokenizer.ggml.token_type") or []],
        "model": field("tokenizer.ggml.model"),
        "add_bos": field("tokenizer.ggml.add_bos_token"),
        "add_eos": field("tokenizer.ggml.add_eos_token"),
        "bos": field("tokenizer.ggml.bos_token_id"),
        "eos": field("tokenizer.ggml.eos_token_id"),
        "pre": field("tokenizer.ggml.pre") or "",
        "merges": field("tokenizer.ggml.merges") is not None,
    }


def llama_pre_defaults(pre):
    """add_bos/add_eos that llama-vocab.cpp sets for a pre-tokenizer name before it reads the GGUF's own keys."""
    src = open(os.path.join(TREE, "src", "llama-vocab.cpp"), encoding="utf-8").read()
    at = src.find(f'tokenizer_pre == "{pre}"') if pre else -1
    if at < 0:
        return False, False
    start = src.index(") {", at)
    block = src[start:src.index("} else", start)]
    return "add_bos = true" in block, "add_eos = true" in block


# ---------------------------------------------------------------------------------------------------------------------
# 3. src/llama-toks.cpp tables

def jdump(v):
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"))


def template(tok):
    """The half of a tokenizer.json a GGUF does not carry, as k_families strings."""
    model = tok["model"]
    members = ",".join(f"{jdump(k)}:{jdump(v)}" for k, v in model.items() if k not in ("vocab", "merges"))
    vocab = model.get("vocab", {})
    added = tok.get("added_tokens", [])
    in_vocab = sum(1 for a in added if vocab.get(a["content"]) == a["id"])
    return {
        "model": members,
        "normalizer": jdump(tok.get("normalizer")),
        "pre_tokenizer": jdump(tok.get("pre_tokenizer")),
        "post_processor": jdump(tok.get("post_processor")),
        "decoder": jdump(tok.get("decoder")),
        "added": len(added), "added_in_vocab_count": in_vocab,
        # hf lists some or all added tokens in model.vocab: the rebuilt vocab then lists all of them, to stay dense
        "added_in_vocab": in_vocab > 0,
    }


def raw(s):
    if ')json"' in s:
        raise ValueError("template text ends a C++ raw string")
    return f'R"json({s})json"'


def family_row(f):
    b = lambda v: "true" if v else "false"  # noqa: E731
    t = f["template"]
    out = f"    // {f['repo']}@{f['revision']} tokenizer.json, sha256 {f['tokenizer_json_sha256']}\n"
    if 0 < t["added_in_vocab_count"] < t["added"] and t["added_in_vocab"]:
        out += (f"    // model.vocab lists {t['added_in_vocab_count']} of the {t['added']} added tokens; the rebuilt vocab "
                "lists all of them to stay dense\n")
    out += "    {\n"
    out += f"        {jdump(f['pre'])}, {b(t['added_in_vocab'])}, {b(f['canary_special_text'])}, {b(f['space_to_metaspace'])},\n"
    for k in ("model", "normalizer", "pre_tokenizer", "post_processor", "decoder"):
        out += f"        {raw(t[k])},\n"
    if f.get("added_facts"):
        out += f"        {raw(jdump(f['added_facts']))},\n"
    out += "    },\n"
    return out


def variant_row(f):
    """A k_variants entry: the family row of a vocab whose tokenizer.json is not the one its pre-name's row is from."""
    lines = family_row(f).splitlines(keepends=True)
    at = lines.index("    {\n")
    return "".join(lines[:at]) + f"    {{ 0x{f['fingerprint']:016x}ull, {{\n" + "".join(lines[at + 1:-1]) + "    } },\n"


def verified_fingerprint(src, f):
    """The k_verified fingerprint of a family that is already served: the row of its pre-tokenizer that names its
    vocab, or its only row."""
    a, b = table_span(src, "const toks_verified k_verified[] = {")
    rows = re.findall(r"\{ " + re.escape(jdump(f["pre"])) + r", +0x([0-9a-f]{16})ull, (\"(?:[^\"\\]|\\.)*\") \}", src[a:b])
    named = [fp for fp, source in rows if os.path.basename(f["gguf"]) in json.loads(source)]
    if len(named) == 1 or len(rows) == 1:
        return int((named or [rows[0][0]])[0], 16)
    return None


def verified_row(f):
    return f"    {{ {jdump(f['pre'])}, 0x{f['fingerprint']:016x}ull, {jdump(f['source'])} }},\n"


def golden_rows(f):
    out = ""
    for text, ps, ids in f["golden"]:
        out += f"    {{ 0x{f['fingerprint']:016x}ull, {'true, ' if ps else 'false,'} {jdump(text)},\n"
        out += "      { " + ", ".join(str(i) for i in ids) + " } },\n"
    return out


def table_span(src, opener):
    a = src.index(opener)
    return a, src.index("\n};", a) + 1


def existing_family(src, pre):
    """-> (start, end, row text) of the k_families row for pre, with its leading comment lines, or None."""
    a, b = table_span(src, "const toks_family k_families[] = {")
    m = re.search(r"((?:    //[^\n]*\n)*)    \{\n        " + re.escape(jdump(pre)) + r", .*?\n    \},\n", src[a:b], re.S)
    return None if not m else (a + m.start(), a + m.end(), m.group(0))


def patch_tables(base, fams):
    """base llama-toks.cpp text plus each family's rows. k_families has one row per pre-tokenizer name: the first
    family of a name writes it, a family written again ("reverify": "row") replaces its own, and a family whose row
    is not the one its name already has (in the tree, or from an earlier family of this run) gets a k_variants entry
    instead, taken by fingerprint, so the vocabs the name already serves keep their row."""
    src = base
    body = lambda r: re.sub(r"^(?:    //[^\n]*\n)*", "", r)  # noqa: E731
    for f in fams:
        row = family_row(f)
        gone = existing_family(src, f["replaces_pre"]) if f.get("replaces_pre") else None
        if gone:
            src = src[:gone[0]] + src[gone[1]:]
        old = existing_family(src, f["pre"])
        f["variant"] = False
        if old and (f.get("already") or (f.get("reverify") and f["reverify"] != "row")):
            pass  # judged with the row it is served with
        elif old and f.get("reverify") == "row":
            if body(old[2]) != body(row):
                src = src[:old[0]] + row + src[old[1]:]
        elif old:
            if body(old[2]) != body(row):
                f["variant"] = True
                if f.get("fingerprint") is not None:
                    a, end = table_span(src, "const std::vector<toks_variant> k_variants = {")
                    if f"0x{f['fingerprint']:016x}ull" not in src[a:end]:
                        src = src[:end] + variant_row(f) + src[end:]
        else:
            _, end = table_span(src, "const toks_family k_families[] = {")
            src = src[:end] + row + src[end:]
        if f.get("fingerprint") is not None:
            a, end = table_span(src, "const toks_verified k_verified[] = {")
            if f"0x{f['fingerprint']:016x}ull" not in src[a:end]:
                src = src[:end] + verified_row(f) + src[end:]
            if f.get("golden"):
                a, end = table_span(src, "const std::vector<toks_golden> k_golden = {")
                if f"0x{f['fingerprint']:016x}ull" not in src[a:end]:
                    src = src[:end] + golden_rows(f) + src[end:]
    return src


def build(build_dir, jobs):
    p = subprocess.run(["cmake", "--build", build_dir, f"-j{jobs}", "--target", "test-tokenizer-toks", "test-tokenizer-0"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit("build failed:\n" + (p.stdout + p.stderr)[-4000:])


def load_report(build_dir, gguf_path, env=None):
    """What the build says when it loads the vocab."""
    p = subprocess.run([os.path.join(build_dir, "bin", "test-tokenizer-0"), gguf_path],
                       capture_output=True, text=True, errors="replace", env=dict(os.environ, **(env or {})))
    text = p.stdout + p.stderr
    rep = {"retyped": [int(x) for x in re.findall(r"control-looking token: +(\d+) ", text)], "kind": "no-report",
           # <|end|> ends up USER_DEFINED (the gpt-oss / solar-open rule); </s> ends up NORMAL again (gemma4, plamo, beam)
           "end_user_defined": "removing '<|end|>' token from EOG list" in text,
           "s_normal": "'</s>' is a normal token here" in text}
    for key in ("BOS", "EOS"):
        m = re.search(rf"print_info: {key} token += (\d+) ", text)
        rep[key.lower()] = int(m.group(1)) if m else None
    m = re.search(r"error loading model[^\n]*|unknown pre-tokenizer type[^\n]*|unknown tokenizer[^\n]*", text)
    if m:
        rep.update(kind="load-failed", diag=m.group(0))
    m = re.search(r"toks disagrees with the (native tokenizer|golden hf ids) on probe (\d+) \(parse_special = (\d)\)", text)
    if m:
        rep.update(kind="canary", against=m.group(1), probe=int(m.group(2)), parse_special=int(m.group(3)))
        return rep
    m = re.search(r"init_toks_impl: tokenizer backend = ([^\n]*)", text)
    if not m:
        m2 = re.search(r"toks setup failed \(([^\n]*)\); tokenizer backend = native", text)
        if m2:
            rep.update(kind="rebuild-refused", diag=m2.group(1))
        return rep
    line = m.group(1)
    m = re.match(r"native \(vocab fingerprint 0x([0-9a-f]{16}) is not verified", line)
    if m:
        rep.update(kind="unverified", fingerprint=int(m.group(1), 16))
    elif line.startswith("native (toks refused the rebuilt tokenizer: "):
        rep.update(kind="toks-refused", diag=line[len("native (toks refused the rebuilt tokenizer: "):-1])
    elif line.startswith("native ("):
        rep.update(kind="rebuild-refused", diag=line[len("native ("):-1])
    elif line.startswith("toks "):
        rep.update(kind="toks", backend=re.sub(r", ready in .*", "", line))
    return rep


# ---------------------------------------------------------------------------------------------------------------------
# 4. the Hugging Face reference and the challenge

def resolved_types(facts, report):
    """The token types that decide what parse_special = false matches, from the GGUF's own types and the re-typing
    llama-vocab does at load, in its order. A token the GGUF types USER_DEFINED stays USER_DEFINED when llama-vocab adds
    CONTROL to it by its text (deepseek-coder's FIM tokens, Laya's "</s>"): Hugging Face has it as a non-special added
    token, the rebuilt tokenizer keeps matching it, and tests/toks-fixtures/laya froze that. The native tokenizer does
    not match such a token then."""
    types = list(facts["types"])
    for i in report["retyped"]:
        if types[i] != USER_DEFINED:
            types[i] = CONTROL
    for i, tok in enumerate(facts["tokens"]):
        if tok in FORCED_USER_DEFINED or (tok == "<|end|>" and report.get("end_user_defined")):
            types[i] = USER_DEFINED
        elif tok == "</s>" and report.get("s_normal"):
            types[i] = NORMAL
    return types


MAX_RESPELLED = 64


def added_facts(tok, facts, report, metaspace):
    """Hugging Face's facts about the added tokens that the GGUF's token types and texts do not give
    (toks_family::added in src/llama-toks.cpp): [GGUF token text, letters] or [GGUF token text, letters, hf content].

    l, r, w: the added token's lstrip, rstrip, single_word. v: a token llama-vocab re-types as CONTROL by its text
    while the GGUF types it NORMAL and the tokenizer.json has no added token for it. A third member is the
    tokenizer.json's spelling of an added token whose text the converter rewrote (it stores decode(encode(content)));
    U+2581 runs stored as spaces are left to space_to_metaspace when they are the only rewrites."""
    toks, types = facts["tokens"], facts["types"]
    added = {a["id"]: a for a in tok.get("added_tokens", [])}
    out, respelled = [], 0
    for i, a in sorted(added.items()):
        if i >= len(toks):
            continue
        letters = "".join(c for c, k in (("l", "lstrip"), ("r", "rstrip"), ("w", "single_word")) if a.get(k))
        row = [toks[i], letters]
        if toks[i] != a["content"] and not metaspace:
            row.append(a["content"])
            respelled += 1
        if letters or len(row) == 3:
            out.append(row)
    if respelled > MAX_RESPELLED:
        out = [r[:2] for r in out if r[1]]
    final = resolved_types(facts, report)
    for i in sorted(set(report["retyped"])):
        if i not in added and types[i] == NORMAL and final[i] == CONTROL:
            out.append([toks[i], "v"])
    return out


def loaded_reference(src_dir, plain_path, pythons):
    """The tokenizer transformers loads for a model, for one whose tokenizer_config.json adds added tokens or changes
    their flags: what the model is trained and served with is that tokenizer, not tokenizer.json read alone.
    Writes the loaded fast tokenizer's backend (AutoTokenizer.from_pretrained(dir).backend_tokenizer) to
    <src_dir>/loaded-tokenizer.json. -> (path, None, facts) or (None, why it cannot be the reference, None).

    Held unless: at least two transformers versions (the converter Pythons) load it, and the file the first loads
    has the normalizer, pre-tokenizer, model and decoder of tokenizer.json, so differs from it in added tokens only. The
    caller then requires the versions to give the same ids on every text it checks, and the loaded tokenizer and the
    plain file to give the same ids on every text that holds none of the tokens only the loaded one has."""
    if len(pythons) < 2:
        return None, "the loaded-tokenizer reference needs two converter Pythons (two transformers versions)", None
    from tokenizers import Tokenizer
    # both files as tokenizers 0.23.2 writes them, so that spellings of one thing (merges as strings or as pairs, a
    # member left at its default) do not count as a difference
    written = lambda path: json.loads(Tokenizer.from_file(path).to_str())  # noqa: E731
    plain = written(plain_path)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    paths, versions = [], []
    for i, python in enumerate(pythons):
        out = os.path.join(src_dir, "loaded-tokenizer.json" if i == 0 else f"loaded-tokenizer-{i}.json")
        p = subprocess.run([python, "-c", "import sys, transformers; from transformers import AutoTokenizer; "
                            "t = AutoTokenizer.from_pretrained(sys.argv[1]); open(sys.argv[2], 'w', encoding='utf-8')"
                            ".write(t.backend_tokenizer.to_str()); print(transformers.__version__)", src_dir, out],
                           env=env, capture_output=True, text=True, timeout=600)
        if p.returncode != 0:
            return None, f"transformers under {python_env(python)} does not load the tokenizer: " + (p.stderr.strip().splitlines() or ["?"])[-1][:200], None
        loaded = written(out)
        # the first Python's file is the reference and gives the family its template; the other version is held to
        # it by ids alone (transformers 5 writes a ByteLevel trim_offsets that changes offsets, not ids)
        for k in ("normalizer", "pre_tokenizer", "decoder", "model") if i == 0 else ():
            if loaded.get(k) != plain.get(k):
                return None, f"the tokenizer transformers {p.stdout.strip()} loads has another {k} than tokenizer.json", None
        paths.append(out)
        versions.append(p.stdout.strip())
    loaded = written(paths[0])
    key = lambda a: (a["id"], a["content"], a["special"], a["lstrip"], a["rstrip"], a["single_word"], a["normalized"])  # noqa: E731
    in_plain = {key(a) for a in plain.get("added_tokens", [])}
    only = [a["content"] for a in loaded.get("added_tokens", []) if key(a) not in in_plain]
    gone = len(in_plain - {key(a) for a in loaded.get("added_tokens", [])})
    return paths[0], None, {"versions": versions, "paths": paths, "plain": plain_path, "config_only": only,
                            "note": f"the tokenizer transformers loads ({' and '.join(versions)}, the same ids): "
                                    f"{len(only)} added tokens are not in tokenizer.json as it loads them"
                                    + (f", {gone} of tokenizer.json's are not loaded as written" if gone else "")}


def loaded_reference_holds(loaded, texts):
    """The two conditions on ids. -> None, or why the loaded tokenizer cannot be the reference."""
    from tokenizers import Tokenizer
    a, b = (Tokenizer.from_file(p) for p in loaded["paths"][:2])
    plain = Tokenizer.from_file(loaded["plain"])
    for tk in (a, b, plain):
        tk.no_truncation()
        tk.no_padding()
    for t in texts:
        ids = a.encode(t, add_special_tokens=False).ids
        if ids != b.encode(t, add_special_tokens=False).ids:
            return f"transformers {loaded['versions'][0]} and {loaded['versions'][1]} load tokenizers that differ on {t[:60]!r}"
        if not any(tok in t for tok in loaded["config_only"]) and ids != plain.encode(t, add_special_tokens=False).ids:
            return f"the loaded tokenizer and tokenizer.json differ on {t[:60]!r}, which holds no token only the loaded one has"
    return None


def config_disagreement(src_dir, tok):
    """transformers re-adds each added token with the flags of tokenizer_config.json's added_tokens_decoder. When those
    differ from the tokenizer.json's, the file alone is not the tokenizer the model is used with.
    -> the first difference in content, lstrip, rstrip or single_word, or None."""
    path = os.path.join(src_dir, "tokenizer_config.json")
    if not os.path.exists(path):
        return None
    try:
        dec = json.load(open(path, encoding="utf-8")).get("added_tokens_decoder") or {}
    except ValueError:
        return None
    for a in tok.get("added_tokens", []):
        d = dec.get(str(a["id"]))
        for k in ("content", "lstrip", "rstrip", "single_word") if isinstance(d, dict) else ():
            if k in d and d[k] != a.get(k):
                return (f"added token {a['id']} {a['content']!r}: {k} is {jdump(a.get(k))} in tokenizer.json and "
                        f"{jdump(d[k])} in tokenizer_config.json")
    return None


class Reference:
    """Hugging Face tokenizers on the family's own tokenizer.json, with the two llama rules."""

    def __init__(self, tok_path, facts, report, pre):
        import tokenizers
        from tokenizers import Tokenizer
        if tokenizers.__version__ != REFERENCE_VERSION:
            sys.exit(f"the reference is tokenizers {REFERENCE_VERSION}, this Python has {tokenizers.__version__}")
        hf = json.load(open(tok_path, encoding="utf-8"))
        self.plain_tk = Tokenizer.from_str(json.dumps(hf))
        types = resolved_types(facts, report)
        rule = json.loads(json.dumps(hf))
        self.flips = []
        for a in rule["added_tokens"]:
            ty = types[a["id"]] if a["id"] < len(types) else None
            want = None if ty is None else (ty in (CONTROL, UNKNOWN))
            if ty in (CONTROL, UNKNOWN, USER_DEFINED) and want != a["special"]:
                self.flips.append(a["content"])
                a["special"] = want
        self.r2_tk = Tokenizer.from_str(json.dumps(rule))
        self.r2_tk.encode_special_tokens = True
        d_bos, d_eos = llama_pre_defaults(pre)
        self.add_bos = bool(facts["add_bos"]) if facts["add_bos"] is not None else d_bos
        self.add_eos = bool(facts["add_eos"]) if facts["add_eos"] is not None else d_eos
        # the ids llama-vocab ends up with: the GGUF's, or its defaults for the tokenizer model
        self.bos = [report["bos"]] if self.add_bos else []
        self.eos = [report["eos"]] if self.add_eos else []
        if None in self.bos + self.eos:
            raise ValueError("llama-vocab adds a BOS or EOS token for this vocab but has no id for it")
        self.added = hf.get("added_tokens", [])
        # tokens the GGUF types as added (llama_tokenize matches them whole) that tokenizer.json does not list as added
        listed = {a["id"] for a in self.added}
        self.gguf_only_added = [facts["tokens"][i] for i, ty in enumerate(types)
                                if ty in (CONTROL, UNKNOWN, USER_DEFINED) and i not in listed]

    def ids(self, mode, text):
        if mode == "nonspecial":
            return self.r2_tk.encode(text, add_special_tokens=False).ids
        plain = self.plain_tk.encode(text, add_special_tokens=False).ids
        return plain if mode == "plain" else self.bos + plain + self.eos

    def rows(self, texts):
        return {m: [self.ids(m, t) for t in texts] for m in MODES}


def vocab_differences(tok_path, facts):
    """Where the GGUF's token texts are not this tokenizer.json's.
    -> (count, first difference, space_to_metaspace, the first 8 (hf text, GGUF text) pairs).

    space_to_metaspace: every difference is an hf token made only of U+2581 that the GGUF stores as a run of spaces,
    which src/llama-toks.cpp maps back (toks_family::space_to_metaspace).
    """
    hf = json.load(open(tok_path, encoding="utf-8"))
    want = dict((i, t) for t, i in hf["model"].get("vocab", {}).items())
    for a in hf.get("added_tokens", []):
        want[a["id"]] = a["content"]
    toks = facts["tokens"]
    n, first, spaces, pairs = 0, None, True, []
    for i in sorted(want):
        got = toks[i] if i < len(toks) else None
        if got != want[i]:
            n += 1
            if len(pairs) < 8:
                pairs.append((want[i], got or ""))
            first = first or (f"hf id {i} ({want[i]!r}) is past the GGUF's {len(toks)} tokens" if got is None
                              else f"id {i}: hf {want[i]!r}, GGUF {got!r}")
            spaces = spaces and got is not None and set(want[i]) == {"\u2581"} and got == " " * len(want[i])
    return n, first, bool(n) and spaces, pairs


def special_texts(ref, diff_pairs, fact_rows=(), retyped=()):
    """Seeded strings: one from the family's own added tokens (glued to text, alone, doubled and around whitespace),
    one from the tokens whose text the GGUF stores differently, in both spellings, and one from the tokens of the
    family's added-token facts (those with lstrip, rstrip or single_word, and the ordinary vocabulary tokens that
    llama-vocab re-types as control tokens) and the other tokens llama-vocab re-types, each inside text and with
    whitespace on either side. Every family of a challenge is judged on every text, so these are kept short;
    own_token_texts() covers all added tokens before a family passes."""
    out = []
    added = sorted(ref.added, key=lambda a: a["id"])
    if added:
        n = len(added)
        pick = sorted({0, 1, n // 3, (2 * n) // 3, n - 2, n - 1} & set(range(n)))
        toks = [added[i]["content"] for i in pick]
        out.append("".join(f"x{t}y {t} " for t in toks) + "".join(f" {t}\n{t}{t}  " for t in toks[:2]) + "end")
    if diff_pairs:
        out.append("".join(f"a{hf}b {hf} {gg} c{gg}d " for hf, gg in diff_pairs))
    fact_toks = [r[2] if len(r) == 3 else r[0] for r in fact_rows]
    fact_toks = (fact_toks + [t for t in retyped if t not in fact_toks])[:12]
    if fact_toks:
        out.append("".join(f"a {t} b{t}c\n{t}\n \t{t}  {t}{t} d" for t in fact_toks) + " end")
    if ref.gguf_only_added:
        # tokens the GGUF types as added that tokenizer.json does not list as added
        n = len(ref.gguf_only_added)
        pick = sorted({0, 1, n // 3, (2 * n) // 3, n - 2, n - 1} & set(range(n)))
        text = "".join(f"x{t}y {t} " for t in (ref.gguf_only_added[i] for i in pick)) + "end"
        if text not in out:
            out.append(text)
    return out


def own_token_texts(ref):
    """Survey only, not frozen: every added token of the family and every token only the GGUF types as added, glued to
    text and alone, twelve tokens a text."""
    toks = [a["content"] for a in sorted(ref.added, key=lambda a: a["id"])] + ref.gguf_only_added
    return ["".join(f"x{t}y {t} " for t in toks[i:i + 12]) for i in range(0, len(toks), 12)]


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


def write_texts(path, texts):
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(texts)))
        for t in texts:
            f.write(struct.pack("<I", len(t)))
            f.write(t)


def write_ids(path, rows):
    with open(path, "wb") as f:
        for ids in rows:
            f.write(struct.pack("<I", len(ids)))
            f.write(struct.pack(f"<{len(ids)}I", *ids))


def judge(build_dir, scratch, name, gguf_path, texts, rows, expect="toks", env=None):
    """Run test-tokenizer-toks on texts/rows. -> {ok, backend, misses: {mode: (count, first)}, out}."""
    shutil.rmtree(scratch, ignore_errors=True)
    os.makedirs(os.path.join(scratch, "expected"))
    write_texts(os.path.join(scratch, "corpus.bin"), [t.encode("utf-8") for t in texts])
    for mode in MODES:
        write_ids(os.path.join(scratch, "expected", f"{name}_{mode}.bin"), rows[mode])
    p = subprocess.run([os.path.join(build_dir, "bin", "test-tokenizer-toks"), scratch, name, gguf_path, expect],
                       capture_output=True, text=True, errors="replace", env=dict(os.environ, **(env or {})))
    out = p.stdout + p.stderr
    misses = {}
    for mode in MODES:
        m = re.search(rf"^  {mode} +\(add_special=\d, parse_special=\d\): (\d+)/(\d+) exact(?:, first miss at text (\d+))?", out, re.M)
        if m:
            misses[mode] = (int(m.group(2)) - int(m.group(1)), None if m.group(3) is None else int(m.group(3)))
    b = re.search(r"backend = (.*), \d+ texts", out)
    return {"ok": p.returncode == 0, "misses": misses, "backend": b.group(1) if b else "", "out": out}


def minimize(build_dir, scratch, name, gguf_path, ref, mode, text, env=None, budget=80):
    """Shrink a failing text (delta debugging over code points); each round is one run of the judged binary."""

    def first_failing(cands):
        rows = {m: [ref.ids(m, c) for c in cands] for m in MODES}
        r = judge(build_dir, scratch, name, gguf_path, cands, rows, env=env)
        return r["misses"].get(mode, (0, None))[1]

    s, n = text, 2
    while len(s) >= 2 and budget > 0:
        budget -= 1
        size = max(1, len(s) // n)
        parts = [s[i:i + size] for i in range(0, len(s), size)]
        comps = ["".join(parts[:i] + parts[i + 1:]) for i in range(len(parts))] if len(parts) > 2 else []
        cands = sorted({c for c in parts + comps if c and c != s}, key=lambda c: (len(c), c))
        i = first_failing(cands) if cands else None
        if i is not None:
            s, n = cands[i], 2
        elif size == 1:
            break
        else:
            n = min(len(s), n * 2)
    return s


def base_texts(max_bytes, n_long):
    """The slice of the pinned in-tree corpus every new challenge starts from."""
    src = os.path.join(TREE, "tests", "toks-fixtures", "families-2")
    texts = read_texts(os.path.join(src, "corpus.bin"))
    longs = [t for t in texts if len(t) > 1024][:n_long]
    keep = [t for t in texts if len(t) <= max_bytes or t in longs]
    info = {"toks-challenge-families-2": {"corpus_sha256": sha256(os.path.join(src, "corpus.bin")),
                                          "root": sha256(os.path.join(src, "SHA256SUMS"))}}
    return [t.decode("utf-8") for t in keep], info


def write_challenge(out, challenge, texts, n_base, sources, selection, fams, specs):
    if os.path.exists(out):
        sys.exit(f"{out} exists: a frozen challenge is never rewritten in place")
    os.makedirs(os.path.join(out, "expected"))
    os.makedirs(os.path.join(out, "tools"))
    write_texts(os.path.join(out, "corpus.bin"), [t.encode("utf-8") for t in texts])
    families = []
    for f in fams:
        rows = f["ref"].rows(texts)
        files = {}
        for mode in MODES:
            rel = f"expected/{f['name']}_{mode}.bin"
            write_ids(os.path.join(out, rel), rows[mode])
            files[mode] = {"file": rel, "sha256": sha256(os.path.join(out, rel))}
        families.append({
            "name": f["name"], "pre": f["pre"], "gguf": os.path.basename(f["gguf"]), "gguf_sha256": sha256(f["gguf"]),
            "gguf_in_tree": bool(f["in_tree"]),
            "hf_repo": f["repo"], "hf_revision": f["revision"], "hf_tokenizer_sha256": f["tokenizer_json_sha256"],
            "reference": f["loaded_reference"]["note"] if f.get("loaded_reference") else "tokenizer.json",
            "fingerprint": f"0x{f['fingerprint']:016x}",
            "canary": "golden" if f.get("golden") or "(golden canary)" in f["loaded"] else "native",
            "native_passes": not f["native_fails"],
            "added_facts": f.get("added_facts") or [],
            "expected": files,
            "rules": {
                "nonspecial": {"rule": "R2-gguf-special-labels", "flips_special_on": f["ref"].flips},
                "llama_default": {"rule": "R1-llama-bos-eos", "add_bos": f["ref"].add_bos, "add_eos": f["ref"].add_eos},
            },
        })
    shutil.copy(os.path.abspath(__file__), os.path.join(out, "tools", os.path.basename(__file__)))
    # the specs that reproduce this challenge's families, with every revision pinned
    with open(os.path.join(out, "tools", "specs.json"), "w") as fh:
        json.dump(specs, fh, indent=1)
        fh.write("\n")
    shutil.copy(os.path.join(TREE, "tests", "toks-fixtures", "families-2", "check.cmake"), os.path.join(out, "check.cmake"))
    manifest = {
        "challenge": challenge,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "derived_from": {"corpora": sources, "texts": len(texts), "base_texts": n_base,
                         "family_special_token_texts": len(texts) - n_base, "selection": selection},
        "reference": {"engine": "huggingface tokenizers", "version": REFERENCE_VERSION},
        "generator": {"script": os.path.basename(__file__), "sha256": sha256(os.path.abspath(__file__))},
        "modes": MODES,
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
    root = sha256(os.path.join(out, "SHA256SUMS"))
    # the vocabs that are not in the tree: toks_family.py vocabs rebuilds them from tools/specs.json and checks these
    external = sorted((os.path.basename(f["gguf"]), sha256(f["gguf"])) for f in fams if not f["in_tree"])
    if external:
        with open(os.path.join(out, "VOCAB_SHA256SUMS"), "w") as fh:
            for name, digest in external:
                fh.write(f"{digest}  {name}\n")
    # the test list tests/CMakeLists.txt includes: family, pre, vocab, vocab sha256, where the vocab lives, native-fails
    with open(os.path.join(out, "families.cmake"), "w") as fh:
        fh.write(f"# Generated by tools/{os.path.basename(__file__)} with the challenge; tests/CMakeLists.txt includes it.\n")
        fh.write("# toks_challenge_family(<family> <pre> <vocab gguf> <vocab sha256> <models|external> <native-fails|native-passes>)\n")
        for f in fams:
            fh.write(f"toks_challenge_family({f['name']} \"{f['pre']}\" {os.path.basename(f['gguf'])} {sha256(f['gguf'])} "
                     f"{'models' if f['in_tree'] else 'external'} {'native-fails' if f['native_fails'] else 'native-passes'})\n")
    return root


# ---------------------------------------------------------------------------------------------------------------------
# the survey

def survey(args):
    specs = json.load(open(args.specs))
    work = os.path.abspath(args.work)
    build_dir = os.path.abspath(args.build)
    scratch = os.path.join(work, "scratch")
    cpp = os.path.join(TREE, "src", "llama-toks.cpp")
    base = subprocess.run(["git", "-C", TREE, "show", f"{args.base_ref}:src/llama-toks.cpp"], capture_output=True,
                          text=True, check=True).stdout
    matrix, fams = {}, []
    if args.land:
        # a family's name is its ctest name: it must not be one an earlier challenge or tests/CMakeLists.txt uses
        taken = set(re.findall(r"^\s*llama_test_toks\w*\((\S+)\s", open(os.path.join(TREE, "tests", "CMakeLists.txt")).read(), re.M))
        fixtures = os.path.join(TREE, "tests", "toks-fixtures")
        for d in sorted(os.listdir(fixtures)):
            if os.path.exists(os.path.join(fixtures, d, "families.cmake")):
                taken |= set(re.findall(r"^toks_challenge_family\((\S+) ", open(os.path.join(fixtures, d, "families.cmake")).read(), re.M))
        names = [s.get("name", s["pre"]) for s in specs]
        clash = sorted(n for n in set(names) if n in taken or names.count(n) > 1)
        if clash:
            sys.exit("family names already in use (give the spec another \"name\"): " + ", ".join(clash))

    def prepare(spec):
        row = fetch(work, spec)
        return row, (None, None, None) if "status" in row else convert(work, spec, args.converter_python)

    # downloads and conversions are independent of each other and of the build
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs // 2)) as pool:
        prepared = list(pool.map(prepare, specs))

    for spec, (row, (gguf_path, err, conv_env)) in zip(specs, prepared):
        pre = spec["pre"]
        row = dict(row, pre=pre)
        if spec.get("note"):
            row["note"] = spec["note"]
        matrix[pre] = row
        if "status" in row:
            log(f"{pre}: {row['status']} {row.get('detail', '')}")
            continue
        tok_path = tokenizer_json(work, spec)
        tok = json.load(open(tok_path, encoding="utf-8"))
        if conv_env:
            row["converter"] = conv_env
        if err:
            row.update(status="convert-failed", detail=err)
            log(f"{pre}: convert-failed {err}")
            continue
        facts = gguf_facts(gguf_path)
        row["gguf_sha256"] = sha256(gguf_path)
        row["gguf_pre"] = facts["pre"]
        if tok["model"].get("type", "BPE") != "BPE" or facts["model"] not in ("gpt2", "gemma4", "whitespace") or not facts["merges"]:
            row.update(status="not-bpe", detail=f"tokenizer.json model type {tok['model'].get('type')}, GGUF tokenizer "
                                                f"model {facts['model']}: the toks route only serves BPE vocabs")
            log(f"{pre}: {row['status']} {row['detail']}")
            continue
        if facts["pre"] != spec.get("gguf_pre", pre):
            row.update(status="convert-failed", detail=f"the converter names this tokenizer '{facts['pre']}', not '{pre}'")
            log(f"{pre}: {row['status']} {row['detail']}")
            continue
        loaded = None
        if spec.get("reference") == "loaded":
            path, why, loaded = loaded_reference(os.path.dirname(tok_path), tok_path, args.converter_python)
            if why:
                row.update(status="hf-files-disagree", detail=why)
                log(f"{pre}: {row['status']} {row['detail']}")
                continue
            tok_path, tok = path, json.load(open(path, encoding="utf-8"))
            row["reference"] = loaded["note"]
        disagree = None if loaded else config_disagreement(os.path.dirname(tok_path), tok)
        if disagree:
            row.update(status="hf-files-disagree", detail=disagree)
            log(f"{pre}: {row['status']} {row['detail']}")
            continue
        n_diff, first_diff, metaspace, diff_pairs = vocab_differences(tok_path, facts)
        if n_diff:
            row["vocab_note"] = (f"{n_diff} GGUF token texts are not the tokenizer.json's (first: {first_diff})"
                                 + ("; all are U+2581 runs stored as spaces, mapped back by space_to_metaspace" if metaspace else ""))
        t = template(tok)
        size = sum(len(t[k]) for k in ("model", "normalizer", "pre_tokenizer", "post_processor", "decoder"))
        if size > MAX_TEMPLATE:
            row.update(status="template-too-large", detail=f"{size} bytes of template")
            continue
        fams.append({"pre": facts["pre"], "name": spec.get("name", pre), "key": pre, "repo": row["repo"],
                     "revision": row["revision"], "tokenizer_json_sha256": row["tokenizer_json_sha256"],
                     "tok_path": tok_path, "gguf": gguf_path, "in_tree": bool(spec.get("vocab")), "facts": facts,
                     "template": t, "replaces_pre": spec.get("replaces_pre"), "canary_special_text": True,
                     "tok": tok, "reverify": spec.get("reverify"), "loaded_reference": loaded,
                     "space_to_metaspace": metaspace, "diff_pairs": diff_pairs, "fingerprint": None, "golden": None,
                     "source": (spec["vocab"] if spec.get("vocab")
                                else os.path.basename(gguf_path) + " sha256 " + row["gguf_sha256"][:16])
                     + f" ({row['repo']}@{row['revision'][:8]})"})

    def settle(f, status, **kw):
        matrix[f["key"]].update(status=status, **kw)
        f["dead"] = True
        log(f"{f['key']}: {status} {kw.get('detail', '')}")

    live = lambda: [f for f in fams if not f.get("dead")]  # noqa: E731

    # fingerprints: the build logs them for a family without a verified entry. The same load says which tokens
    # llama-vocab re-types, which the added-token facts need.
    open(cpp, "w").write(patch_tables(base, live()))
    build(build_dir, args.jobs)
    for f in live():
        rep = load_report(build_dir, f["gguf"])
        f["report"] = rep
        if rep["kind"] == "unverified":
            f["fingerprint"] = rep["fingerprint"]
            same = next((o for o in live() if o is not f and o.get("fingerprint") == rep["fingerprint"]
                         and o["tokenizer_json_sha256"] == f["tokenizer_json_sha256"]), None)
            if same:
                # the same tokenizer.json and the same vocab fingerprint as an earlier spec: one entry serves both
                settle(f, "same-vocab", detail=f"as {same['key']}", fingerprint=f"0x{rep['fingerprint']:016x}")
        elif rep["kind"] in ("toks", "canary") and f["reverify"]:
            f["fingerprint"] = verified_fingerprint(base, f)
            if f["fingerprint"] is None:
                settle(f, "rebuild-refused", detail="reverify: no k_verified row names this vocab")
        elif rep["kind"] == "toks":
            # served already by an entry in the tree: still judged against its own tokenizer.json below
            f["already"] = f["loaded"] = rep["backend"]
        else:
            settle(f, "rebuild-refused" if rep["kind"] != "load-failed" else "convert-failed", detail=rep.get("diag", rep["kind"]))
    for f in live():
        # a family judged again with the row it has keeps what that row says
        f["added_facts"] = [] if f.get("already") or (f["reverify"] and f["reverify"] != "row") else \
            added_facts(f["tok"], f["facts"], f["report"], f["space_to_metaspace"])
        f["retyped_texts"] = [f["facts"]["tokens"][i] for i in sorted(set(f["report"]["retyped"]))]
        if f["added_facts"]:
            matrix[f["key"]]["added_facts"] = f["added_facts"]

    # load: toks's own verdict on the rebuilt tokenizer, then the canary
    for _ in range(5):
        open(cpp, "w").write(patch_tables(base, live()))
        build(build_dir, args.jobs)
        again = False
        for f in live():
            if f.get("loaded"):
                continue
            rep = load_report(build_dir, f["gguf"])
            if rep["kind"] == "toks":
                f["loaded"] = rep["backend"]
            elif rep["kind"] == "toks-refused":
                settle(f, "toks-refused", detail=rep["diag"])
            elif rep["kind"] == "rebuild-refused" and "repeats another token's text" in rep["diag"] and f["template"]["added_in_vocab"] \
                    and f["template"]["added_in_vocab_count"] < f["template"]["added"] and not f.get("tried_sparse"):
                f["tried_sparse"] = True
                f["template"]["added_in_vocab"] = False
                again = True
            elif rep["kind"] == "canary" and rep["against"] == "native tokenizer":
                if rep["probe"] >= len(PROBES) and rep["parse_special"] == 0 and f["canary_special_text"]:
                    f["canary_special_text"] = False
                else:
                    # the native tokenizer and toks disagree: hf decides, through golden ids for the probes
                    ref = Reference(f["tok_path"], f["facts"], f["report"], f["pre"])
                    f["golden"] = [(p, ps, ref.ids("plain" if ps else "nonspecial", p)) for p in PROBES for ps in (True, False)]
                    f["canary_note"] = f"native disagrees with toks on probe {rep['probe']} (parse_special = {rep['parse_special']})"
                again = True
            elif rep["kind"] == "canary":
                settle(f, "ids-differ", detail=f"toks disagrees with the hf ids on canary probe {rep['probe']} "
                                               f"(parse_special = {rep['parse_special']})",
                       failing_text=PROBES[rep["probe"]], minimized=False)
            else:
                settle(f, "rebuild-refused", detail=rep.get("diag", rep["kind"]))
        if not again:
            break

    # the candidate challenge
    texts, sources = base_texts(args.max_text_bytes, args.long_texts)
    n_base = len(texts)
    for f in live():
        try:
            f["ref"] = Reference(f["tok_path"], f["facts"], f["report"], f["pre"])
        except ValueError as e:
            settle(f, "rebuild-refused", detail=str(e))
    for f in live():
        for t in special_texts(f["ref"], f["diff_pairs"], f["added_facts"], f["retyped_texts"]):
            if t not in texts:
                texts.append(t)
    for f in live():
        ref = f["ref"]
        rows = ref.rows(texts)
        own = own_token_texts(ref)
        if f["loaded_reference"]:
            why = loaded_reference_holds(f["loaded_reference"], texts + own + list(PROBES))
            if why:
                settle(f, "hf-files-disagree", detail=why)
                continue
        failed = None
        for label, tx, env in (("the candidate challenge, whole", texts, None),
                               ("the candidate challenge, in 1 KiB parts", texts, {"ACI_TOKS_CHUNK_BYTES": "1024"}),
                               ("every added token of the family", own, None)):
            if not tx:
                continue
            rw = rows if tx is texts else ref.rows(tx)
            r = judge(build_dir, scratch, f["name"], f["gguf"], tx, rw, env=env)
            if not r["ok"]:
                failed = (label, tx, rw, env, r)
                break
        if failed:
            label, tx, rw, env, r = failed
            mode = next((m for m in MODES if r["misses"].get(m, (0, None))[0]), None)
            if mode is None:
                settle(f, "ids-differ", detail=f"test-tokenizer-toks failed on {label}: " + r["out"].strip().splitlines()[-1])
                continue
            order = sorted(range(len(tx)), key=lambda i: len(tx[i]))
            r2 = judge(build_dir, scratch, f["name"], f["gguf"], [tx[i] for i in order],
                       {m: [rw[m][i] for i in order] for m in MODES}, env=env)
            text = tx[order[r2["misses"][mode][1]]]
            small = minimize(build_dir, scratch, f["name"], f["gguf"], ref, mode, text, env=env)
            settle(f, "ids-differ", detail=f"{r['misses'][mode][0]} of {len(tx)} texts differ in mode {mode} ({label})",
                   mode=mode, failing_text=small, minimized=True, hf_ids=ref.ids(mode, small))
            continue
        if f.get("already"):
            settle(f, "already-verified", detail=f["already"] + "; exact on the candidate challenge and its own added tokens",
                   added_tokens_judged=len(ref.added))
            continue
        if f.get("variant"):
            matrix[f["key"]]["variant_of"] = f["pre"]
        nat = judge(build_dir, scratch, f["name"], f["gguf"], texts, rows, expect="native-fails")
        f["native_fails"] = nat["ok"]
        matrix[f["key"]].update(status="verified-now", backend=f["loaded"], fingerprint=f"0x{f['fingerprint']:016x}",
                                canary="golden: " + f["canary_note"] if f.get("golden") else
                                "golden" if "(golden canary)" in f["loaded"] else "native",
                                canary_special_text=f["canary_special_text"],
                                native_misses=sum(c for c, _ in nat["misses"].values()),
                                added_tokens_judged=len(ref.added),
                                gguf_in_tree=f["in_tree"])
        log(f"{f['key']}: verified-now ({f['loaded']}; native misses {matrix[f['key']]['native_misses']})")

    passed = live()
    if args.land and passed:
        open(cpp, "w").write(patch_tables(base, passed))
        build(build_dir, args.jobs)
        out = os.path.join(TREE, "tests", "toks-fixtures", args.land)
        keep = texts[:n_base]
        for f in passed:
            for t in special_texts(f["ref"], f["diff_pairs"], f["added_facts"], f["retyped_texts"]):
                if t not in keep:
                    keep.append(t)
        selection = (f"texts of toks-fixtures/families-2 of at most {args.max_text_bytes} bytes plus its first "
                     f"{args.long_texts} over 1 KiB, in order, then for each family one seeded string built from its "
                     "own added tokens, one from the tokens whose text its GGUF stores differently, if any, one "
                     "from the tokens of its added-token facts, if any, and one from the tokens its GGUF types as "
                     "added that tokenizer.json does not list as added, if any")
        pinned = [dict({k: v for k, v in s.items() if k != "note"}, revision=matrix[s["pre"]]["revision"],
                       **({"config_revision": matrix[s["pre"]]["config_revision"]} if s.get("config_repo") else {}))
                  for s in specs if any(f["key"] == s["pre"] for f in passed)]
        root = write_challenge(out, "aci-cpp-toks-" + args.land, keep, n_base, sources, selection, passed, pinned)
        log(f"{args.land}: {len(passed)} families, {len(keep)} texts")
        log(f"tests/CMakeLists.txt: toks_generated_challenge({args.land} {root})")
    else:
        open(cpp, "w").write(base)
        log("llama-toks.cpp restored (no --land, or nothing to land)")

    vocabs = os.path.join(work, "vocabs")
    if os.path.isdir(vocabs):
        with open(os.path.join(vocabs, "SHA256SUMS"), "w") as fh:
            for name in sorted(os.listdir(vocabs)):
                if name.endswith(".gguf"):
                    fh.write(f"{sha256(os.path.join(vocabs, name))}  {name}\n")

    if args.out:
        counts = {}
        for r in matrix.values():
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        json.dump({"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "reference": f"huggingface tokenizers {REFERENCE_VERSION}", "counts": counts,
                   "families": [matrix[s["pre"]] for s in specs]},
                  open(args.out, "w"), indent=1, ensure_ascii=False)
        log(json.dumps(counts))


def vocabs(args):
    """Rebuild the vocabs of a landed challenge from its pinned specs and compare them with the pinned sha256s.
    Anything short of every vocab, byte for byte, is an error: a download or conversion that fails is named, never
    skipped."""
    specs = [s for s in json.load(open(args.specs)) if not s.get("vocab")]  # a vocab in the tree is not rebuilt
    work = os.path.abspath(args.work)
    want = dict(reversed(ln.split("  ", 1)) for ln in open(args.check).read().splitlines() if ln.strip())
    bad = []

    def one(spec):
        row = fetch(work, spec)
        if "status" in row:
            return f"{spec['pre']}: {row['status']}: {row.get('detail', '')}"
        if row["revision"] != spec.get("revision"):
            return f"{spec['pre']}: the spec does not pin a revision (got {row['revision']})"
        path, err, env = convert(work, spec, args.converter_python)
        if err:
            return f"{spec['pre']}: convert-failed: {err}"
        name = os.path.basename(path)
        got = sha256(path)
        if want.get(name) != got:
            return f"{spec['pre']}: {name} is {got}, pinned {want.get(name)} (converted with {env})"
        log(f"{name}: ok ({env})")
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs // 2)) as pool:
        bad = [b for b in pool.map(one, specs) if b]
    made = {f"ggml-vocab-{s['pre']}.gguf" for s in specs}
    bad += [f"{name}: pinned in {args.check} but not in {args.specs}" for name in sorted(set(want) - made)]
    if bad:
        sys.exit("vocabs that were not reproduced:\n  " + "\n  ".join(bad))
    log(f"{len(want)} vocabs reproduced byte for byte in {os.path.join(work, 'vocabs')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("survey")
    s.add_argument("--specs", required=True)
    s.add_argument("--work", required=True)
    s.add_argument("--out")
    s.add_argument("--build", default=os.path.join(TREE, "build"))
    s.add_argument("--converter-python", action="append", required=True,
                   help="a Python with the converter's requirements; repeat it to name fallbacks, tried in order")
    s.add_argument("--base-ref", default="HEAD", help="the src/llama-toks.cpp the rows are added to")
    s.add_argument("--land", metavar="NAME", help="write tests/toks-fixtures/NAME and keep the passing rows")
    s.add_argument("--max-text-bytes", type=int, default=256)
    s.add_argument("--long-texts", type=int, default=1)
    s.add_argument("--jobs", type=int, default=8)
    v = sub.add_parser("vocabs")
    v.add_argument("--specs", required=True)
    v.add_argument("--work", required=True)
    v.add_argument("--check", required=True, help="the pinned sha256s (VOCAB_SHA256SUMS of the challenge)")
    v.add_argument("--converter-python", action="append", required=True)
    v.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    (survey if args.cmd == "survey" else vocabs)(args)


if __name__ == "__main__":
    main()
