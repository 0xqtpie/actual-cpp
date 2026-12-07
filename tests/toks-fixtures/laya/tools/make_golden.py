"""Print k_golden entries: hf tokenizers ids for llama-vocab.cpp's k_toks_probes on one vocab.

usage: make_golden.py <llama-vocab.cpp> <vocab gguf> <tokenizer.json> <fingerprint>
"""

import json
import re
import sys

import gguf
from tokenizers import Tokenizer

CONTROL, USER_DEFINED, UNKNOWN = 3, 4, 2
FORCED_USER_DEFINED = ("<|channel|>", "<|message|>", "<|start|>", "<|constrain|>")


def c_unescape(s):
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            n = s[i + 1]
            out.append({"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}[n])
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def probes(src):
    body = re.search(r"static const char \* k_toks_probes\[\] = \{(.*?)\n\};", open(src).read(), re.S).group(1)
    return [c_unescape(m) for m in re.findall(r'^\s*"((?:[^"\\]|\\.)*)",\s*$', body, re.M)]


def c_escape(s):
    return "".join({"\n": "\\n", "\t": "\\t", "\r": "\\r", '"': '\\"', "\\": "\\\\"}.get(c, c) for c in s)


def main():
    src, gguf_path, tok_path, fingerprint = sys.argv[1:5]
    r = gguf.GGUFReader(gguf_path)
    types = [USER_DEFINED if t in FORCED_USER_DEFINED else int(ty) for t, ty in
             zip(r.fields["tokenizer.ggml.tokens"].contents(), r.fields["tokenizer.ggml.token_type"].contents())]
    hf = json.load(open(tok_path))
    plain = Tokenizer.from_str(json.dumps(hf))
    for a in hf["added_tokens"]:
        ty = types[a["id"]] if a["id"] < len(types) else None
        if ty in (CONTROL, UNKNOWN, USER_DEFINED):
            a["special"] = ty in (CONTROL, UNKNOWN)
    nonspecial = Tokenizer.from_str(json.dumps(hf))
    nonspecial.encode_special_tokens = True
    texts = probes(src)
    assert len(texts) == 6, texts
    for text in texts:
        for parse_special, tk in ((True, plain), (False, nonspecial)):
            ids = tk.encode(text, add_special_tokens=False).ids
            flag = "true" if parse_special else "false"
            print(f'    {{ {fingerprint}ull, {flag:5}, "{c_escape(text)}",\n      {{ {", ".join(map(str, ids))} }} }},')


if __name__ == "__main__":
    main()
