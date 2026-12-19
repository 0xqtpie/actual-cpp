"""Embed a model's Hugging Face tokenizer.json in a GGUF, with the ids hf tokenizers returns for a few probe texts.

A GGUF that carries `tokenizer.huggingface.json` is tokenized by the vendored toks library from that file
(`src/llama-toks.cpp`, `llama_toks_init_embedded`), with no per-model code. Before serving it the loader proves that
the file describes the GGUF's vocab and that toks reproduces the ids recorded here. Three keys are written:

  tokenizer.huggingface.json            the bytes of the model's tokenizer.json, unchanged
  tokenizer.huggingface.canary.texts    probe texts
  tokenizer.huggingface.canary.ids      for each text in order: the count and the ids with every added token
                                        recognized, then the count and the ids with no added token recognized
                                        (int32, no BOS/EOS, no truncation, no padding)
  tokenizer.huggingface.canary.source   what computed the ids, e.g. "tokenizers 0.23.2"

The recorded ids do not depend on which added tokens are special, because the loader decides that, not the file:
llama.cpp's parse_special == false matches user-defined tokens only, so the loader takes each added token's special
flag from the token type it ends up with (USER_DEFINED is not special; CONTROL, UNKNOWN, UNUSED and "[PAD<n>]" filler
are; any other type keeps the file's flag), and llama.cpp retypes some tokens at load. set_special_flags_from_token_types is that rule, for
tools that compute the ids llama_tokenize(parse_special=false) must return.
"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from .constants import GGUFValueType, Keys, TokenType

# the loader requires these texts among the recorded ones: keep in step with k_toks_probes in src/llama-vocab.cpp
# (scripts/tests/test_toks_canary_probes.py compares the two lists)
CANARY_PROBES: tuple[str, ...] = (
    "Hello world",
    " Hello World! 123 4567 89012 'll 've 're 's 't 'm 'd HELLO's",
    "\n\n\t  x = foo(bar[1]) + {baz: \"qux\"};  \r\n  ",
    "int main(int argc, char ** argv) { return argc > 1 ? 0 : -1; } // c++",
    "    indented\n\tline  with   spaces\n\n\n",
    "3.14159 1,000,000 0x1F 2026-10-07T12:00:00Z user@example.com https://example.com/a?b=c&d=e",
)

# added tokens in the probe that puts each inside and beside text
SPECIALS_PROBE_TOKENS = 64


def set_special_flags_from_token_types(tokenizer: dict[str, Any], toktypes: Sequence[int],
                                       tokens: Sequence[str] | None = None) -> list[str]:
    """Set each added token's special flag from its token type, as the loader does; returns the contents whose flag
    changed. tokens, the GGUF's token texts, lets the converter's "[PAD<n>]" filler count as special whatever its type."""
    special = (int(TokenType.CONTROL), int(TokenType.UNKNOWN), int(TokenType.UNUSED))
    flips: list[str] = []
    for added in tokenizer.get("added_tokens") or []:
        token_id = added["id"]
        toktype = int(toktypes[token_id]) if 0 <= token_id < len(toktypes) else None
        filler = tokens is not None and 0 <= token_id < len(tokens) and re.fullmatch(r"\[PAD\d+\]", tokens[token_id])
        if filler or toktype in special:
            want = True
        elif toktype == int(TokenType.USER_DEFINED):
            want = False
        else:
            continue
        if added["special"] != want:
            flips.append(added["content"])
            added["special"] = want
    return flips


def specials_probe(tokenizer: dict[str, Any]) -> str:
    """A text with the first printable-ASCII added tokens, each inside a word and between spaces."""
    text = ""
    count = 0
    for added in sorted(tokenizer.get("added_tokens") or [], key=lambda a: a["id"]):
        content = added["content"]
        if content and len(content) <= 64 and all(" " < ch < "\x7f" for ch in content):
            text += f"x{content}y {content} "
            count += 1
            if count == SPECIALS_PROBE_TOKENS:
                break
    return text


def canary_texts(tokenizer: dict[str, Any]) -> list[str]:
    texts = list(CANARY_PROBES)
    probe = specials_probe(tokenizer)
    if probe:
        texts.append(probe)
    return texts


def hf_tokenizer(tokenizer: dict[str, Any]):
    """The hf tokenizers Tokenizer of a parsed tokenizer.json, truncation and padding off."""
    from tokenizers import Tokenizer

    tk = Tokenizer.from_str(json.dumps(tokenizer))
    tk.no_truncation()
    tk.no_padding()
    return tk


def llama_tokenizer(tokenizer_json: bytes | str, toktypes: Sequence[int], tokens: Sequence[str] | None = None):
    """(Tokenizer, parsed json, flipped contents) for the file with its special flags set from token types: what
    llama_tokenize serves from an embedded tokenizer.json when toktypes are the types llama.cpp ends up with."""
    tokenizer = json.loads(tokenizer_json)
    flips = set_special_flags_from_token_types(tokenizer, toktypes, tokens)
    return hf_tokenizer(tokenizer), tokenizer, flips


def encode(tk, text: str, parse_special: bool) -> list[int]:
    """llama_tokenize(text, add_special=false, parse_special) as hf tokenizers computes it."""
    tk.encode_special_tokens = not parse_special
    return tk.encode(text, add_special_tokens=False).ids


def record_canary(tokenizer_json: bytes | str) -> tuple[list[str], list[int], str]:
    """(texts, ids, source) for the canary keys. Raises if hf tokenizers is missing or cannot load the file."""
    import tokenizers

    tokenizer = json.loads(tokenizer_json)
    every = hf_tokenizer(tokenizer)
    for added in tokenizer.get("added_tokens") or []:
        added["special"] = True
    none = hf_tokenizer(tokenizer)  # with encode_special_tokens no added token is recognized
    texts = canary_texts(tokenizer)
    flat: list[int] = []
    for text in texts:
        for ids in (encode(every, text, True), encode(none, text, False)):
            flat.append(len(ids))
            flat.extend(ids)
    return texts, flat, f"tokenizers {tokenizers.__version__}"


def add_to_writer(writer, tokenizer_json: bytes, texts: Sequence[str], ids: Sequence[int], source: str) -> None:
    writer.add_key_value(Keys.Tokenizer.HF_JSON, tokenizer_json, GGUFValueType.STRING)
    writer.add_key_value(Keys.Tokenizer.HF_CANARY_TEXTS, list(texts), GGUFValueType.ARRAY, sub_type=GGUFValueType.STRING)
    writer.add_key_value(Keys.Tokenizer.HF_CANARY_IDS, list(ids), GGUFValueType.ARRAY, sub_type=GGUFValueType.INT32)
    writer.add_key_value(Keys.Tokenizer.HF_CANARY_SOURCE, source, GGUFValueType.STRING)
