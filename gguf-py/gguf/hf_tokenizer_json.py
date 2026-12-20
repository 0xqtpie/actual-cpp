"""Embed a model's Hugging Face tokenizer.json in a GGUF, with the ids hf tokenizers returns for a few probe texts.

A GGUF that carries `tokenizer.huggingface.json` is tokenized by the vendored toks library from that file
(`src/llama-toks.cpp`, `llama_toks_init_embedded`), with no per-model code. Before serving it the loader proves that
the file describes the GGUF's vocab and that toks reproduces the ids recorded here. Three keys are written:

  tokenizer.huggingface.json            the bytes of the model's tokenizer.json, unchanged (or, when the model has
                                        none that transformers agrees with, the loaded tokenizer's own pipeline:
                                        choose_embedding has the rule)
  tokenizer.huggingface.canary.texts    probe texts
  tokenizer.huggingface.canary.ids      for each text in order: the count and the ids with every added token
                                        recognized, then the count and the ids with no added token recognized
                                        (int32, no BOS/EOS, no truncation, no padding)
  tokenizer.huggingface.canary.source   what computed the ids and what the file is, e.g. "tokenizers 0.23.2;
                                        transformers 5.24.1 BertTokenizer; tokenizer.json"

The recorded ids do not depend on which added tokens are special, because the loader decides that, not the file:
llama.cpp's parse_special == false matches user-defined tokens only, so the loader takes each added token's special
flag from the token type it ends up with (USER_DEFINED is not special; CONTROL, UNKNOWN, UNUSED and "[PAD<n>]" filler
are; any other type keeps the file's flag), and llama.cpp retypes some tokens at load. set_special_flags_from_token_types is that rule, for
tools that compute the ids llama_tokenize(parse_special=false) must return.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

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

# Texts the guard also compares (choose_embedding) and the canary also records. The probes above are short enough for
# every native tokenizer to agree on, so they miss whole pipeline steps: transformers 5 drops a file's Digits
# pre-tokenizer for some classes, which only a digit after a run of spaces shows.
GUARD_TEXTS: tuple[str, ...] = (
    "        4 spaces then 8 digits 12345678",
    "  1. first\n  2. second\n\t3. third",
    " leading space and trailing space ",
    "a  b   c    d     e",
    "\tTabbed\tline\r\nCRLF line\n\n\nblank lines",
    "MiXeD CaSe UPPER lower camelCase snake_case kebab-case 1st 2nd 3.0e-5",
    "H\u00e9llo W\u00f6rld na\u00efve caf\u00e9 \u00c0\u00c9\u00ce\u00d5\u00dc e\u0301 n\u0303",
    "\u4f60\u597d\uff0c\u4e16\u754c\uff01 \u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8 \ud55c\uad6d\uc5b4 \uff21\uff22\uff23",
    "\U0001f642\U0001f44d\U0001f3fd emoji \u00a9 \u2122 \u20ac100 \u00bd \u2026 \u201cquoted\u201d \u2014 dash",
    "zero\u200bwidth no\u00a0break ideographic\u3000space \u2581 underscore",
    "<s>x</s> y <unk> [CLS] z [SEP] <|endoftext|> <pad> <mask>",
    "don't can't it's I'm we've THEY'RE o'clock 'quoted' \"double\"",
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
    texts.extend(GUARD_TEXTS)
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


# ---- which file to embed ---------------------------------------------------------------------------------------------

SENTENCEPIECE_FILES = ("tokenizer.model", "spiece.model", "sentencepiece.bpe.model")


class NotEmbedded(Exception):
    """No tokenizer.json can be embedded for the model with a guarantee; str() is the reason."""


@dataclass
class Embedding:
    data: bytes          # the tokenizer.json to embed
    texts: list[str]     # the canary keys
    ids: list[int]
    source: str
    origin: str          # "tokenizer.json", or "loaded pipeline" for the loaded tokenizer's own serialisation


def _added_contents(tokenizer: dict[str, Any]) -> list[str]:
    return [a["content"] for a in tokenizer.get("added_tokens") or [] if a.get("content")]


def _disagreement(reference, raw, texts: Iterable[str]) -> str | None:
    """The first text on which the tokenizer transformers loaded and the file's own pipeline return different ids."""
    for text in texts:
        if list(reference.encode(text, add_special_tokens=False)) != encode(raw, text, True):
            return text
    return None


def _sentencepiece_disagreement(model_path: str, raw, tokenizer: dict[str, Any], texts: Iterable[str]) -> str | None:
    """The first text without an added token's content on which the pipeline does not return the sentencepiece model's
    own ids."""
    import sentencepiece

    sp = sentencepiece.SentencePieceProcessor(model_file=model_path)
    contents = _added_contents(tokenizer)
    for text in texts:
        if any(content in text for content in contents):
            continue
        if list(sp.encode(text)) != encode(raw, text, True):
            return text
    return None


def choose_embedding(dir_model: str | os.PathLike[str]) -> Embedding:
    """The tokenizer.json to embed for the model in dir_model and its canary, or NotEmbedded.

    The reference is the tokenizer transformers loads for the model (no remote code is run). Two candidates, in order:

    1. the model's tokenizer.json as it is on disk, if the reference returns the same ids on every canary text;
    2. the reference's own pipeline (backend_tokenizer.to_str()), for a model whose file transformers does not use as
       it is or that has none. A tokenizer class that rebuilds its pipeline is not evidence that the rebuilt one is
       the model's: across transformers versions the two sides trade places (version 5 drops the leading-space rule
       of Llama 2's file and the Digits step of others, and repairs T5 files that version 4 used as they were). So
       the pipeline is embedded only when a second witness agrees: the model's sentencepiece file must return the
       same ids on every canary text that has no added token in it.

    Whatever is chosen is what the canary ids are computed from, so the GGUF records what the loader will run."""
    import tokenizers

    try:
        import transformers
        from transformers import AutoTokenizer
        reference = AutoTokenizer.from_pretrained(str(dir_model), trust_remote_code=False)
    except Exception as e:
        raise NotEmbedded(f"transformers cannot load the model's tokenizer ({type(e).__name__}: {str(e)[:200]})") from e

    versions = f"tokenizers {tokenizers.__version__}; transformers {transformers.__version__} {type(reference).__name__}"
    reasons: list[str] = []

    def candidate(data: bytes, origin: str) -> Embedding | None:
        try:
            tokenizer = json.loads(data)
            texts, ids, _ = record_canary(data)
            raw = hf_tokenizer(tokenizer)
            differs = _disagreement(reference, raw, texts)
        except Exception as e:
            reasons.append(f"{origin}: {type(e).__name__}: {str(e)[:200]}")
            return None
        if differs is not None:
            reasons.append(f"{origin}: the tokenizer transformers loads ({type(reference).__name__}) returns other ids "
                           f"on {differs[:40]!r}")
            return None
        if origin != "tokenizer.json":
            model = next((p for name in SENTENCEPIECE_FILES if os.path.isfile(p := os.path.join(dir_model, name))), None)
            if model is None:
                reasons.append(f"{origin}: no sentencepiece model in the directory to confirm it")
                return None
            try:
                differs = _sentencepiece_disagreement(model, raw, tokenizer, texts)
            except Exception as e:
                reasons.append(f"{origin}: {os.path.basename(model)}: {type(e).__name__}: {str(e)[:200]}")
                return None
            if differs is not None:
                reasons.append(f"{origin}: {os.path.basename(model)} returns other ids on {differs[:40]!r}")
                return None
            origin_note = f"the loaded tokenizer's pipeline, confirmed by {os.path.basename(model)}"
        else:
            origin_note = origin
        return Embedding(data, texts, ids, f"{versions}; {origin_note}", origin)

    path = os.path.join(dir_model, "tokenizer.json")
    if os.path.isfile(path):
        with open(path, "rb") as f:
            chosen = candidate(f.read(), "tokenizer.json")
        if chosen is not None:
            return chosen
    else:
        reasons.append("tokenizer.json: the model has none")

    backend = getattr(reference, "backend_tokenizer", None) if getattr(reference, "is_fast", False) else None
    if backend is None:
        reasons.append("loaded pipeline: the tokenizer transformers loads is not built on tokenizers")
    else:
        chosen = candidate(backend.to_str().encode("utf-8"), "loaded pipeline")
        if chosen is not None:
            return chosen
    raise NotEmbedded("; ".join(reasons))


# ---- the loader's checks, for tools that write the keys ---------------------------------------------------------------

# toks's limits (vendor/toks/include/toks.h): TOKS_MAX_SOURCE_BYTES, TOKS_MAX_IDS
MAX_JSON_BYTES = 256 << 20
MAX_IDS = (1 << 21) - 1

# tokenizer.ggml.model values and the vocab type llama.cpp gives them; the embedded route serves these
# (toks_embedded_serves in src/llama-vocab.cpp)
SERVED_MODELS = {"llama": "SPM", "gpt2": "BPE", "hybriddna": "BPE", "whitespace": "BPE", "bert": "WPM", "t5": "UGM"}

_METASPACE = "\u2581"
_PAD_FILLER = re.compile(r"\[PAD\d+\]")


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"the key {key[:40]!r} repeats")
        out[key] = value
    return out


def _quoted(text: str) -> str:
    return json.dumps(text if len(text) <= 48 else text[:48] + "...", ensure_ascii=False)


def vocab_refusal(tokenizer_model: str, tokens: Sequence[str], toktypes: Sequence[int] | None,
                  tokenizer_json: bytes) -> str | None:
    """Why llama.cpp would not serve this tokenizer.json for a GGUF with these tokens, or None: the checks of
    llama_toks_init_embedded (src/llama-toks.cpp) that need neither toks nor the canary. A token that is not valid
    UTF-8 must be passed with errors="surrogateescape"; it then matches nothing, as in the loader."""
    if tokenizer_model not in SERVED_MODELS:
        return f"tokenizer.ggml.model {tokenizer_model!r} is not a vocab type served through toks"
    vocab_type = SERVED_MODELS[tokenizer_model]
    n = len(tokens)
    if b"\0" in tokenizer_json:
        return "the tokenizer.json has a NUL byte, which a GGUF string cannot carry to the loader"
    if len(tokenizer_json) > MAX_JSON_BYTES or n > MAX_IDS:
        return "the tokenizer is beyond toks's limits"
    try:
        parsed = json.loads(tokenizer_json.decode("utf-8"), object_pairs_hook=_no_duplicates)
        if not isinstance(parsed, dict):
            raise ValueError("not an object")
        model = parsed.get("model")
        if not isinstance(model, dict) or "vocab" not in model:
            raise ValueError("no model.vocab")
        vocab: list[str | None] = [None] * n

        def set_vocab(token_id: Any, text: Any) -> None:
            if type(token_id) is not int or not isinstance(text, str):
                raise ValueError("a vocabulary entry is not a string with an integer id")
            if not 0 <= token_id < n:
                raise ValueError(f"vocabulary id {token_id} is beyond the GGUF's {n} tokens")
            if vocab[token_id] is not None:
                raise ValueError(f"two vocabulary tokens share id {token_id}")
            text.encode("utf-8")  # a lone surrogate is refused, as by the loader
            vocab[token_id] = text

        if isinstance(model["vocab"], dict):
            for text, token_id in model["vocab"].items():
                set_vocab(token_id, text)
        elif isinstance(model["vocab"], list):
            for token_id, entry in enumerate(model["vocab"]):
                if not isinstance(entry, list) or not entry:
                    raise ValueError("a Unigram vocabulary entry is not [piece, score]")
                set_vocab(token_id, entry[0])
        else:
            raise ValueError("no model.vocab")
        added = parsed.get("added_tokens")
        added = added if isinstance(added, list) else []
        for a in added:
            if not isinstance(a, dict) or type(a.get("id")) is not int or not isinstance(a.get("content"), str) or \
                    type(a.get("special")) is not bool:
                raise ValueError("an added token without one id, content and special flag")
            a["content"].encode("utf-8")
    except (ValueError, UnicodeError, RecursionError) as e:
        return f"the embedded tokenizer.json is not usable: {e}"

    added_of: dict[int, dict[str, Any]] = {}
    for a in added:
        if not 0 <= a["id"] < n:
            return f"embedded added token {_quoted(a['content'])} has id {a['id']}, beyond the GGUF's {n} tokens"
        if a["id"] in added_of:
            return f"two embedded added tokens share id {a['id']}"
        if vocab[a["id"]] is not None and vocab[a["id"]] != a["content"]:
            return (f"embedded added token {_quoted(a['content'])} and vocabulary token {_quoted(vocab[a['id']])} "
                    f"share id {a['id']}")
        added_of[a["id"]] = a

    def despace(text: str) -> str:
        return text.replace(_METASPACE, " ")

    def phantom(text: str) -> str:
        return text[2:] if text.startswith("##") else _METASPACE + text

    for token_id, text in enumerate(tokens):
        if _PAD_FILLER.fullmatch(text):
            continue
        is_added = token_id in added_of
        if not is_added and vocab[token_id] is None:
            return f"GGUF token {token_id} {_quoted(text)} is not in the embedded tokenizer"
        theirs = added_of[token_id]["content"] if is_added else vocab[token_id]
        assert theirs is not None
        same = text == theirs or (is_added and text == despace(theirs))
        if not same and vocab_type == "WPM":
            same = text == phantom(theirs) or (is_added and text == phantom(despace(theirs)))
        if not same and vocab_type == "SPM":  # a byte token the file spells as the byte itself (Gemma's tab)
            same = len(theirs) == 1 and ord(theirs) < 0x80 and text == f"<0x{ord(theirs):02X}>"
        if not same:
            return f"token {token_id} is {_quoted(text)} in the GGUF and {_quoted(theirs)} in the embedded tokenizer"
        if not is_added and toktypes is not None and 2 <= int(toktypes[token_id]) <= 4:
            return f"GGUF special token {token_id} {_quoted(text)} is not an added token in the embedded tokenizer"
    return None


def parse_canary(texts: Sequence[str], flat: Sequence[int]) -> list[tuple[str, list[int], list[int]]] | None:
    """(text, ids with every added token recognized, ids with none) per recorded text; None when malformed."""
    out = []
    off = 0
    for text in texts:
        pair = []
        for _ in range(2):
            if off >= len(flat) or not 0 <= flat[off] <= len(flat) - off - 1:
                return None
            count = flat[off]
            pair.append([int(x) for x in flat[off + 1:off + 1 + count]])
            off += 1 + count
        out.append((text, pair[0], pair[1]))
    return out if off == len(flat) else None


def canary_refusal(tokenizer_model: str, tokens: Sequence[str], toktypes: Sequence[int], tokenizer_json: bytes,
                   texts: Sequence[str], flat: Sequence[int]) -> str | None:
    """Why the loader's canary would refuse the file, or None, with hf tokenizers standing in for toks (toks returns
    hf's ids for every file it accepts; whether it accepts this one only the loader can say). Token types are the
    file's: the loader goes by the types it ends up with, which differ for the few tokens it retypes at load."""
    canary = parse_canary(texts, flat)
    if canary is None:
        return "the hf canary recorded in the GGUF is malformed"
    recorded = [text for text, _, _ in canary]
    if any(probe not in recorded for probe in CANARY_PROBES):
        return "the hf canary recorded in the GGUF lacks a required probe text"
    tokenizer = json.loads(tokenizer_json)
    every = hf_tokenizer(tokenizer)
    served, _, _ = llama_tokenizer(tokenizer_json, toktypes, tokens)
    for a in tokenizer.get("added_tokens") or []:
        a["special"] = True
    none = hf_tokenizer(tokenizer)
    for i, (text, want_every, want_none) in enumerate(canary):
        if encode(every, text, True) != want_every or encode(none, text, False) != want_none or \
                (want_every == want_none and encode(served, text, False) != want_every):
            return f"hf tokenizers disagrees with the hf ids recorded in the GGUF on probe {i}"
    if SERVED_MODELS.get(tokenizer_model) == "SPM":
        for token_id, (text, toktype) in enumerate(zip(tokens, toktypes)):
            if int(toktype) != int(TokenType.CONTROL) or not text:
                continue
            if encode(every, text, True) != [token_id] or encode(every, f"a{text}a", True).count(token_id) != 1:
                return f"the embedded tokenizer.json does not find control token {token_id} {text!r} in text"
    return None
