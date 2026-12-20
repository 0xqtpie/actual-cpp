"""Freeze the embedded-route challenge for sentencepiece BPE vocabs (../README.md).

usage: make_embedded_spm_challenge.py <repo root> <hf files dir> <out dir> <test-tokenizer-toks-embed binary>

This is tests/toks-fixtures/embedded/tools/make_embedded_challenge.py, unchanged, run on this directory's
families.json with more texts: what sentencepiece-style pipelines treat specially (leading and repeated spaces, a
literal U+2581, byte-token spellings), these families' control tokens inside and beside text, with the spaces
around them that their added tokens strip, and the text of a filler token the converter writes for an id the
tokenizer does not define.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "embedded", "tools"))

import make_embedded_challenge as base  # noqa: E402

SPM_TEXTS = [
    "x<|assistant|>y <|assistant|> z<|end|> w",
    "<|user|> spaced  out <|end|>  <|endoftext|>",
    "<|system|>\nYou are helpful.<|end|>\n<|user|>\nHi<|end|>\n<|assistant|>\n",
    "</s> after</s>before </s>",
    "<s>  two spaces after bos",
    " <s> leading space",
    "x<unk>y <unk> z",
    "[INST] hi [/INST] hello</s><s>[INST] again [/INST]",
    "\u2581literal \u2581\u2581metaspace\u2581 in text",
    "<0x0A> byte token text <0xFF>",
    "    four leading spaces",
    "trailing spaces    ",
    "\n\nnewlines first",
    "a\u00a0b\u2003c wide spaces",
    "[PAD32011] is the converter's filler, not a token: x[PAD32063]y",
]

if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    base.EXTRA_TEXTS = base.EXTRA_TEXTS + SPM_TEXTS
    sys.argv.append(os.path.join(HERE, "families.json"))
    base.main()
