# toks challenge, families whose special tokens Hugging Face treats differently from llama-vocab (CI slice)

The same frozen, checksummed contract as `tests/toks-fixtures/v1`, written by `tests/toks-fixtures/tools/toks_family.py`
(a copy is in `tools/`, with the `specs.json` that reproduces this directory; `tests/toks-fixtures/tools/README.md`
describes the script and the added-token facts). `tests/CMakeLists.txt` pins this directory's root (the sha256 of
`SHA256SUMS`), `families.cmake` lists the families with the sha256 of each vocab GGUF, and `check.cmake` verifies both
before `test-tokenizer-toks` runs.

Each family here was judged before and left out, because `llama_tokenize` returned other ids than Hugging Face
tokenizers around a special or added token. What differed, and what serves each family now:

| cause | families | Hugging Face | llama-vocab's native tokenizer | through toks |
|---|---|---|---|---|
| an ordinary vocabulary token that llama-vocab re-types as a control token by its text | `</s>` in qwen2 (five vocabs), deepseek-r1-qwen, f2llmv2, gigachat; `<\|endoftext\|>` in roberta-bpe; `<PRE>` in poro-chat | the text is tokenized like any other (`</s>` is three ids in the Qwen vocabs) | one id, the control token | Hugging Face's ids: the family's row says the token is ordinary vocabulary (fact `v`) |
| `lstrip` of a mask token | roberta-bpe, jina-v5-nano, granite-embed-multi-311m | whitespace before the token belongs to it | the whitespace is tokenized | Hugging Face's ids (fact `l`) |
| `rstrip` of the chat tokens | gpt-4o (Phi-4-mini) | whitespace after `<\|user\|>`, `<\|end\|>` and eight more belongs to the token | the whitespace is tokenized | Hugging Face's ids (fact `r`) |
| an added token the converter stores under another spelling | falcon3: `Ċ` and `ĉ` are stored as a newline and a tab | the letters `Ċ` and `ĉ` in a text are the newline and tab tokens | the letters are tokenized as bytes | Hugging Face's ids (the fact carries the spelling) |
| `<\|end\|>` re-typed as user-defined | solar-open | not a special token | matched with `parse_special = false` too | the same ids as the native tokenizer; the generator's rule R2 now knows this re-typing |
| a user-defined token that llama-vocab also types as a control token by its text | deepseek-coder's three FIM tokens, `</s>` in granite-embed-multi-311m | a non-special added token, always matched | not matched with `parse_special = false` | matched, as Hugging Face does and as `tests/toks-fixtures/laya` froze for Laya's `</s>`; rule R2 now says so |

The native tokenizer is unchanged. Where a row says it differs from Hugging Face, it still does for a vocab that toks
does not serve and with `ACI_TOKS=0`; the `native-fails` tests record that.

## The vocabs

Two are in `models/` (qwen2, deepseek-coder). The other 14 are not committed; `VOCAB_SHA256SUMS` pins their
bytes. Their tests run when the build is configured with `-DACI_TOKS_VOCAB_DIR=<dir>` and are reported as skipped
otherwise. To get them:

```sh
tests/toks-fixtures/tools/make_vocabs.sh tests/toks-fixtures/families-special-tokens <dir>
```

The `toks families` CI job (`.github/actions/toks-families`) does that on a cache miss, verifies the sha256s on every
run and runs the tokenizer tests with the variable set. All 14 are converted with transformers 4.57.6 and carry no
embedded `tokenizer.json`.

## Families

- qwen2, one row for five vocabs: `qwen2` is `models/ggml-vocab-qwen2.gguf`; `qwen1.5` is what the converter writes
  today for Qwen/Qwen1.5-7B-Chat, whose `tokenizer.json` is byte for byte Qwen/Qwen2-7B's; `qwen2.5`
  (Qwen/Qwen2.5-7B-Instruct, the same `tokenizer.json` as Qwen2.5-Coder-7B-Instruct), `qwen3` (Qwen/Qwen3-8B) and
  `qwen3-embedding` (Qwen/Qwen3-Embedding-0.6B). A fingerprint in `k_verified` covers one vocab: a Qwen GGUF with
  another token list stays on the native tokenizer until its vocab is added.
- deepseek-r1-qwen, f2llmv2, gigachat, roberta-bpe, jina-v5-nano, granite-embed-multi-311m, gpt-4o, falcon3,
  solar-open: one vocab each, from the repo and revision in `MANIFEST.json`.
- poro-chat-2 and deepseek-coder-2 are families that were served before, judged a second time on this challenge's
  texts. poro-chat is here because its row gained the `<PRE>` fact: text holding `<PRE>` after a space now gets
  Hugging Face's ids. Nothing changed for deepseek-coder: it is here to freeze `parse_special = false` on its FIM
  tokens, which no challenge held. Their first challenges (`families-4`, `families`) hold none of these texts and
  still pass unchanged.

mmBERT (`mmbert`) is not here: its `tokenizer.json` gives `<mask>` no `lstrip` and its `tokenizer_config.json` gives it
one, which is what transformers applies and what llama-vocab does. The generator reports such a family as
`hf-files-disagree` and writes no row.

Ten families use golden canary ids (`k_golden`), because the native tokenizer differs from toks on a load-time
probe: on the probe built from the vocab's special tokens when a fact applies to one of them, and for gigachat on
plain text as well.

## Provenance

- Reference: Hugging Face tokenizers 0.23.2 on each family's own `tokenizer.json` (sha256s in `MANIFEST.json`).
- Texts: 132. The first 109 are the texts of `tests/toks-fixtures/families-2` of at most 256 bytes and its first text
  over 1 KiB, in order. The other 23 are seeded strings: for each family one from its added tokens (glued to text,
  alone, doubled and around whitespace), one from the tokens its GGUF stores under another spelling, in both spellings,
  and one from the tokens of its facts and the tokens llama-vocab re-types, each inside text and with whitespace on
  either side. Families with the same tokens share a string. Every family is judged on all 132.
- Before a family was accepted it was also judged on strings holding every one of its added tokens. Those strings are
  not frozen here.
- Modes and rules (R1-llama-bos-eos, R2-gguf-special-labels) are those of `tests/toks-fixtures/v1`, with the token
  types, BOS/EOS ids and BOS/EOS defaults as llama-vocab resolves them. `MANIFEST.json` has both per family, and each
  family's facts.

## Negative controls

Every toks run plants one corrupted expected id and must report it. The native tokenizer misses texts on 15 of the 16
vocabs; each of those has a `native-fails` test. On solar-open the native tokenizer passes this challenge too.
