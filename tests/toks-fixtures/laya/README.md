# toks challenge, Laya multilingual (CI slice)

The same frozen, checksummed contract as `tests/toks-fixtures/families-2`, for Laya multilingual
(`convaiinnovations/laya-multilingual@e4e9ddf21a7b1903b7acffd8814ad4307bf63a67`, pre-tokenizer name `modern-bert`).
`tests/CMakeLists.txt` pins this directory's root and the vocab GGUF's sha256; `check.cmake` verifies both.

## Provenance

- Vocab: `models/ggml-vocab-laya-multilingual.gguf` is the tokenizer metadata of the F16 GGUF published on
  models.actual.inc, with no tensors.
- Reference: Hugging Face tokenizers 0.23.2 on Laya's own `tokenizer.json`.
- Texts: 168 public-source and synthetic texts selected from the parent corpora plus the 6 Laya-specific texts
  (`EXTRA_TEXTS` in the generator), 174 in all, including the lstrip `<mask>` after whitespace. Fifty-eight are exact
  matches in the public toks or upstream llama.cpp revisions recorded in `MANIFEST.json`; the others are seeded or
  synthetic probes. Thirty-nine unverified or flagged source excerpts were dropped with their expected-id records.
- Rules: R1 adds BOS (id 2) and EOS (id 1), from the GGUF's `add_bos`/`add_eos`. R2 resets the special flag of 102 added
  tokens from their GGUF types.

## Why this vocab is different

- llama-vocab maps `modern-bert` to GPT-2 byte-level BPE, but Laya's tokenizer is Metaspace (`▁`) BPE with byte
  fallback. The native `llama_tokenize` still misses the challenge, so the load-time canary for this vocab uses golden
  hf ids (`k_golden` in `src/llama-toks.cpp`, built with `tools/make_golden.py`) instead of the native tokenizer.
- The GGUF converter stores hf's 30 pure-`▁` added tokens (ids 139–168) as space runs; the family maps spaces back to
  `▁` when rebuilding the tokenizer for toks.
- Laya's runtime (`tools/laya`) has its own reference-qualified tokenizer port. With this vocab verified, `laya_tokenize`
  uses libllama's toks path after it agrees with that port on fixed probes at load.

## Negative controls

Planted corrupted expected id (every toks run); `native-fails` (ACI_TOKS=0 must miss); `golden-rejects`
(`ACI_TOKS_CORRUPT_GOLDEN=1` must keep the vocab native).

## `<mask>` lstrip

hf's `<mask>` AddedToken has `lstrip`, so ` <mask>` drops the space. llama-vocab now sets LLAMA_TOKEN_ATTR_LSTRIP on
`<mask>` for `modern-bert` vocabs that have it (Laya's runtime port already did); the extra texts pin this.
