# toks challenge, new families (CI slice)

The same frozen, checksummed contract as `tests/toks-fixtures/v1`, for the families added after that challenge was
frozen: llama-bpe (Llama 3), deepseek-llm, deepseek-coder, starcoder, refact, mpt and command-r. The build under test
cannot change it: `tests/CMakeLists.txt` pins this directory's root (the sha256 of `SHA256SUMS`) and the sha256 of each
vocab GGUF, and `check.cmake` verifies both before `test-tokenizer-toks` runs.

## Provenance

- Reference: Hugging Face tokenizers 0.23.2, run on each family's own `tokenizer.json` (sha256s in `MANIFEST.json`).
- Corpus: 138 texts selected from `toks-hf-equivalence-v1` (root
  `0e0789a0380f581110cdd9e2a7222f15bedbe5fd183f2aa27cda16480d848cb0`). Sixty-two are exact byte matches in public toks
  commit `7bdb41a6dfa14961489ea8a188e949adcf1c877a` or upstream llama.cpp commit
  `8b8de44c287ae2390adbb7a6d7e251f514602c43`; 76 are retained seeded multi-script and special-token strings. Thirty-one
  source excerpts were dropped with their expected-id records because they had no exact public-source match or contained a
  flagged string. Each retained text keeps its original expected ids. The public-source revisions and counts are also
  recorded in `MANIFEST.json`.
- Modes and rules (R2-gguf-special-labels, R1-llama-bos-eos) are identical to `tests/toks-fixtures/v1`; see its
  README. In this slice R1 adds llama-bpe's BOS (id 128000), deepseek-llm's BOS (id 100000), deepseek-coder's BOS
  (id 32013) and command-r's BOS (id 5); R2 changes no text (the GGUF token types agree with hf's special flags for
  every added token here).
- llama-bpe's R1 differs from the GGUF's own metadata: `models/ggml-vocab-llama-bpe.gguf` carries no
  `tokenizer.ggml.add_bos_token`, but llama.cpp forces `add_bos = true` for the `llama-bpe` pre
  (`src/llama-vocab.cpp`), so the BOS is added. `tools/make_aci_challenge.py` encodes that rule.

## Negative controls

Every toks run plants one corrupted expected id and must report it. The vocabs' native paths stay covered by the
`test-tokenizer-0` suite in `tests/CMakeLists.txt`.

## Adding a family

Verify the family's `tokenizer.json` against hf on the full challenge, add its template and its vocab fingerprint
(logged at load as "vocab fingerprint 0x... is not verified") to `src/llama-toks.cpp`, then regenerate this slice with
`tools/make_aci_challenge.py` and update the pinned root and vocab hashes in `tests/CMakeLists.txt`.
