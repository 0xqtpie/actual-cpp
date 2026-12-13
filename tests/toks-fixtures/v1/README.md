# toks challenge (CI slice)

A frozen, checksummed statement of what `llama_tokenize` must return for every vocab that tokenizes through toks
(`src/llama-toks.cpp`). The build under test cannot change it: `tests/CMakeLists.txt` pins this directory's root
(the sha256 of `SHA256SUMS`) and the sha256 of each vocab GGUF, and `check.cmake` verifies both before
`test-tokenizer-toks` runs.

## Provenance

- Reference: Hugging Face tokenizers 0.23.2, run on each family's own `tokenizer.json` (sha256s in `MANIFEST.json`).
- Corpus: 157 texts selected from `toks-hf-equivalence-v1` (root
  `0e0789a0380f581110cdd9e2a7222f15bedbe5fd183f2aa27cda16480d848cb0`). Sixty are exact byte matches in public toks
  commit `7bdb41a6dfa14961489ea8a188e949adcf1c877a` or upstream llama.cpp commit
  `8b8de44c287ae2390adbb7a6d7e251f514602c43`; 97 are retained seeded multi-script and special-token strings. Thirty-eight
  source excerpts were dropped with their expected-id records because they had no exact public-source match or contained a
  flagged string. Each retained text keeps its original expected ids.
- `models/ggml-vocab-qwen38.gguf` contains tokenizer-focused metadata from the Qwen3.8-27B GGUF, with no tensors or
  quantization build-input keys, written by `tools/make_vocab_gguf.py`.

## Modes and the allowlist

| mode | llama_tokenize(add_special, parse_special) | expected ids |
|---|---|---|
| plain | (false, true) | hf `encode(text, add_special_tokens=False)`, no deviation allowed |
| nonspecial | (false, false) | rule R2: hf with each added token's special flag taken from the GGUF token type (CONTROL and UNKNOWN special, USER_DEFINED not), `encode_special_tokens=True` |
| llama_default | (true, true) | rule R1: the plain ids with BOS/EOS added per the GGUF's `add_bos`/`add_eos` |

R1 and R2 are llama.cpp's contracts where they differ from hf's defaults; each is frozen as its own expected ids, and
`MANIFEST.json` counts the texts each rule changes. Any other difference fails. In this slice R2 changes 23 Qwen 3.8 texts
(`<|fim_*|>`, `<|repo_name|>`, `<|file_sep|>` are CONTROL in the GGUF and non-special in hf) and no Gemma 4 texts; R1
adds Gemma 4's BOS to all 157 texts.

## Negative controls

- Every toks run plants one corrupted expected id and must report it.
- `test-tokenizer-toks-qwen38-native-fails` loads the same vocab with `ACI_TOKS=0`; the native tokenizer skips Qwen
  3.8's NFC normalization and must fail the challenge.

## Adding a family

Verify the family's `tokenizer.json` against hf on the full challenge, add its template and its vocab fingerprint (logged
at load as "vocab fingerprint 0x... is not verified") to `src/llama-toks.cpp`, then regenerate this slice with
`tools/make_aci_challenge.py --subset` and update the pinned root and vocab hashes in `tests/CMakeLists.txt`.
