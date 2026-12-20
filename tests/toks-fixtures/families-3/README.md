# toks challenge, generated families with an in-tree vocab (CI slice)

The same frozen, checksummed contract as `tests/toks-fixtures/v1`, written by `tests/toks-fixtures/tools/toks_family.py`
(a copy is in `tools/`; `tests/toks-fixtures/tools/README.md` describes it). `tests/CMakeLists.txt` pins this
directory's root (the sha256 of `SHA256SUMS`), `families.cmake` lists the families with the sha256 of each vocab GGUF,
and `check.cmake` verifies both before `test-tokenizer-toks` runs.

## Families

- `aquila`: `models/ggml-vocab-aquila.gguf`, the vocab of BAAI/Aquila-7B. The GGUF has no `tokenizer.ggml.pre`, so
  llama-vocab loads it with the default pre-tokenizer and the family's name in `src/llama-toks.cpp` is the empty
  string. The native tokenizer differs from Hugging Face on one of the load-time probes, so the canary compares toks
  with golden Hugging Face ids instead (`k_golden`), as for Laya.

`models/ggml-vocab-qwen2.gguf` was judged in the same run and is not here: llama-vocab re-types the ordinary vocab
token `</s>` (id 128247) as a control token, so `llama_tokenize` returns that one id for the text `</s>` where Hugging
Face returns `<`, `/s`, `>`. The qwen2 template stays in `k_families` without a verified fingerprint.

## Provenance

- Reference: Hugging Face tokenizers 0.23.2 on the family's own `tokenizer.json`; repo, revision and sha256 are in
  `MANIFEST.json` and in the `k_families` comment.
- Texts: all 168 texts of `tests/toks-fixtures/families-2` (root and corpus hash in `MANIFEST.json`), then two seeded
  strings built from Aquila's own added tokens.
- Modes and rules (R1-llama-bos-eos, R2-gguf-special-labels) are those of `tests/toks-fixtures/v1`. R2 treats eight
  added tokens as special that Hugging Face lists as not special (`MANIFEST.json` names them); R1 adds nothing, the
  vocab adds neither BOS nor EOS.

## Negative controls

Every toks run plants one corrupted expected id and must report it. `test-tokenizer-toks-aquila-native-fails` loads the
vocab with `ACI_TOKS=0`: the native tokenizer misses texts in every mode, so the challenge tells the two apart.
