# toks challenge, models.actual.inc families (CI slice)

The same frozen, checksummed contract as `tests/toks-fixtures/v1` and `tests/toks-fixtures/families`, for the vocabs
added here: `pixtral` (Nemotron 3.5 Super VL and Nemotron 3 Nano Omni, which share one vocab, and Nemotron 3.5
Lightning), `llama4` (Muse-Glimmer-30B) and `joyai-llm` (DeepSeek V4 Flash). `tests/CMakeLists.txt` pins this
directory's root (the sha256 of `SHA256SUMS`) and the sha256 of each vocab GGUF; `check.cmake` verifies both before
`test-tokenizer-toks` runs.

## Provenance

- Vocabs: each `models/ggml-vocab-*.gguf` holds exactly the tokenizer metadata of the GGUF published on
  models.actual.inc for that model (read from the first Q8_0 part), with no tensors.
- Reference: Hugging Face tokenizers 0.23.2, run on each model's own `tokenizer.json` at the revision the registry
  entry was built from (repo, revision and sha256 in `src/llama-toks.cpp`; tokenizer sha256s in `MANIFEST.json`).
- Texts: 168 distinct public-source and synthetic texts selected from the two pinned in-repo corpora
  (`toks-fixtures/v1`, `toks-fixtures/families`), in that order. Fifty-eight occur verbatim in the public toks or
  upstream llama.cpp revisions recorded in `MANIFEST.json`; 110 are seeded multi-script and special-token strings.
  Thirty-nine source excerpts without an exact public-source match or with a flagged string were dropped with their
  expected-id records. The parent corpora's current roots and hashes are recorded in `MANIFEST.json`.
- Modes and rules match `tests/toks-fixtures/v1`. R2 takes each added token's special flag from its type as
  llama-vocab resolves it: llama-vocab's gpt-oss rule re-types `<|channel|>`, `<|message|>`, `<|start|>` and
  `<|constrain|>` as USER_DEFINED, which changes Muse-Glimmer's `<|start|>` and `<|message|>`. R1 adds Muse-Glimmer's
  BOS (id 200000); the other three vocabs add neither BOS nor EOS.

Regenerate with `tools/make_aci_challenge.py <tests dir> <new dir> <name>:<vocab gguf>:<tokenizer.json> ...` into a new
directory; a frozen challenge is never rewritten in place.

## Negative controls

Every toks run plants one corrupted expected id and must report it. Each family also has a `native-fails` test: the
native tokenizer misses texts on all four vocabs, so the challenge tells the two apart.
