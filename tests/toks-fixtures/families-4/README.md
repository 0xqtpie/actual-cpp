# toks challenge, generated families with a vocab outside the tree (CI slice)

The same frozen, checksummed contract as `tests/toks-fixtures/v1`, written by `tests/toks-fixtures/tools/toks_family.py`
(a copy is in `tools/`, with the `specs.json` that reproduces this directory; `tests/toks-fixtures/tools/README.md`
describes the script). `tests/CMakeLists.txt` pins this directory's root (the sha256 of `SHA256SUMS`), `families.cmake`
lists the families with the sha256 of each vocab GGUF, and `check.cmake` verifies both before `test-tokenizer-toks`
runs.

## The vocabs are not in the tree

The 45 vocab GGUFs are 235 MB together and are not committed; `VOCAB_SHA256SUMS` pins their bytes. Their tests run
when the build is configured with `-DACI_TOKS_VOCAB_DIR=<dir>`, where `<dir>` holds `ggml-vocab-<pre>.gguf` with the
pinned sha256 (also in `families.cmake`); a file with other bytes fails the test. Without the variable every test of
this directory is reported by ctest as skipped, and `test-tokenizer-toks-coverage` lists the pre-tokenizers that were
not judged.

To get the vocabs:

```sh
tests/toks-fixtures/tools/make_vocabs.sh tests/toks-fixtures/families-4 <dir>
```

It downloads each `tokenizer.json` at the revision pinned in `tools/specs.json`, without credentials, runs
`convert_hf_to_gguf.py --vocab-only --no-tokenizer-json` and fails unless every vocab is byte for byte the pinned one.
`lfm2` is converted with transformers 5.27.1, because the pinned 4.57.6 cannot load that repo's
`tokenizer_config.json`; the other 44 with 4.57.6.

CI does not skip these families: the `toks families` job (`.github/actions/toks-families`) runs that script on a cache
miss, verifies the sha256s on every run and runs the tokenizer tests with the variable set. The cache key covers the
pins, the generator and the converter, so a converter change that alters a vocab's bytes fails that job until the
vocabs are regenerated into a new challenge.

The vocabs carry no embedded `tokenizer.json`, so they load through the rebuilt route that these families are for.

## Families

One family per pre-tokenizer name, each from the repo and revision in `MANIFEST.json` (and in its `k_families` comment):
bailingmoe, bailingmoe2, bloom, chatglm-bpe, codeshell, cohere2moe, deepseek-v3, domyn-edge, domyn-small, exaone-moe,
exaone4, falcon-h1, flint, glm4, gpt3-finnish, granite-docling, grok-2, hunyuan-dense, hy_v4, inkling2, jina-v2-code,
jina-v2-de, jina-v2-es, kanana2, kormo, laguna, lfm2, megrez, mellum, mellum2, midm-2.0, minicpm5, minimax-m2, olmo,
phi-2, poro-chat, seed-coder, smaug-bpe, smollm, spark2_5, talkie, tekken, trillion, ufakzeka, viking.

A fingerprint in `k_verified` covers one vocab. Another model with the same pre-tokenizer name and a different vocab
(the four Falcon-H1 sizes, for example) stays on the native tokenizer until its own vocab is added.

For `hunyuan-dense` and `laguna` the native tokenizer differs from toks on a load-time probe, so their canary compares
toks with golden Hugging Face ids (`k_golden`), as for Laya.

## Provenance

- Reference: Hugging Face tokenizers 0.23.2 on each family's own `tokenizer.json` (sha256s in `MANIFEST.json`).
- Texts: 151. The first 109 are the texts of `tests/toks-fixtures/families-2` of at most 256 bytes and its first text
  over 1 KiB, in order. The other 42 are seeded strings built from the families' own added tokens (glued to text, alone,
  doubled and around whitespace); families with the same tokens share a string. Every family is judged on all 151.
- Before a family was accepted it was also judged on strings holding every one of its added tokens (4 to 1003 per
  family). Those strings are not frozen here.
- Modes and rules (R1-llama-bos-eos, R2-gguf-special-labels) are those of `tests/toks-fixtures/v1`, with the token
  types, BOS/EOS ids and BOS/EOS defaults as llama-vocab resolves them. R1 adds a BOS for 13 families and an EOS for
  the three jina-v2 families; R2 changes the special flag of added tokens in 9 families. `MANIFEST.json` has both per
  family.

## Negative controls

Every toks run plants one corrupted expected id and must report it. The native tokenizer misses texts on 14 of the 45
vocabs; each of those has a `native-fails` test. On the other 31 the native tokenizer passes this challenge too.
