# toks (vendored)

toks is Actual Computer's tokenizer: given a model's Hugging Face `tokenizer.json`, it returns exactly the ids
Hugging Face tokenizers returns, from a C library with hand-written NEON and AVX2 kernels.

- Upstream: https://github.com/actual-computer/toks (private)
- Version: 0.3.1, commit `361883a3945e1bb6fb159d7f1a4468fc08bc3ac0`
- Copied: `include/`, `src/`, `LICENSE` and `THIRD_PARTY_NOTICES.md` (Unicode License v3 for the `src/gen` tables),
  unmodified. The upstream tree's tests, tools and docs are not vendored.
- License: Business Source License 1.1 (`LICENSE`), licensor Actual Computer Inc.
- Build: `CMakeLists.txt` here (not upstream's Makefile) compiles the same sources with the same semantic and Linux
  hardening flags (minus the warning set) into an object library that `src/CMakeLists.txt` adds to libllama. Enabled
  for gcc or clang on arm64 and x86-64 under Linux, macOS and Windows; anywhere else (MSVC, other ISAs) the build skips
  it and tokenization stays native.

## Updating

```sh
rm -rf vendor/toks/include vendor/toks/src vendor/toks/LICENSE vendor/toks/THIRD_PARTY_NOTICES.md
git -C <toks checkout> archive <commit> include src LICENSE THIRD_PARTY_NOTICES.md | tar -x -C vendor/toks
```

Then update the commit above and run the tokenizer tests (`ctest -R test-tokenizer`), including the toks challenge.

## How aci-cpp uses it

`src/llama-toks.cpp` rebuilds a `tokenizer.json` from the GGUF's tokenizer metadata (vocab, merges, token types) plus a
per-family template, loads it with `toks_load_mem_copy`, and checks it against the native tokenizer on fixed probe texts
before serving any call. Only families whose template is verified against Hugging Face are listed there.
Texts over 32 KiB are encoded in parts at toks's certified cut points, so a thread's scratch stays at a few MiB
(`ACI_TOKS_CHUNK_BYTES` overrides the part size, for tests). `ACI_TOKS=0` in the environment keeps every vocab on the
native tokenizer.
