# toks (vendored)

toks is Actual Computer's tokenizer: given a model's Hugging Face `tokenizer.json`, it returns exactly the ids
Hugging Face tokenizers returns, from a C library with hand-written NEON and AVX2 kernels.

- Upstream: https://github.com/actual-computer/toks
- Version: 0.3.4, commit `9bdb818c347e66854645cc233f165c3e53d028f2` (tag `v0.3.4`)
- Copied: `include/`, `src/`, `LICENSE` and `THIRD_PARTY_NOTICES.md` (Unicode License v3 for the `src/gen` tables),
  unmodified. The upstream tree's tests, tools and docs are not vendored.
- License: Apache License 2.0 (`LICENSE`), Actual Computer Inc.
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

## How actual-cpp uses it

`src/llama-toks.cpp` gives toks a `tokenizer.json` by one of two routes, and `llama_vocab::impl::tokenize`
(`src/llama-vocab.cpp`) then encodes whole texts with it, adding BOS / EOS / SEP itself (`TOKS_NO_POSTPROCESS`).

**Embedded.** A GGUF that carries its model's own `tokenizer.json` in `tokenizer.huggingface.json` is loaded from
those bytes with `toks_load_mem_copy` (`llama_toks_init_embedded`). No family table is involved, so a new model needs
no code. It serves BPE, WordPiece (`tokenizer.ggml.model = bert`) and Unigram (`t5`) vocabularies. Before any call is
served:

- The file is scanned independently of toks, and every GGUF token must be the file's token of the same id. Only the
  converter's own rewrites count as the same token: spaces for `▁` in an added token, the phantom-space spelling of a
  WordPiece vocab (`##ing` stored as `ing`, `the` as `▁the`), and `[PAD<n>]` filler. Every id of the file must exist
  in the GGUF, and every token the GGUF file types as control, user-defined or unknown must be an added token of the
  file.
- Each added token's special flag is set from the token type llama.cpp ends up with (user-defined: not special;
  control, unknown, unused and filler: special), by rewriting the flag's bytes in a copy of the file. llama.cpp's
  `parse_special = false` (`TOKS_ADDED_NONSPECIAL`) then recognizes user-defined tokens only, as it does natively,
  whatever the file says. With no flag to change, the file's bytes are loaded as they are.
- toks must load the file and report the same added tokens with those flags (`toks_added`).
- Canary: the converter records Hugging Face tokenizers' ids for probe texts in the GGUF
  (`tokenizer.huggingface.canary.texts` / `.ids` / `.source`), once with every added token recognized and once with
  none, so they do not depend on the flags above. toks must reproduce every one (`TOKS_ADDED_ALL`, `TOKS_ADDED_NONE`).
  A GGUF that embeds the file without recorded ids is served only if toks agrees with the native tokenizer on the
  probes and on the special tokens inside text: with nothing recorded, a disagreement cannot be attributed.
- The file's truncation and padding are not applied (`TOKS_NO_TRUNCATE | TOKS_NO_PAD`).

`convert_hf_to_gguf.py` writes these keys by default (`--no-tokenizer-json` leaves them out) when the model has a
`tokenizer.json` and the tokenizer transformers loads for the model returns the same ids as the file alone on the
probes; a tokenizer class that rebuilds the pipeline at load (the Llama tokenizer does) is not embedded. The GGUF
grows by the size of the file; every other key is written as before, in the same order.

Sentencepiece BPE vocabularies (`tokenizer.ggml.model = llama`) are not served from an embedded file. toks reproduces
such a file exactly as well, but for those models the file is often not the tokenizer transformers runs, and a GGUF
does not say which case it is.

**Rebuilt.** Without the key, `llama_toks_init` rebuilds a `tokenizer.json` from the GGUF's tokenizer metadata (vocab,
merges, token types) plus a per-family template, for BPE vocabularies only, and checks it against the native tokenizer
on fixed probe texts (or against golden Hugging Face ids where the native tokenizer is known to be wrong). Only
families whose template is verified against Hugging Face are listed there.

Any failed check logs its reason (`embedded tokenizer.json not used (...)`) and leaves the vocabulary to the next
route, then to the native tokenizer. Texts over 32 KiB are encoded in parts at toks's certified cut points, so a
thread's scratch stays at a few MiB (`ACI_TOKS_CHUNK_BYTES` overrides the part size, for tests). `ACI_TOKS=0` in the
environment keeps every vocab on the native tokenizer.
