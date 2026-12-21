# toks (vendored)

toks is Actual Computer's tokenizer: given a model's Hugging Face `tokenizer.json`, it returns exactly the ids
Hugging Face tokenizers returns, from a C library with hand-written NEON and AVX2 kernels.

- Upstream: https://github.com/actual-computer/toks
- Version: **0.4.2**, tag `v0.4.2`, commit `aceb2e496a30d2f72d022d50e398ead12523c704`.
- Copied, unmodified: `CMakeLists.txt`, `include/toks.h`, `src/asm`, `src/core`, `src/gen`, `src/par`,
  `src/platform`, `LICENSE` and `THIRD_PARTY_NOTICES.md` (Unicode License v3 for the `src/gen` tables).
- Not copied: toks's image library (`include/toks_img.h`, `src/img`), which nothing here uses and
  `CMakeLists.txt` does not build, and the upstream tree's tests, tools and docs.
- `src/gen/dict.c` is 4.3 MB: toks writes its piece dictionary as integer initializers, because cl refuses a
  string literal over 65,535 bytes. The object's data is the same as before.
- License: Apache License 2.0 (`LICENSE`), Actual Computer Inc.

## Build and speed class

`cmake/toks.cmake` adds toks's own `CMakeLists.txt` with `add_subdirectory`, as an object library whose objects
`src/CMakeLists.txt` puts into libllama. toks builds one of two configurations: its hand-written asm kernels (NEON on
arm64, AVX2 on x86-64) or a portable C-only build that returns the same ids at about half the speed (the scalar
tier). What each target gets:

| target | compiler | toks build |
|---|---|---|
| Linux, macOS: arm64, x86-64 | gcc, clang | asm kernels |
| macOS universal (`CMAKE_OSX_ARCHITECTURES=arm64;x86_64`) | Apple clang | asm kernels, each slice its own |
| Windows x86-64 | clang, clang-cl, MinGW gcc | asm kernels |
| Windows x86-64 | MSVC (cl) | asm kernels, assembled by clang-cl; portable if no clang-cl is found |
| Windows arm64, any other 64-bit little-endian target | any | portable |
| 32-bit or big-endian | any | toks is not built; tokenization stays native |

cl cannot assemble the kernels (GNU-syntax `.S` files); clang-cl can, and its objects link with cl's.
`cmake/toks.cmake` looks for `clang-cl` on `PATH`, in Visual Studio's "C++ Clang tools for Windows" component and
in a standalone LLVM install, and passes it to toks as `TOKS_ASM_COMPILER` (which can also be set by hand). Without
one, an MSVC x64 build is the portable configuration, with a CMake warning.

A slow configuration cannot hide:

- The configure log has one line `toks: compiled tier = ...`: `asm kernels (...)`, or `PORTABLE C, scalar only`
  with the reason, and a warning when the target has kernels and the build left them out.
  `-DTOKS_PORTABLE=OFF` turns that case into a configure error; `-DTOKS_PORTABLE=ON` asks for the portable build.
- The load log names the tier bound on the machine it runs on: `tokenizer backend = toks 0.4.2 (avx2 kernels, ...)`,
  or `(scalar: SLOW, <reason>, ...)`. The asm build still binds the scalar tier on an x86-64 CPU without AVX2 and
  BMI2, or when `TOKS_TIER=scalar` is set.
- `test-tokenizer-toks-tier` loads a vocab and fails when a target of the first four rows binds the scalar tier on
  a CPU that has the kernels' features.

## Updating

```sh
cd vendor/toks
git rm -rq CMakeLists.txt LICENSE THIRD_PARTY_NOTICES.md include src
git -C <toks checkout> archive <commit> CMakeLists.txt LICENSE THIRD_PARTY_NOTICES.md include/toks.h \
    src/asm src/core src/gen src/par src/platform | tar -xm
git add .
```

`tar -m` gives the files the time of the copy. Without it they carry the commit's date, older than the objects of
an existing build directory, and a build tool that compares timestamps keeps the previous snapshot's kernel objects.
The build also guards against that itself (`cmake/toks.cmake` rebuilds toks when the sha256 of any vendored file
changes).

Then update the commit above and run the tokenizer tests (`ctest -R test-tokenizer`), configured with
`-DACI_TOKS_VOCAB_DIR=<dir>` so every family is tested. A family whose test fails after an update is not served by
that toks: its fingerprint stays out of `src/llama-toks.cpp` until it passes again.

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
route, then to the native tokenizer. `ACI_TOKS=0` in the environment keeps every vocab on the native tokenizer.

### Scratch pool, chunking, and parallel batching

- **Direct encode.** `llama_tokenize` (`llama_vocab::impl::tokenize`) calls `llama_toks_encode_into`, which writes
  the ids into the caller's buffer and reads the text in place, with no heap allocation for texts up to `chunk_bytes`
  (256 KiB; `ACI_TOKS_CHUNK_BYTES` overrides it for tests). The ids llama.cpp puts around a text (BOS, EOS, SEP) come
  from one helper for all four vocab types (`toks_frame_of`).
- **Per-vocab scratch pool.** Each `llama_toks` keeps up to 64 scratches (2 MiB-aligned OS mappings, initialized with
  flags `0`: 2 MiB piece cache and 4 MiB segment memo), mapped when first taken. Which are taken is one atomic word.
  A call that finds none taken gets slot 0, so requests that arrive one at a time on different HTTP worker threads
  keep hitting the same warm cache and memo. A call that finds others running goes back to the slot its thread held
  the last time that happened (else the lowest free one), so threads that tokenize at the same moment keep a scratch
  each instead of passing them between cores. The pool holds as many scratches as calls ever overlapped: 5 to 9 MiB
  resident each for BPE, about 4 MiB for WordPiece and Unigram, more than the caches alone because the mappings ask
  for huge pages (measured: 25 to 55% more throughput when requests move between threads). With all 64 taken, and
  for a scratch over 64 MiB, a call maps one for itself.
- **Prefix-stable chunking.** A text longer than `chunk_bytes` is cut at certified points. Each cut is asked of toks
  in a 32 KiB window around `previous cut + chunk_bytes`, so earlier cuts stay where they were as a prompt grows and
  keep hitting the segment memo. A window is a text of its own to toks, so a cut is kept only when everything toks
  read to certify it (the longest added token plus 16 bytes either side) lies inside the window; otherwise, and when
  a window holds no cut, one `toks_split_points` call over the remainder plans the rest.
- **Texts without cuts.** Some tokenizers certify no cut (the Phi-3 and Llama 2 sentencepiece pipelines) and some
  texts have none (CJK without spaces for WordPiece, long runs without whitespace). They are encoded in one call with
  a scratch of about 35 bytes per text byte (108 with an NFC normalizer), up to 4 GiB; beyond that, or when the system
  refuses the mapping, the text is tokenized natively and counted as a fallback.
- **Lazy `toks_par`.** A per-vocab `toks_par` pool (at most 4 participants, the caller included, never more than
  `llama_vocab_set_tokenize_threads` allows; 1 turns it off) is created by the first qualifying call: one text of
  2 MiB or more for which the plan above found a cut at every target, or a plain-string batch through
  `llama_tokenize_batch` / `common_tokenize_batch` (4 or more items of at most 1 MiB, 64 KiB or more in total; used by
  `/embeddings`, `/rerank` and array prompts). It is skipped while another call is encoding on the vocab. `toks_par`
  keeps what a call made it allocate (4 bytes of staging per id of a split text, each worker's scratch at its largest
  part), so the pool is destroyed after a text over 32 MiB and created again, in about 4 ms, by the next call that
  qualifies.

### Benchmarks and warm-state tests

- `test-tokenizer-toks-warm` (run by `ctest -R test-tokenizer`) asserts zero scratch re-initializations and
  preserved segment memo hits across sequential single-thread chat turns, across distinct OS threads, across >256 KiB
  chunked prefix growth, under 12-thread contention, and exactness for `llama_tokenize_batch`, >= 2 MiB parallel
  encode, and `ACI_TOKS=0` fallback.
- `test-tokenizer-toks-chunk` (run by `ctest -R test-tokenizer`) compares `llama_tokenize` with one `toks_encode`
  call over the whole text, on texts built to make cutting hard and at the sizes where the bridge starts cutting and
  threading, for byte-level BPE, sentencepiece BPE, WordPiece and Unigram; it also holds `llama_tokenize_batch` to
  `llama_tokenize`'s return values for buffers that fit, are short or are absent.
- `test-tokenizer-toks-bench` measures direct `toks_encode` / `toks_par` against `llama_tokenize` /
  `llama_tokenize_batch` / `common_tokenize` and `ACI_TOKS=0` native tokenization across cold / pass / warm states,
  64 B to 16 MiB inputs, model load time, multi-turn growing chat (1T and HTTP thread pool with RSS delta), and
  batches:

```sh
./build/bin/test-tokenizer-toks-bench \
    --gguf models/ggml-vocab-qwen38.gguf \
    --toks-json /path/to/qwen38/tokenizer.json \
    --corpus en:/path/to/en1.txt,/path/to/en2.txt \
    --sizes 64,512,4096,32768,1048576,16777216 \
    --common --chat --batch --concurrent 1,16,200 --reps 5
```
