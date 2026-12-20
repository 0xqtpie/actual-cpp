# actual-cpp

[![CI](https://github.com/actual-computer/actual-cpp/actions/workflows/public-ci.yml/badge.svg?branch=master)](https://github.com/actual-computer/actual-cpp/actions/workflows/public-ci.yml) [![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE) [![fork of llama.cpp](https://img.shields.io/badge/fork%20of-llama.cpp-blue)](https://github.com/ggml-org/llama.cpp) [![platforms](https://img.shields.io/badge/platforms-Metal%20%C2%B7%20CUDA%20%C2%B7%20ROCm%20%C2%B7%20CPU-blue)](docs/build.md)

![actual-cpp](media/actual-cpp-cover.jpg)

**The inference engine inside the [Actual](https://actual.inc) client.**

actual-cpp is Actual Computer's fork of [llama.cpp](https://github.com/ggml-org/llama.cpp). It is the engine the Actual
client runs on Macs, on the DGX Spark and on consumer NVIDIA cards. It tracks upstream: the history here keeps every
llama.cpp commit with its original hash, so merges and cherry-picks work in both directions.

[Build guide](docs/build.md) · [In Search of Perfection](https://actual.inc/blog/in-search-of-perfection) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## Use it with the Actual client

actual-cpp ships inside the [Actual](https://actual.inc) client, which installs the engine, downloads models and serves
a local OpenAI-compatible API. Most people should use it that way.

```bash
curl -fsSL 'https://actual.inc/install?channel=stable' | bash   # macOS (Apple silicon) and Linux
actual                              # start the local service and print its status
actual models search gemma          # find a model
actual models download <model>      # an identifier from the search or from https://models.actual.inc
actual models load                  # choose an installed model
actual status --format json         # api.url is the local API: http://127.0.0.1:8080 unless that port is taken
```

```bash
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "<id from /v1/models>", "messages": [{"role": "user", "content": "Hello"}]}'
```

- The installer ends with `actual login`. Signing in is required for the website and relay; `actual --offline` runs
  the local API only, without relay, telemetry or clustering.
- On Windows the install command is a PowerShell line generated on the website: see
  [Set up on Windows](https://actual.inc/docs/windows-setup). Platform notes are in the
  [macOS](https://actual.inc/docs/macos-setup) and [Linux](https://actual.inc/docs/linux-setup) guides, and everything
  else is in the [docs](https://actual.inc/docs).
- The local API also serves `/v1/completions`, `/v1/responses` and `/v1/messages`.
- If you run your own `actual-server` (below), `actual --attach <URL> --model <name>` puts the client's local API,
  relay and monitoring in front of it. The engine keeps control of model loading.

## Build from source

Apple silicon (Metal):

```bash
git clone https://github.com/actual-computer/actual-cpp && cd actual-cpp
cmake -B build -DGGML_METAL=ON
cmake --build build --config Release -j
```

NVIDIA (CUDA toolkit installed):

```bash
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j
```

CPU only:

```bash
cmake -B build -DGGML_METAL=OFF      # the flag matters on macOS only, where Metal is on by default
cmake --build build --config Release -j
```

Run the server with a small model and send it a request:

```bash
./build/bin/actual-server -hf ggml-org/gemma-3-1b-it-GGUF --port 8080
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello"}]}'
```

`actual-server` is this tree's llama-server; the build also provides it as `llama-server`, the same binary under
upstream's name. `./build/bin/llama-cli -hf ggml-org/gemma-3-1b-it-GGUF` chats in the terminal. The server's options
and API are in [tools/server/README.md](tools/server/README.md), and what the fork adds to it is in
[tools/server/README-actual.md](tools/server/README-actual.md).

[docs/build.md](docs/build.md) covers everything else: ROCm, Windows, the DGX Spark, the other backends, build options
and the environment switches. There are no pre-built binaries or Docker images of this tree outside the Actual client.

## What we add

On top of upstream llama.cpp. [FORK.md](FORK.md) is the complete list: every entry with its switch, its tests and its
files, checked in CI against every file that differs from upstream.

**NVIDIA** (DGX Spark and RTX Blackwell unless noted)

- int8 GEMMs for prefill: Q4_K read in place (`mmq-q4k-gemm.cu`), Q8_0 after a one-time in-place repack
  (`mmq-soa-gemm.cu`), both with an mbarrier-ring main loop.
- A fused f16 GEMM for Q4_K and Q6_K weights (`kqf16.cu`).
- Prefill graph fusions around those GEMMs: one activation conversion shared by several matmuls, norms and SwiGLU
  written in the next GEMM's input format (`fusion.cu`).
- Flash attention that skips chunks of the KV cache the mask hides, on every GPU that runs the tensor-core kernel.
- This tree's version of the few-row multiply (`mmq-few.cu`), on by default on the DGX Spark only. It does not have
  upstream's newer variants for NVFP4, F8_E4M3, BF16 and HIP; those cases take the regular kernels.

**Apple GPUs**

- The few-row multiply extended from 16 to 64 rows on GPUs without the tensor API (M1 to M4).
- On M5-class GPUs, a tensor-API GEMM for Q4_K, Q6_K and Q8_0 (`mul_mm_q4kt.metal`), on once its on-device
  self-test passes. An int8 GEMM for Q8_0 (`mul_mm_q8i.metal`) is opt-in with `GGML_METAL_Q8_0_INT8=1`.
- Flash attention: blocks hidden from a partial query tile are skipped, and a row-list K/V read that is the default
  on the M3 Ultra only (`GGML_METAL_FA_VEC_ROW_LIST=1` elsewhere).
- For gated delta net layers: a row-blocked kernel for head size 128, a time-major convolution for prompt
  processing, and a fused ADD + RMS_NORM.

**Long context and many streams**

- Per-sequence blocks in a shared KV cache, so the kernels above can skip other sequences' chunks. Upstream's
  per-row KV indexing is in the tree as well.
- Sequences in non-adjacent slots decoded in one batch (CPU and CUDA).
- The attention mask of a large batch filled on several threads.
- Sampling for all slots of a step in parallel, returning the same tokens.
- Prompts served oldest first under a per-step token budget. A cap on prompt tokens while other slots decode is
  available (`--prefill-decode-cap`) and off by default.
- For Qwen 3.5 class models, the two small projections of a gated delta net layer joined at load.

**`actual-server`**, the fork's llama-server ([tools/server/README-actual.md](tools/server/README-actual.md))

- What a managing process needs: `--parent-pid`, an `aci` object in `/props`, and extra `/metrics` lines.
- A bounded `/v1/responses` store behind `previous_response_id`, and `/v1/responses/compact`.
- Strict memory fitting (`--fit-strict`): refuse to load instead of overcommitting the host.
- Speculative decoding policy: an embedded MTP head is used automatically (`--spec-auto`), its draft length follows
  load, and a DSpark or DFlash drafter is checked against the target at startup.
- Requests with a reasoning effort the chat template does not know are clamped to one it accepts.
- A serving mode for laya decision models.

**Tokenization**

- [toks](https://github.com/actual-computer/toks) is vendored under `vendor/toks` (Apache-2.0). It serves the
  vocabularies it reproduces exactly against Hugging Face tokenizers, checked at load; everything else uses the
  native tokenizer.
- toks is built with its NEON or AVX2 kernels on Linux, macOS (universal builds included) and Windows x86-64; an
  MSVC build needs `clang-cl` to assemble them. Other targets get its portable C build at about half the speed.
  The configure log (`toks: compiled tier = ...`) and the load log (`tokenizer backend = ...`) name the tier.
- `convert_hf_to_gguf.py` embeds the model's `tokenizer.json` in the GGUF (`tokenizer.huggingface.json`;
  `--no-tokenizer-json` leaves it out), and a GGUF that carries it is tokenized by toks from that file with no
  per-model code: BPE, WordPiece and Unigram vocabularies, after the loader has checked the file against the GGUF's
  vocab and against the Hugging Face ids the converter recorded.

**Fixes upstream does not have yet**

- `tool_choice: required` no longer lets a model answer without calling a tool.
- The RPC server refuses messages above 256 MiB instead of allocating what the length prefix asks for.
- Metal recovers after a failed command buffer, and reports free memory no larger than what the system has.
- The prompt cache drops an entry whose state write or restore failed.
- Video input is sampled to a bounded number of frames.
- The converter can pin a Hugging Face revision and retries failed range reads.
- The build pins the prebuilt web UI by version and checksum.

Everything else is llama.cpp's, including the int8 tensor-core multiplies (MMQ), MTP, the DFlash/DSpark drafters and
the base Gated DeltaNet kernels that the items above build on.

The kernel routes are on by default on the hardware named, and `test-backend-ops` compares them with the CPU
reference at the tolerance upstream uses. A few changes have no switch or no test of their own; FORK.md says which.
The environment switches are in [docs/build.md](docs/build.md).

Measurements against upstream, with the conditions for every number, are in
[In Search of Perfection](https://actual.inc/blog/in-search-of-perfection).

## Tracking upstream

The history keeps every upstream llama.cpp commit with its original hash, and upstream is merged regularly.
[FORK.md](FORK.md) lists every difference from upstream by purpose, and CI checks that the list is complete.
`scripts/fork-delta.sh <upstream-ref>` lists exactly how this tree differs from any upstream commit. General llama.cpp
usage (models, GGUF conversion and quantization, the command-line tools, grammars, bindings) works the same here and
is documented in [upstream's README](https://github.com/ggml-org/llama.cpp#readme) and in [docs/](docs).

## Contributing, security, license

- Development happens in an internal tree and is exported here, roughly weekly. Pull requests are welcome and are
  picked up through that tree with your authorship: see [CONTRIBUTING.md](CONTRIBUTING.md). Questions and proposals go
  to [Discussions](https://github.com/actual-computer/actual-cpp/discussions).
- Report vulnerabilities privately: see [SECURITY.md](SECURITY.md).
- MIT, like llama.cpp ([LICENSE](LICENSE)). Vendored code under [vendor/](vendor) keeps its own license;
  `vendor/toks` is Apache-2.0 with its own notices.
