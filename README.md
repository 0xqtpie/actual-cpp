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

On top of upstream llama.cpp:

- **Prefill on the DGX Spark and RTX Blackwell.** Asynchronously pipelined int8 GEMMs specialized for Q4_K, read in
  place, and for Q8_0, after a one-time repack (`ggml/src/ggml-cuda/mmq-q4k-gemm.cu`, `mmq-soa-gemm.cu`).
- **Serving many streams.** Sampling runs in parallel across slots and returns the same tokens; prefill is scheduled by
  token budget across slots; the MTP draft length follows load.
- **Apple GPUs.** The few-row multiply extended to 17 to 64 rows on pre-M5 chips. On M5-class GPUs, a tensor-API
  GEMM for Q4_K, Q6_K and Q8_0 (`mul_mm_q4kt.metal`) is the default once its on-device self-test passes. An int8 GEMM
  for Q8_0 (`mul_mm_q8i.metal`) is opt-in with `GGML_METAL_Q8_0_INT8=1`.
- **Long context.** Flash attention that skips masked blocks, and per-sequence KV blocks in shared caches. The tree
  has upstream's per-row KV indexing as well. A row-list KV read path on Apple GPUs is the default only on the M3
  Ultra class (head size 256, long caches) and opt-in elsewhere with `GGML_METAL_FA_VEC_ROW_LIST=1`.
- **Tokenization.** [toks](https://github.com/actual-computer/toks) is vendored under `vendor/toks` (Apache-2.0). It
  serves the vocabularies it reproduces exactly against Hugging Face tokenizers, checked at load, and everything else
  uses the native tokenizer.
- **`actual-server`**, the fork's llama-server (see [tools/server/README-actual.md](tools/server/README-actual.md)): a
  bounded `/v1/responses` store and strict memory fitting (`--fit-strict`).

Everything else is llama.cpp's, including the int8 tensor-core multiplies, the Gated DeltaNet kernels, MTP and the
DFlash/DSpark drafters. One gap: on CUDA this tree runs its own few-row multiply (`ggml/src/ggml-cuda/mmq-few.cu`) and
does not yet have upstream's newer variants of it for NVFP4, F8_E4M3, BF16 and HIP; those cases take the regular
kernels.

Measurements against upstream, with the conditions for every number, are in
[In Search of Perfection](https://actual.inc/blog/in-search-of-perfection).

The fork's paths are on by default where `test-backend-ops` holds them to the same tolerance as upstream's against the
CPU reference. The environment switches that turn them off are in [docs/build.md](docs/build.md).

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
