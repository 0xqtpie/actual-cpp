# Qwen prefill on RTX Blackwell

The CUDA path combines chunked gated delta net, transposed concatenation,
Q8 activation reuse, RMS/SiLU fusion, and Q8 tile/scaling improvements. It
preserves the GGUF quantization and KV type selected by the caller. No benchmark
environment variables are required.

## Weight and request-state ownership

Weights retain their ordinary backend representation. There is no persistent
packed copy of model weights, cache admission mutex, or packed-weight graph
generation. The Q8 tile changes operate inside the matmul kernel, and shared
activation quantization uses the existing backend workspace lifetime.

KV/prompt caching, recurrent state, CUDA graph replay and MTP state retain their
existing ownership and behavior. Removing the packed-weight experiment does not
disable these mechanisms or cause model weights to reload between requests.

The persistent packed layout was rejected after matched measurements on
Qwen3.8-27B Q8_0. It increased peak device memory from about 27.8 to 52.3 GiB
for a further 7.3% prefill throughput over the other optimizations. A selective
4 GiB cache added only 1.5%. The cache-free experiment retained approximately
21–22% faster prefill than the original engine, with essentially unchanged
decode. Final-source qualification is tracked separately; these
measurements are specific to the pinned RTX/model/workload.

## Verification

Build with `-DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=ON` and an appropriate CUDA
architecture. On an isolated GPU:

```sh
./build/bin/test-cuda-weight-lifecycle
./build/bin/test-cuda-weight-lifecycle --pressure
./build/bin/test-backend-ops test -b CUDA0 -o GATED_DELTA_NET
./build/bin/test-backend-ops test -b CUDA0 -p 'q8_pair|q8_glu|residual_rms|rms_silu_projection'
GGML_CUDA_DISABLE_GRAPHS=1 ./build/bin/test-cuda-weight-lifecycle
```

The weight lifecycle regression covers graph replay, shared contexts, nine
mutation methods, repeated buffer destruction/reload, graph writes, width
transitions and gate/up matrix mutation. It compares weight-usage buffers with
compute-usage buffers without relaxing the existing numerical threshold. The
optional `--pressure` case allocates a large fraction of free VRAM; run it only
on an otherwise idle device. CUDA absence returns CTest skip code 77.

Use the same model shard hashes, batch and microbatch, F16 KV, input/output
lengths, and independent counterbalanced processes for throughput comparisons.
Measure native throughput separately from profiling. Retain both cold and warm
request measurements and check actual prompt-token reuse. Operator/lifecycle
tests do not replace full-model quality or repeated serving verification.

## Provenance

The chunked GDN work adapts the MIT-licensed proof of concept by Jesus Gulfo
(jesdga95) in https://github.com/ggml-org/llama.cpp/discussions/28514 . The source
attachment is `01-cuda-chunked-gdn-and-graph-fusions.patch`, SHA256
`eca4af17d82d4cb82ae8660017fbf8190ec3385fe0fad94ec230e07d3fe5e2b6`.
The adaptation narrows dispatch and adds alignment, retained-state, extreme-gate,
and graph fusion regressions.

This fork's CI builds and tests changes. Merging does not update the Actual
Client dependency pin or deploy a service. Downstream adoption requires a
separate dependency update and its platform/model qualification.
