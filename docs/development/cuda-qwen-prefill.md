# Qwen prefill on RTX Blackwell

The CUDA path combines chunked gated delta net, transposed concatenation,
Q8 activation reuse, RMS/SiLU fusion, and a packed Q8 weight cache. It preserves
the GGUF quantization and KV type selected by the caller. No benchmark environment
variables are required.

## Packed weight ownership

Packing is limited to one visible CUDA device, compute capability 12.0, and a
build containing that architecture. Other devices, multi-device configurations,
HIP, MUSA, forced cuBLAS, unsupported shapes, mutable graph outputs, and
insufficient memory use the existing matmul path. Eligible weights are contiguous
2-D Q8_0 tensors in CUDA weight buffers, with rows divisible by 128 and columns
by 256. The activation width must be 512. The bulk-copy variant additionally
requires 17,408 rows and 5,120 columns; other eligible matrices use the packed
asynchronous-copy variant.

The cache belongs to the weight buffers, not a model name or an inference
context. Multiple backend contexts reuse the same packed allocation. Upload,
copy, memset, clear, and buffer destruction invalidate the affected buffer.
Graph outputs exclude their entire backing buffer from packing, including
views. A generation change clears each context's captured graphs before replay.
CUDA allocation failure during packing falls back to the ordinary kernel.

The cache mutex orders preparation, kernel/graph submission and invalidation.
It does not wait for steady-state graph execution. Packed allocations use
`cudaMalloc`/`cudaFree`, whose free operation synchronizes prior readers; they
must not be replaced with asynchronous pool allocations without changing this
lifetime contract. As with ordinary backend tensors, callers must synchronize
asynchronous uploads before consuming changed weights on another context.

Admission reserves the larger of 4 GiB and one quarter of device memory. The
shared cache cap is the smaller of 32 GiB and one third of device memory.
Backend buffer allocation evicts packed weights when needed to maintain that
reserve. Eviction invalidates graph generations. The original weights remain
available for decode and fallback, so packing can add substantial VRAM use.
The research configuration used an additional 24.07 GiB for Qwen3.8-27B Q8_0.

## Verification

Build with `-DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=ON` and an appropriate CUDA
architecture. On an isolated GPU:

```sh
./build/bin/test-cuda-weight-cache
./build/bin/test-cuda-weight-cache --pressure
./build/bin/test-backend-ops test -b CUDA0 -o GATED_DELTA_NET
./build/bin/test-backend-ops test -b CUDA0 -p 'q8_pair|q8_glu|residual_rms|rms_silu_projection'
GGML_CUDA_DISABLE_GRAPHS=1 ./build/bin/test-cuda-weight-cache
```

`--pressure` deliberately allocates most available VRAM to test eviction,
fallback, and readmission. Run it only on an otherwise idle device. The ordinary
test covers graph replay, shared contexts, nine mutation methods, repeated
buffer destruction/reload, writes inside a graph, width fallback, and the bulk
kernel. It compares with an uncached CUDA weight buffer; it does not replace
CPU-oracle operator tests or full-model quality evaluation. CUDA absence returns
CTest skip code 77.

Use the same model shard hashes, batch and microbatch, F16 KV, input/output
lengths, and independent counterbalanced processes for throughput comparisons.
Measure native throughput separately from Nsight captures. Confirm that the
packed and bulk kernels actually execute. The research result was approximately
31% faster native prefill at 512, 2,048 and 8,192 tokens with unchanged decode;
that result predates lifecycle integration and is not qualification of this
final implementation. Current verification is tracked separately.

## Provenance

The chunked GDN work adapts the MIT-licensed proof of concept by Jesus Gulfo
(jesdga95) in https://github.com/ggml-org/llama.cpp/discussions/28514 . The source
attachment is `01-cuda-chunked-gdn-and-graph-fusions.patch`, SHA256
`eca4af17d82d4cb82ae8660017fbf8190ec3385fe0fad94ec230e07d3fe5e2b6`.
The adaptation narrows dispatch and adds alignment, retained-state, extreme-gate,
and graph fusion regressions. Packed Q8 work retains the existing MMQ numerical
implementation rather than a second copy of the matmul code.

This fork's CI builds and tests changes. Merging does not update the Actual
Client dependency pin or deploy a service. Downstream adoption requires a
separate dependency update and its platform/model qualification.
