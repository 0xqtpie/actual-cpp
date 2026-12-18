# CUDA prefill fusions

While it evaluates a graph, the CUDA backend replaces some runs of nodes with one kernel
(`ggml_cuda_try_fuse` in `ggml/src/ggml-cuda/fusion.cu`). This note covers the fusions this fork adds around its
prefill GEMMs. They run next to upstream's fusions, which include the ones for gated delta net layers (Qwen3.8).
The GEMMs themselves and their switches are described in
[build.md](../build.md#runtime-cuda-environmental-variables).

## What is fused

- **Shared activation conversion.** An input read by two or more quantized matmuls is converted to f16, or
  quantized to int8, once. The later matmuls read that copy.
- **Norm and activation outputs in the next matmul's format.** `ADD + RMS_NORM + MUL` and SwiGLU also write their
  result in the f16 or int8 form the following GEMM reads, so that GEMM skips its own conversion.
- **Gate/up + SwiGLU.** The Q4_K gate and up projections of an FFN block and the SwiGLU between them run as one
  GEMM that feeds `ffn_down`.
- **RMS_NORM, weight and SiLU of a projection.** `RMS_NORM * w * silu(projection)` runs as one kernel after the
  projection, on RTX Blackwell (sm_120) and DGX Spark (GB10) only. Its output matches the unfused nodes bit for bit.
- **Concatenation with a transposed source** (`ggml/src/ggml-cuda/concat.cu`) is one tiled kernel instead of a
  transpose followed by a copy.

A fusion applies only when the node pattern, the tensor types and shapes, and the memory ranges all match. Otherwise
the nodes run one by one. No environment variable is needed to turn the fusions on, and they do not change the GGUF
quantization or the KV type. Weights are not copied. The Q8_0 layout described in build.md is repacked in place.

## Switches

- `GGML_CUDA_DISABLE_FUSION=1` turns off every graph fusion of the CUDA backend, upstream's included.
- The GEMM switches in build.md (`GGML_CUDA_Q4K_SOA`, `GGML_CUDA_Q8_0_SOA`, `GGML_CUDA_Q4K_F16_FUSED`) also turn off
  the fusions that depend on that GEMM.

## Tests

Build with `-DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=ON`. `test-backend-ops` compares each fused pattern with the CPU
backend and also checks, through a per-fusion counter, that the fusion ran:

```sh
./build/bin/test-backend-ops test -b CUDA0 -o GATED_DELTA_NET
./build/bin/test-backend-ops test -b CUDA0 -p 'q8_pair|q8_glu|residual_rms|rms_silu_projection'
./build/bin/test-cuda-weight-lifecycle
GGML_CUDA_DISABLE_GRAPHS=1 ./build/bin/test-cuda-weight-lifecycle
```

`test-cuda-weight-lifecycle` checks that the kernels keep reading correct weights across graph replay, shared
contexts, buffer reloads and in-place weight changes. `--pressure` adds a case that allocates most of the free device
memory, so run it on an idle GPU only. Without a CUDA device the test exits with the CTest skip code 77.
