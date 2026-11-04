#pragma once

#include "common.cuh"

// Fused Q4_K / Q6_K -> f16 mma prefill GEMM (kqf16.cuh) for ne11 >= 2048. On GB10 (DGX Spark) it is on by default
// and replaces MMQ's q8_1 activations; on sm_120 it is opt-in with GGML_CUDA_Q4K_F16_FUSED=1 and replaces the
// dequant-to-f16 + cuBLAS route. GGML_CUDA_Q4K_F16_FUSED unset or empty means the default, "0", "off" or "false"
// disables it everywhere and any other value enables it. Always off in GGML_CUDA_FORCE_CUBLAS builds.
bool ggml_cuda_kqf16_enabled(int cc);

// Weight/shape half of the gate: sm_120 or GB10 with an sm_80+ image in the build, Q4_K or Q6_K, a non-view 2-D contiguous
// weight whose data is 16-byte (Q4_K) or 8-byte (Q6_K) aligned, ne00 % 256 == 0, ne01 % 128 == 0
// (Q6_K: ne00 / 256 % 4 == 0), ne11 >= 2048. The caller checks the activation and dst layout.
bool ggml_cuda_kqf16_supported(const ggml_tensor * src0, int64_t ne11, int cc);

// dst[t][w] (f32, row stride ldd) = sum_k x[t][k] (f16, row stride ldx) * dequant(src0)[w][k], t < ne11.
void ggml_cuda_kqf16_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const half * x, int64_t ldx,
                             float * dst, int64_t ldd, int64_t ne11);

// Fused gate/up + swiglu (GB10): both weights Q4_K with the same shape, each supported, and a token count at which
// the unfused GEMMs run plain, so the fused values are bit-identical to them.
bool ggml_cuda_kqf16_glu_supported(const ggml_tensor * gate, const ggml_tensor * up, int64_t ne11, int cc);

// dst[t][c] (f16, row stride ldd) = f16(silu(G[t][c]) * U[t][c]), G and U = ggml_cuda_kqf16_mul_mat of x with gate / up.
void ggml_cuda_kqf16_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
                         const half * x, int64_t ldx, half * dst, int64_t ldd, int64_t ne11);
