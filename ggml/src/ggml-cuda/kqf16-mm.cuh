#pragma once

#include "common.cuh"

// Opt-in fused Q4_K / Q6_K -> f16 mma prefill GEMM (kqf16.cuh) that replaces the sm_120 dequant-to-f16 + cuBLAS
// route for ne11 >= 2048. Enabled by GGML_CUDA_Q4K_F16_FUSED=1 (parsed by value).
bool ggml_cuda_kqf16_enabled();

// Weight/shape half of the gate: sm_120 with an sm_80+ image in the build, Q4_K or Q6_K, a non-view 2-D contiguous
// weight whose data is 16-byte (Q4_K) or 8-byte (Q6_K) aligned, ne00 % 256 == 0, ne01 % 128 == 0
// (Q6_K: ne00 / 256 % 4 == 0), ne11 >= 2048. The caller checks the activation and dst layout.
bool ggml_cuda_kqf16_supported(const ggml_tensor * src0, int64_t ne11, int cc);

// dst[t][w] (f32, row stride ldd) = sum_k x[t][k] (f16, row stride ldx) * dequant(src0)[w][k], t < ne11.
void ggml_cuda_kqf16_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const half * x, int64_t ldx,
                             float * dst, int64_t ldd, int64_t ne11);
