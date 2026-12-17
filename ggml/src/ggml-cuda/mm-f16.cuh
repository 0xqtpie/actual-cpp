#pragma once

#include "common-context.cuh"

// Shared f16 activation conversion: when several mul_mats in one graph evaluation read the same f32 tensor as src1
// (gate/up, fused qkv + gate, ...), convert it once into a dedicated buffer and let every consumer read the same
// bytes. Returns the f16 image (converted now on a miss), or nullptr when src1 is not a candidate and the caller
// converts per op. See shared_f16_convert_cache in common-context.cuh for the CUDA-graph and pool-lifetime
// constraints. emit: the caller writes the image (it is published without a conversion, and a cached entry for src1
// is not reused).
half * ggml_cuda_shared_f16_src1(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, bool emit = false);

// The shared f16 image buffer of `out` for a producer that writes the image itself (ADD + RMS_NORM + MUL), already
// published as the cache entry, or nullptr when `out` is not in shared_f16_emit or the cache cannot take it.
half * ggml_cuda_shared_f16_emit_target(ggml_backend_cuda_context & ctx, const ggml_tensor * out);

// True when the cuBLAS route of MUL_MAT(src0, src1) -> dst would run the fused Q4_K/Q6_K GEMM (kqf16-mm.cuh).
bool ggml_cuda_kqf16_takes(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

// True when the cuBLAS route of MUL_MAT(src0, src1) -> dst computes in F16 (the fused Q4_K/Q6_K GEMM included).
bool ggml_cuda_mul_mat_cublas_is_f16(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int device);

// MUL_MAT on the F16 cuBLAS route (or the fused Q4_K/Q6_K GEMM) with the rows of the contiguous f32 src1 given in f16.
void ggml_cuda_mul_mat_cublas_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const half * src1_f16);
