#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"

// int8 mma.sync Q4_K prefill GEMM (default on GB10 and sm_120, GGML_CUDA_Q4K_SOA=0 disables it; see mmq-q4k-gemm.cu).
// Reads the GGUF Q4_K bytes in place: 144-B superblocks are 16-B aligned, so no repack exists.

// GGML_CUDA_Q4K_SOA not "0", "off" or "false" (any case), a single GB10 or sm_120 device (where ggml_cuda_q4k_gemm_shape_ok
// takes only whole 2048-token slices) and a CUDA build with
// an sm_80+ image that is not GGML_CUDA_FORCE_MMQ or GGML_CUDA_FORCE_CUBLAS. Cached.
bool ggml_cuda_q4k_gemm_enabled();

// Weight/shape gate: enabled, Q4_K, non-view 2-D contiguous weight with 16-B aligned data, K % 256 == 0,
// N % 256 == 0, ne11 >= the minimum batch (GGML_CUDA_Q4K_SOA_MIN_NE11, default 256). A single weight (plain MUL_MAT,
// a Q4_K ffn_down) also needs 2048+ rows, where it beats kqf16 / MMQ; the FFN gate/up dual tile has no row floor.
bool ggml_cuda_q4k_gemm_shape_ok(const ggml_tensor * src0, int64_t ne11);

// Full gate for a plain MUL_MAT: the shape gate plus F32 contiguous 2-D src1/dst.
bool ggml_cuda_should_use_q4k_gemm(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

void ggml_cuda_mul_mat_q4k_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                const ggml_tensor * src1, ggml_tensor * dst);

// Test hook: runs of the path `name` ("gemm", "ffn", "ffn_f16", "swiglu", "ffn_f32") in this process, -1 when disabled.
int64_t ggml_cuda_q4k_gemm_counter(const char * name);

// FFN arm: the gate/up dual tile emits ffn_down's input with swiglu folded: the int8 X image for a Q4_K ffn_down
// (int8 Q4_K GEMM), f16 rows for any other ffn_down (kqf16, which the caller has checked takes it).
// ggml_cuda_q4k_gemm_ffn_ok: the dual tile equals the separate gate / up GEMMs (they run unsplit).
bool ggml_cuda_q4k_gemm_ffn_ok(const ggml_tensor * w_gate, const ggml_tensor * w_up, int64_t ne11);
void ggml_cuda_mul_mat_q4k_gemm_ffn(ggml_backend_cuda_context & ctx, const ggml_tensor * w_gate,
                                    const ggml_tensor * w_up, const ggml_tensor * input,
                                    const ggml_tensor * w_down, ggml_tensor * dst);

// GLU arm: the dual tile writes silu(gate)*up (f32) into the GLU node's output; ffn_down then runs on its own route.
void ggml_cuda_mul_mat_q4k_gemm_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * w_gate,
                                    const ggml_tensor * w_up, const ggml_tensor * input, ggml_tensor * glu);

// Swiglu arm: silu(gate)*up folded into the X quantizer, then the GEMM on the Q4_K weight.
void ggml_cuda_mul_mat_q4k_gemm_swiglu(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                       const ggml_tensor * glu, ggml_tensor * dst);
