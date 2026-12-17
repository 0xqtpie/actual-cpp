#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "soa.cuh"

// int8 mma.sync Q8_0 GEMM reading the per-row SoA weight layout (sm_120 and GB10).
// See mmq-soa-gemm.cu and soa.cuh.

// Dispatch gate: SoA-repacked Q8_0 weight, F32 src1/dst, ne11 >= the device minimum, sm_120 or GB10, plain 2-D
// contiguous GEMM whose shape satisfies the 256x128x512 tile constraints. MMQ remains the
// runnable twin for every other case.
bool ggml_cuda_should_use_mmq_soa_gemm(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
                                       int64_t ne11);

// Shape/cc half of the gate above, usable before the weight has been repacked (fusion
// eligibility checks in ggml-cuda.cu run on graph nodes whose weights are only lazily
// repacked at dispatch time): Q8_0 weight, ne11 >= the device minimum (sm_120 2048, GB10
// SOA_GEMM_MIN_NE11_GB10; GGML_CUDA_Q8_0_SOA_GEMM_MIN_NE11 overrides down to one 128-token tile), sm_120 or GB10,
// 2-D, K%512==0, N%256==0,
// M%128==0 on sm_120 (GB10 pads ragged M), K/32 <= 1024. src1/dst type checks stay with the caller.
bool ggml_cuda_soa_gemm_shape_ok(const ggml_tensor * src0, int64_t ne11);

// Runs the SoA-GEMM path (quantize X into the fixture-B layout, launch the kernel, fold split-K
// partials). Caller has already ensured the SoA repack (ggml_cuda_soa_ensure) and the gate above.
void ggml_cuda_mul_mat_soa_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                const ggml_tensor * src1, ggml_tensor * dst);

// Pair arm (fused gate/up pair on one shared input): caller has ensured both weights are
// SoA-repacked and shape-eligible; X is quantized once for the shared input.
void ggml_cuda_mul_mat_soa_gemm_pair(ggml_backend_cuda_context & ctx, const ggml_tensor * w_first,
                                     const ggml_tensor * w_second, const ggml_tensor * input,
                                     ggml_tensor * first, ggml_tensor * second);

// FFN arm (gate/up pair + GLU(swiglu) + ffn_down in one call): a dual-tile GEMM computes gate and
// up together and emits ffn_down's X image directly. ggml_cuda_soa_gemm_ffn_ok: the dual tile
// is bitwise to the separate gate / up GEMMs at this batch (they would run unsplit).
bool ggml_cuda_soa_gemm_ffn_ok(const ggml_tensor * w_gate, const ggml_tensor * w_up, int64_t ne11);
void ggml_cuda_mul_mat_soa_gemm_ffn(ggml_backend_cuda_context & ctx, const ggml_tensor * w_gate,
                                    const ggml_tensor * w_up, const ggml_tensor * input,
                                    const ggml_tensor * w_down, ggml_tensor * dst);

// Swiglu arm (fused GLU(swiglu) -> ffn_down): the X quantizer folds silu(gate)*up with the
// same math as the fused MMQ path's quantize_mmq_q8_1<..., true>.
void ggml_cuda_mul_mat_soa_gemm_swiglu(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                       const ggml_tensor * glu, ggml_tensor * dst);

// Fused producers of an SoA GEMM input (GB10): when `out` is a producer in soa_x_emit and its MUL_MAT input fits one
// slice, reserves the soa_x_quant image (padding rows zeroed), publishes it as the pending entry for that input and
// returns its xq / xd / padded row count / row length k; the caller then writes the input's rows with
// quantize_row_q8_x_fxb's math. When the input's first reader runs the int8 Q4_K GEMM, *xs is the image's block-sum
// plane (quantize_row_q8_x_q4g's layout, which shares xq / xd and the 128-row padding), else nullptr. row_len > 0:
// refuse unless the input's rows are row_len long.
bool ggml_cuda_soa_x_emit_target(ggml_backend_cuda_context & ctx, const ggml_tensor * out, int64_t row_len,
                                 int8_t ** xq, float ** xd, half ** xs, int64_t * mp, int64_t * k);
