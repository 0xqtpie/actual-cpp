#include "common-context.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_add_rms_norm_mul(ggml_backend_cuda_context & ctx, ggml_tensor * residual,
                                  ggml_tensor * norm, ggml_tensor * dst, const ggml_tensor * weight);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

// ADD -> RMS_NORM -> MUL(weight) in one launch; also writes the ADD result
// MUL_MAT input image that a fused norm writes besides its f32 output: none, f16 (row-major, the output's elements in
// order), or the SoA GEMM X image of the output read as k-column rows (int8 xq[row][k], fp32 xd[k / 32][mp]; padding
// rows untouched) plus, when xs is set, the int8 Q4_K GEMM's block sums (f16 xs[k / 256][mp][8] = d * sum(q)).
// NORM_EMIT_F16_SOA_Q8 writes both (readers on the f16 GEMM and on the int8 GEMMs / MMQ).
enum { NORM_EMIT_NONE = 0, NORM_EMIT_F16 = 1, NORM_EMIT_SOA_Q8 = 2, NORM_EMIT_F16_SOA_Q8 = 3 };
struct ggml_cuda_norm_emit {
    int      kind = NORM_EMIT_NONE;
    half   * f16  = nullptr;
    int8_t * xq   = nullptr;
    float  * xd   = nullptr;
    half   * xs   = nullptr;
    int64_t  mp   = 0;
    int64_t  k    = 0;
};

void ggml_cuda_op_add_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms_norm,
                                     ggml_tensor * mul_tensor, const ggml_cuda_norm_emit & emit = {});

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_sigmoid_gate(ggml_backend_cuda_context & ctx,
                                     const ggml_tensor * norm,
                                     const ggml_tensor * weighted,
                                     const ggml_tensor * gate,
                                     ggml_tensor * dst);
// weighted: the MUL node of RMS_NORM * weight, not written
void ggml_cuda_op_rms_norm_silu_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * norm, const ggml_tensor * weighted,
                                    const ggml_tensor * weight, const ggml_tensor * gate, ggml_tensor * dst,
                                    const ggml_cuda_norm_emit & emit = {});
// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);
