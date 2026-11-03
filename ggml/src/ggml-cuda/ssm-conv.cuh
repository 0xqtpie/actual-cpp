#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// conv input taken straight from the conv-state cache row (a GET_ROWS + CONCAT the graph would have
// materialized) plus the new tokens, with the cache snapshot CPYs written by the same kernel
// (see ggml_cuda_match_ssm_conv_state / ggml_cuda_ssm_conv_state_elides)
#define GGML_CUDA_SSM_CONV_STATE_MAX_SNAP 8
// tokens kept in one register window by the decode kernel; longer batches take the token-tiled prefill kernel
#define GGML_CUDA_SSM_CONV_STATE_MAX_T    8
struct ggml_cuda_ssm_conv_state_fusion {
    const float *   state_src;        // conv cache base (GET_ROWS src0)
    const int32_t * state_rows;       // device row index (single sequence)
    int64_t         state_row_stride; // elements
    const float *   x;                // new tokens: (channel c, token t) at x[t*x_stride_t + c*x_stride_c]
    int64_t         x_stride_t;
    int64_t         x_stride_c;
    int             n_snap;
    float *         snap_dst[GGML_CUDA_SSM_CONV_STATE_MAX_SNAP];   // contiguous [d_conv-1, nr] cache rows
    int             snap_start[GGML_CUDA_SSM_CONV_STATE_MAX_SNAP]; // first window index each one copies
};

void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node,
                                 ggml_tensor * silu_dst, const ggml_cuda_ssm_conv_state_fusion & fusion);
