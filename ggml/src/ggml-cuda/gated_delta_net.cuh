#include "common.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)
};

// input-state gather: read s0 straight from the recurrent-state cache row the GET_ROWS would have
// copied (see ggml_cuda_try_gdn_state_gather), so that copy is never launched
struct ggml_cuda_gated_delta_net_state_gather {
    const float *   src;        // cache base (GET_ROWS src0)
    const int32_t * rows;       // device row index per sequence (GET_ROWS src1)
    int64_t         row_stride; // cache row stride, in elements
};

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);

// either fusion may be null
void ggml_cuda_op_gated_delta_net_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                        const ggml_cuda_gated_delta_net_fused_cache *  cache,
                                        const ggml_cuda_gated_delta_net_state_gather * gather);

// prompt batches of at least this many tokens take the chunked prefill path, which reads the state without
// row indirection; the decode-side state gather (ggml-cuda.cu) is refused for them
#define GGML_CUDA_GDN_CHUNKED_MIN_TOKENS 128
