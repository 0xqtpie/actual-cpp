#include "common.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)
};

// input-state gather: read s0 straight from the recurrent-state cache row the GET_ROWS would have
// copied (see ggml_cuda_try_gdn_state_gather), so that copy is never launched.
//
// With several sequences the kernel's state write-back can land on a row that another sequence
// gathers (the recurrent cache permutes or shares cells between ubatches), and the blocks of different
// sequences are not ordered. Sequence j writes cache rows write_row0 + k*write_slot_rows + j for the
// written slots k < n_written; a sequence whose gathered row is one of another sequence's written rows
// reads its state from `saved` instead, the GET_ROWS output into which ggml_cuda_gdn_state_save copied
// exactly those rows before the gdn ran.
struct ggml_cuda_gated_delta_net_state_gather {
    const float *   src;             // cache base (GET_ROWS src0)
    const int32_t * rows;            // device row index per sequence (GET_ROWS src1)
    int64_t         row_stride;      // cache row stride, in elements
    float *         saved;           // GET_ROWS output, or nullptr when no written row can be a gathered row
    int64_t         write_row0;      // cache row written by sequence 0, slot 0
    int64_t         write_slot_rows; // rows between written slots
    int             n_written;       // written slots
};

// true when sequence `seq` gathers a cache row that another sequence's state write-back overwrites
static __device__ __forceinline__ bool ggml_cuda_gdn_state_row_shared(
        const ggml_cuda_gated_delta_net_state_gather & g, const int64_t row, const int64_t seq, const int64_t n_seqs) {
    for (int k = 0; k < g.n_written; ++k) {
        const int64_t j = row - (g.write_row0 + k*g.write_slot_rows);
        if (j >= 0 && j < n_seqs && j != seq) {
            return true;
        }
    }
    return false;
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// either fusion may be null
void ggml_cuda_op_gated_delta_net_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                        const ggml_cuda_gated_delta_net_fused_cache *  cache,
                                        const ggml_cuda_gated_delta_net_state_gather * gather);

// runs at the elided GET_ROWS when gather.saved is set: copies, into gather.saved (row s = sequence s), the
// gathered rows that ggml_cuda_gdn_state_row_shared flags, and nothing else (row_size elements per row)
void ggml_cuda_gdn_state_save(ggml_backend_cuda_context & ctx, const ggml_cuda_gated_delta_net_state_gather & gather,
                              int64_t n_seqs, int64_t row_size);

// whether the tensor-core GDN (gated-delta-net-mma.cu) may run on a device of compute capability cc
bool ggml_cuda_gdn_mma_enabled(int cc);

// prompt batches of at least this many tokens take the chunked prefill path, which reads the state without
// row indirection; the decode-side state gather (ggml-cuda.cu) is refused for them
#define GGML_CUDA_GDN_CHUNKED_MIN_TOKENS 128

// whether the tensor-core GDN prefill kernels are enabled for a device of compute capability cc (GGML_CUDA_GDN_MMA)
bool ggml_cuda_gdn_mma_enabled(int cc);
