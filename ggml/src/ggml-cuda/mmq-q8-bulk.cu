#include "common.cuh"
#include "cp-async.cuh"
#include "vecdotq.cuh"
#include "mma.cuh"
#include <climits>
#include <cstdint>
#include <cstring>
#define GGML_CUDA_MMQ_Q8_PACKED
#define GGML_CUDA_MMQ_Q8_BULK
namespace bulk_q8 {
#include "mmq.cuh"
}
void ggml_cuda_launch_q8_bulk(ggml_backend_cuda_context &, const void *, size_t, cudaStream_t);
void ggml_cuda_launch_q8_bulk(ggml_backend_cuda_context & ctx, const void * raw, size_t size, cudaStream_t stream) {
    GGML_ASSERT(size == sizeof(bulk_q8::mmq_args));
    bulk_q8::mmq_args args;
    memcpy(&args, raw, size);
#if defined(__CUDA_ARCH_LIST__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    bulk_q8::launch_mul_mat_q<GGML_TYPE_Q8_0, 128, false>(ctx, args, stream);
#else
    GGML_ABORT("Q8 packed kernel unavailable");
#endif
}
