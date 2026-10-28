#include "kqf16-mm.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "kqf16.cuh"
#endif

#include <climits>
#include <cstdlib>

bool ggml_cuda_kqf16_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_Q4K_F16_FUSED");
        return env != nullptr && atoi(env) != 0;
    }();
    return enabled;
}

bool ggml_cuda_kqf16_supported(const ggml_tensor * src0, int64_t ne11, int cc) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(src0); GGML_UNUSED(ne11); GGML_UNUSED(cc);
    return false;
#else
    // cp_async_available: the build has an image with the kernel body (sm_80+ SASS or PTX) for this device
    if (cc != GGML_CUDA_CC_BLACKWELL || !cp_async_available(cc) || ne11 < 2048 || ne11 > INT_MAX) {
        return false;
    }
    const bool q6 = src0->type == GGML_TYPE_Q6_K;
    if (src0->type != GGML_TYPE_Q4_K && !q6) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || !ggml_is_contiguous(src0) || src0->view_src != nullptr) {
        return false;
    }
    if (src0->ne[0] > INT_MAX || src0->ne[1] > INT_MAX || (uintptr_t) src0->data % (q6 ? 8 : 16) != 0) {
        return false;
    }
    return kqf16::shape_ok(q6, src0->ne[1], src0->ne[0]);
#endif
}

void ggml_cuda_kqf16_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const half * x, int64_t ldx,
                             float * dst, int64_t ldd, int64_t ne11) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(ctx); GGML_UNUSED(src0); GGML_UNUSED(x); GGML_UNUSED(ldx); GGML_UNUSED(dst); GGML_UNUSED(ldd);
    GGML_UNUSED(ne11);
    GGML_ABORT("kqf16 is CUDA-only");
#else
    GGML_ASSERT(ldx % 8 == 0 && (uintptr_t) x % 16 == 0 && ldd % 2 == 0);
    cudaStream_t stream = ctx.stream();
    const int M = (int) ne11, N = (int) src0->ne[1], K = (int) src0->ne[0];
    kqf16::Split sp = kqf16::plan(M, N, ggml_cuda_info().devices[ctx.device].nsm);
    ggml_cuda_pool_alloc<float> ws(ctx.pool());
    ggml_cuda_pool_alloc<int>   flags(ctx.pool());
    if (sp.sk_ctas > 0) {
        sp.ws    = ws.alloc(kqf16::ws_floats(sp));
        sp.flags = flags.alloc(sp.sk_tiles);
        CUDA_CHECK(cudaMemsetAsync(sp.flags, 0, sizeof(int) * sp.sk_tiles, stream));
    }
    const bool q6 = src0->type == GGML_TYPE_Q6_K;
    if (q6) {
        CUDA_SET_SHARED_MEMORY_LIMIT((kqf16::kq_f16_gemm<true, false>), kqf16::smem_bytes(true));
    } else {
        CUDA_SET_SHARED_MEMORY_LIMIT((kqf16::kq_f16_gemm<false, false>), kqf16::smem_bytes(false));
    }
    kqf16::launch(q6, x, ldx, src0->data, dst, ldd, M, N, K, sp, stream);
    CUDA_CHECK(cudaGetLastError());
#endif
}
