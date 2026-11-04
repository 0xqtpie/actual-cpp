#include "kqf16-mm.cuh"
#include "unary.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "kqf16.cuh"
#endif

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <string>

bool ggml_cuda_kqf16_enabled(int cc) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    GGML_UNUSED(cc);
    return false;
#else
    // -1: unset or empty (device default), 0: "0", "off" or "false" (any case), 1: any other value
    static const int forced = [] {
        const char * env = getenv("GGML_CUDA_Q4K_F16_FUSED");
        if (env == nullptr || env[0] == '\0') {
            return -1;
        }
        std::string v = env;
        for (char & c : v) {
            c = (char) std::tolower((unsigned char) c);
        }
        return v == "0" || v == "off" || v == "false" ? 0 : 1;
    }();
    return forced < 0 ? cc == GGML_CUDA_CC_DGX_SPARK || cc == GGML_CUDA_CC_BLACKWELL : forced == 1;
#endif // GGML_CUDA_FORCE_CUBLAS
}

int64_t ggml_cuda_kqf16_min_ne11(const ggml_tensor * src0, int cc) {
    if (src0->type != GGML_TYPE_Q6_K || cc != GGML_CUDA_CC_DGX_SPARK) {
        return 2048;
    }
    // GB10 Q6_K crossover against MMQ (test-backend-ops perf at the Qwen3.8-27B Q4_K_M shapes, q6k-int8 lab report):
    // weights of 2048+ rows are faster from 256 tokens (ffn_down -33% at 256, -39% at 512), 1024-row weights only from
    // 1536 (+15% at 1024, -23% at 1536). GGML_CUDA_KQF16_Q6K_MIN_NE11 overrides both (floored at 128; 2048 restores
    // the route of the fused GEMM's first release). A value that is not a decimal integer keeps the default, so "off"
    // cannot select the lowest minimum.
    static const int64_t forced = [] {
        const char * env = getenv("GGML_CUDA_KQF16_Q6K_MIN_NE11");
        if (env == nullptr || env[0] == '\0') {
            return (int64_t) -1;
        }
        char * end = nullptr;
        errno = 0;
        const long long v = std::strtoll(env, &end, 10);
        if (end == env || *end != '\0' || errno == ERANGE) {
            GGML_LOG_WARN("ggml_cuda_kqf16_min_ne11: ignoring GGML_CUDA_KQF16_Q6K_MIN_NE11=%s (not a decimal integer)\n", env);
            return (int64_t) -1;
        }
        return std::max<int64_t>((int64_t) v, 128);
    }();
    if (forced > 0) {
        return forced;
    }
    return src0->ne[1] >= 2048 ? 256 : 1536;
}

bool ggml_cuda_kqf16_supported(const ggml_tensor * src0, int64_t ne11, int cc) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(src0); GGML_UNUSED(ne11); GGML_UNUSED(cc);
    return false;
#else
    // cp_async_available: the build has an image with the kernel body (sm_80+ SASS or PTX) for this device
    if ((cc != GGML_CUDA_CC_BLACKWELL && cc != GGML_CUDA_CC_DGX_SPARK) || !cp_async_available(cc) ||
            ne11 < ggml_cuda_kqf16_min_ne11(src0, cc) || ne11 > INT_MAX) {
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
    sp.tfast = ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_DGX_SPARK;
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

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// unary_gated_op_kernel<op_silu, float>'s value: silu(gate) * up
struct kqf16_swiglu_epi {
    __device__ __forceinline__ float operator()(float gate, float up) const { return ggml_cuda_op_silu_single(gate) * up; }
};
#endif

bool ggml_cuda_kqf16_glu_supported(const ggml_tensor * gate, const ggml_tensor * up, int64_t ne11, int cc) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(gate); GGML_UNUSED(up); GGML_UNUSED(ne11); GGML_UNUSED(cc);
    return false;
#else
    if (cc != GGML_CUDA_CC_DGX_SPARK || gate->type != GGML_TYPE_Q4_K || up->type != GGML_TYPE_Q4_K ||
            !ggml_are_same_shape(gate, up) || !ggml_cuda_kqf16_supported(gate, ne11, cc) ||
            !ggml_cuda_kqf16_supported(up, ne11, cc)) {
        return false;
    }
    // bit-identical to the two unfused GEMMs only when those run plain (no stream-K split)
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    return kqf16::plan((int) ne11, (int) gate->ne[1], nsm).sk_ctas == 0;
#endif
}

void ggml_cuda_kqf16_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
                         const half * x, int64_t ldx, half * dst, int64_t ldd, int64_t ne11) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(ctx); GGML_UNUSED(gate); GGML_UNUSED(up); GGML_UNUSED(x); GGML_UNUSED(ldx); GGML_UNUSED(dst);
    GGML_UNUSED(ldd); GGML_UNUSED(ne11);
    GGML_ABORT("kqf16 is CUDA-only");
#else
    GGML_ASSERT(ldx % 8 == 0 && (uintptr_t) x % 16 == 0 && ldd % 2 == 0 && (uintptr_t) dst % 4 == 0);
    const int M = (int) ne11, N = (int) gate->ne[1], K = (int) gate->ne[0];
    const int T = (2 * N / kqf16::BW) * ((M + kqf16::BT - 1) / kqf16::BT);
    CUDA_SET_SHARED_MEMORY_LIMIT((kqf16::kq_f16_glu_gemm<kqf16_swiglu_epi>), kqf16::smem_bytes(false));
    kqf16::kq_f16_glu_gemm<kqf16_swiglu_epi><<<T, kqf16::NTH, kqf16::smem_bytes(false), ctx.stream()>>>(
        x, ldx, (const uint8_t *) gate->data, (const uint8_t *) up->data, dst, ldd, M, N, K,
        ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_DGX_SPARK);
    CUDA_CHECK(cudaGetLastError());
#endif
}
