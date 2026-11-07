#pragma once

#include <cctype>
#include <climits>
#include <cstring>

// Minimum padded slice size (tokens) at which the int8 prefill GEMMs run their mbarrier-ring main loop (bitwise to the
// CTA-barrier loop), per compute capability. Pure C++ so tests/test-cuda-gemm-ring-gate.cpp can pin the per-arch
// thresholds without a GPU; the .cu files static_assert that the cc literals match common.cuh.
//
// GB10 (cc 1210): Q8_0 SoA from 1024 tokens, int8 Q4_K from 512 (same-process GB10 bench). Below 1024 a SoA token
// tile sweep shares each weight tile with too few token tiles to keep it in the 24 MB L2, and the ring's one-stage
// prefetch (the barrier loop keeps two in flight) loses.
// sm_120 (cc 1200, 128 MB L2, weight-fastest raster): the SoA ring won at every measured slice, 256 to 2048 tokens
// (+7.5% to +9.8% weighted, RTX PRO 6000), so it starts at 256; 128-token tail slices keep the barrier loop (not
// measured). The int8 Q4_K ring won +19% to +21% weighted at 256 to 2048 tokens there, so it also starts at 256.
// Every other arch: never.
#define GGML_CUDA_RING_GATE_CC_SM120 1200
#define GGML_CUDA_RING_GATE_CC_GB10  1210

// The ring kernels have device code only in images for sm_90 and newer (mbarrier.try_wait); an older newest image
// for the device (e.g. sm_80/sm_89 PTX JIT-compiled on sm_120 or GB10) holds their NO_DEVICE_CODE stubs, while the
// CTA-barrier loop only needs sm_80. Takes ggml_cuda_highest_compiled_arch(cc).
#define GGML_CUDA_RING_GATE_MIN_ARCH 900

static constexpr bool ggml_cuda_ring_compiled(int highest_compiled_arch) {
    return highest_compiled_arch >= GGML_CUDA_RING_GATE_MIN_ARCH;
}

// GGML_CUDA_GEMM_RING: "0", "off" or "false" (any case) keeps the CTA-barrier loop on every arch; unset, empty or any
// other value keeps the per-arch default.
static inline bool ggml_cuda_gemm_ring_env_off(const char * env) {
    if (env == nullptr) {
        return false;
    }
    char v[8] = {};
    for (size_t i = 0; env[i] != '\0'; i++) {
        if (i + 1 == sizeof(v)) {
            return false;
        }
        v[i] = (char) std::tolower((unsigned char) env[i]);
    }
    return strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "false") == 0;
}

static constexpr int ggml_cuda_soa_ring_min_m(int cc) {
    return cc == GGML_CUDA_RING_GATE_CC_GB10 ? 1024 : cc == GGML_CUDA_RING_GATE_CC_SM120 ? 256 : INT_MAX;
}

static constexpr int ggml_cuda_q4k_ring_min_m(int cc) {
    return cc == GGML_CUDA_RING_GATE_CC_GB10 ? 512 : cc == GGML_CUDA_RING_GATE_CC_SM120 ? 256 : INT_MAX;
}

// The int8 Q4_K GEMM runs a batch as launches of GGML_CUDA_Q4K_GATE_SLICE_M tokens, the last one ragged. It takes a
// batch only when its smallest launch (the ragged tail, before tile padding) has at least
// ggml_cuda_q4k_gemm_min_slice_m(cc) tokens; a declined batch keeps the route it had before the GEMM ran there.
// sm_120: 2048, i.e. whole 2048-token slices only. There the GEMM replaces kqf16 (f16 activations) at >= 2048 tokens
// and MMQ below; the accuracy check (Qwen3.8-27B Q4_K_M, fp32 reference) found int8 at 2048-token slices no worse
// than upstream llama.cpp's MMQ on mean KL, max KL and top-1 in every cell, but worse than upstream's max KL at
// 512-token slices, so smaller launches keep MMQ / kqf16.
// GB10: 0 (any slice the GEMM's minimum batch admits). Every other arch: the GEMM does not run, the value is unused.
#define GGML_CUDA_Q4K_GATE_SLICE_M 2048

static constexpr int ggml_cuda_q4k_gemm_min_slice_m(int cc) {
    return cc == GGML_CUDA_RING_GATE_CC_SM120 ? GGML_CUDA_Q4K_GATE_SLICE_M : 0;
}

static constexpr bool ggml_cuda_q4k_gemm_slices_ok(long long ne11, long long min_slice_m) {
    return ne11 > 0 &&
        (ne11 % GGML_CUDA_Q4K_GATE_SLICE_M == 0 ? GGML_CUDA_Q4K_GATE_SLICE_M : ne11 % GGML_CUDA_Q4K_GATE_SLICE_M) >= min_slice_m;
}
