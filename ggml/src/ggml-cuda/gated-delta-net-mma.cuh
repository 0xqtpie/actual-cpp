#pragma once

#include "common.cuh"

#include <cstdint>

// Single-kernel chunked GDN prefill on tensor cores (f16 hi/lo split, f32 accumulate).
// On by default on GB10, opt-in elsewhere with GGML_CUDA_GDN_MMA=1; see gated-delta-net-mma.cu for the numerics class.
struct ggml_cuda_gdn_mma_args {
    const float * q;
    const float * k;
    const float * v;
    const float * g;
    const float * beta;
    const float * state;
    float *       dst;
    float *       state_out;

    int64_t H;
    int64_t H_k;
    int64_t n_tokens;
    int64_t n_seqs;
    int64_t rq3;
    int64_t sq1;
    int64_t sq2;
    int64_t sq3;
    int64_t sv1;
    int64_t sv2;
    int64_t sv3;
    int64_t sb1;
    int64_t sb2;
    int64_t sb3;
    float   scale;
    bool    eligible;
};

// fewest tokens per sequence the MMA kernel takes
#define GGML_CUDA_GDN_MMA_MIN_TOKENS 64

// Returns true when the MMA kernel ran; false means the caller falls back to the existing paths.
bool ggml_cuda_gdn_mma_launch(int device, const ggml_cuda_gdn_mma_args & args, cudaStream_t stream);
