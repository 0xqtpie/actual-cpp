#include "common.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    float * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 3, 4, 5, 9, 15 right now.");
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    }
}

// same arithmetic as ssm_conv_f32 (window x[i..i+d_conv-1] dotted with w in j order, then + b), with the
// window built from the cache row and the new tokens instead of a materialized concat
template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_state_f32(const ggml_cuda_ssm_conv_state_fusion f, const float * src1_ptr,
                                          const float * bias_ptr, const int src1_nb1, float * dst_ptr,
                                          const int dst_nb0, const int dst_nb1, const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    const int tid  = threadIdx.x;
    const int bidy = blockIdx.y;
    const int c    = bidy * split_d_inner + tid;

    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidy * split_d_inner * dst_nb0);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    constexpr int max_window = d_conv - 1 + GGML_CUDA_SSM_CONV_STATE_MAX_T;
    float window[max_window];
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }
    const float * row = f.state_src + f.state_rows[0] * f.state_row_stride + c * (int64_t) (d_conv - 1);
#pragma unroll
    for (size_t j = 0; j < d_conv - 1; j++) {
        window[j] = row[j];
    }
#pragma unroll
    for (int t = 0; t < GGML_CUDA_SSM_CONV_STATE_MAX_T; t++) {
        if (t < n_t) {
            window[d_conv - 1 + t] = f.x[t * f.x_stride_t + c * f.x_stride_c];
        }
    }

    float b = bias != nullptr ? bias[c] : 0.0f;

#pragma unroll
    for (int i = 0; i < GGML_CUDA_SSM_CONV_STATE_MAX_T; i++) {
        if (i < n_t) {
            float sumf = 0.0f;
#pragma unroll
            for (size_t j = 0; j < d_conv; j++) {
                sumf += window[i + j] * w[j];
            }
            sumf += b;
            y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        }
    }

    for (int s = 0; s < f.n_snap; s++) {
        float * out = f.snap_dst[s] + c * (int64_t) (d_conv - 1);
        const int start = f.snap_start[s];
        // Select through registers: storing window[t + j] under t == start lets the compiler fold the
        // match into window[start + j], a runtime index that moves the whole window to local memory.
        bool  hit = false;
        float v[d_conv - 1];
#pragma unroll
        for (size_t j = 0; j < d_conv - 1; j++) {
            v[j] = 0.0f;
        }
#pragma unroll
        for (int t = 0; t < GGML_CUDA_SSM_CONV_STATE_MAX_T + 1; t++) {
            const bool m = t == start;
            hit = hit || m;
#pragma unroll
            for (size_t j = 0; j < d_conv - 1; j++) {
                v[j] = m ? window[t + j] : v[j];
            }
        }
        if (hit) {
#pragma unroll
            for (size_t j = 0; j < d_conv - 1; j++) {
                out[j] = v[j];
            }
        }
    }
}

// prefill form of ssm_conv_state_f32: one block per 128 channels x split_n_t tokens, the window of each block
// (its tokens plus the d_conv-1 before them) read from the cache row and x, same per-output arithmetic
template <bool apply_silu, size_t split_d_inner, size_t d_conv, int split_n_t>
static __global__ void ssm_conv_state_long_f32(const ggml_cuda_ssm_conv_state_fusion f, const float * src1_ptr,
                                               const float * bias_ptr, const int src1_nb1, float * dst_ptr,
                                               const int dst_nb0, const int dst_nb1, const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    const int     tid  = threadIdx.x;
    const int     bidy = blockIdx.y;
    const int     c    = bidy * split_d_inner + tid;
    const int64_t t0   = (int64_t) blockIdx.z * split_n_t;

    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidy * split_d_inner * dst_nb0);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    constexpr int window_len = d_conv - 1 + split_n_t;
    float window[window_len];
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }
    // window index u is concat column t0 + u: columns below d_conv-1 are the cache row, the rest token u-(d_conv-1)
    const float * row = f.state_src + f.state_rows[0] * f.state_row_stride + c * (int64_t) (d_conv - 1);
#pragma unroll
    for (int u = 0; u < window_len; u++) {
        const int64_t col = t0 + u;
        const int64_t t   = col - (int64_t) (d_conv - 1);
        window[u] = col < (int64_t) (d_conv - 1) ? row[col] : (t < n_t ? f.x[t * f.x_stride_t + c * f.x_stride_c] : 0.0f);
    }

    float b = bias != nullptr ? bias[c] : 0.0f;

#pragma unroll
    for (int i = 0; i < split_n_t; i++) {
        if (t0 + i < n_t) {
            float sumf = 0.0f;
#pragma unroll
            for (size_t j = 0; j < d_conv; j++) {
                sumf += window[i + j] * w[j];
            }
            sumf += b;
            y_block[(t0 + i) * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        }
    }

    // the snapshots may overwrite the cache row read above: only the token-0 block reads it, and each thread
    // gathers every snapshot of its own channel before writing any
    if (blockIdx.z != 0) {
        return;
    }
    float v[GGML_CUDA_SSM_CONV_STATE_MAX_SNAP][d_conv - 1];
#pragma unroll
    for (int s = 0; s < GGML_CUDA_SSM_CONV_STATE_MAX_SNAP; s++) {
#pragma unroll
        for (size_t j = 0; j < d_conv - 1; j++) {
            v[s][j] = 0.0f;
            if (s < f.n_snap) {
                const int64_t col = f.snap_start[s] + (int64_t) j;
                const int64_t t   = col - (int64_t) (d_conv - 1);
                v[s][j] = col < (int64_t) (d_conv - 1) ? row[col] : f.x[t * f.x_stride_t + c * f.x_stride_c];
            }
        }
    }
#pragma unroll
    for (int s = 0; s < GGML_CUDA_SSM_CONV_STATE_MAX_SNAP; s++) {
        if (s < f.n_snap) {
            float * out = f.snap_dst[s] + c * (int64_t) (d_conv - 1);
#pragma unroll
            for (size_t j = 0; j < d_conv - 1; j++) {
                out[j] = v[s][j];
            }
        }
    }
}

void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node,
                                 ggml_tensor * silu_dst, const ggml_cuda_ssm_conv_state_fusion & fusion) {
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;
    GGML_ASSERT(!fuse_bias || fuse_silu);
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;
    const struct ggml_tensor * out  = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];
    const int64_t nr  = dst->src[0]->ne[1];
    const int64_t n_t = out->ne[1];
    GGML_ASSERT(out->ne[0] == nr && out->ne[2] == 1 && nc == 4);
    GGML_ASSERT(src1->nb[0] == sizeof(float) && out->type == GGML_TYPE_F32);

    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    if (n_t > GGML_CUDA_SSM_CONV_STATE_MAX_T) {
        constexpr int split_n_t = 32;
        const dim3 blocks(1, nr / threads, (n_t + split_n_t - 1) / split_n_t);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
        if (fuse_silu) {
            ggml_cuda_kernel_launch(ssm_conv_state_long_f32<true, 128, 4, split_n_t>, launch_params, fusion,
                                    (const float *) src1->data, bias_d, (int) src1->nb[1], (float *) out->data,
                                    (int) out->nb[0], (int) out->nb[1], n_t);
        } else {
            ggml_cuda_kernel_launch(ssm_conv_state_long_f32<false, 128, 4, split_n_t>, launch_params, fusion,
                                    (const float *) src1->data, bias_d, (int) src1->nb[1], (float *) out->data,
                                    (int) out->nb[0], (int) out->nb[1], n_t);
        }
        return;
    }
    const dim3 blocks(1, nr / threads, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
    if (fuse_silu) {
        ggml_cuda_kernel_launch(ssm_conv_state_f32<true, 128, 4>, launch_params, fusion, (const float *) src1->data,
                                bias_d, (int) src1->nb[1], (float *) out->data, (int) out->nb[0], (int) out->nb[1], n_t);
    } else {
        ggml_cuda_kernel_launch(ssm_conv_state_f32<false, 128, 4>, launch_params, fusion, (const float *) src1->data,
                                bias_d, (int) src1->nb[1], (float *) out->data, (int) out->nb[0], (int) out->nb[1], n_t);
    }
}
