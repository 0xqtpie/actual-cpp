#include "common-arch.cuh"
#include "common-context.cuh"
#include "mmq-config.cuh"
#include "quantize.cuh"
#include "mmid.cuh"
#include "soa.cuh"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <string>

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static ggml_prec ggml_cuda_mmq_get_prec_env() {
    const char * env_c = getenv("GGML_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    std::string env_cpp = env_c;
    for (char & c : env_cpp) {
        c = std::tolower(c);
    }
    if (env_cpp == "q4") {
        return GGML_PREC_Q4;
    }
    if (env_cpp == "q8") {
        return GGML_PREC_Q8;
    }
    if (env_cpp != "auto") {
        GGML_LOG_WARN("%s: Unknown value for GGML_CUDA_MMQ_PREC: '%s'. Available: 'q4', 'q8', 'auto'.\n", __func__, env_cpp.c_str());
    }
    return GGML_PREC_UNDEFINED;
}

// GGML_CUDA_MMQ_PREC if set, else the src1 precision requested by the graph
static ggml_prec ggml_cuda_mmq_get_prec(const ggml_prec prec_requested) {
    static const ggml_prec prec_env = ggml_cuda_mmq_get_prec_env();
    return prec_env != GGML_PREC_UNDEFINED ? prec_env : prec_requested;
}

bool ggml_cuda_mmq_prec_src1_supported(const ggml_prec prec_requested) {
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);
    return prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    GGML_ASSERT(ggml_cuda_mmq_prec_src1_supported(prec_requested));
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);

    // Q4 only for the FP4 types on Blackwell
    const bool can_use_q4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == GGML_PREC_Q8 || !can_use_q4) {
        return GGML_PREC_Q8;
    }
    return GGML_PREC_Q4;
}

// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const ggml_prec prec_src1,
        int * nthreads_best = nullptr) {
    int J_best        = 0;
    int ntiles_J_best = INT_MAX;

    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }

        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }

        const int ntiles_x = (ncols + config.J - 1) / config.J;

        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            if (nthreads_best) {
                *nthreads_best = config.nthreads;
            }
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

// Upper bound of the src1 padding over all tile widths and thread counts: a full tile of the widest J.
// Used where the tile width of the reader is not known when the buffer is sized (shared quantization, small-Q8 tile override).
static constexpr size_t mmq_src1_padding_max = 128 * sizeof(block_q8_1_mmq);
static_assert(mmq_src1_padding_max % (512 * sizeof(int)) == 0, "must be a multiple of the bytes that the most threads load in parallel");

// GB10: an MMQ MUL_MAT (Q4_K or Q8_0 weight, 128-token tiles) whose f32 input already has an int8 GEMM X image in
// this graph walk (ctx.soa_x_quant, written by the input's fused producer) reads that image in place of quantizing the
// input again: the image holds quantize_mmq_q8_1's values, so the tiles and the output are the same bits.
// GGML_CUDA_MMQ_XIMAGE=0 (or "off", "false") keeps the separate quantization.
static bool ggml_cuda_mmq_ximage_enabled() {
    static const bool enabled = ggml_cuda_env_switch("GGML_CUDA_MMQ_XIMAGE", true);
    return enabled;
}

static const int * ggml_cuda_mmq_ximage(const ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                        const int cc, const int J_best) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, src0, src1, cc, J_best);
    return nullptr;
#else
    const auto & sx = ctx.soa_x_quant;
    const int64_t K = src1->ne[0], M = src1->ne[1];
    if (cc != GGML_CUDA_CC_GB10 || J_best != 128 || (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q8_0) ||
            !ggml_cuda_mmq_ximage_enabled() || src1->type != GGML_TYPE_F32 || src1->op == GGML_OP_NONE ||
            src1->ne[2] != 1 || src1->ne[3] != 1 || !ggml_is_contiguous(src1) || K % MATRIX_ROW_PADDING != 0 || M > 2048 ||
            ctx.curr_stream_no != 0 || ctx.mul_mat_id_fallback_active ||
            sx.src1 != src1 || sx.src1_data != src1->data || sx.generation != ctx.soa_x_quant_generation ||
            sx.buffer == nullptr || sx.ne10 != K || sx.ne11 != M || (src0->type == GGML_TYPE_Q4_K && !sx.has_xs)) {
        return nullptr;
    }
    return (const int *) sx.buffer;
#endif
}

// glu_up: src1 is a SWIGLU node, its gate (src1->src[0]) and up (glu_up) inputs are combined while src1 is quantized (Q8_0 only).
// shared_quant: Q8_1 quantization of src1 that the caller made for several MUL_MATs.
static void ggml_cuda_mul_mat_q_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr, const float * glu_up = nullptr, const char * shared_quant = nullptr) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    // Fused scale (no gate): dst is the MUL_MAT whose attached weight scale is applied.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        // NVFP4 weight scales (only applied for NVFP4): one value per tensor, or one per expert with ids.
        for (const ggml_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
            GGML_ASSERT(!scale || (src0->type == GGML_TYPE_NVFP4 && scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
                ggml_nelements(scale) == (ids ? src0->ne[2] : 1)));
        }
        if (gate) {
            GGML_ASSERT(!fusion->x_scale == !fusion->gate_scale);
            GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
            fusion_device.gate       = gate->data;
            fusion_device.gate_scale = fusion->gate_scale ? fusion->gate_scale->data : nullptr;
            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
        } else {
            GGML_ASSERT(!fusion->gate_scale && fusion->x_scale);
        }
        fusion_device.x_scale = fusion->x_scale ? fusion->x_scale->data : nullptr;
        GGML_ASSERT(glu_up == nullptr && shared_quant == nullptr);
    }
    GGML_ASSERT(!(glu_up || shared_quant) || (!ids && src1->type == GGML_TYPE_F32));

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    void        *  dst_d =                  dst->data;

    // Q8_0 SoA (soa.cuh): repacks src0 (and a fused gate) when eligible; 0 keeps the GGUF loaders.
    const int soa_kb = ggml_cuda_soa_prepare_reader(ctx, src0, gate, ids);

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * t : { src0, gate }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);

    // With fusion dst can be the GLU output, not a MUL_MAT; the src1 precision requested by the fused MUL_MATs is in the fusion args.
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc);

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    int J_best        = 0;
    int nthreads_best = 0;
    {
        int64_t ncols_opt = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
            if (cc == GGML_CUDA_CC_BLACKWELL && !fallback && ncols_opt <= 16 &&
                    (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K)) {
                ncols_opt = ncols_opt <= 8 ? 16 : 32;
            }
        }

        J_best = ggml_cuda_mmq_get_J_best(src0->type, ncols_opt, fallback, cc, smpbo, prec_src1, &nthreads_best);
    }
    GGML_ASSERT(J_best > 0);

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    if (!ids) {
        const int ntj = (ne1 + J_best - 1) / J_best;

        if (!fusion && !glu_up && !shared_quant && !use_native_fp4 && dst->type == GGML_TYPE_F32) {
            if (const int * ximage = ggml_cuda_mmq_ximage(ctx, src0, src1, cc, J_best)) {
                const int64_t s12 = ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
                const mmq_args args = {
                    src0_d, src0->type, ximage, nullptr, nullptr, dst_d, dst->type, nullptr,
                    ne00, ne01, ne1, s01, ne11, s1,
                    ne02, ne12, s02, s12, s2,
                    ne03, ne13, s03, ne12*s12, s3,
                    ntj, J_best, {}, soa_kb};
                if (soa_kb) {
                    ggml_cuda_soa_count(ctx, GGML_CUDA_SOA_MMQ);
                }
                if (src0->type == GGML_TYPE_Q4_K) {
                    mul_mat_q_ximage_case<GGML_TYPE_Q4_K>(ctx, args, stream);
                } else {
                    mul_mat_q_ximage_case<GGML_TYPE_Q8_0>(ctx, args, stream);
                }
                ctx.pf_fusion_counters[GGML_CUDA_PF_MMQ_X_HIT]++;
                return;
            }
        }

        // The padding covers every tile width: a shared quantization can be read by a MUL_MAT with another
        // fallback variant (ne01 % 128 != 0) and the small-Q8 route narrows the tiles (mul_mat_q_switch_J).
        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block +
            std::max(src1_q8_1_padding, mmq_src1_padding_max);
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());

        // Shared activation quantization: if another MUL_MAT in this graph evaluation already quantized
        // this exact f32 input tensor for this weight type, reuse its Q8_1 bytes. quantize_mmq_q8_1 is a
        // pure function of the input bytes (written once, before the first consumer runs), so the reused
        // bytes are bitwise identical to a fresh quantization.
        //
        // The reused bytes live in a dedicated cudaMalloc buffer owned by the CUDA context, never in the
        // ggml_cuda pool: the VMM pool allocates/frees as a strict LIFO stack, so a chunk kept alive across
        // ops breaks the free order. The publish path therefore quantizes straight into the dedicated buffer.
        auto & sq = ctx.mmq_shared_quant;
        bool shared_quant_hit = false;
        // only verified on NVIDIA
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
        constexpr bool shared_quant_enabled = false;
#else
        constexpr bool shared_quant_enabled = true;
#endif
        const bool shared_quant_candidate = shared_quant_enabled &&
            ne11 >= 128 && !shared_quant && !glu_up && !gate && !use_native_fp4 &&
            src1->type == GGML_TYPE_F32 && ctx.curr_stream_no == 0 &&
            ne12 == 1 && ne13 == 1 && ne10 % 4 == 0 && ne10_padded % QK8_1_MMQ == 0 &&
            src1->nb[1] == ts_src1*ne10 && src1->nb[2] == ts_src1*ne10*ne11 &&
            src1->nb[3] == ts_src1*ne10*ne11*ne12*ne13;
        if (shared_quant_candidate &&
                sq.src1 == src1 && sq.src1_data == src1->data && sq.type_x == src0->type &&
                sq.generation == ctx.mmq_shared_quant_generation && sq.buffer &&
                sq.ne11 == ne11 && sq.ne10_padded == ne10_padded &&
                sq.buffer_size >= nbytes_src1_q8_1) {
            shared_quant_hit = true;
        }

        // Decide whether this op publishes a fresh quantization into the dedicated buffer for later
        // consumers in the same evaluation.
        //
        // CUDA graphs: publishing and hitting during a capture is safe: the captured graph then contains
        // both the quantize kernel that writes sq.buffer and every consumer that reads it, so each replay
        // rewrites the bytes before they are read. The only forbidden action during capture is growth:
        // cudaMalloc is illegal in a capture, and a capture must never observe the buffer address changing.
        // A candidate that would need growth during capture falls back to its own pool-scratch
        // quantization (identical results). A buffer replaced by growth outside capture is retired (kept
        // allocated until the context dies) because a previously captured graph may still replay against it.
        bool shared_quant_publish = false;
        if (shared_quant_candidate && !shared_quant_hit) {
            if (sq.buffer_size < nbytes_src1_q8_1) {
                if (ctx.cuda_graph_capture_active) {
                    // would need to grow during capture: skip the cache for this op
                } else {
                    // grow at least 2x so the retired buffers together stay smaller than the live one
                    const size_t new_size = std::max(nbytes_src1_q8_1, 2*sq.buffer_size);
                    void * new_buffer = nullptr;
                    CUDA_CHECK(cudaMalloc(&new_buffer, new_size));
                    if (sq.buffer != nullptr) {
                        sq.retired.push_back({sq.buffer, sq.buffer_size});
                    }
                    sq.buffer      = new_buffer;
                    sq.buffer_size = new_size;
                    shared_quant_publish = true;
                }
            } else {
                shared_quant_publish = true;
            }
        }

        if (!shared_quant && !shared_quant_hit && !shared_quant_publish) {
            src1_q8_1.alloc(nbytes_src1_q8_1);
        }
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11 + J_best-1); // Needs to be padded for unconditional memory access.
        }

        if (!shared_quant && !shared_quant_hit) {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            // publish path: quantize straight into the dedicated buffer
            char * quant_dst = shared_quant_publish ? (char *) sq.buffer : src1_q8_1.get();
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1->data, src1->type, nullptr, quant_dst, src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else if (glu_up) {
                GGML_ASSERT(src0->type == GGML_TYPE_Q8_0 && ne12 == 1 && ne13 == 1);
                quantize_mmq_q8_1_swiglu_cuda((const float *) src1->src[0]->data, glu_up, quant_dst, ne10, ne10_padded, ne11, stream);
            } else {
                quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, quant_dst, src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Q8_1 bytes used by this matmul: the buffer of the caller, the shared-quant entry, or the pool allocation of this call.
        const char * quant_bytes = shared_quant ? shared_quant :
            ((shared_quant_hit || shared_quant_publish) ? (const char *) sq.buffer : (const char *) src1_q8_1.ptr);

        // Publish the shared-quant entry so later matmuls on the same input can hit.
        // A second weight type never overwrites an entry in use (type_x must match on hit).
        if (shared_quant_publish) {
            sq.src1        = src1;
            sq.src1_data   = src1->data;
            sq.type_x      = src0->type;
            sq.generation  = ctx.mmq_shared_quant_generation;
            sq.ne11        = ne11;
            sq.ne10_padded = ne10_padded;
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) quant_bytes, nullptr, nullptr, dst_d, dst->type,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_best, fusion_device, soa_kb};
        if (soa_kb) {
            ggml_cuda_soa_count(ctx, gate ? GGML_CUDA_SOA_MMQ_GATE : GGML_CUDA_SOA_MMQ);
        }
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_best-1); // Needs to be padded for unconditional memory access.

    const int ntj = ggml_cuda_mm_ids_n_tiles(ne02, ne_get_rows, J_best);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, dst_d, ne0, s1, s2, dst->type, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used + J_best-1); // Needs to be padded for unconditional memory access.
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), tile_spec.get(), dst_d, dst->type,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    ggml_cuda_mul_mat_q_impl(ctx, src0, src1, ids, dst, fusion);
}

void ggml_cuda_mul_mat_q_swiglu(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * glu, ggml_tensor * dst) {
    GGML_ASSERT(glu->src[1] && src0->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(glu->src[0]->type == GGML_TYPE_F32 && glu->src[1]->type == GGML_TYPE_F32);
    ggml_cuda_mul_mat_q_impl(ctx, src0, glu, nullptr, dst, nullptr, (const float *) glu->src[1]->data);
}

void ggml_cuda_mul_mat_q_pair(ggml_backend_cuda_context & ctx, ggml_tensor * first, ggml_tensor * second) {
    const ggml_tensor * input = first->src[1];
    GGML_ASSERT(input == second->src[1] && input->type == GGML_TYPE_F32 && ggml_is_contiguous(input));
    GGML_ASSERT(first->src[0]->type == GGML_TYPE_Q8_0 && second->src[0]->type == GGML_TYPE_Q8_0);
    const int64_t padded = GGML_PAD(input->ne[0], MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> quant(ctx.pool(), input->ne[1]*padded*sizeof(block_q8_1_mmq)/QK8_1_MMQ + mmq_src1_padding_max);
    quantize_mmq_q8_1_cuda(input->data, input->type, nullptr, quant.ptr, GGML_TYPE_Q8_0,
        input->ne[0], input->nb[1]/sizeof(float), input->nb[2]/sizeof(float), input->nb[3]/sizeof(float),
        padded, input->ne[1], 1, 1, ctx.stream());
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_mul_mat_q_impl(ctx, first->src[0], input, nullptr, first, nullptr, nullptr, quant.ptr);
    ggml_cuda_mul_mat_q_impl(ctx, second->src[0], input, nullptr, second, nullptr, nullptr, quant.ptr);
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts, bool kqf16_takes) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        default:
            mmq_supported = false;
            break;
    }

#ifndef GGML_CUDA_FORCE_MMQ
    // Blackwell sm_120 K-quant prefill: from 2048 rows the dequantize-to-f16 + cuBLAS path keeps f16 activations
    // and is slightly faster. Q8_0 stays on MMQ, where f16 cuBLAS is slower. GGML_CUDA_FORCE_MMQ builds keep MMQ.
    if (mmq_supported && GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL &&
        n_experts == 0 && ne11 >= 2048 &&
        (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K)) {
        return false;
    }
    // GB10: leave MMQ only for an op the fused Q4_K/Q6_K GEMM takes (kqf16_takes, which implies it is enabled);
    // every other op keeps MMQ rather than the dequantize + cuBLAS route and its weight-sized scratch.
    if (mmq_supported && GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10 && kqf16_takes &&
        n_experts == 0 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K)) {
        return false;
    }
#else
    GGML_UNUSED(kqf16_takes);
#endif // GGML_CUDA_FORCE_MMQ

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE || n_experts > 0;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q2_K:
                    return ne11 <= 128;
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

// Tiles of the fused gate/up MMQ, 0 when no tile width fits the device.
static int64_t ggml_cuda_mmq_fusion_ntiles_impl(
        const ggml_type type, const ggml_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int       J_best    = ggml_cuda_mmq_get_J_best(type, ncols, fallback, cc, smpbo, prec_src1);
    if (J_best == 0) {
        return 0;
    }
    const int64_t nrows_tile = ggml_cuda_mmq_get_config(type, J_best, fallback, cc, prec_src1).I / 2;
    return (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
}

int64_t ggml_cuda_mmq_fusion_ntiles(const ggml_type type, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    return ggml_cuda_mmq_fusion_ntiles_impl(type, GGML_PREC_Q8, nrows_x, ncols, nchannels, device);
}

bool ggml_cuda_mmq_fusion_is_efficient(
        const ggml_type type, const ggml_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int     nsm    = ggml_cuda_info().devices[device].nsm;
    const int64_t ntiles = ggml_cuda_mmq_fusion_ntiles_impl(type, prec_requested, nrows_x, ncols, nchannels, device);
    if (ntiles == 0) {
        return false;
    }
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}
