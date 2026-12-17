#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"
#include "soa.cuh"

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <string>

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const int prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4: {
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_MMQ_PREC_Q4) {
                if (args.type_x == GGML_TYPE_MXFP4) {
                    mul_mat_q_case<GGML_TYPE_MXFP4, GGML_MMQ_PREC_Q4>(ctx, args, stream);
                } else {
                    mul_mat_q_case<GGML_TYPE_NVFP4, GGML_MMQ_PREC_Q4>(ctx, args, stream);
                }
                break;
            }
            if (args.type_x == GGML_TYPE_MXFP4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            } else {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_MMQ_PREC_Q8>(ctx, args, stream);
            }
            break;
        }
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

// actual-cpp's ggml_prec has no Q8/Q4 members (upstream added them for MMQ src1 selection);
// the MMQ templates use plain ints with the upstream values instead, see mmq.cuh.
static int ggml_cuda_mmq_get_prec_src1(const ggml_tensor * src0, const ggml_tensor * dst, const int cc) {
    GGML_UNUSED(dst);
    // The FP4 types can use 4-bit activations with the native W4A4 instructions on Blackwell.
    return (src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc)
        ? GGML_MMQ_PREC_Q4 : GGML_MMQ_PREC_Q8;
}


// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const int prec_src1,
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
    if (cc != GGML_CUDA_CC_DGX_SPARK || J_best != 128 || (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q8_0) ||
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

static void ggml_cuda_mul_mat_q_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr,
        const float * glu_up = nullptr, const char * shared_quant = nullptr) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    if (fusion) {
        GGML_ASSERT(gate && !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
        GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
        GGML_ASSERT(glu_up == nullptr && shared_quant == nullptr);
    }
    GGML_ASSERT(gate == nullptr || glu_up == nullptr);

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    const float * src1_d = (const float *) (glu_up ? src1->src[0]->data : src1->data);
    float       *  dst_d = (float       *)  dst->data;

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

    // src1 precision for MMQ: with the gate/up GLU fusion (gate or glu_up set) dst is the GLU output,
    // not a MUL_MAT, and the fused types always quantize src1 to Q8_1.
    const int prec_src1 = (gate || glu_up) ? GGML_MMQ_PREC_Q8 : ggml_cuda_mmq_get_prec_src1(src0, dst, cc);
    const bool use_native_fp4 = prec_src1 == GGML_MMQ_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    // Tile width selection: same J_best as mul_mat_q_switch_J picks on the device side.
    int J_best        = 0;
    int nthreads_best = 0;
    {
        const size_t smpbo = ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
        int64_t ncols_opt = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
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

        if (!gate && !glu_up && !shared_quant && !use_native_fp4) {
            if (const int * ximage = ggml_cuda_mmq_ximage(ctx, src0, src1, cc, J_best)) {
                const int64_t s12 = ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
                const mmq_args args = {
                    src0_d, src0->type, ximage, nullptr, nullptr, dst_d, nullptr,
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
        // Shared-quant candidates size the workspace for the max J_max over both MMQ
        // fallback variants, because later consumers of the same input may have weight
        // row counts that select the fallback kernel (ne01 % 128 != 0).
        // get_J_max walks the whole config table; during CUDA graph capture that host time is not hidden by GPU work
        int (&jmax_memo_ne11)[2 * GGML_TYPE_COUNT] = ctx.mmq_jmax_memo_ne11;
        int (&jmax_memo)[2 * GGML_TYPE_COUNT]       = ctx.mmq_jmax_memo;
        auto mmq_jmax_memoized = [&](const ggml_type type, const bool fallback) -> int {
            const int cc_ctx = ggml_cuda_info().devices[ctx.device].cc;
            GGML_ASSERT(cc_ctx == cc && "J_max memo assumed a fixed cc for this context");
            const int idx = 2 * (int) type + (fallback ? 1 : 0);
            if (jmax_memo_ne11[idx] != (int) ne11 || jmax_memo_ne11[idx] == 0) {
                jmax_memo_ne11[idx] = (int) ne11;
                jmax_memo[idx]       = ggml_cuda_mmq_get_J_max(type, fallback, cc, ne11);
            }
            return jmax_memo[idx];
        };
        const int jmax_plain    = mmq_jmax_memoized(src0->type, /*fallback=*/false);
        const int jmax_fallback = mmq_jmax_memoized(src0->type, /*fallback=*/true);
        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block +
            (glu_up || use_native_fp4 ? jmax_plain : std::max(jmax_plain, jmax_fallback)) * sizeof(block_q8_1_mmq);
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());

        // Shared activation quantization (bitwise-exact): if another mul_mat in this graph
        // evaluation already quantized this exact f32 input tensor for this weight
        // type, reuse its q8_1 bytes. quantize_mmq_q8_1 is a pure function of the
        // input bytes (which are written once, before the first consumer runs), so
        // the reused bytes are bitwise identical to a fresh quantization.
        //
        // The reused q8_1 bytes live in a dedicated cudaMalloc buffer owned by the
        // CUDA context -- never the ggml_cuda pool: the VMM pool allocates/frees as
        // a strict LIFO stack, so a chunk kept alive across ops breaks the free
        // order (GGML_ASSERT(ptr == pool_addr + pool_used)). The publish path
        // therefore quantizes straight into the dedicated buffer and never touches
        // the pool.
        auto & sq = ctx.mmq_shared_quant;
        bool shared_quant_hit = false;
        // only verified on NVIDIA: no CI lane exercises HIP or MUSA kernels on a device
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
        constexpr bool shared_quant_enabled = false;
#else
        constexpr bool shared_quant_enabled = true;
#endif
        const bool shared_quant_candidate = shared_quant_enabled &&
            ne11 >= 128 && !shared_quant && !glu_up && !gate && !use_native_fp4 &&
            src1->type == GGML_TYPE_F32 && ctx.curr_stream_no == 0 &&
            ne12 == 1 && ne13 == 1 && ne11 >= 128 && ne10 % 4 == 0 && ne10_padded % QK8_1_MMQ == 0 &&
            src1->nb[1] == ts_src1*ne10 && src1->nb[2] == ts_src1*ne10*ne11 &&
            (ne11 == 1 || src1->nb[2] == ts_src1*ne10*ne11) && src1->nb[3] == ts_src1*ne10*ne11*ne12*ne13;
        if (shared_quant_candidate &&
                sq.src1 == src1 && sq.src1_data == src1->data && sq.type_x == src0->type &&
                sq.generation == ctx.mmq_shared_quant_generation && sq.buffer &&
                sq.ne11 == ne11 && sq.ne10_padded == ne10_padded &&
                sq.buffer_size >= nbytes_src1_q8_1) {
            shared_quant_hit = true;
        }

        // Decide whether this op publishes a fresh quantization into the dedicated
        // buffer for later consumers in the same evaluation.
        //
        // CUDA graphs: publishing and hitting DURING a capture is safe and is what
        // keeps the sharing alive under graph replay -- the captured graph then
        // contains both the quantize kernel that writes sq.buffer and every
        // consumer that reads it, so each replay rewrites the bytes before they
        // are read (self-contained, bitwise identical). The only forbidden action
        // during capture is GROWTH: cudaMalloc is illegal in a capture, and a
        // capture must never observe the buffer address changing. A candidate that
        // would need growth during capture falls back to its own pool-scratch
        // quantization (identical results, launches not saved). A buffer replaced
        // by growth outside capture is retired (kept allocated until the context
        // dies) because a previously captured graph may still replay against its
        // address -- and, by the argument above, only ever with its own producer
        // kernel in the same graph.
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
            src1_scale.alloc(ne13*ne12*ne11);
        }

        if (!shared_quant && !shared_quant_hit) {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            // publish path: quantize straight into the dedicated buffer (no pool
            // allocation involved at all; the address is stable across the whole
            // evaluation and across CUDA graph capture/replay)
            char * quant_dst = shared_quant_publish ? (char *) sq.buffer : src1_q8_1.get();
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1_d, nullptr, quant_dst, src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else if (glu_up) {
                GGML_ASSERT(src0->type == GGML_TYPE_Q8_0 && ne12 == 1 && ne13 == 1);
                quantize_mmq_q8_1_swiglu_cuda(src1_d, glu_up, quant_dst, ne10, ne10_padded, ne11, stream);
            } else {
                quantize_mmq_q8_1_cuda(src1_d, nullptr, quant_dst, src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // q8_1 bytes used by this matmul: caller-provided pair-shared buffer, the
        // cross-node shared-quant entry, or this call's own pool allocation.
        const char * quant_bytes = shared_quant ? shared_quant :
            ((shared_quant_hit || shared_quant_publish) ? (const char *) sq.buffer : (const char *) src1_q8_1.ptr);

        // Publish (or keep) the shared-quant entry so later matmuls on the same input
        // can hit. Only plain (non-glu, non-fp4, non-ids) paths publish; a second
        // weight type never overwrites an entry (type_x must match on hit).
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

        ggml_cuda_mm_fusion_args_device fusion_device = {};
        if (gate) {
            fusion_device.gate      = gate->data;
            fusion_device.glu_op    = fusion->glu_op;
            fusion_device.glu_limit = fusion->glu_limit;
        }

        const mmq_args args = {
            src0_d, src0->type, (const int *) quant_bytes, nullptr, nullptr, dst_d,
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

    const int ntj = (ne_get_rows + J_best - 1) / J_best + ne02;
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block +
        ggml_cuda_mmq_get_J_max(src0->type, fallback, cc, ne11) * sizeof(block_q8_1_mmq);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used);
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
                quantize_scatter_mmq_fp4_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (gate) {
        fusion_device.gate      = gate->data;
        fusion_device.glu_op    = fusion->glu_op;
        fusion_device.glu_limit = fusion->glu_limit;
    }

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), tile_spec.get(), dst_d,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device, /*soa_kb =*/ 0};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    ggml_cuda_mul_mat_q_impl(ctx, src0, src1, ids, dst, fusion);
}

void ggml_cuda_mul_mat_q_swiglu(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * glu, ggml_tensor * dst) {
    GGML_ASSERT(glu->src[1] && src0->type == GGML_TYPE_Q8_0);
    ggml_cuda_mul_mat_q_impl(ctx, src0, glu, nullptr, dst, nullptr, (const float *) glu->src[1]->data);
}

void ggml_cuda_mul_mat_q_pair(ggml_backend_cuda_context & ctx, ggml_tensor * first, ggml_tensor * second) {
    const ggml_tensor * input = first->src[1];
    GGML_ASSERT(input == second->src[1] && ggml_is_contiguous(input));
    GGML_ASSERT(first->src[0]->type == GGML_TYPE_Q8_0 && second->src[0]->type == GGML_TYPE_Q8_0);
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int64_t padded = GGML_PAD(input->ne[0], MATRIX_ROW_PADDING);
    const int jmax = std::max(
        ggml_cuda_mmq_get_J_max(GGML_TYPE_Q8_0, first->src[0]->ne[1] % 128 != 0, cc, input->ne[1]),
        ggml_cuda_mmq_get_J_max(GGML_TYPE_Q8_0, second->src[0]->ne[1] % 128 != 0, cc, input->ne[1]));
    ggml_cuda_pool_alloc<char> quant(ctx.pool(), input->ne[1]*padded*sizeof(block_q8_1_mmq)/QK8_1_MMQ +
        jmax*sizeof(block_q8_1_mmq));
    quantize_mmq_q8_1_cuda((const float *) input->data, nullptr, quant.ptr, GGML_TYPE_Q8_0,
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
    // (Qwen3.8-27B Q4_K_M, 2048-token chunks: mean KL vs fp32 0.00029 against 0.00187 for q8_1 activations) and is
    // about 3% faster. Q8_0 stays on MMQ, where f16 cuBLAS is slower. GGML_CUDA_FORCE_MMQ builds keep MMQ.
    if (mmq_supported && GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL &&
        n_experts == 0 && ne11 >= 2048 &&
        (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K)) {
        return false;
    }
    // GB10: leave MMQ only for an op the fused Q4_K/Q6_K GEMM takes (kqf16_takes, which implies it is enabled);
    // every other op keeps MMQ rather than the dequantize + cuBLAS route and its weight-sized scratch.
    if (mmq_supported && GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_DGX_SPARK && kqf16_takes &&
        n_experts == 0 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K)) {
        return false;
    }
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
        return false;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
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
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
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
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10) lacks native dp4a, loses to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA) {
        return n_experts > 0;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

int64_t ggml_cuda_mmq_fusion_ntiles(const ggml_type type, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback, quantizes src1 to Q8_1 and writes I/2 output rows per tile.
    const bool fallback = false;
    const int  J_best   = ggml_cuda_mmq_get_J_best(type, ncols, fallback, cc, smpbo, GGML_MMQ_PREC_Q8);
    if (J_best == 0) {
        return 0;
    }
    const int64_t nrows_tile = ggml_cuda_mmq_get_config(type, J_best, fallback, cc, GGML_MMQ_PREC_Q8).I / 2;
    return (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
}

bool ggml_cuda_mmq_fusion_is_efficient(const ggml_type type, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int     nsm    = ggml_cuda_info().devices[device].nsm;
    const int64_t ntiles = ggml_cuda_mmq_fusion_ntiles(type, nrows_x, ncols, nchannels, device);
    if (ntiles == 0) {
        return false;
    }
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}
