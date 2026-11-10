// Exactness of the CUDA flash attention masked-chunk skip and of the per-walk shared chunk map.
//
// Masks have the block structure of a KV cache shared by several sequences (--kv-unified): every row keeps only the
// cells of its own sequence, so most 256-cell chunks are masked for every row of a Q tile. Each case runs the same graph
// with GGML_CUDA_FA_SKIP_MASKED=0 (the kernel walks every chunk, as before the skip existed) and with the variable
// unset (three evaluations: direct, CUDA graph capture, replay), and the outputs must be bit-identical. Path counters
// prove which path ran:
//   - skip off: no chunk scan;
//   - one FLASH_ATTN_EXT node: one scan;
//   - two nodes reading one mask: one scan and one shared hit;
//   - a node that writes into the mask between two readers: two scans, no hit (a stale map would drop kept cells).
// Row counts that are not a multiple of the Q tile width cover the row bound of both mask scans (chunk map, and the
// trailing-chunk trim that runs when the skip is off). A read past the last row does not change the output, so this
// binary detects it only under compute-sanitizer (memcheck); the mask has its own device allocation for that.
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

typedef int64_t (*fusion_counter_t)(ggml_backend_t backend, const char * name);

static void set_skip(const bool on) {
#if defined(_WIN32)
    _putenv_s("GGML_CUDA_FA_SKIP_MASKED", on ? "" : "0");
#else
    if (on) {
        unsetenv("GGML_CUDA_FA_SKIP_MASKED");
    } else {
        setenv("GGML_CUDA_FA_SKIP_MASKED", "0", 1);
    }
#endif
}

enum graph_kind {
    GRAPH_SINGLE,  // one FLASH_ATTN_EXT
    GRAPH_SHARED,  // two FLASH_ATTN_EXT reading the same mask
    GRAPH_REWRITE, // FLASH_ATTN_EXT, a copy into the mask, FLASH_ATTN_EXT on the rewritten mask
};

struct fa_case {
    graph_kind kind;
    int        n_q;       // query rows
    int        n_kv;      // cells
    int        n_seq;     // sequences sharing the cells
    int        run_len;   // cells are assigned to sequences round robin in runs of this length
    int        n_head;
    int        n_head_kv;
    int        scans;     // chunk-map scans expected with the skip on
    int        hits;      // shared chunk-map hits expected with the skip on
    int        n_strm   = 1;     // KV streams (dim 3 of Q, K, V and the mask), as with a per-sequence KV cache
    bool       sinks    = false; // attention sinks
    float      softcap  = 0.0f;  // logit softcap
};

// Row i belongs to sequence min(n_seq - 1, i / (n_q / n_seq)) and attends causally to that sequence's cells. `shift`
// rotates the cell-to-sequence assignment, which gives a second mask with different kept chunks.
static std::vector<ggml_fp16_t> block_mask_stream(const fa_case & c, const int shift) {
    std::vector<int> cell_seq(c.n_kv), cell_pos(c.n_kv), seq_len(c.n_seq, 0);
    for (int j = 0; j < c.n_kv; ++j) {
        const int s = (j / c.run_len + shift) % c.n_seq;
        cell_seq[j] = s;
        cell_pos[j] = seq_len[s]++;
    }
    const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t drop = ggml_fp32_to_fp16(-INFINITY);
    std::vector<ggml_fp16_t> mask(size_t(c.n_kv)*c.n_q, drop);
    const int per = std::max(1, c.n_q / c.n_seq);
    for (int i = 0; i < c.n_q; ++i) {
        const int s = std::min(c.n_seq - 1, i / per);
        const int p = seq_len[s] - per + (i % per);
        for (int j = 0; j < c.n_kv; ++j) {
            if (cell_seq[j] == s && cell_pos[j] <= p) {
                mask[size_t(i)*c.n_kv + j] = keep;
            }
        }
    }
    return mask;
}

// one block mask per stream, each with its own cell-to-sequence assignment
static std::vector<ggml_fp16_t> block_mask(const fa_case & c, const int shift) {
    std::vector<ggml_fp16_t> mask;
    for (int s = 0; s < c.n_strm; ++s) {
        const std::vector<ggml_fp16_t> m = block_mask_stream(c, shift + s);
        mask.insert(mask.end(), m.begin(), m.end());
    }
    return mask;
}

struct fa_graph {
    ggml_context *             ctx;
    ggml_context *             ctx_mask;
    ggml_backend_buffer_t      buffer;
    ggml_backend_buffer_t      buffer_mask;
    ggml_cgraph *              gf;
    ggml_tensor *              m;
    std::vector<ggml_tensor *> outs;

    fa_graph(ggml_backend_t backend, const fa_case & c, const uint32_t seed) {
        constexpr int D = 256;
        ctx = ggml_init({ 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
        ggml_tensor * q0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, c.n_q, c.n_head, c.n_strm);
        ggml_tensor * q1 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, c.n_q, c.n_head, c.n_strm);
        ggml_tensor * k  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, c.n_kv, c.n_head_kv, c.n_strm);
        ggml_tensor * v  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, c.n_kv, c.n_head_kv, c.n_strm);
        ggml_tensor * m2 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.n_kv, c.n_q, 1, c.n_strm);
        ggml_tensor * s  = c.sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.n_head) : nullptr;
        // the mask gets its own device allocation, so that a scan past its last row leaves the allocation
        ctx_mask = ggml_init({ 2*ggml_tensor_overhead(), nullptr, true });
        m = ggml_new_tensor_4d(ctx_mask, GGML_TYPE_F16, c.n_kv, c.n_q, 1, c.n_strm);
        buffer_mask = ggml_backend_alloc_ctx_tensors(ctx_mask, backend);
        GGML_ASSERT(buffer_mask);

        gf = ggml_new_graph(ctx);
        outs.push_back(ggml_flash_attn_ext(ctx, q0, k, v, m, 1.0f/16.0f, 0.0f, c.softcap));
        ggml_flash_attn_ext_add_sinks(outs.back(), s);
        ggml_flash_attn_ext_set_prec(outs.back(), GGML_PREC_F32);
        ggml_build_forward_expand(gf, outs.back());
        if (c.kind == GRAPH_REWRITE) {
            // the copy is a view of m: the second reader gets the same mask tensor with new bytes
            ggml_build_forward_expand(gf, ggml_cpy(ctx, m2, m));
        }
        if (c.kind != GRAPH_SINGLE) {
            outs.push_back(ggml_flash_attn_ext(ctx, q1, k, v, m, 1.0f/16.0f, 0.0f, c.softcap));
            ggml_flash_attn_ext_add_sinks(outs.back(), s);
            ggml_flash_attn_ext_set_prec(outs.back(), GGML_PREC_F32);
            ggml_build_forward_expand(gf, outs.back());
        }
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buffer);

        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> q0d(ggml_nelements(q0)), q1d(ggml_nelements(q1));
        std::vector<ggml_fp16_t> kd(ggml_nelements(k)), vd(ggml_nelements(v));
        for (auto & x : q0d) { x = nd(rng); }
        for (auto & x : q1d) { x = nd(rng); }
        for (auto & x : kd)  { x = ggml_fp32_to_fp16(nd(rng)); }
        for (auto & x : vd)  { x = ggml_fp32_to_fp16(nd(rng)); }
        const std::vector<ggml_fp16_t> m2d = block_mask(c, 1);
        ggml_backend_tensor_set(q0, q0d.data(), 0, ggml_nbytes(q0));
        ggml_backend_tensor_set(q1, q1d.data(), 0, ggml_nbytes(q1));
        ggml_backend_tensor_set(k,  kd.data(),  0, ggml_nbytes(k));
        ggml_backend_tensor_set(v,  vd.data(),  0, ggml_nbytes(v));
        ggml_backend_tensor_set(m2, m2d.data(), 0, ggml_nbytes(m2));
        if (s != nullptr) {
            std::vector<float> sd(c.n_head);
            for (auto & x : sd) { x = 3.0f*nd(rng); }
            ggml_backend_tensor_set(s, sd.data(), 0, ggml_nbytes(s));
        }
    }

    ~fa_graph() {
        ggml_backend_buffer_free(buffer);
        ggml_backend_buffer_free(buffer_mask);
        ggml_free(ctx);
        ggml_free(ctx_mask);
    }

    std::vector<std::vector<float>> run(ggml_backend_t backend, const std::vector<ggml_fp16_t> & mask) {
        ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m)); // GRAPH_REWRITE overwrites it
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        std::vector<std::vector<float>> res;
        for (ggml_tensor * o : outs) {
            res.emplace_back(ggml_nelements(o));
            ggml_backend_tensor_get(o, res.back().data(), 0, ggml_nbytes(o));
        }
        return res;
    }
};

static bool run_case(ggml_backend_t backend, fusion_counter_t counter, const bool skip_build, const fa_case & c, const uint32_t seed) {
    const std::vector<ggml_fp16_t> mask = block_mask(c, 0);
    bool ok = true;

    // the reference graph only ever runs with the skip off, the candidate graph only with it on, so a CUDA graph
    // captured for one never replays for the other
    set_skip(false);
    fa_graph reference(backend, c, seed);
    int64_t scan0 = counter(backend, "fattn_act_scan");
    const auto expected = reference.run(backend, mask);
    if (counter(backend, "fattn_act_scan") != scan0) {
        fprintf(stderr, "FAIL: the mask was scanned for chunks with the skip off\n");
        ok = false;
    }
    for (const auto & out : expected) {
        for (const float x : out) {
            if (!std::isfinite(x)) {
                fprintf(stderr, "FAIL: non-finite reference output\n");
                ok = false;
                break;
            }
        }
    }

    set_skip(true);
    fa_graph candidate(backend, c, seed);
    // first evaluation runs directly; the next ones go through CUDA graph capture and replay where the build has them
    for (int eval = 0; eval < 3; ++eval) {
        scan0 = counter(backend, "fattn_act_scan");
        const int64_t hit0 = counter(backend, "fattn_act_hit");
        const auto actual = candidate.run(backend, mask);
        const int64_t scans = counter(backend, "fattn_act_scan") - scan0;
        const int64_t hits  = counter(backend, "fattn_act_hit")  - hit0;
        if (eval == 0 && (scans != (skip_build ? c.scans : 0) || hits != (skip_build ? c.hits : 0))) {
            fprintf(stderr, "FAIL: %lld chunk scans and %lld shared hits, expected %d and %d\n", (long long) scans, (long long) hits,
                skip_build ? c.scans : 0, skip_build ? c.hits : 0);
            ok = false;
        }
        for (size_t i = 0; i < expected.size(); ++i) {
            size_t n_diff = 0;
            for (size_t j = 0; j < expected[i].size(); ++j) {
                n_diff += std::memcmp(&expected[i][j], &actual[i][j], sizeof(float)) != 0;
            }
            if (n_diff != 0) {
                fprintf(stderr, "FAIL: evaluation %d, output %zu: %zu of %zu values differ from the full walk\n", eval, i, n_diff,
                    expected[i].size());
                ok = false;
            }
        }
    }
    printf("%s kind=%d n_q=%d n_kv=%d n_seq=%d run=%d heads=%d/%d streams=%d sinks=%d softcap=%g\n", ok ? "PASS" : "FAIL",
        (int) c.kind, c.n_q, c.n_kv, c.n_seq, c.run_len, c.n_head, c.n_head_kv, c.n_strm, (int) c.sinks, c.softcap);
    return ok;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t device = ggml_backend_dev_by_name("CUDA0");
    if (!device) {
        fprintf(stderr, "SKIP: CUDA0 unavailable\n");
        return 77;
    }
    ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
    GGML_ASSERT(backend);
    auto counter = (fusion_counter_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_backend_cuda_fusion_counter");
    GGML_ASSERT(counter);
    const int64_t skip_build = counter(backend, "fattn_skip_build");
    GGML_ASSERT(skip_build >= 0 && counter(backend, "fattn_act_scan") >= 0 && counter(backend, "fattn_act_hit") >= 0);
    printf("mma chunk skip on this device: %s\n", skip_build ? "yes" : "no (exactness only)");

    // Qwen3.8 attention geometry (head size 256, 24 heads over 4 KV heads) unless noted
    const fa_case cases[] = {
        // decode-like: one row per sequence
        { GRAPH_SINGLE,    64, 16384, 64,  256, 24, 4, 1, 0 },
        // prefill-like: several sequences, long runs
        { GRAPH_SINGLE,   512,  8192,  4, 1024, 24, 4, 1, 0 },
        // sequences interleaved below the chunk size: no chunk is masked for a whole tile
        { GRAPH_SINGLE,   512,  4096,  8,   64, 24, 4, 1, 0 },
        { GRAPH_SINGLE,     8,  2048,  8,   16, 32, 8, 1, 0 },
        // row counts that are not a multiple of the Q tile width; 1029 rows also reach the trailing-chunk trim
        { GRAPH_SINGLE,  1029,  4096,  3, 1100, 24, 4, 1, 0 },
        { GRAPH_SINGLE,    13,  8192, 13,  256, 24, 4, 1, 0 },
        { GRAPH_SINGLE,   301, 16384, 32,  300, 24, 4, 1, 0 },
        // below four chunks the kernel keeps the full walk
        { GRAPH_SINGLE,    64,   768,  3,  256, 24, 4, 0, 0 },
        // cells not a multiple of the chunk: no scan
        { GRAPH_SINGLE,    64,  4100,  4,  256, 24, 4, 0, 0 },
        { GRAPH_SHARED,   320,  8192, 16,  256, 24, 4, 1, 1 },
        { GRAPH_SHARED,  1029,  4096,  3, 1100, 24, 4, 1, 1 },
        { GRAPH_REWRITE,  320,  8192, 16,  256, 24, 4, 2, 0 },
        { GRAPH_REWRITE,   61,  4096,  4,  512, 24, 4, 2, 0 },
        // several KV streams (per-sequence caches): the chunk map is indexed by stream and Q tile
        { GRAPH_SINGLE,   301,  4096,  4,  512, 24, 4, 1, 0, 3 },
        { GRAPH_SHARED,    13,  2048,  5,  256, 24, 4, 1, 1, 4 },
        // attention sinks and logit softcap
        { GRAPH_SINGLE,   320,  8192, 16,  256, 24, 4, 1, 0, 1, true,  0.0f },
        { GRAPH_SINGLE,   320,  8192, 16,  256, 24, 4, 1, 0, 1, false, 30.0f },
    };
    bool ok = true;
    uint32_t seed = 7;
    for (const fa_case & c : cases) {
        ok = run_case(backend, counter, skip_build != 0, c, seed++) && ok;
    }
    set_skip(true);
    ggml_backend_free(backend);
    printf("%s\n", ok ? "PASS: flash attention chunk skip is bit-identical to the full walk" : "FAIL");
    return ok ? 0 : 1;
}
