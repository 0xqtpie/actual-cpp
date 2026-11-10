// The Metal flash attention kernels skip a 64-cell block of the KV cache when the block map says that the mask hides
// it from all 8 queries of a tile. A last tile with fewer than 8 queries used to get every block marked as visible,
// so one decode batch of 20-63 rows next to a full unified cache computed the whole cache for its last rows. The map
// now scans the rows such a tile has. A masked block contributes exp(-INF) = 0, so the output must keep its bits:
// each case runs once with GGML_METAL_FA_BLK_PART=0 (the old map) and once with the scan, and compares all of it.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static ggml_backend_dev_t find_metal() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (strncmp(ggml_backend_dev_name(dev), "MTL", 3) == 0) {
            return dev;
        }
    }
    return nullptr;
}

enum mask_kind {
    MASK_DECODE,  // every query sees its own run of cells (one decode row per sequence)
    MASK_PROMPT,  // causal rows of one sequence behind the cells of other sequences
    MASK_MIXED,   // decode rows of other sequences followed by a causal prompt chunk
    MASK_NONE,    // nothing hidden
};

static const char * mask_name(mask_kind k) {
    switch (k) {
        case MASK_DECODE: return "decode";
        case MASK_PROMPT: return "prompt";
        case MASK_MIXED:  return "mixed";
        case MASK_NONE:   return "none";
    }
    return "?";
}

// visible[q*n_kv + c]
static std::vector<char> make_visible(mask_kind kind, int n_q, int n_kv) {
    std::vector<char> vis((size_t) n_q*n_kv, 0);
    const int run = 200; // not a multiple of the 64-cell block
    const auto decode_row = [&](int q, int s) {
        const int c0 = (s*run) % (n_kv - run);
        for (int c = c0; c < c0 + run - 7*(s % 5); ++c) {
            vis[(size_t) q*n_kv + c] = 1;
        }
    };
    switch (kind) {
        case MASK_DECODE:
            for (int q = 0; q < n_q; ++q) {
                decode_row(q, q);
            }
            break;
        case MASK_PROMPT:
            for (int q = 0; q < n_q; ++q) {
                const int c0 = n_kv - n_q - 37;
                for (int c = c0; c <= c0 + q; ++c) {
                    vis[(size_t) q*n_kv + c] = 1;
                }
            }
            break;
        case MASK_MIXED: {
            const int n_dec = n_q/3;
            for (int q = 0; q < n_dec; ++q) {
                decode_row(q, q);
            }
            const int c0 = n_kv - n_q - 101;
            for (int q = n_dec; q < n_q; ++q) {
                for (int c = c0; c <= c0 + q - n_dec; ++c) {
                    vis[(size_t) q*n_kv + c] = 1;
                }
            }
        } break;
        case MASK_NONE:
            std::fill(vis.begin(), vis.end(), 1);
            break;
    }
    return vis;
}

struct fa_case {
    mask_kind kind;
    int n_q;
    int n_kv;
};

static std::vector<float> run_case(ggml_backend_t backend, const fa_case & c, const char * part) {
    const int d = 128, n_head = 4;

    ggml_init_params pw = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(pw);
    ggml_tensor * q = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, d, c.n_q,  n_head);
    ggml_tensor * k = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F16, d, c.n_kv, n_head);
    ggml_tensor * v = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F16, d, c.n_kv, n_head);
    ggml_tensor * m = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F16, c.n_kv, c.n_q);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    GGML_ASSERT(buf);

    std::mt19937 rng(1109 + 131*c.n_q + c.n_kv + (int) c.kind);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    {
        std::vector<float> data(ggml_nelements(q));
        for (auto & x : data) x = nd(rng);
        ggml_backend_tensor_set(q, data.data(), 0, ggml_nbytes(q));
    }
    for (ggml_tensor * t : { k, v }) {
        std::vector<ggml_fp16_t> data(ggml_nelements(t));
        for (auto & x : data) x = ggml_fp32_to_fp16(nd(rng));
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    }
    {
        const std::vector<char> vis = make_visible(c.kind, c.n_q, c.n_kv);
        std::vector<ggml_fp16_t> data(vis.size());
        const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
        for (size_t i = 0; i < vis.size(); ++i) data[i] = vis[i] ? zero : ninf;
        ggml_backend_tensor_set(m, data.data(), 0, ggml_nbytes(m));
    }

    ggml_init_params pg = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_g = ggml_init(pg);
    ggml_cgraph * gf = ggml_new_graph(ctx_g);
    ggml_tensor * out = ggml_flash_attn_ext(ctx_g, q, k, v, m, 1.0f/sqrtf((float) d), 0.0f, 0.0f);
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));

    setenv("GGML_METAL_FA_BLK_PART", part, 1);
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));

    ggml_gallocr_free(galloc);
    ggml_free(ctx_g);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_w);
    return res;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = find_metal();
    if (!dev) {
        printf("no Metal device, skipping\n");
        return 0;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(backend);

    const mask_kind kinds[] = { MASK_DECODE, MASK_PROMPT, MASK_MIXED, MASK_NONE };
    const int rows[] = { 20, 21, 23, 27, 31, 32, 33, 47, 63, 70, 129 };
    const int cells[] = { 1024, 4096, 16384 };

    int n_case = 0, n_fail = 0;
    for (mask_kind kind : kinds) {
        for (int n_q : rows) {
            for (int n_kv : cells) {
                const fa_case c = { kind, n_q, n_kv };
                const std::vector<float> ref = run_case(backend, c, "0");
                const std::vector<float> got = run_case(backend, c, "1");

                size_t n_bad = 0, n_nan = 0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    n_bad += memcmp(&ref[i], &got[i], sizeof(float)) != 0;
                    n_nan += std::isnan(ref[i]);
                }
                const bool ok = n_bad == 0 && n_nan == 0;
                if (!ok || n_kv == 16384) {
                    printf("%-6s rows=%-3d cells=%-5d: %zu of %zu values differ, %zu NaN in the reference %s\n",
                            mask_name(kind), n_q, n_kv, n_bad, ref.size(), n_nan, ok ? "" : "FAIL");
                }
                n_case++;
                n_fail += ok ? 0 : 1;
            }
        }
    }

    unsetenv("GGML_METAL_FA_BLK_PART");
    ggml_backend_free(backend);

    printf("%d cases, %d failed\n%s\n", n_case, n_fail, n_fail == 0 ? "PASS" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
