// The one-row (vec) flash-attention kernels on Metal read F16 K/V in one of two forms: by a fixed stride from the
// first row of a 32-row block, or through a list of the block's row numbers. The backend takes the row list on an
// M3 Ultra for head size 256 when the K rows of a head span enough bytes, where the strided read slows down. Each case runs strided
// (GGML_METAL_FA_VEC_ROW_LIST=0), with the backend's own choice (unset) and with the row list (=1):
//   - the backend's choice must give the bits of the strided read on every device;
//   - the row list must read the same rows: equal to the strided read within rounding on every device, and
//     bit for bit where the backend takes it by default (elsewhere the two shaders may round differently).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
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
    MASK_NONE,    // no mask tensor
    MASK_ALL,     // a mask that hides nothing
    MASK_WINDOW,  // every query sees its own run of cells, the blocks around it are hidden
    MASK_CAUSAL,  // query i sees the cells up to n_kv - n_q + i
};

static const char * mask_name(mask_kind k) {
    switch (k) {
        case MASK_NONE:   return "none";
        case MASK_ALL:    return "all";
        case MASK_WINDOW: return "window";
        case MASK_CAUSAL: return "causal";
    }
    return "?";
}

struct fa_case {
    mask_kind kind;
    int d;          // head size
    int n_head;     // query heads
    int n_head_kv;  // K/V heads (grouped-query attention when smaller)
    int n_q;        // query rows, below 20: the vec kernels
    int n_kv;
    bool cache;     // K/V are views of a [d*n_head_kv, kv_size] cache, as in a model
};

static std::vector<float> run_case(ggml_backend_t backend, const fa_case & c, const char * form) {
    const int kv_size = c.n_kv + 77;

    ggml_init_params pw = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(pw);
    ggml_tensor * q = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, c.d, c.n_q, c.n_head);
    ggml_tensor * k = c.cache ? ggml_new_tensor_2d(ctx_w, GGML_TYPE_F16, c.d*c.n_head_kv, kv_size)
                              : ggml_new_tensor_3d(ctx_w, GGML_TYPE_F16, c.d, c.n_kv, c.n_head_kv);
    ggml_tensor * v = c.cache ? ggml_new_tensor_2d(ctx_w, GGML_TYPE_F16, c.d*c.n_head_kv, kv_size)
                              : ggml_new_tensor_3d(ctx_w, GGML_TYPE_F16, c.d, c.n_kv, c.n_head_kv);
    ggml_tensor * m = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F16, c.n_kv, c.n_q);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    GGML_ASSERT(buf);

    std::mt19937 rng(1113 + 131*c.n_q + c.n_kv + 7*c.d + (int) c.kind);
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
        std::vector<ggml_fp16_t> data((size_t) c.n_kv*c.n_q, ggml_fp32_to_fp16(-INFINITY));
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
        for (int iq = 0; iq < c.n_q; ++iq) {
            int c0 = 0, c1 = c.n_kv;
            if (c.kind == MASK_WINDOW) {
                c0 = (iq*211) % (c.n_kv/2);
                c1 = c0 + c.n_kv/3 + 5;
            } else if (c.kind == MASK_CAUSAL) {
                c1 = c.n_kv - c.n_q + iq + 1;
            }
            for (int i = c0; i < c1; ++i) data[(size_t) iq*c.n_kv + i] = zero;
        }
        ggml_backend_tensor_set(m, data.data(), 0, ggml_nbytes(m));
    }

    ggml_init_params pg = { 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_g = ggml_init(pg);
    ggml_cgraph * gf = ggml_new_graph(ctx_g);
    ggml_tensor * kk = k;
    ggml_tensor * vv = v;
    if (c.cache) {
        kk = ggml_view_3d(ctx_g, k, c.d, c.n_head_kv, c.n_kv, ggml_row_size(k->type, c.d), ggml_row_size(k->type, c.d*c.n_head_kv), 0);
        vv = ggml_view_3d(ctx_g, v, c.d, c.n_head_kv, c.n_kv, ggml_row_size(v->type, c.d), ggml_row_size(v->type, c.d*c.n_head_kv), 0);
        kk = ggml_permute(ctx_g, kk, 0, 2, 1, 3);
        vv = ggml_permute(ctx_g, vv, 0, 2, 1, 3);
    }
    ggml_tensor * out = ggml_flash_attn_ext(ctx_g, q, kk, vv, c.kind == MASK_NONE ? nullptr : m, 1.0f/sqrtf((float) c.d), 0.0f, 0.0f);
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));

    if (form) {
        setenv("GGML_METAL_FA_VEC_ROW_LIST", form, 1);
    } else {
        unsetenv("GGML_METAL_FA_VEC_ROW_LIST");
    }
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

    // the device on which the backend takes the row list by default (for head size 256)
    const bool strict_dev = strstr(ggml_backend_dev_description(dev), "M3 Ultra") != nullptr;
    printf("device: %s, the row list must keep the bits for head size 256: %s\n", ggml_backend_dev_description(dev), strict_dev ? "yes" : "no");

    std::vector<fa_case> cases;
    const mask_kind kinds[] = { MASK_NONE, MASK_ALL, MASK_WINDOW, MASK_CAUSAL };
    // 113 and 4321 leave a partial last block (the pad buffer path), 70016 is past the length where the default changes
    const int cells[] = { 96, 113, 1024, 4321, 16384, 70016 };
    const int rows[]  = { 1, 2, 3, 4, 5, 19 };
    for (mask_kind kind : kinds) {
        for (int n_kv : cells) {
            for (int n_q : rows) {
                if (n_kv == 70016 && n_q != 1 && n_q != 4) {
                    continue;
                }
                cases.push_back({ kind, 128, 4, 4, n_q, n_kv, false });
            }
        }
        // the cache layout of a model with grouped-query attention, head sizes 64 and 256
        cases.push_back({ kind, 256, 12, 2, 1, 4321, true });
        cases.push_back({ kind, 256, 12, 2, 3, 1024, true });
        cases.push_back({ kind,  64,  8, 4, 1, 2048, true });
        // K rows that span more than the length from which an M3 Ultra takes the row list
        if (kind == MASK_NONE || kind == MASK_CAUSAL) {
            cases.push_back({ kind, 256, 8, 4, 1, 90624, true });
            cases.push_back({ kind, 256, 8, 4, 4, 90624, true });
        }
        for (int n_q : rows) {
            cases.push_back({ kind, 256, 8, 4, n_q, 4321, true });
            cases.push_back({ kind, 256, 8, 4, n_q, 16384, true });
        }
    }

    int n_fail = 0;
    for (const fa_case & c : cases) {
        const std::vector<float> ref = run_case(backend, c, "0");
        const std::vector<float> def = run_case(backend, c, nullptr);
        const std::vector<float> got = run_case(backend, c, "1");

        size_t n_def = 0, n_bad = 0, n_nan = 0;
        double err = 0.0, mag = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            n_def += memcmp(&ref[i], &def[i], sizeof(float)) != 0;
            n_bad += memcmp(&ref[i], &got[i], sizeof(float)) != 0;
            n_nan += std::isnan(ref[i]) || std::isnan(got[i]);
            err = std::max(err, (double) fabsf(ref[i] - got[i]));
            mag = std::max(mag, (double) fabsf(ref[i]));
        }
        const bool strict = strict_dev && c.d == 256;
        const bool ok = n_def == 0 && n_nan == 0 && err <= 1e-3*mag && (!strict || n_bad == 0);
        if (!ok || n_bad != 0 || c.n_kv >= 70016 || c.cache) {
            printf("mask=%-6s d=%-3d heads=%d/%d rows=%-2d cells=%-5d cache=%d: backend's choice %zu, row list %zu of %zu values differ from strided (max %.3g of %.3g), %zu NaN %s\n",
                    mask_name(c.kind), c.d, c.n_head, c.n_head_kv, c.n_q, c.n_kv, c.cache,
                    n_def, n_bad, ref.size(), err, mag, n_nan, ok ? "" : "FAIL");
        }
        n_fail += ok ? 0 : 1;
    }

    unsetenv("GGML_METAL_FA_VEC_ROW_LIST");
    ggml_backend_free(backend);

    printf("%zu cases, %d failed\n%s\n", cases.size(), n_fail, n_fail == 0 ? "PASS" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
