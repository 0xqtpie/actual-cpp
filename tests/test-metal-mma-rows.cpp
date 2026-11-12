// GGML_METAL_MMA_ROWS_MAX extends the few-row MMA mat-mul from 16 to up to 64 activation rows by running 16-row tiles
// along the dispatch grid. Each output row must then carry exactly the bits the same row gets in a 16-row batch
// (the numerics the default configuration already produces for 9-16 rows): mul_mat over N rows is compared, bit for
// bit, with mul_mat over rows [0, 16) and over the window of 16 rows that ends at each later tile.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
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

// y = W * x for the rows [r0, r0 + n) of x
static std::vector<float> mul_mat_rows(ggml_backend_t backend, ggml_type type, const std::vector<uint8_t> & wq,
        int64_t K, int64_t M, const std::vector<float> & x, int64_t r0, int64_t n) {
    ggml_init_params pw = { 4*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(pw);
    ggml_tensor * w  = ggml_new_tensor_2d(ctx_w, type, K, M);
    ggml_tensor * xt = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, n);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    GGML_ASSERT(buf && ggml_nbytes(w) == wq.size());
    ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(xt, x.data() + r0*K, 0, ggml_nbytes(xt));

    ggml_init_params pg = { 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_g = ggml_init(pg);
    ggml_cgraph * gf = ggml_new_graph(ctx_g);
    ggml_tensor * y = ggml_mul_mat(ctx_g, w, xt);
    ggml_build_forward_expand(gf, y);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> out(M*n);
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));

    ggml_gallocr_free(galloc);
    ggml_free(ctx_g);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_w);
    return out;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = find_metal();
    if (!dev) {
        printf("no Metal device, skipping\n");
        return 0;
    }
    const char * env = getenv("GGML_METAL_MMA_ROWS_MAX");
    const int rows_max = env ? atoi(env) : 16;
    printf("GGML_METAL_MMA_ROWS_MAX = %d\n", rows_max);

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(backend);

    const ggml_type types[] = { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 };
    const int64_t   shapes[][2] = { { 5120, 1024 }, { 5120, 48 }, { 1024, 5120 } };   // K, M
    const int64_t   widths[] = { 17, 24, 32, 33, 48, 64 };

    int n_fail = 0, n_case = 0;
    std::mt19937 rng(1109);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (ggml_type type : types) {
        for (const auto & sh : shapes) {
            const int64_t K = sh[0], M = sh[1];
            std::vector<float> wf(K*M);
            for (auto & v : wf) v = 0.05f*nd(rng);
            std::vector<uint8_t> wq(ggml_row_size(type, K)*M);
            ggml_quantize_chunk(type, wf.data(), wq.data(), 0, M, K, nullptr);

            std::vector<float> x(K*64);
            for (int64_t r = 0; r < 64; ++r) {
                const float scale = r % 5 == 0 ? 1e3f : r % 7 == 0 ? 1e-4f : 1.0f;
                for (int64_t k = 0; k < K; ++k) x[r*K + k] = scale*nd(rng);
            }

            for (int64_t n : widths) {
                if (n > rows_max) {
                    continue;
                }
                const std::vector<float> full = mul_mat_rows(backend, type, wq, K, M, x, 0, n);
                int64_t n_bad = 0;
                for (int64_t t0 = 0; t0 < n; t0 += 16) {
                    const int64_t t1 = std::min<int64_t>(t0 + 16, n);
                    const int64_t r0 = t1 - 16;   // a 16-row batch that holds the rows of this tile
                    const std::vector<float> ref = mul_mat_rows(backend, type, wq, K, M, x, r0, 16);
                    for (int64_t r = t0; r < t1; ++r) {
                        n_bad += memcmp(full.data() + r*M, ref.data() + (r - r0)*M, M*sizeof(float)) != 0;
                    }
                }
                printf("%-5s K=%-5lld M=%-5lld rows=%-3lld: %lld of %lld rows differ from their 16-row batch\n",
                        ggml_type_name(type), (long long) K, (long long) M, (long long) n, (long long) n_bad, (long long) n);
                n_fail += n_bad != 0;
                n_case++;
            }
        }
    }

    // dispatch: above 16 rows a Q6_K weight of more than 5120 rows and a Q8_0 weight of more than 17408 rows stay on
    // the kernel that runs with the few-row MMA off; weights of exactly that many rows go to the few-row MMA
    const struct { ggml_type type; int64_t K, M; bool want_mma; } routes[] = {
        { GGML_TYPE_Q6_K, 5120, 10240, false },
        { GGML_TYPE_Q6_K, 5120,  5120, true  },
        { GGML_TYPE_Q8_0, 1024, 17472, false },
        { GGML_TYPE_Q8_0, 1024, 17408, true  },
        { GGML_TYPE_Q4_K, 1024, 17472, true  },
    };
    for (const auto & rt : routes) {
        const ggml_type type = rt.type;
        const int64_t K = rt.K, M = rt.M;
        const bool want_mma = rt.want_mma;
        std::vector<float> wf(K*M);
        for (auto & v : wf) v = 0.05f*nd(rng);
        std::vector<uint8_t> wq(ggml_row_size(type, K)*M);
        ggml_quantize_chunk(type, wf.data(), wq.data(), 0, M, K, nullptr);

        std::vector<float> x(K*64);
        for (auto & v : x) v = nd(rng);

        for (int64_t n : widths) {
            if (n > rows_max) {
                continue;
            }
            const std::vector<float> full = mul_mat_rows(backend, type, wq, K, M, x, 0, n);

            const char * prev = getenv("GGML_METAL_FEWROW_MMA");
            const std::string saved = prev ? prev : "";
            setenv("GGML_METAL_FEWROW_MMA", "0", 1);
            const std::vector<float> off = mul_mat_rows(backend, type, wq, K, M, x, 0, n);
            if (prev) {
                setenv("GGML_METAL_FEWROW_MMA", saved.c_str(), 1);
            } else {
                unsetenv("GGML_METAL_FEWROW_MMA");
            }

            int64_t n_tile = 0;   // rows that differ from their 16-row few-row MMA batch
            for (int64_t t0 = 0; t0 < n; t0 += 16) {
                const int64_t t1 = std::min<int64_t>(t0 + 16, n);
                const int64_t r0 = t1 - 16;
                const std::vector<float> ref = mul_mat_rows(backend, type, wq, K, M, x, r0, 16);
                for (int64_t r = t0; r < t1; ++r) {
                    n_tile += memcmp(full.data() + r*M, ref.data() + (r - r0)*M, M*sizeof(float)) != 0;
                }
            }
            const bool eq_off = memcmp(full.data(), off.data(), full.size()*sizeof(float)) == 0;
            const bool ok = want_mma ? (n_tile == 0 && !eq_off) : (eq_off && n_tile != 0);
            printf("route %-5s K=%-5lld M=%-5lld rows=%-3lld: want %s; %s the few-row-MMA-off result, %lld of %lld rows differ from their 16-row batch: %s\n",
                    ggml_type_name(type), (long long) K, (long long) M, (long long) n, want_mma ? "few-row MMA" : "the other kernel",
                    eq_off ? "equals" : "differs from", (long long) n_tile, (long long) n, ok ? "ok" : "WRONG KERNEL");
            n_fail += !ok;
            n_case++;
        }
    }

    ggml_backend_free(backend);
    printf("%d cases, %d failed\n%s\n", n_case, n_fail, n_fail == 0 && n_case > 0 ? "PASS" : n_case == 0 ? "NO CASES (set GGML_METAL_MMA_ROWS_MAX)" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
