// One MUL_MAT over the row-stacked [ssm_beta; ssm_alpha] Q4_K weight, split exactly as
// llm_build_delta_net_base::build_beta_alpha does, must be bitwise identical to the two separate
// MUL_MATs at every batch width on the backends the loader enables it for (CPU, CUDA). Other backends
// are run and reported but not judged.

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct split_result {
    std::vector<float> beta;
    std::vector<float> alpha;
};

static void build_cat_split(ggml_context * ctx, ggml_tensor * w_cat, ggml_tensor * x, int64_t n_v,
                            ggml_tensor ** beta, ggml_tensor ** alpha) {
    const int64_t n_tokens = x->ne[1];
    ggml_tensor * ba = ggml_mul_mat(ctx, w_cat, x);
    if (n_tokens > 1) {
        ba = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, ba, n_v, 2, n_tokens), 0, 2, 1, 3));
    }
    const size_t es = ggml_element_size(ba);
    *beta  = ggml_view_2d(ctx, ba, n_v, n_tokens, es*n_v, 0);
    *alpha = ggml_view_2d(ctx, ba, n_v, n_tokens, es*n_v, n_tokens > 1 ? es*n_v*n_tokens : es*n_v);
    // the model reshapes both, which requires contiguity
    require(ggml_is_contiguous(*beta) && ggml_is_contiguous(*alpha), "split views are not contiguous");
    *beta  = ggml_cont(ctx, *beta);
    *alpha = ggml_cont(ctx, *alpha);
}

static split_result run(ggml_backend_t backend, bool cat, const std::vector<uint8_t> & q_beta, const std::vector<uint8_t> & q_alpha,
                        const std::vector<float> & input, int64_t k, int64_t n_v, int64_t n_tokens) {
    ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    require(ctx != nullptr, "context allocation");

    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_tokens);
    ggml_tensor * w_beta  = nullptr;
    ggml_tensor * w_alpha = nullptr;
    ggml_tensor * w_cat   = nullptr;
    ggml_tensor * beta    = nullptr;
    ggml_tensor * alpha   = nullptr;
    if (cat) {
        w_cat = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, 2*n_v);
        build_cat_split(ctx, w_cat, x, n_v, &beta, &alpha);
    } else {
        w_beta  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n_v);
        w_alpha = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n_v);
        beta  = ggml_mul_mat(ctx, w_beta,  x);
        alpha = ggml_mul_mat(ctx, w_alpha, x);
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, beta);
    ggml_build_forward_expand(graph, alpha);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buf != nullptr, "buffer allocation");
    ggml_backend_tensor_set(x, input.data(), 0, input.size()*sizeof(float));
    if (cat) {
        ggml_backend_tensor_set(w_cat, q_beta.data(),  0,             q_beta.size());
        ggml_backend_tensor_set(w_cat, q_alpha.data(), q_beta.size(), q_alpha.size());
    } else {
        ggml_backend_tensor_set(w_beta,  q_beta.data(),  0, q_beta.size());
        ggml_backend_tensor_set(w_alpha, q_alpha.data(), 0, q_alpha.size());
    }
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "graph compute");

    split_result r;
    r.beta.resize(n_v*n_tokens);
    r.alpha.resize(n_v*n_tokens);
    ggml_backend_tensor_get(beta,  r.beta.data(),  0, r.beta.size()*sizeof(float));
    ggml_backend_tensor_get(alpha, r.alpha.data(), 0, r.alpha.size()*sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return r;
}

static bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
}

int main() {
    ggml_backend_load_all();

    // Qwen3.8-27B GDN shapes: n_embd 5120, 48 value heads
    const int64_t k   = 5120;
    const int64_t n_v = 48;

    std::mt19937 rng(154);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> f_beta(k*n_v), f_alpha(k*n_v);
    for (auto & v : f_beta)  { v = 0.02f*dist(rng); }
    for (auto & v : f_alpha) { v = 0.02f*dist(rng); }
    std::vector<uint8_t> q_beta(ggml_row_size(GGML_TYPE_Q4_K, k)*n_v), q_alpha(q_beta.size());
    ggml_quantize_chunk(GGML_TYPE_Q4_K, f_beta.data(),  q_beta.data(),  0, n_v, k, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q4_K, f_alpha.data(), q_alpha.data(), 0, n_v, k, nullptr);

    int n_fail = 0;
    int n_pass = 0;
    for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(di);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            continue;
        }
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            continue;
        }
        const std::string reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
        const bool judged = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU || reg == "CUDA";
        for (int64_t n_tokens : {1, 2, 3, 4, 5, 8, 9, 16, 32, 64, 127, 128, 256, 512, 1024}) {
            std::vector<float> input(k*n_tokens);
            for (auto & v : input) { v = dist(rng); }

            const split_result ref = run(backend, false, q_beta, q_alpha, input, k, n_v, n_tokens);
            const split_result got = run(backend, true,  q_beta, q_alpha, input, k, n_v, n_tokens);
            const bool ok = same_bits(ref.beta, got.beta) && same_bits(ref.alpha, got.alpha);

            // planted bug: swapped halves must be detected
            const split_result bad = run(backend, true, q_alpha, q_beta, input, k, n_v, n_tokens);
            const bool detected = !same_bits(ref.beta, bad.beta) && !same_bits(ref.alpha, bad.alpha);

            printf("%-12s n_tokens=%5lld bitwise=%s planted_bug_detected=%s%s\n", ggml_backend_dev_name(dev),
                   (long long) n_tokens, ok ? "yes" : "NO", detected ? "yes" : "NO", judged ? "" : " (not judged)");
            if (!judged) {
                continue;
            }
            if (ok && detected) {
                n_pass++;
            } else {
                n_fail++;
            }
        }
        ggml_backend_free(backend);
    }

    printf("%d passed, %d failed\n", n_pass, n_fail);
    return n_fail == 0 && n_pass > 0 ? 0 : 1;
}
