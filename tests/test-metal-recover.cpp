// A Metal command buffer can fail after the graph call that committed it has returned (GPU timeout, device error).
// The next graph reports that failure without computing, and every graph after it must run normally. The test-only
// injection follows the same status path only after the real second command buffer has completed.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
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

int main() {
    setenv("GGML_METAL_TEST_FAIL_CMDBUF", "2", 1);
    ggml_backend_load_all();

    ggml_backend_dev_t dev = find_metal();
    if (!dev) {
        printf("no Metal device, skipping\n");
        return 0;
    }

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(backend);

    constexpr int64_t N = 256;
    ggml_init_params pw = { 4*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(pw);
    ggml_tensor * a = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, N);
    ggml_tensor * b = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, N);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    GGML_ASSERT(buf);

    std::vector<float> av(N), bv(N);
    for (int64_t i = 0; i < N; ++i) {
        av[i] = 0.25f*i;
        bv[i] = 1.0f - 0.5f*i;
    }
    ggml_backend_tensor_set(a, av.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, bv.data(), 0, ggml_nbytes(b));

    ggml_init_params pg = { 4*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_g = ggml_init(pg);
    ggml_cgraph * gf = ggml_new_graph(ctx_g);
    ggml_tensor * out = ggml_add(ctx_g, a, b);
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));

    int n_fail = 0;
    const auto check = [&](const char * name, bool ok) {
        printf("%-64s %s\n", name, ok ? "OK" : "FAIL");
        n_fail += ok ? 0 : 1;
    };

    const ggml_status ref_status = ggml_backend_graph_compute(backend, gf);
    std::vector<float> ref(N);
    ggml_backend_tensor_get(out, ref.data(), 0, ggml_nbytes(out));
    check("the reference graph succeeds", ref_status == GGML_STATUS_SUCCESS);

    const ggml_status injected_status = ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    check("the real second command buffer completes before injection", injected_status == GGML_STATUS_SUCCESS);

    const ggml_status failed_status = ggml_backend_graph_compute(backend, gf);
    printf("the graph after the injected failure returned status %d\n", (int) failed_status);
    check("the next graph reports the failure", failed_status == GGML_STATUS_FAILED);

    const ggml_status recovered_status = ggml_backend_graph_compute(backend, gf);
    std::vector<float> got(N);
    ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
    check("the following graph succeeds", recovered_status == GGML_STATUS_SUCCESS);
    check("the following graph is bitwise equal to the reference",
            recovered_status == GGML_STATUS_SUCCESS && memcmp(ref.data(), got.data(), ggml_nbytes(out)) == 0);

    ggml_backend_synchronize(backend);
    check("another graph succeeds without reporting the failure again",
            ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    ggml_gallocr_free(galloc);
    ggml_free(ctx_g);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_w);
    ggml_backend_free(backend);
    unsetenv("GGML_METAL_TEST_FAIL_CMDBUF");

    printf("%s\n", n_fail == 0 ? "PASS" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
