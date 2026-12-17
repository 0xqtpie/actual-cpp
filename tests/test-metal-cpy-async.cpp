// Async tensor copies and event waits on Metal must survive a long-running graph ahead of them on the device queue.
// A command buffer that waits for a shared event is failed by the driver with a GPU timeout once it has been blocked
// for about 5 s, and the backend that committed it stays in its error state. The async copy used to commit such a
// buffer for the destination, behind whatever the source still had in flight (actual-server with the MTP drafter: the
// target context copies its hidden rows to a device buffer behind every batch), and ggml_backend_event_wait commits
// one for an event recorded behind in-flight work (the target waiting for the draft context's read of those rows).
//
//   case 1: copy within one backend (the actual-server flow)
//   case 2: copy between two backends of the device
//   case 3: one backend records an event behind its long graph, a second backend waits for it
//
// usage: test-metal-cpy-async [case]   (no argument: all cases)

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static const int N = 2048;

struct graph {
    ggml_context * ctx   = nullptr;
    ggml_cgraph  * gf    = nullptr;
    ggml_tensor  * out   = nullptr;
    ggml_gallocr_t alloc = nullptr;
};

// out = w * (w * (... * x)), n_rep products; w = 1/N everywhere and x = 1, so every product is exactly 1
static graph build_chain(ggml_backend_t backend, ggml_tensor * w, ggml_tensor * x, int n_rep) {
    graph g;
    ggml_init_params ip = { (size_t) (n_rep + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(n_rep + 8, false), nullptr, true };
    g.ctx = ggml_init(ip);
    g.gf  = ggml_new_graph_custom(g.ctx, n_rep + 8, false);
    ggml_tensor * y = x;
    for (int i = 0; i < n_rep; i++) {
        y = ggml_mul_mat(g.ctx, w, y);
    }
    g.out = y;
    ggml_build_forward_expand(g.gf, g.out);
    g.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(g.alloc, g.gf));
    return g;
}

// out = a + a
static graph build_sum(ggml_backend_t backend, ggml_tensor * a) {
    graph g;
    ggml_init_params ip = { 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    g.ctx = ggml_init(ip);
    g.out = ggml_add(g.ctx, a, a);
    g.gf  = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(g.gf, g.out);
    g.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(g.alloc, g.gf));
    return g;
}

static void free_graph(graph & g) {
    ggml_gallocr_free(g.alloc);
    ggml_free(g.ctx);
}

static void fill(ggml_tensor * t, float v) {
    std::vector<float> data((size_t) N*N, v);
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

// ms of GPU time per product of the chain on this device
static double calibrate(ggml_backend_dev_t dev) {
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(backend != nullptr);

    ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, N);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, N);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    fill(w, 1.0f/N);
    fill(x, 1.0f);

    const int n_cal = 64;
    graph c = build_chain(backend, w, x, n_cal);
    GGML_ASSERT(ggml_backend_graph_compute(backend, c.gf) == GGML_STATUS_SUCCESS);   // pipelines compiled
    const int64_t t0 = ggml_time_us();
    GGML_ASSERT(ggml_backend_graph_compute(backend, c.gf) == GGML_STATUS_SUCCESS);
    const double ms_per_rep = (ggml_time_us() - t0)/1e3/n_cal;

    free_graph(c);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);

    return ms_per_rep;
}

static bool run_case(int id, ggml_backend_dev_t dev, int n_rep) {
    ggml_backend_t src = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t dst = id == 1 ? src : ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(src != nullptr && dst != nullptr);

    ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_src = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(ctx_src, GGML_TYPE_F32, N, N);
    ggml_tensor * x = ggml_new_tensor_2d(ctx_src, GGML_TYPE_F32, N, N);
    ggml_backend_buffer_t buf_src = ggml_backend_alloc_ctx_tensors(ctx_src, src);

    ggml_context * ctx_dst = ggml_init(ip);
    ggml_tensor * t = ggml_new_tensor_2d(ctx_dst, GGML_TYPE_F32, N, N);
    ggml_backend_buffer_t buf_dst = ggml_backend_alloc_ctx_tensors(ctx_dst, dst);

    fill(w, 1.0f/N);
    fill(x, 1.0f);
    fill(t, id == 3 ? 1.0f : -3.0f);

    graph c = build_chain(src, w, x, n_rep);

    // the destination sums the copied tensor (case 3: its own tensor, after the wait)
    graph z = build_sum(dst, t);

    ggml_backend_event_t ev = id == 3 ? ggml_backend_event_new(dev) : nullptr;
    GGML_ASSERT(id != 3 || ev != nullptr);

    const int64_t t0 = ggml_time_us();
    GGML_ASSERT(ggml_backend_graph_compute_async(src, c.gf) == GGML_STATUS_SUCCESS);
    if (id == 3) {
        ggml_backend_event_record(ev, src);
        ggml_backend_event_wait(dst, ev);
    } else {
        ggml_backend_tensor_copy_async(src, dst, c.out, t);
    }
    const ggml_status st_async = ggml_backend_graph_compute_async(dst, z.gf);
    ggml_backend_synchronize(dst);
    const double t_long = (ggml_time_us() - t0)/1e6;

    // a backend left in its error state refuses every later graph
    const ggml_status st_after = ggml_backend_graph_compute(dst, z.gf);

    std::vector<float> out((size_t) N*N);
    ggml_backend_tensor_get(z.out, out.data(), 0, ggml_nbytes(z.out));
    size_t n_bad = 0;
    for (float v : out) {
        n_bad += v != 2.0f;
    }

    const bool ok = st_async == GGML_STATUS_SUCCESS && st_after == GGML_STATUS_SUCCESS && n_bad == 0;

    printf("case %d: behind %.2f s of work: compute %d, compute after %d, %zu of %zu values wrong: %s\n",
            id, t_long, (int) st_async, (int) st_after, n_bad, out.size(), ok ? "OK" : "FAIL");
    if (t_long < 5.5) {
        printf("case %d: warning: the queued work lasted under 5.5 s, so the driver limit of about 5 s may not have been reached\n", id);
    }

    if (ev != nullptr) {
        ggml_backend_event_free(ev);
    }
    free_graph(z);
    free_graph(c);
    ggml_backend_buffer_free(buf_dst);
    ggml_backend_buffer_free(buf_src);
    ggml_free(ctx_dst);
    ggml_free(ctx_src);
    if (dst != src) {
        ggml_backend_free(dst);
    }
    ggml_backend_free(src);

    return ok;
}

int main(int argc, char ** argv) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("MTL0");
    if (dev == nullptr) {
        printf("no Metal device, skipping\n");
        return 0;
    }

    const int only = argc > 1 ? atoi(argv[1]) : 0;

    // size the long graph from a timed short one: about 7 s of GPU work on this device
    const double ms_per_rep = calibrate(dev);
    const int n_rep = (int) fmin(60000.0, fmax(64.0, ceil(7000.0/ms_per_rep)));
    printf("%.3f ms per product, long graph: %d products\n", ms_per_rep, n_rep);

    bool ok = true;
    for (int id = 1; id <= 3; id++) {
        if (only == 0 || only == id) {
            ok = run_case(id, dev, n_rep) && ok;
        }
    }

    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
