// Launch geometry of the CUDA tensor-core flash attention kernel on DGX Spark (GGML_CUDA_FA_ALIGN_BLOCKS).
//
// A Stream-K launch whose blocks would start inside output tiles at 8 or more distinct K/V offsets switches to
// upstream's whole-tile launch: one block per output tile and no fixup. Each case runs the same graph with
// GGML_CUDA_FA_ALIGN_BLOCKS=0 (the Stream-K block count as before) and evaluates it three times with the variable unset.
// The path counter proves which launch ran:
//   - a row count the rule takes moves the counter once per evaluation on DGX Spark and is bit-identical to the same
//     rows of a 1024-row batch, which already uses the whole-tile launch;
//   - a row count the rule declines (few offsets, a block count that is already a multiple of the tiles, a batch that
//     already runs whole tiles) keeps the counter still and is bit-identical to the variable at 0;
//   - on every other device the counter never moves and every case is bit-identical to the variable at 0.
// The expected launches assume the 96 concurrent blocks of the head-size-256 kernel on GB10 (48 SMs, 2 blocks each).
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

static void set_align(const bool on) {
#if defined(_WIN32)
    _putenv_s("GGML_CUDA_FA_ALIGN_BLOCKS", on ? "" : "0");
#else
    if (on) {
        unsetenv("GGML_CUDA_FA_ALIGN_BLOCKS");
    } else {
        setenv("GGML_CUDA_FA_ALIGN_BLOCKS", "0", 1);
    }
#endif
}

struct fa_case {
    int  n_q;     // query rows
    int  n_kv;    // cells
    bool aligned; // the rule takes the launch on DGX Spark
    int  n_peer;  // aligned launches: rows of a batch that runs the same number of blocks per output tile
};

constexpr int D         = 256;
constexpr int N_HEAD    = 32;
constexpr int N_HEAD_KV = 4;
constexpr int N_Q_MAX   = 1024;

// Qwen3.8 attention geometry. The first n_q rows of every tensor hold the same values whatever n_rows is, so a batch
// of n_q rows can be compared with the first n_q rows of a longer batch.
struct fa_graph {
    ggml_context *        ctx;
    ggml_backend_buffer_t buffer;
    ggml_cgraph *         gf;
    ggml_tensor *         out;
    int                   n_rows;

    fa_graph(ggml_backend_t backend, const fa_case & c, const int n_rows, const uint32_t seed) : n_rows(n_rows) {
        ctx = ggml_init({ 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_rows, N_HEAD);
        ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, c.n_kv, N_HEAD_KV);
        ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, c.n_kv, N_HEAD_KV);
        ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.n_kv, n_rows);
        gf  = ggml_new_graph(ctx);
        out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/16.0f, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
        ggml_build_forward_expand(gf, out);
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buffer);

        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> qd(ggml_nelements(q));
        for (int h = 0; h < N_HEAD; ++h) {
            for (int i = 0; i < n_rows; ++i) {
                std::mt19937 rng(seed + 7919u*uint32_t(h) + 104729u*uint32_t(i));
                for (int d = 0; d < D; ++d) {
                    qd[(size_t(h)*n_rows + i)*D + d] = nd(rng);
                }
            }
        }
        std::mt19937 rng(seed);
        std::vector<ggml_fp16_t> kd(ggml_nelements(k)), vd(ggml_nelements(v));
        for (auto & x : kd) { x = ggml_fp32_to_fp16(nd(rng)); }
        for (auto & x : vd) { x = ggml_fp32_to_fp16(nd(rng)); }
        // a follow-up batch on a resident prompt: row i sees the resident cells and the batch rows up to its own
        const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t drop = ggml_fp32_to_fp16(-INFINITY);
        std::vector<ggml_fp16_t> md(size_t(c.n_kv)*n_rows, drop);
        const int n_resident = c.n_kv - N_Q_MAX;
        for (int i = 0; i < n_rows; ++i) {
            std::fill(md.begin() + size_t(i)*c.n_kv, md.begin() + size_t(i)*c.n_kv + n_resident + i + 1, keep);
        }
        ggml_backend_tensor_set(q, qd.data(), 0, ggml_nbytes(q));
        ggml_backend_tensor_set(k, kd.data(), 0, ggml_nbytes(k));
        ggml_backend_tensor_set(v, vd.data(), 0, ggml_nbytes(v));
        ggml_backend_tensor_set(m, md.data(), 0, ggml_nbytes(m));
    }

    ~fa_graph() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }

    // [row][head][D]
    std::vector<float> run(ggml_backend_t backend) {
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        std::vector<float> res(ggml_nelements(out));
        ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
        return res;
    }
};

static size_t count_diff(const std::vector<float> & a, const std::vector<float> & b, const size_t n) {
    size_t n_diff = 0;
    for (size_t j = 0; j < n; ++j) {
        n_diff += std::memcmp(&a[j], &b[j], sizeof(float)) != 0;
    }
    return n_diff;
}

static bool run_case(ggml_backend_t backend, fusion_counter_t counter, const bool build, const fa_case & c, const uint32_t seed) {
    const bool   aligned = build && c.aligned;
    const size_t n_out   = size_t(c.n_q)*N_HEAD*D;
    bool ok = true;

    // the reference graph only ever runs with the variable at 0 and the candidate graphs only with it unset, so a CUDA
    // graph captured for one never replays for the other
    set_align(false);
    fa_graph reference(backend, c, c.n_q, seed);
    int64_t n0 = counter(backend, "fattn_align");
    const std::vector<float> kept = reference.run(backend);
    if (counter(backend, "fattn_align") != n0) {
        fprintf(stderr, "FAIL: the aligned launch ran with GGML_CUDA_FA_ALIGN_BLOCKS=0\n");
        ok = false;
    }
    for (const float x : kept) {
        if (!std::isfinite(x)) {
            fprintf(stderr, "FAIL: non-finite reference output\n");
            ok = false;
            break;
        }
    }

    set_align(true);
    fa_graph candidate(backend, c, c.n_q, seed);
    std::vector<float> first;
    for (int eval = 0; eval < 3; ++eval) {
        n0 = counter(backend, "fattn_align");
        const std::vector<float> actual = candidate.run(backend);
        const int64_t n_aligned = counter(backend, "fattn_align") - n0;
        if (eval == 0) {
            if (n_aligned != (aligned ? 1 : 0)) {
                fprintf(stderr, "FAIL: %lld aligned launches, expected %d\n", (long long) n_aligned, aligned ? 1 : 0);
                ok = false;
            }
            first = actual;
        } else if (count_diff(first, actual, n_out) != 0) {
            fprintf(stderr, "FAIL: evaluation %d differs from the first evaluation\n", eval);
            ok = false;
        }
    }

    if (!aligned) {
        const size_t n_diff = count_diff(kept, first, n_out);
        if (n_diff != 0) {
            fprintf(stderr, "FAIL: a declined launch differs from GGML_CUDA_FA_ALIGN_BLOCKS=0 in %zu of %zu values\n", n_diff, n_out);
            ok = false;
        }
    } else {
        fa_graph peer(backend, c, c.n_peer, seed);
        const std::vector<float> other = peer.run(backend);
        const size_t n_cmp  = size_t(std::min(c.n_q, c.n_peer))*N_HEAD*D;
        const size_t n_diff = count_diff(other, first, n_cmp);
        if (n_diff != 0) {
            fprintf(stderr, "FAIL: %zu of %zu values differ from the same rows of a %d-row batch\n", n_diff, n_cmp, c.n_peer);
            ok = false;
        }
    }
    printf("%s n_q=%d n_kv=%d launch=%s\n", ok ? "PASS" : "FAIL", c.n_q, c.n_kv, aligned ? "aligned" : "kept");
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
    const int64_t build = counter(backend, "fattn_align_build");
    GGML_ASSERT(build >= 0 && counter(backend, "fattn_align") >= 0);
    printf("aligned Stream-K launches on this device: %s\n", build ? "yes" : "no (every case must keep its launch)");

    // output tiles = ceil(n_q / 8) * 4; Stream-K offsets = 96 / gcd(96, tiles); the route runs one block per tile
    const fa_case cases[] = {
        {  513, 4096, true,  1024 }, // 260 tiles, 24 offsets
        {  385, 4096, false,    0 }, // 68% tile efficiency: upstream keeps Stream-K
        {  257, 8192, false,    0 }, // 68% tile efficiency: upstream keeps Stream-K
        { 1000, 4096, true,  1024 }, // 500 tiles, 24 offsets
        {  136, 2048, false,    0 }, // 71% tile efficiency: upstream keeps Stream-K
        {   72, 2048, false,    0 }, // 38% tile efficiency: upstream keeps Stream-K
        {   40, 2048, false,    0 }, // 21% tile efficiency: upstream keeps Stream-K
        {  512, 4096, false,    0 }, // 256 tiles, 3 offsets
        {  528, 4096, false,    0 }, // 264 tiles, 4 offsets
        {  160, 2048, false,    0 }, // 80 tiles, 6 offsets
        {   64, 2048, false,    0 }, // 32 tiles: 96 blocks is already a multiple
        { 1024, 4096, false,    0 }, // already one block per tile
        {    8, 2048, false,    0 }, // 4 tiles
        {    1, 2048, false,    0 }, // decode
    };
    bool ok = true;
    uint32_t seed = 11;
    for (const fa_case & c : cases) {
        ok = run_case(backend, counter, build != 0, c, seed++) && ok;
    }
    set_align(true);
    ggml_backend_free(backend);
    printf("%s\n", ok ? "PASS: flash attention launch alignment" : "FAIL");
    return ok ? 0 : 1;
}
