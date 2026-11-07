// Host-only route test for the int8 prefill GEMMs' mbarrier-ring gate (ggml-cuda/gemm-ring-gate.h): hard-coded
// per-arch thresholds, and the GB10 predicate equal to the one before sm_120 was admitted (cc == 1210 && M >= 1024 for
// the Q8_0 SoA GEMM, M >= 512 for the int8 Q4_K GEMM) for every cc other than sm_120 and every padded slice size.
// Needs no GPU, so it runs in every CI job.
#include "gemm-ring-gate.h"

#include <cstdio>
#include <initializer_list>

static int failures = 0;

static void expect(bool ok, const char * what, int cc, int m) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s (cc %d, M %d)\n", what, cc, m);
        failures++;
    }
}

static bool soa_ring(int cc, int m) { return m >= ggml_cuda_soa_ring_min_m(cc); }
static bool q4k_ring(int cc, int m) { return m >= ggml_cuda_q4k_ring_min_m(cc); }

int main() {
    // the ring needs an sm_90+ image for the device; an older newest image (sm_80..sm_89 PTX on sm_120 / GB10) keeps
    // the CTA-barrier loop instead of launching the ring's NO_DEVICE_CODE stub
    for (int arch : { 0, 750, 800, 860, 870, 890 }) {
        expect(!ggml_cuda_ring_compiled(arch), "no ring without an sm_90+ image", arch, 0);
    }
    for (int arch : { 900, 1000, 1200, 1210 }) {
        expect(ggml_cuda_ring_compiled(arch), "an sm_90+ image has the ring", arch, 0);
    }
    for (const char * v : { "0", "off", "OFF", "False", "false" }) {
        expect(ggml_cuda_gemm_ring_env_off(v), "GGML_CUDA_GEMM_RING off value", 0, 0);
    }
    for (const char * v : { (const char *) nullptr, "", "1", "on", "true", "yes", "00", "offf", "falsey" }) {
        expect(!ggml_cuda_gemm_ring_env_off(v), "GGML_CUDA_GEMM_RING value that keeps the default", 0, 0);
    }

    // GB10
    expect(!soa_ring(1210, 896), "GB10 SoA 896 keeps the barrier loop", 1210, 896);
    expect(!soa_ring(1210, 1023), "GB10 SoA 1023", 1210, 1023);
    expect(soa_ring(1210, 1024), "GB10 SoA 1024 takes the ring", 1210, 1024);
    expect(soa_ring(1210, 2048), "GB10 SoA 2048 takes the ring", 1210, 2048);
    expect(!q4k_ring(1210, 384), "GB10 Q4_K 384 keeps the barrier loop", 1210, 384);
    expect(!q4k_ring(1210, 511), "GB10 Q4_K 511", 1210, 511);
    expect(q4k_ring(1210, 512), "GB10 Q4_K 512 takes the ring", 1210, 512);
    expect(q4k_ring(1210, 2048), "GB10 Q4_K 2048 takes the ring", 1210, 2048);

    // sm_120: SoA ring from 256 tokens, no int8 Q4_K ring (the GEMM does not run there)
    expect(!soa_ring(1200, 128), "sm_120 SoA 128-token tail keeps the barrier loop", 1200, 128);
    expect(!soa_ring(1200, 255), "sm_120 SoA 255", 1200, 255);
    expect(soa_ring(1200, 256), "sm_120 SoA 256 takes the ring", 1200, 256);
    expect(soa_ring(1200, 2048), "sm_120 SoA 2048 takes the ring", 1200, 2048);
    for (int m = 0; m <= 8192; m++) {
        expect(!q4k_ring(1200, m), "sm_120 Q4_K never rings", 1200, m);
    }

    // every other cc: the gate is exactly the GB10-only predicate it replaced
    const int ccs[] = { 0, 500, 610, 700, 750, 800, 860, 870, 890, 900, 1000, 1030, 1100, 1201, 1209, 1211, 1220, 1300 };
    for (int cc : ccs) {
        for (int m = 0; m <= 8192; m++) {
            const bool old_soa = cc == 1210 && m >= 1024;
            const bool old_q4k = cc == 1210 && m >= 512;
            expect(soa_ring(cc, m) == old_soa, "SoA gate differs from the GB10-only gate", cc, m);
            expect(q4k_ring(cc, m) == old_q4k, "Q4_K gate differs from the GB10-only gate", cc, m);
        }
    }
    for (int m = 0; m <= 8192; m++) {
        expect(soa_ring(1210, m) == (m >= 1024), "GB10 SoA gate differs from the GB10-only gate", 1210, m);
        expect(q4k_ring(1210, m) == (m >= 512), "GB10 Q4_K gate differs from the GB10-only gate", 1210, m);
    }

    if (failures != 0) {
        fprintf(stderr, "%d failures\n", failures);
        return 1;
    }
    printf("gemm ring gate: OK\n");
    return 0;
}
