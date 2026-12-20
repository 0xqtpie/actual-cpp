// The speed class of the toks build: a target toks has asm kernels for must bind them when a vocab loads.
//
// toks builds either its asm kernels (neon on arm64, avx2 on x86-64) or a portable C-only configuration that returns
// the same ids at about half the speed. Which one a build gets is decided by the toolchain at configure time
// (cmake/toks.cmake), so a compiler or image change could drop a platform to the portable build without any id
// changing. This test loads a vocab toks serves and reads the tier from the load log:
//   Linux, macOS (arm64, x86-64) and Windows x86-64: the asm tier, or the test fails
//   anything else (Windows arm64, other isas):       scalar is all toks has; reported
// On x86-64 a cpu without the avx2 tier's features can only bind scalar: reported, not failed.
//
// usage: test-tokenizer-toks-tier <vocab.gguf> [--portable-asked]
//   --portable-asked  the build was configured with -DTOKS_PORTABLE=ON: scalar is the expected tier

#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64)
#include <intrin.h>
#elif defined(__x86_64__)
#include <cpuid.h>
#endif

static std::string g_backend;

static void log_capture(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    const char * key = "tokenizer backend = ";
    const char * p = strstr(text, key);
    if (p && g_backend.empty()) {
        g_backend = p + strlen(key);
        while (!g_backend.empty() && (g_backend.back() == '\n' || g_backend.back() == '\r')) {
            g_backend.pop_back();
        }
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

#if defined(__x86_64__) || defined(_M_X64)
static void cpuid(unsigned leaf, unsigned sub, unsigned r[4]) {
#if defined(_MSC_VER) && !defined(__clang__)
    int v[4];
    __cpuidex(v, (int) leaf, (int) sub);
    for (int i = 0; i < 4; i++) {
        r[i] = (unsigned) v[i];
    }
#else
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}

// what toks's avx2 tier needs: avx2, bmi1, bmi2, lzcnt, popcnt, sse4.2, and an OS that saves ymm state
static bool cpu_has_avx2_tier() {
    unsigned r[4];
    cpuid(0, 0, r);
    const unsigned max_leaf = r[0];
    if (max_leaf < 7) {
        return false;
    }
    cpuid(1, 0, r);
    const bool popcnt = r[2] & (1u << 23), sse42 = r[2] & (1u << 20), osxsave = r[2] & (1u << 27), avx = r[2] & (1u << 28);
    if (!popcnt || !sse42 || !osxsave || !avx) {
        return false;
    }
#if defined(_MSC_VER) && !defined(__clang__)
    const unsigned long long xcr0 = _xgetbv(0);
#else
    unsigned lo, hi;
    __asm__(".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0));   // xgetbv
    const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
    if ((xcr0 & 6) != 6) {
        return false;
    }
    cpuid(7, 0, r);
    const bool avx2 = r[1] & (1u << 5), bmi1 = r[1] & (1u << 3), bmi2 = r[1] & (1u << 8);
    cpuid(0x80000001u, 0, r);
    const bool lzcnt = r[2] & (1u << 5);
    return avx2 && bmi1 && bmi2 && lzcnt;
}
#endif

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <vocab.gguf> [--portable-asked]\n", argv[0]);
        return 2;
    }
    const bool portable_asked = argc > 2 && strcmp(argv[2], "--portable-asked") == 0;

    llama_log_set(log_capture, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 2;
    }
    llama_model_free(model);
    llama_backend_free();

    // the tier this target must bind; empty: toks has no asm kernels for it
    const char * want   = "";
    const char * target = "a target toks has no asm kernels for";
#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__linux__) || defined(__APPLE__))
    want   = "neon";
    target = "arm64";
#elif (defined(__x86_64__) || defined(_M_X64)) && (defined(__linux__) || defined(__APPLE__) || defined(_WIN32))
    target = "x86-64";
    if (cpu_has_avx2_tier()) {
        want = "avx2";
    } else {
        target = "x86-64 without the avx2 tier's cpu features";
    }
#endif

    printf("tokenizer backend = %s\n", g_backend.c_str());
    printf("target: %s; tier that must be bound: %s\n", target, *want ? want : "none (scalar is all there is)");

    if (g_backend.rfind("toks ", 0) != 0) {
        fprintf(stderr, "FAIL: %s was not served by toks, so no tier was bound\n", argv[1]);
        return 1;
    }
    const bool scalar = g_backend.find("(scalar") != std::string::npos;
    const bool avx512 = g_backend.find("(avx512 kernels") != std::string::npos;   // above avx2: also an asm tier
    const bool bound  = *want && (g_backend.find(std::string("(") + want + " kernels") != std::string::npos || (avx512 && strcmp(want, "avx2") == 0));

    if (getenv("TOKS_TIER")) {
        printf("SKIP: TOKS_TIER is set in the environment, the tier is the caller's choice\n");
        return 0;
    }
    if (portable_asked) {
        if (!scalar) {
            fprintf(stderr, "FAIL: the build was configured with TOKS_PORTABLE=ON and did not bind the scalar tier\n");
            return 1;
        }
        printf("OK: portable build asked for at configure time (TOKS_PORTABLE=ON), scalar tier\n");
        return 0;
    }
    if (!*want) {
        if (!scalar) {
            fprintf(stderr, "FAIL: expected the scalar tier on this target\n");
            return 1;
        }
        printf("OK: scalar tier, the only one toks has here\n");
        return 0;
    }
    if (!bound) {
        fprintf(stderr, "FAIL: this target has toks asm kernels (%s) and the load bound another tier: the build compiled\n"
                        "      toks without them, or the dispatch did not pick them. See the 'toks:' lines of the cmake\n"
                        "      configure log (cmake/toks.cmake); with MSVC the kernels need clang-cl.\n", want);
        return 1;
    }
    printf("OK: %s kernels bound\n", want);
    return 0;
}
