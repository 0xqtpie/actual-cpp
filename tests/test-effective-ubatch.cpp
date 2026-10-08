// Unit test for common_effective_n_ubatch: the pre-context
// recurrent-rollback window check must compare against the ubatch llama_context will
// actually use, i.e. min(n_batch, n_ubatch == 0 ? n_batch : n_ubatch) - mirroring the
// ctor clamp in src/llama-context.cpp. The raw value lets
// `--batch 64 --ubatch 512 --spec-draft-n-max 127` pass the check and then fail every
// hybrid-target decode in split_equal.
#include "common.h"

#include <cstdio>

static int n_fail = 0;

static void check(uint32_t n_batch, uint32_t n_ubatch, uint32_t expected) {
    const uint32_t got = common_effective_n_ubatch(n_batch, n_ubatch);
    const bool ok = got == expected;
    printf("common_effective_n_ubatch(%u, %u) = %u (expected %u) | %s\n",
            n_batch, n_ubatch, got, expected, ok ? "\033[1;32mOK\033[0m" : "\033[1;31mFAIL\033[0m");
    if (!ok) {
        n_fail++;
    }
}

int main(void) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    // the review's failing config: raw ubatch 512 passes a raw check, effective 64 must not
    check( 64, 512,  64);
    // ubatch smaller than batch clamps down to ubatch
    check(512,  64,  64);
    // no clamp when ubatch already fits
    check(512, 512, 512);
    check(2048, 512, 512);
    // n_ubatch == 0 defaults to n_batch (mirrors the ctor's 0 handling)
    check( 64,   0,  64);
    check(512,   0, 512);
    // degenerate zero batch
    check(  0,  64,   0);
    check(  0,   0,   0);

    if (n_fail > 0) {
        fprintf(stderr, "effective ubatch test: %d failure(s)\n", n_fail);
        return 1;
    }
    printf("effective ubatch test: all checks passed\n");
    return 0;
}
