// common_rs_window_for_ngram: the ngram-simple rollback widening must fit the effective ubatch and never shrink a
// drafter's own window.
#include "common.h"

#include <cstdio>
#include <cstdlib>

static int failures = 0;

static void expect(const char * name, uint32_t got, uint32_t want) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: got %u want %u\n", name, got, want);
        failures++;
    } else {
        std::printf("ok   %s: %u\n", name, got);
    }
}

int main() {
    common_params p;
    p.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
    p.speculative.ngram_simple.size_m = 48;
    p.n_batch  = 2048;
    p.n_ubatch = 512;

    expect("widened to size_m", common_rs_window_for_ngram(p, 7), 48);
    expect("disabled window stays disabled", common_rs_window_for_ngram(p, 0), 0);

    p.n_ubatch = 32;
    expect("capped by ubatch - 2", common_rs_window_for_ngram(p, 7), 30);

    p.n_ubatch = 8;
    expect("never below the drafter window", common_rs_window_for_ngram(p, 7), 7);

    p.n_batch  = 16;
    p.n_ubatch = 512;
    expect("uses the effective ubatch (min of batch and ubatch)", common_rs_window_for_ngram(p, 7), 14);

    p.n_batch  = 2048;
    p.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
    expect("no ngram-simple, no widening", common_rs_window_for_ngram(p, 7), 7);

    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
