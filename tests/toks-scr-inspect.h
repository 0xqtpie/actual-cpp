#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct toks_scr_counters {
    uint64_t hits_static;
    uint64_t hits_cache;
    uint64_t misses;
    uint64_t epoch;
    uint64_t max_len;
    uint64_t bytes;
    uint64_t memo_bytes;
    uint64_t memo_pos;
    uint64_t memo_hits;
    uint64_t memo_probes;
} toks_scr_counters;

/* Read running counters from an initialized toks scratch buffer (outside any timer).
 * Returns 1 if scr holds a valid bound scratch header, 0 otherwise. */
int toks_scr_inspect(const void * scr, toks_scr_counters * out);

#ifdef __cplusplus
}
#endif
