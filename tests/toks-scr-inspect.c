#include "toks-scr-inspect.h"

#include "core.h"

#include <string.h>

int toks_scr_inspect(const void * scr, toks_scr_counters * out) {
    memset(out, 0, sizeof(*out));
    if (scr == NULL) {
        return 0;
    }
    toks_scratch * h = toks_scr_header((void *)(uintptr_t)scr);
    if (h->magic != TOKS_SCRATCH_MAGIC) {
        return 0;
    }
    out->hits_static = h->hits_static;
    out->hits_cache  = h->hits_cache;
    out->misses      = h->misses;
    out->epoch       = h->epoch;
    out->max_len     = h->max_len;
    out->bytes       = h->bytes;
    uint64_t mb = 0;
    const toks_memo_head * m = (const toks_memo_head *)(const void *)toks_scr_memo(h, &mb);
    out->memo_bytes = mb;
    if (m != NULL) {
        out->memo_pos    = m->pos;
        out->memo_hits   = m->hits;
        out->memo_probes = m->probes;
    }
    return 1;
}
