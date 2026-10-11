#pragma once

#include <algorithm>
#include <cstdint>

// Per-step prompt token budget for the server's continuous batching.
//
// Decode tokens are placed in the batch first. Prompt tokens then fill what is
// left, oldest request first. While any slot is decoding, prompt tokens per step
// are capped so inter-token latency stays bounded. A slot is not started on a
// chunk smaller than `min_chunk` unless its whole remaining prompt fits, because
// per-sequence ubatch depth below the chunked recurrent-kernel threshold falls
// back to the sequential path.
struct server_prefill_budget {
    int32_t total;     // prompt tokens allowed this step
    int32_t min_chunk; // smallest chunk worth starting
    int32_t used = 0;  // prompt tokens placed so far

    // n_batch: logical batch size; n_decode: tokens already in the batch;
    // decode_cap: prompt cap while decoding (<= 0 means no cap)
    static server_prefill_budget make(int32_t n_batch, int32_t n_decode, int32_t decode_cap, int32_t min_chunk) {
        int32_t total = std::max<int32_t>(0, n_batch - n_decode);
        if (n_decode > 0 && decode_cap > 0) {
            total = std::min(total, decode_cap);
        }
        return { total, std::max<int32_t>(1, min_chunk) };
    }

    // tokens this slot may add now; 0 = skip the slot this step
    int32_t grant(int32_t remaining) const {
        const int32_t avail = total - used;
        if (avail <= 0 || remaining <= 0) {
            return 0;
        }
        if (remaining <= avail) {
            return remaining;
        }
        // the first prompt chunk of a step always makes progress
        if (avail < min_chunk && used > 0) {
            return 0;
        }
        return avail;
    }

    void consume(int32_t n) { used += n; }

    // true = leave this slot for the next step. A slot with nothing left to
    // prefill (e.g. an empty prompt on a vocab without BOS) is never deferred,
    // so the caller still reaches its release/finish path.
    bool defer(bool can_split, int32_t remaining) const {
        return can_split && remaining > 0 && grant(remaining) == 0;
    }
};
