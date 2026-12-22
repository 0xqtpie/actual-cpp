#pragma once

#include <algorithm>
#include <cstddef>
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

    // true if a younger prompt may go ahead of an older waiting prompt while
    // leaving enough budget for the older prompt to make progress
    bool can_promote(int32_t head_used, int32_t remaining, int32_t oldest_long_remaining, bool atomic = false) const {
        const int32_t reserve = oldest_long_remaining > 0
            ? (atomic ? oldest_long_remaining : std::min(oldest_long_remaining, min_chunk))
            : 0;
        return head_used + remaining <= total - reserve;
    }
};

// A prompt with at most this many tokens left ends in this step: it is batched right after the sampled
// tokens and before the other prompts.
inline int32_t server_prompt_tail_max(int32_t n_ubatch) {
    return std::min<int32_t>(std::max<int32_t>(n_ubatch / 8, 4), 64);
}

// Remaining prompt tokens to evaluate given total tokens and reusable cached prefix.
// At least one token is evaluated for a non-empty prompt ([TAG_PROMPT_LOGITS]).
inline int32_t server_prompt_remaining(int32_t n_tokens, int32_t n_past) {
    if (n_tokens <= 0) {
        return 0;
    }
    int32_t reused = std::max<int32_t>(0, std::min<int32_t>(n_past, n_tokens));
    if (reused == n_tokens) {
        reused--;
    }
    return n_tokens - reused;
}

inline bool server_prompt_ends_soon(int32_t remaining, int32_t n_ubatch) {
    return remaining > 0 && remaining <= server_prompt_tail_max(n_ubatch);
}

// Tokens of the batch view that starts at `off`. The batch holds the sampled tokens and the prompts that
// end soon in [0, n_head) and the other prompts after them; the first view stops at n_head, so that first
// tokens and sampled tokens are answered without waiting for the long prompts. n_head < 0: no such boundary.
inline int32_t server_batch_view_size(int32_t off, int32_t n_batch, int32_t batch_size, int32_t n_head) {
    int32_t n = std::min(n_batch, batch_size - off);
    if (off < n_head && n_head < batch_size) {
        n = std::min(n, n_head - off);
    }
    return n;
}

// Tokens to keep of `n_accepted` verified tokens (the sampled token and the accepted draft tokens) when
// `n_left` more tokens may be predicted. At least one is kept: the slot stops when it processes it.
inline size_t server_spec_accept_limit(size_t n_accepted, int32_t n_left) {
    return std::min<size_t>(n_accepted, (size_t) std::max<int32_t>(1, n_left));
}

// Longest draft for a slot that may predict `n_remaining` more tokens (<= 0: no limit). The draft is not
// shortened to the tokens left, so that the slots of a step verify the same number of rows and share a ubatch;
// what is accepted beyond the limit is dropped (server_spec_accept_limit). A request that asked for token
// probabilities keeps the shortened draft: probabilities are attached to tokens sampled outside a verify step
// only, and with the shortened draft the last token of a request is sampled in such a step.
// A checkpointed target (`ckpt_target`, seq_rm type FULL) replays a partly rejected draft; a draft that reaches
// past the limit would have its last token cut on every replay and never be accepted, so it is shortened too.
inline int server_spec_draft_limit(int n_draft_max, int32_t n_remaining, bool with_probs, bool ckpt_target) {
    if ((with_probs || ckpt_target) && n_remaining > 0) {
        n_draft_max = std::min<int>(n_draft_max, n_remaining - 1);
    }
    return n_draft_max;
}
