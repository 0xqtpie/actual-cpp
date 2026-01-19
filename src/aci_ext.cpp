/**
 * ACI Extension API Implementation - Post-sampler logprobs capture
 *
 * See aci_ext.h for API documentation.
 */

#include "aci_ext.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

// Conservative upper bound for token bytes (most tokens are <10 bytes,
// but some tokenizers can have longer byte fallback sequences)
static constexpr int32_t ACI_MAX_TOKEN_BYTES = 256;

static inline float aci_logprob_from_p(float p) {
    if (!(p > 0.0f) || !std::isfinite(p)) {
        return -std::numeric_limits<float>::infinity();
    }
    return std::log(p);
}

uint32_t aci_logprobs_bytes_upper_bound(const struct llama_model * model, int32_t top_n) {
    if (!model) {
        return 0;
    }
    top_n = std::clamp(top_n, 0, static_cast<int32_t>(ACI_LOGPROBS_MAX));
    // selected + up to top_n entries (selected may be reused if INCLUDE_SELECTED_IN_TOP)
    const uint32_t n_items = 1u + static_cast<uint32_t>(top_n);
    return static_cast<uint32_t>(ACI_MAX_TOKEN_BYTES) * n_items;
}

int32_t aci_sampler_sample_with_logprobs(
    struct llama_sampler * smpl,
    struct llama_context * ctx,
    int32_t idx,
    int32_t top_n,
    int32_t flags,
    aci_logprobs_result * out,
    uint8_t * bytes_buf,
    uint32_t bytes_buf_cap,
    uint32_t * bytes_buf_used
) {
    if (bytes_buf_used) {
        *bytes_buf_used = 0;
    }

    if (!smpl || !ctx) {
        return -1;
    }

    // Fast path: no logprobs requested => identical behavior & overhead to upstream
    if (out == nullptr) {
        return static_cast<int32_t>(llama_sampler_sample(smpl, ctx, idx));
    }

    top_n = std::clamp(top_n, 0, static_cast<int32_t>(ACI_LOGPROBS_MAX));

    const bool want_bytes = (flags & ACI_LOGPROBS_F_INCLUDE_BYTES) != 0;
    const bool special = (flags & ACI_LOGPROBS_F_SPECIAL_TOKENS) != 0;
    const bool include_selected_in_top = (flags & ACI_LOGPROBS_F_INCLUDE_SELECTED_IN_TOP) != 0;

    const llama_model * model = llama_get_model(ctx);
    if (!model) {
        return -2;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0) {
        return -3;
    }

    float * logits = llama_get_logits_ith(ctx, idx);
    if (!logits) {
        return -4;
    }

    // Pre-check bytes capacity using safe upper bound
    if (want_bytes) {
        if (!bytes_buf) {
            return -5;
        }
        const uint32_t need = aci_logprobs_bytes_upper_bound(model, top_n);
        if (bytes_buf_cap < need) {
            return -6;
        }
    }

    // Avoid per-token heap churn: reuse a thread_local candidates buffer
    static thread_local std::vector<llama_token_data> candidates;
    candidates.resize(static_cast<size_t>(n_vocab));

    for (int32_t i = 0; i < n_vocab; i++) {
        candidates[static_cast<size_t>(i)] = llama_token_data{
            static_cast<llama_token>(i),
            logits[i],
            0.0f
        };
    }

    llama_token_data_array cur_p;
    cur_p.data = candidates.data();
    cur_p.size = static_cast<size_t>(n_vocab);
    cur_p.selected = -1;
    cur_p.sorted = false;

    llama_sampler_apply(smpl, &cur_p);

    if (cur_p.selected < 0 || static_cast<size_t>(cur_p.selected) >= cur_p.size) {
        return -7;
    }

    const llama_token_data & sel = cur_p.data[cur_p.selected];
    const llama_token selected_tok = sel.id;

    // Detect whether sampler chain actually produced probabilities in `p`.
    // (Some deterministic samplers may only set `selected`.)
    bool has_any_prob = false;
    for (size_t i = 0; i < cur_p.size; i++) {
        const float p = cur_p.data[i].p;
        if (p > 0.0f && std::isfinite(p)) {
            has_any_prob = true;
            break;
        }
    }

    uint32_t used = 0;

    // Helper to write bytes for a token into bytes_buf
    auto write_bytes = [&](llama_token tok, aci_logprob_item & item) -> bool {
        item.bytes_off = 0;
        item.bytes_len = 0;
        if (!want_bytes) {
            return true;
        }

        if (used + static_cast<uint32_t>(ACI_MAX_TOKEN_BYTES) > bytes_buf_cap) {
            return false;
        }
        char * dst = reinterpret_cast<char *>(bytes_buf + used);
        const int32_t n = llama_token_to_piece(vocab, tok, dst, ACI_MAX_TOKEN_BYTES, 0, special);
        if (n < 0) {
            // Token piece is larger than ACI_MAX_TOKEN_BYTES - shouldn't happen
            return false;
        }
        if (static_cast<uint32_t>(n) > bytes_buf_cap - used) {
            return false;
        }

        item.bytes_off = used;
        item.bytes_len = static_cast<uint32_t>(n);
        used += static_cast<uint32_t>(n);
        return true;
    };

    // Fill selected
    out->selected.token = selected_tok;
    out->selected.logprob = has_any_prob ? aci_logprob_from_p(sel.p) : 0.0f; // one-hot fallback
    if (!write_bytes(selected_tok, out->selected)) {
        return -8;
    }

    // Build top-N
    out->n_top = 0;
    if (top_n == 0) {
        if (bytes_buf_used) {
            *bytes_buf_used = used;
        }
        llama_sampler_accept(smpl, selected_tok);
        return static_cast<int32_t>(selected_tok);
    }

    // One-hot fallback: only selected has prob 1
    if (!has_any_prob) {
        if (include_selected_in_top) {
            out->top[0] = out->selected; // reuse offsets/len (no duplication)
            out->n_top = 1;
        } else {
            out->n_top = 0;
        }
        if (bytes_buf_used) {
            *bytes_buf_used = used;
        }
        llama_sampler_accept(smpl, selected_tok);
        return static_cast<int32_t>(selected_tok);
    }

    // Keep a min-heap of best candidates by p (size <= want)
    struct Best {
        float p;
        llama_token tok;
    };
    const int32_t want = include_selected_in_top ? std::max(0, top_n - 1) : top_n;

    // Use a small fixed-size array for the heap (max 20 entries)
    Best heap[ACI_LOGPROBS_MAX];
    int32_t heap_sz = 0;

    auto cmp_minheap = [](const Best & a, const Best & b) {
        // min-heap by p: smallest p at heap[0]
        return a.p > b.p;
    };

    for (size_t i = 0; i < cur_p.size; i++) {
        if (static_cast<int64_t>(i) == cur_p.selected) {
            continue; // exclude selected from "others" heap
        }

        const float p = cur_p.data[i].p;
        const llama_token tok = cur_p.data[i].id;

        // Treat NaN/-inf as very small
        const float key = std::isfinite(p) ? p : -1.0f;

        if (want == 0) {
            break;
        }

        if (heap_sz < want) {
            heap[heap_sz++] = Best{key, tok};
            if (heap_sz == want) {
                std::make_heap(heap, heap + heap_sz, cmp_minheap);
            }
        } else if (key > heap[0].p) {
            std::pop_heap(heap, heap + heap_sz, cmp_minheap);
            heap[heap_sz - 1] = Best{key, tok};
            std::push_heap(heap, heap + heap_sz, cmp_minheap);
        }
    }

    // Sort descending by p for output
    std::sort(heap, heap + heap_sz, [](const Best & a, const Best & b) {
        return a.p > b.p;
    });

    uint32_t out_i = 0;
    if (include_selected_in_top) {
        out->top[out_i++] = out->selected; // reuse offsets
    }

    for (int32_t i = 0; i < heap_sz && out_i < static_cast<uint32_t>(top_n); i++) {
        aci_logprob_item & it = out->top[out_i++];
        it.token = heap[i].tok;
        it.logprob = aci_logprob_from_p(heap[i].p);
        if (!write_bytes(it.token, it)) {
            return -9;
        }
    }

    out->n_top = out_i;

    if (bytes_buf_used) {
        *bytes_buf_used = used;
    }

    // Accept exactly once (prevents the double-accept bug by design)
    llama_sampler_accept(smpl, selected_tok);

    return static_cast<int32_t>(selected_tok);
}
