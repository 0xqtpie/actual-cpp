#include "server-prefill-budget.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int failures = 0;

#define CHECK_EQ(a, b) do { \
    const long long va = (a), vb = (b); \
    if (va != vb) { std::fprintf(stderr, "%s:%d: %s = %lld, expected %lld\n", __FILE__, __LINE__, #a, va, vb); failures++; } \
} while (0)

// allocate one step for prompts with the given remaining lengths, oldest first
static std::vector<int> step(server_prefill_budget b, const std::vector<int> & remaining) {
    std::vector<int> out;
    for (int r : remaining) {
        const int g = b.grant(r);
        out.push_back(g);
        b.consume(g);
    }
    return out;
}

int main() {
    // no decodes: the oldest prompt takes the whole batch
    {
        auto b = server_prefill_budget::make(2048, 0, 512, 128);
        CHECK_EQ(b.total, 2048);
        auto g = step(b, {16000, 16000, 16000});
        CHECK_EQ(g[0], 2048); CHECK_EQ(g[1], 0); CHECK_EQ(g[2], 0);
    }
    // short prompts pack together before a long one
    {
        auto b = server_prefill_budget::make(2048, 0, 512, 128);
        auto g = step(b, {300, 500, 16000});
        CHECK_EQ(g[0], 300); CHECK_EQ(g[1], 500); CHECK_EQ(g[2], 1248);
    }
    // decodes active: prompt tokens capped, decode tokens counted first
    {
        auto b = server_prefill_budget::make(2048, 8, 512, 128);
        CHECK_EQ(b.total, 512);
        auto g = step(b, {16000, 16000});
        CHECK_EQ(g[0], 512); CHECK_EQ(g[1], 0);
    }
    // cap of 0 means no cap
    {
        auto b = server_prefill_budget::make(2048, 8, 0, 128);
        CHECK_EQ(b.total, 2040);
    }
    // a leftover below the minimum chunk is not started for a long prompt...
    {
        auto b = server_prefill_budget::make(2048, 0, 512, 128);
        auto g = step(b, {1960, 16000});
        CHECK_EQ(g[0], 1960); CHECK_EQ(g[1], 0);
    }
    // ...but a prompt that fits entirely in it is
    {
        auto b = server_prefill_budget::make(2048, 0, 512, 128);
        auto g = step(b, {1960, 80});
        CHECK_EQ(g[0], 1960); CHECK_EQ(g[1], 80);
    }
    // the first chunk of a step always progresses, even below the minimum
    {
        auto b = server_prefill_budget::make(2048, 2000, 0, 128);
        CHECK_EQ(b.total, 48);
        auto g = step(b, {16000});
        CHECK_EQ(g[0], 48);
    }
    // batch already full of decodes: nothing granted
    {
        auto b = server_prefill_budget::make(2048, 2048, 0, 128);
        auto g = step(b, {16000});
        CHECK_EQ(g[0], 0);
    }
    // degenerate inputs
    {
        auto b = server_prefill_budget::make(2048, 0, 512, 0);
        CHECK_EQ(b.min_chunk, 1);
        CHECK_EQ(b.grant(0), 0);
        CHECK_EQ(b.grant(-5), 0);
    }
    // defer: nothing remaining is never deferred (empty prompt on a BOS-less vocab must reach its release path)
    {
        auto b = server_prefill_budget::make(2048, 0, 0, 128);
        b.consume(2000);
        CHECK_EQ(b.defer(true, 0), 0);
        CHECK_EQ(b.defer(true, -1), 0);
        CHECK_EQ(b.defer(true, 16000), 1);   // leftover 48 < min chunk, long prompt waits
        CHECK_EQ(b.defer(true, 40), 0);      // fits in the leftover
        CHECK_EQ(b.defer(false, 16000), 0);  // non-splittable slots are never deferred
        auto full = server_prefill_budget::make(2048, 2048, 0, 128);
        CHECK_EQ(full.defer(true, 0), 0);
        CHECK_EQ(full.defer(true, 10), 1);
    }
    // every token of a set of prompts is eventually scheduled, oldest finishing first
    {
        std::vector<int> rem = {5000, 3000, 9000, 200};
        std::vector<int> done_step(rem.size(), -1);
        for (int s = 0; s < 1000; s++) {
            const int n_decode = (int) std::count_if(done_step.begin(), done_step.end(), [](int d) { return d >= 0; });
            auto b = server_prefill_budget::make(2048, n_decode, 512, 128);
            for (size_t i = 0; i < rem.size(); i++) {
                if (rem[i] == 0) continue;
                const int g = b.grant(rem[i]);
                b.consume(g);
                rem[i] -= g;
                if (rem[i] == 0) done_step[i] = s;
            }
            if (std::all_of(rem.begin(), rem.end(), [](int r) { return r == 0; })) break;
        }
        for (int r : rem) CHECK_EQ(r, 0);
        CHECK_EQ(done_step[0] <= done_step[1], 1);
        CHECK_EQ(done_step[1] <= done_step[2], 1);
    }

    // batch views: rows that are ready first, then the long prompts in chunks of n_batch
    {
        CHECK_EQ(server_prompt_tail_max(2048), 64);
        CHECK_EQ(server_prompt_tail_max(512), 64);
        CHECK_EQ(server_prompt_tail_max(16), 4);

        // 20 ready rows, 1900 prompt rows
        CHECK_EQ(server_batch_view_size(0, 2048, 1920, 20), 20);
        CHECK_EQ(server_batch_view_size(20, 2048, 1920, 20), 1900);
        // nothing ready before the long prompts, or nothing after the ready rows: one view
        CHECK_EQ(server_batch_view_size(0, 2048, 1920, -1), 1920);
        CHECK_EQ(server_batch_view_size(0, 2048, 80, 80), 80);
        CHECK_EQ(server_batch_view_size(0, 2048, 80, -1), 80);
        // a retry with a smaller n_batch still stops at the boundary
        CHECK_EQ(server_batch_view_size(0, 16, 100, 40), 16);
        CHECK_EQ(server_batch_view_size(32, 16, 100, 40), 8);
        CHECK_EQ(server_batch_view_size(40, 16, 100, 40), 16);
        CHECK_EQ(server_batch_view_size(20, 512, 1920, 20), 512);
    }

    // a draft verified near the prediction limit keeps only the tokens that may still be sent
    {
        CHECK_EQ(server_spec_accept_limit(5, 100), 5);
        CHECK_EQ(server_spec_accept_limit(5, 5), 5);
        CHECK_EQ(server_spec_accept_limit(5, 2), 2);
        CHECK_EQ(server_spec_accept_limit(5, 0), 1);
        CHECK_EQ(server_spec_accept_limit(1, 3), 1);
    }

    // a request with token probabilities keeps the draft that ends one token before the limit, so that its last
    //   token is sampled outside a verify step and carries its probabilities
    {
        CHECK_EQ(server_spec_draft_limit(4, 100, false, false), 4);
        CHECK_EQ(server_spec_draft_limit(4, 2, false, false), 4);
        CHECK_EQ(server_spec_draft_limit(4, 1, false, false), 4);
        CHECK_EQ(server_spec_draft_limit(4, -1, true, false), 4);
        CHECK_EQ(server_spec_draft_limit(4, 100, true, false), 4);
        CHECK_EQ(server_spec_draft_limit(4, 3, true, false), 2);
        CHECK_EQ(server_spec_draft_limit(4, 1, true, false), 0);
    }

    // a checkpointed target keeps every draft inside the limit, so a replayed partial draft is always accepted
    //   whole and the slot never livelocks at the n_predict boundary
    {
        CHECK_EQ(server_spec_draft_limit(4, 3, false, true), 2);
        CHECK_EQ(server_spec_draft_limit(4, -1, false, true), 4);
        CHECK_EQ(server_spec_draft_limit(4, 0, false, true), 4);
        CHECK_EQ(server_spec_draft_limit(4, 1, false, true), 0);
        CHECK_EQ(server_spec_draft_limit(4, 100, false, true), 4);
        for (int32_t n_rem = 1; n_rem <= 8; ++n_rem) {
            const int limit = server_spec_draft_limit(4, n_rem, false, true);
            for (int d = 0; d <= limit; ++d) {
                for (int a = 0; a <= d; ++a) {
                    CHECK_EQ(server_spec_accept_limit((size_t) a + 1, n_rem), (size_t) a + 1);
                }
            }
        }
    }

    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("test-server-prefill-budget: OK\n");
    return 0;
}
