#include "server-spec-policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

static int failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
} while (0)

// a device where the verify decode costs base + slot*n_slots + row*n_slots*n ms and a draft step d0 + d1*n_slots ms,
// and each draft position holds with probability p given that the one before held
struct sim {
    float base, slot, row, d0, d1, p;

    // a device whose kernels change with the row count: up to 8 rows, up to 16 rows, up to 32 rows, then per row
    bool stepped = false;

    float verify_ms(int n_slots, int n) const {
        if (stepped) {
            const int rows = n_slots*(1 + n);
            return rows <= 8 ? 52.0f : rows <= 16 ? 85.0f : rows <= 32 ? 210.0f : 210.0f + 3.2f*(rows - 32);
        }
        return base + slot*n_slots + row*n_slots*n;
    }

    float rate_best(int n_slots, int n_cap) const {
        float res = 0.0f;
        for (int n = 0; n <= n_cap; ++n) {
            res = std::max(res, rate(n_slots, n));
        }
        return res;
    }
    float draft_ms (int n_slots, int n) const { return n*(d0 + d1*n_slots); }

    // tokens per second with a fixed draft length
    float rate(int n_slots, int n) const {
        float e = 1.0f;
        float a = 1.0f;
        for (int i = 0; i < n; ++i) {
            a *= p;
            e += a;
        }
        return 1000.0f*n_slots*e / (verify_ms(n_slots, n) + draft_ms(n_slots, n));
    }

    // expected tokens per slot of a step that drafts n tokens
    float tokens(int n) const {
        float e = 1.0f;
        float a = 1.0f;
        for (int i = 0; i < n; ++i) {
            a *= p;
            e += a;
        }
        return e;
    }

    // run n_steps steps with n_slots slots, return the tokens per second the chosen lengths are expected to give
    //   (the policy sees sampled acceptances and noisy times; the result does not depend on the luck of the draws)
    float run(server_spec_policy & pol, int n_slots, int n_cap, int n_steps, std::array<int, 17> * hist = nullptr) const {
        unsigned rng = 12345 + n_slots;
        double tok = 0.0;
        double ms  = 0.0;
        for (int i = 0; i < n_steps; ++i) {
            const int n = pol.n_draft(n_slots, n_cap);
            if (hist) {
                (*hist)[n]++;
            }
            for (int s = 0; s < n_slots; ++s) {
                int n_acc = 0;
                while (n_acc < n) {
                    rng = rng*1664525u + 1013904223u;
                    if ((rng >> 8) % 1000 >= (unsigned) (p*1000)) {
                        break;
                    }
                    n_acc++;
                }
                if (n > 0) {
                    pol.on_verify(n, n_acc);
                }
            }
            tok += n_slots*tokens(n);
            rng = rng*1664525u + 1013904223u;
            const float noise = 1.0f + 0.02f*(((rng >> 10) % 200) / 100.0f - 1.0f);
            ms += verify_ms(n_slots, n) + draft_ms(n_slots, n);
            pol.on_step(n_slots, n, noise*verify_ms(n_slots, n), draft_ms(n_slots, n));
        }
        return (float) (1000.0*tok / ms);
    }
};

int main() {
    // nothing measured: the configured length
    {
        server_spec_policy pol;
        CHECK(pol.n_draft(1, 4) == 4);
        CHECK(pol.n_draft(64, 4) == 4);
        CHECK(pol.n_draft(4, 0) == 0);
        CHECK(pol.n_draft(4, 49) == 49); // long ngram drafts are not managed
    }

    // GB10, per-slot KV: 75 ms per pass, 3.1 ms per slot, 1.3 ms per draft row, 5 + 0.25/slot ms per draft step
    const sim gb10 = { 72.0f, 3.1f, 1.3f, 5.0f, 0.25f, 0.72f };

    // the step time model: fitted through the lengths and widths that ran, it prices the ones that did not,
    //   row cost and draft cost included
    {
        server_spec_policy pol;
        for (int i = 0; i < 40; ++i) {
            for (int n_slots : { 8, 16, 32 }) {
                for (int n : { 2, 3, 4 }) {
                    pol.on_step(n_slots, n, gb10.verify_ms(n_slots, n), gb10.draft_ms(n_slots, n));
                }
            }
        }
        CHECK(pol.fitted());
        for (int n_slots : { 4, 48, 64 }) {
            for (int n : { 0, 1, 4 }) {
                const float want = gb10.verify_ms(n_slots, n) + gb10.draft_ms(n_slots, n);
                const float got  = pol.step_ms(n_slots, n);
                CHECK(std::fabs(got - want) < 0.03f*want);
            }
        }
    }

    // a measured step time is used ahead of the fit: on a device with row-count steps the line through the long
    //   drafts misses the short ones
    {
        const sim metal = { 0.0f, 0.0f, 0.0f, 6.0f, 0.1f, 0.8f, true };
        server_spec_policy pol;
        for (int i = 0; i < 40; ++i) {
            for (int n : { 0, 3, 4 }) {
                pol.on_step(8, n, metal.verify_ms(8, n), metal.draft_ms(8, n));
            }
        }
        for (int n : { 0, 3, 4 }) {
            const float want = metal.verify_ms(8, n) + metal.draft_ms(8, n);
            CHECK(std::fabs(pol.step_ms(8, n) - want) < 0.02f*want);
        }
    }

    // one slot always drafts the configured length, whatever was measured before: a request served alone is
    //   decoded in the same batches on every run
    {
        server_spec_policy pol;
        std::array<int, 17> hist = {};
        gb10.run(pol, 1, 4, 400, &hist);
        CHECK(hist[4] == 400);

        const sim slow_rows = { 20.0f, 3.0f, 30.0f, 5.0f, 0.25f, 0.72f };
        server_spec_policy pol2;
        slow_rows.run(pol2, 64, 4, 400);
        CHECK(pol2.n_draft(64, 4) < 4);
        hist = {};
        slow_rows.run(pol2, 1, 4, 400, &hist);
        CHECK(hist[4] == 400);
    }

    // probes are paid for: where the configured length is the best one, the policy stays within 1% of it at
    //   every width, from the first request on and in the long run
    {
        const sim cheap_rows = { 72.0f, 0.5f, 0.05f, 2.0f, 0.02f, 0.72f };
        for (int n_slots : { 2, 4, 8, 16, 64 }) {
            server_spec_policy cold;
            const float rate_cold = cheap_rows.run(cold, n_slots, 4, 40);
            CHECK(rate_cold > 0.99f*cheap_rows.rate(n_slots, 4));

            server_spec_policy pol;
            const float rate = cheap_rows.run(pol, n_slots, 4, 4000);
            CHECK(rate > 0.99f*cheap_rows.rate(n_slots, 4));
            if (rate <= 0.99f*cheap_rows.rate(n_slots, 4) || rate_cold <= 0.99f*cheap_rows.rate(n_slots, 4)) {
                std::fprintf(stderr, "  n_slots %d: cold %.2f, long run %.2f, configured length %.2f tok/s\n", n_slots,
                        rate_cold, rate, cheap_rows.rate(n_slots, 4));
            }
        }
    }

    // 64 slots: each draft step costs 64 rows, a shorter draft returns more tokens per second
    {
        server_spec_policy pol;
        std::array<int, 17> hist = {};
        const float rate = gb10.run(pol, 64, 4, 400, &hist);
        CHECK(hist[4] < 40);
        CHECK(rate > 1.05f*gb10.rate(64, 4));
        CHECK(rate > 0.97f*gb10.rate(64, 2));
    }

    // a server that starts at width: the short lengths are priced within the first steps of the first requests
    {
        for (int n_slots : { 16, 32, 64 }) {
            server_spec_policy cold;
            const float rate = gb10.run(cold, n_slots, 4, 60);
            CHECK(rate > 0.92f*gb10.rate_best(n_slots, 4));
        }
    }

    // a prompt wave: the slot count grows every step and the full width is reached with the row cost known
    {
        server_spec_policy pol;
        for (int n_slots = 4; n_slots <= 60; n_slots += 4) {
            gb10.run(pol, n_slots, 4, 1);
        }
        std::array<int, 17> hist = {};
        gb10.run(pol, 64, 4, 16, &hist);
        CHECK(hist[4] <= 5);
    }

    // drafts that are rarely accepted: stop drafting at width, but keep probing
    {
        server_spec_policy pol;
        std::array<int, 17> hist = {};
        const sim bad = { 72.0f, 3.1f, 1.3f, 5.0f, 0.25f, 0.05f };
        bad.run(pol, 32, 4, 600, &hist);
        CHECK(hist[0] > 400);
        CHECK(hist[1] >= 4);
    }

    // the load drops: one slot drafts the full length again
    {
        server_spec_policy pol;
        gb10.run(pol, 64, 4, 400);
        std::array<int, 17> hist = {};
        gb10.run(pol, 1, 4, 100, &hist);
        CHECK(hist[4] >= 80);
    }

    // a device where rows are nearly free keeps the full draft at any width
    {
        server_spec_policy pol;
        const sim wide = { 10.0f, 0.02f, 0.01f, 0.5f, 0.0f, 0.72f };
        std::array<int, 17> hist = {};
        wide.run(pol, 64, 4, 400, &hist);
        CHECK(hist[4] >= 340);
    }

    // a device with row-count steps (the Metal few-row kernels): the fit through the long drafts does not see
    //   that 16 rows are cheap, the measured short drafts do. no width may fall below not drafting, and the
    //   widths where a short draft fits the cheap kernels must find it
    {
        const sim metal = { 0.0f, 0.0f, 0.0f, 6.0f, 0.1f, 0.8f, true };
        for (int n_slots : { 1, 2, 4, 8, 16, 32, 64 }) {
            server_spec_policy pol;
            metal.run(pol, n_slots, 4, 300);
            const float rate = metal.run(pol, n_slots, 4, 600);
            CHECK(rate > 0.93f*metal.rate_best(n_slots, 4));
            CHECK(rate > 0.98f*metal.rate(n_slots, 0));
            if (rate <= 0.93f*metal.rate_best(n_slots, 4) || rate <= 0.98f*metal.rate(n_slots, 0)) {
                std::fprintf(stderr, "  n_slots %d: %.1f tok/s, best fixed %.1f, none %.1f, full %.1f\n", n_slots, rate,
                        metal.rate_best(n_slots, 4), metal.rate(n_slots, 0), metal.rate(n_slots, 4));
            }
        }
    }

    // the plain rule: from N_STREAMS_NO_DRAFT busy streams on nothing is drafted, whatever the model
    //   measured; below it the model decides as before. the stream count is the only input
    {
        const int n_full = server_spec_policy::N_STREAMS_NO_DRAFT;
        CHECK(n_full >= 2); // a request served alone always drafts the configured length

        // a device where rows are nearly free: the model keeps the full draft at any width
        const sim wide = { 10.0f, 0.02f, 0.01f, 0.5f, 0.0f, 0.72f };
        server_spec_policy pol;
        wide.run(pol, 64, 4, 400);

        const int n_steps = pol.n_steps;
        for (int n_generating : { n_full, n_full + 1, 64 }) {
            CHECK(pol.n_draft(n_generating, n_generating, 4) == 0);
            CHECK(pol.n_draft(n_generating, 1, 4) == 0); // only one of the streams starts a draft
        }
        CHECK(pol.n_steps == n_steps); // a step the rule decides is not a step of the model

        std::array<int, 17> hist = {};
        for (int i = 0; i < 100; ++i) {
            hist[pol.n_draft(n_full - 1, n_full - 1, 4)]++;
        }
        CHECK(hist[4] >= 80);
        CHECK(hist[0] == 0);

        server_spec_policy fresh;
        CHECK(fresh.n_draft(1, 1, 4) == 4);
        CHECK(fresh.n_draft(n_full - 1, n_full - 1, 4) == 4);
        CHECK(fresh.n_draft(n_full, n_full, 4) == 0);

        // a burst still in its prompts: few streams generate, but the busy count stops the drafts
        CHECK(fresh.streams_full(n_full));
        CHECK(!fresh.streams_full(n_full - 1));
        CHECK(fresh.n_draft(n_full, 2, 4) == 0);
        CHECK(fresh.n_draft(64, 1, 4) == 0);

        // the override: another threshold, and 0 for no limit
        fresh.n_streams_no_draft = 3;
        CHECK(fresh.n_draft(2, 2, 4) == 4);
        CHECK(fresh.n_draft(3, 3, 4) == 0);
        fresh.n_streams_no_draft = 0;
        CHECK(fresh.n_draft(64, 64, 4) == 4);
    }

    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("test-server-spec-policy: OK\n");
    return 0;
}
