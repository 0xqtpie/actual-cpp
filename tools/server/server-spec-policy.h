#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

// Draft length for the slots that verify together.
//
// A verify step costs one pass over the weights plus a cost per row, and returns one token plus the accepted
// draft tokens per slot. With few slots the extra rows are almost free and the longest draft wins. With many
// slots every draft row is paid once per slot, and a shorter draft can return more tokens per second.
// All slots get the same length, so that their verify rows share a ubatch.
//
// The policy fits the measured time of the verify decode to  t = b + s*n_slots + r*n_slots*n_draft  and the time
// of a draft step to  d0 + d1*n_slots, counts the acceptance per draft position, and shortens the configured
// draft when another length is expected to return clearly more tokens per second. Every `probe_every` steps it
// runs a neighbouring length once: the fit needs two lengths, and the acceptance of the positions that are not
// drafted would otherwise go stale.
//
// The row cost is not linear on every backend (kernels switch with the row count), so the step time measured at a
// length and at about the present slot count is used ahead of the fit, and every `probe_far_every`-th probe runs
// one of the shorter lengths in turn: a short draft never costs much time, and it is where the fit is wrong when
// few rows are cheap.
//
// A probe that comes out behind costs tokens. The tokens probes are expected to have cost are kept under
// `probe_share` of all tokens returned, so the policy cannot fall behind the configured length by more than that
// share whatever the device, and a probe expected to cost nothing is always allowed.
//
// A single slot always drafts the configured length: its extra rows are nearly free, and a request that is served
// alone is then decoded in the same batches whatever the timings were (the logits of a row depend, at rounding
// level, on the rows that share its batch, so a draft length that followed the clock would make the answer of a
// lone request depend on the clock).
//
// Beside the model there is one plain rule: from `n_streams_no_draft` busy streams on (generating or still in
// their prompts) nothing is drafted, and the server pauses the MTP head's catch-up as well. With that many streams a
// draft row takes the time of another stream's row, and measured drafting no longer returns more tokens per second
// than not drafting. Streams in their prompts count, because a burst that is still in its prompts would otherwise
// let its first streams draft into the prompt batches. The rule looks at the stream count only.
struct server_spec_policy {
    static constexpr int N_DRAFT_MAX = 16; // longer drafts are not managed

    // busy streams from which nothing is drafted (LLAMA_SPEC_DRAFT_STREAMS_MAX overrides, 0 = no limit)
    static constexpr int N_STREAMS_NO_DRAFT = 12;

    int n_streams_no_draft = N_STREAMS_NO_DRAFT;

    int   probe_every     = 8;
    int   probe_far_every = 4;
    float probe_share  = 0.005f; // share of the tokens returned that probes may cost
    float gain_shorter = 1.05f; // expected gain needed to leave the configured length
    float trials_min   = 30.0f; // verified drafts needed before the draft is shortened
    float forget       = 0.97f; // weight of the older timings per new one

    // weighted least squares over x = (1, x1, x2)
    struct fit3 {
        double a[3][3] = {};
        double y[3]    = {};
        double c[3]    = {}; // solution
        bool   ok      = false;

        void add(double x1, double x2, double t, double forget) {
            const double x[3] = { 1.0, x1, x2 };
            for (int i = 0; i < 3; ++i) {
                y[i] = forget*y[i] + x[i]*t;
                for (int j = 0; j < 3; ++j) {
                    a[i][j] = forget*a[i][j] + x[i]*x[j];
                }
            }
            solve();
        }

        void solve() {
            // a small ridge keeps the system solvable while one of the columns does not vary
            double m[3][4];
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    m[i][j] = a[i][j] + (i == j ? 1e-6*(1.0 + a[i][i]) : 0.0);
                }
                m[i][3] = y[i];
            }
            for (int i = 0; i < 3; ++i) {
                int p = i;
                for (int k = i + 1; k < 3; ++k) {
                    if (std::fabs(m[k][i]) > std::fabs(m[p][i])) {
                        p = k;
                    }
                }
                if (std::fabs(m[p][i]) < 1e-12) {
                    ok = false;
                    return;
                }
                for (int j = 0; j < 4; ++j) {
                    std::swap(m[i][j], m[p][j]);
                }
                for (int k = 0; k < 3; ++k) {
                    if (k == i) {
                        continue;
                    }
                    const double f = m[k][i] / m[i][i];
                    for (int j = i; j < 4; ++j) {
                        m[k][j] -= f*m[i][j];
                    }
                }
            }
            for (int i = 0; i < 3; ++i) {
                c[i] = m[i][3] / m[i][i];
            }
            ok = true;
        }
    };

    fit3 fit_verify; // verify decode and sampling over (1, n_slots/16, n_slots*n_draft/64)
    fit3 fit_draft;  // one draft step over (1, n_slots/16)

    // weighted spread of the draft lengths seen: the row cost is known only after two lengths ran
    double w_sum = 0.0;
    double w_n   = 0.0;
    double w_nn  = 0.0;

    int n_steps      = 0;
    int n_step_probe = probe_every;
    int n_probes     = 0;
    int n_far        = 0;

    double tok_total  = 0.0; // tokens the steps were expected to return
    double probe_cost = 0.0; // tokens the probes are expected to have cost

    // whole step (draft and verify) measured per draft length, with the slot count it was measured at
    struct meas {
        float ms      = 0.0f;
        float w       = 0.0f;
        int   n_slots = 0;
    };
    std::array<meas, N_DRAFT_MAX + 1> measured = {};

    bool measured_at(int n_slots, int n) const {
        const auto & m = measured[n];
        return m.w > 0.2f && 4*std::abs(m.n_slots - n_slots) <= std::max(m.n_slots, n_slots);
    }

    // acceptance by draft position: trials[k] drafts were longer than k, hits[k] of them had position k accepted
    std::array<float, N_DRAFT_MAX> hits   = {};
    std::array<float, N_DRAFT_MAX> trials = {};

    // probability that draft position k (0-based) is accepted, given that it was drafted
    float p_accept(int k) const {
        // prior, worth 8 drafts: every position is as likely to hold as the first one
        const float p0 = (hits[0] + 8.0f*0.7f) / (trials[0] + 8.0f);

        float p = p0;
        for (int i = 0; i < k; ++i) {
            p *= p0;
        }
        return k == 0 ? p0 : (hits[k] + 8.0f*p) / (trials[k] + 8.0f);
    }

    // expected tokens per slot of a step that drafts n tokens
    float tokens(int n) const {
        float res = 1.0f;
        for (int k = 0; k < n; ++k) {
            res += p_accept(k);
        }
        return res;
    }

    bool fitted() const {
        if (!fit_verify.ok || !fit_draft.ok || w_sum < 4.0) {
            return false;
        }
        const double mean = w_n / w_sum;
        return w_nn / w_sum - mean*mean > 0.02;
    }

    // expected time of a step in which n_slots slots draft and verify n tokens each
    float step_ms(int n_slots, int n) const {
        if (measured_at(n_slots, n)) {
            // the fit carries the measurement over to the present slot count
            const int n_meas = measured[n].n_slots;
            return n_meas == n_slots ? measured[n].ms : measured[n].ms*fit_ms(n_slots, n) / fit_ms(n_meas, n);
        }
        return fit_ms(n_slots, n);
    }

    float fit_ms(int n_slots, int n) const {
        const double x1 = n_slots / 16.0;
        const double x2 = n_slots*n / 64.0;

        // a row and a draft step are never free
        const double row   = std::max(0.0, fit_verify.c[2]);
        const double base  = std::max(1.0, fit_verify.c[0] + fit_verify.c[1]*x1);
        const double draft = std::max(0.0, fit_draft.c[0] + fit_draft.c[1]*x1);

        return (float) (base + row*x2 + draft*n);
    }

    // tokens a step with n_probe draft tokens is expected to return less than the time it takes would return at
    //   n_cur. a length that was never timed is assumed to save no time (shorter) or to cost a row's worth (longer).
    float probe_cost_tokens(int n_slots, int n_cur, int n_probe) const {
        float t_ratio; // step time at n_probe over step time at n_cur
        if (measured_at(n_slots, n_probe) || fitted()) {
            t_ratio = step_ms(n_slots, n_probe) / std::max(1e-3f, step_ms(n_slots, n_cur));
        } else {
            t_ratio = n_probe < n_cur ? 1.0f : (1.0f + n_probe) / (1.0f + n_cur);
        }
        return n_slots*std::max(0.0f, tokens(n_cur)*t_ratio - tokens(n_probe));
    }

    bool streams_full(int n_busy) const {
        return n_streams_no_draft > 0 && n_busy >= n_streams_no_draft;
    }

    // draft length for this step: n_busy streams are generating or in their prompts, n_slots of them start a draft
    // of up to n_cap tokens
    int n_draft(int n_busy, int n_slots, int n_cap) {
        if (streams_full(n_busy)) {
            return 0;
        }
        return n_draft(n_slots, n_cap);
    }

    // draft length the step time model gives: n_slots slots draft, each may draft up to n_cap tokens
    int n_draft(int n_slots, int n_cap) {
        if (n_slots <= 1 || n_cap <= 0 || n_cap > N_DRAFT_MAX) {
            return n_cap;
        }

        int n_cur = n_cap;

        if (fitted()) {
            const auto rate = [&](int n) {
                return tokens(n) / step_ms(n_slots, n);
            };

            int n_best = n_cap;
            for (int n = 0; n < n_cap; ++n) {
                if (rate(n) > rate(n_best)) {
                    n_best = n;
                }
            }

            if (rate(n_best) > gain_shorter*rate(n_cap) && trials[n_cap - 1] >= trials_min) {
                n_cur = n_best;
            }
        }

        if (++n_steps >= n_step_probe) {
            int n_probe;
            if ((n_probes + 1) % probe_far_every == 0 && n_cur >= 2) {
                n_probe = n_far % (n_cur - 1);
            } else {
                n_probe = n_cur < n_cap ? n_cur + 1 : n_cur - 1;
            }

            // the first probes give the fit its second length and are not charged
            const float cost = fitted() ? probe_cost_tokens(n_slots, n_cur, n_probe) : 0.0f;
            if (probe_cost + cost <= probe_share*tok_total) {
                probe_cost  += cost;
                n_step_probe = n_steps + probe_every;
                n_far       += n_probe < n_cur - 1 || n_cur < 2 ? 1 : 0;
                n_probes++;
                n_cur = n_probe;
            }
        }

        tok_total += n_slots*tokens(n_cur);

        return n_cur;
    }

    // n_slots slots drafted n_draft tokens each in t_draft_ms and verified them in t_verify_ms
    void on_step(int n_slots, int n_draft, float t_verify_ms, float t_draft_ms) {
        if (n_slots <= 0 || n_draft < 0 || n_draft > N_DRAFT_MAX) {
            return;
        }

        fit_verify.add(n_slots / 16.0, n_slots*n_draft / 64.0, t_verify_ms, forget);
        if (n_draft > 0) {
            fit_draft.add(n_slots / 16.0, 0.0, t_draft_ms / n_draft, forget);
        }

        for (auto & m : measured) {
            m.w *= 0.995f;
        }
        auto & m = measured[n_draft];
        const float t = t_verify_ms + t_draft_ms;
        if (!measured_at(n_slots, n_draft)) {
            m.ms = t;
            m.w  = 0.0f;
        } else {
            m.ms += 0.3f*(t - m.ms);
        }
        m.w       = std::min(1.0f, m.w + 0.3f);
        m.n_slots = n_slots;

        w_sum = forget*w_sum + 1.0;
        w_n   = forget*w_n   + n_draft;
        w_nn  = forget*w_nn  + n_draft*n_draft;
    }

    // one slot verified a draft of n_draft tokens and accepted the first n_accepted
    void on_verify(int n_draft, int n_accepted) {
        for (int k = 0; k < std::min(n_draft, (int) N_DRAFT_MAX); ++k) {
            // forget old drafts slowly: about the last 500 count
            hits[k]   *= 0.998f;
            trials[k] *= 0.998f;

            trials[k] += 1.0f;
            if (k < n_accepted) {
                hits[k] += 1.0f;
            }
        }
    }
};
