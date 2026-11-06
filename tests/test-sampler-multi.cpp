// common_sampler_sample_and_accept_n_multi must give the tokens of sequential common_sampler sampling (greedy and
// seeded stochastic chains, any thread count), also when the backend selects the token (deferred candidates) and when
// verifying drafts (accept/reject, with the pre-draft sampler restored on partial acceptance as the server does).

#include "common.h"
#include "llama-cpp.h"
#include "llama.h"
#include "sampling.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

static constexpr int N_SEQ   = 8;
static constexpr int N_STEPS = 16;

using tokens_by_step = std::vector<std::vector<llama_token>>;

enum backend_mode { BACKEND_NONE, BACKEND_CHAIN };

static tokens_by_step generate(llama_model * model, const common_params_sampling & sparams, backend_mode backend, int n_threads) {
    auto cparams = llama_context_default_params();
    cparams.n_ctx     = 1024;
    cparams.n_batch   = 512;
    cparams.n_ubatch  = 512;
    cparams.n_seq_max = N_SEQ;

    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        exit(EXIT_FAILURE);
    }

    std::vector<common_sampler_ptr> smpl;
    for (int s = 0; s < N_SEQ; ++s) {
        common_params_sampling p = sparams;
        p.seed = 1000 + s;
        smpl.emplace_back(common_sampler_init(model, p, cparams.n_ctx));
        if (backend == BACKEND_CHAIN) {
            llama_set_sampler(ctx.get(), s, common_sampler_get(smpl.back().get()));
        }
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    llama_batch batch = llama_batch_init(512, 0, 1);
    std::vector<int> out_idx(N_SEQ);
    std::vector<llama_pos> pos(N_SEQ, 0);

    for (int s = 0; s < N_SEQ; ++s) {
        const std::string prompt = "Story " + std::to_string(s) + ": once upon a time, in a city by the sea, there lived";
        const auto toks = common_tokenize(vocab, prompt, true, false);
        for (size_t i = 0; i < toks.size(); ++i) {
            common_batch_add(batch, toks[i], pos[s]++, { s }, i + 1 == toks.size());
        }
        out_idx[s] = batch.n_tokens - 1;
    }

    tokens_by_step result;
    for (int step = 0; step < N_STEPS; ++step) {
        if (llama_decode(ctx.get(), batch) != 0) {
            fprintf(stderr, "decode failed at step %d\n", step);
            exit(EXIT_FAILURE);
        }

        std::vector<common_sampler_job> jobs(N_SEQ);
        for (int s = 0; s < N_SEQ; ++s) {
            jobs[s].smpl = smpl[s].get();
            jobs[s].idxs = { out_idx[s] };
        }
        if (n_threads > 0) {
            common_sampler_sample_and_accept_n_multi(ctx.get(), jobs, n_threads);
        } else {
            for (int s = 0; s < N_SEQ; ++s) {
                const llama_token id = common_sampler_sample(smpl[s].get(), ctx.get(), out_idx[s]);
                common_sampler_accept(smpl[s].get(), id, true);
                jobs[s].result = { id };
            }
        }

        common_batch_clear(batch);
        std::vector<llama_token> ids(N_SEQ);
        for (int s = 0; s < N_SEQ; ++s) {
            ids[s] = jobs[s].result.at(0);
            common_batch_add(batch, ids[s], pos[s]++, { s }, true);
            out_idx[s] = s;
        }
        result.push_back(ids);
    }

    llama_batch_free(batch);

    return result;
}

static constexpr int N_DRAFT  = 3;
static constexpr int N_ROUNDS = 6;

// per sequence: every token accepted over the rounds, with -1 closing each round
using tokens_by_seq = std::vector<std::vector<llama_token>>;

// each round re-decodes prompt + accepted tokens + a draft from scratch (works for every memory type), then verifies
// the drafts; guess supplies plausible drafts, with one token corrupted in some rounds to force a partial accept
static tokens_by_seq generate_draft(llama_model * model, const common_params_sampling & sparams, int n_threads, const tokens_by_step & guess) {
    auto cparams = llama_context_default_params();
    cparams.n_ctx     = 2048;
    cparams.n_batch   = 1024;
    cparams.n_ubatch  = 512;
    cparams.n_seq_max = N_SEQ;

    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        exit(EXIT_FAILURE);
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<common_sampler_ptr> smpl;
    tokens_by_seq hist(N_SEQ);
    for (int s = 0; s < N_SEQ; ++s) {
        common_params_sampling p = sparams;
        p.seed = 2000 + s;
        smpl.emplace_back(common_sampler_init(model, p, cparams.n_ctx));
        const std::string prompt = "Story " + std::to_string(s) + ": once upon a time, in a city by the sea, there lived";
        hist[s] = common_tokenize(vocab, prompt, true, false);
    }
    const std::vector<size_t> n_prompt = [&] {
        std::vector<size_t> n(N_SEQ);
        for (int s = 0; s < N_SEQ; ++s) {
            n[s] = hist[s].size();
        }
        return n;
    }();

    tokens_by_seq result(N_SEQ);
    llama_batch batch = llama_batch_init(cparams.n_batch, 0, 1);

    for (int round = 0; round < N_ROUNDS; ++round) {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        common_batch_clear(batch);

        std::vector<common_sampler_job> jobs(N_SEQ);
        std::vector<common_sampler_ptr> save(N_SEQ);
        for (int s = 0; s < N_SEQ; ++s) {
            const size_t n_gen = hist[s].size() - n_prompt[s];
            for (int d = 0; d < N_DRAFT; ++d) {
                jobs[s].draft.push_back(guess[(n_gen + d) % guess.size()][s]);
            }
            if ((s + round) % 3 == 0) {
                jobs[s].draft[(s + round) % N_DRAFT] = guess[0][(s + 1) % N_SEQ];
            }

            llama_pos pos = 0;
            for (size_t i = 0; i < hist[s].size(); ++i) {
                const bool last = i + 1 == hist[s].size();
                if (last) {
                    jobs[s].idxs.push_back(batch.n_tokens);
                }
                common_batch_add(batch, hist[s][i], pos++, { s }, last);
            }
            for (const llama_token t : jobs[s].draft) {
                jobs[s].idxs.push_back(batch.n_tokens);
                common_batch_add(batch, t, pos++, { s }, true);
            }
            jobs[s].smpl      = smpl[s].get();
            jobs[s].smpl_save = &save[s];
        }

        if (llama_decode(ctx.get(), batch) != 0) {
            fprintf(stderr, "decode failed at round %d\n", round);
            exit(EXIT_FAILURE);
        }

        if (n_threads > 0) {
            common_sampler_sample_and_accept_n_multi(ctx.get(), jobs, n_threads);
        } else {
            for (int s = 0; s < N_SEQ; ++s) {
                save[s].reset(common_sampler_clone(smpl[s].get()));
                jobs[s].result = common_sampler_sample_and_accept_n(smpl[s].get(), ctx.get(), jobs[s].idxs, jobs[s].draft);
            }
        }

        for (int s = 0; s < N_SEQ; ++s) {
            if (jobs[s].error) {
                fprintf(stderr, "round %d seq %d: sampling threw\n", round, s);
                exit(EXIT_FAILURE);
            }
            const auto & acc = jobs[s].result;
            if (acc.size() < jobs[s].draft.size() + 1 && (s + round) % 2 == 0) {
                // partial accept on a context without partial rollback: restore the sampler, replay the accepted tokens
                smpl[s] = std::move(save[s]);
                for (const llama_token t : acc) {
                    common_sampler_accept(smpl[s].get(), t, true);
                }
            }
            hist[s].insert(hist[s].end(), acc.begin(), acc.end());
            result[s].insert(result[s].end(), acc.begin(), acc.end());
            result[s].push_back(-1);
        }
    }

    llama_batch_free(batch);

    return result;
}

static int compare_draft(const char * name, const tokens_by_seq & ref, const tokens_by_seq & got) {
    int n_diff = 0;
    int n_tok  = 0;
    for (int s = 0; s < N_SEQ; ++s) {
        n_tok += (int) ref[s].size() - 2*N_ROUNDS; // minus the round marks and the token sampled after each draft
        if (ref[s] != got[s]) {
            if (n_diff++ < 4) {
                fprintf(stderr, "%s: seq %d differs (%zu vs %zu tokens)\n", name, s, ref[s].size(), got[s].size());
            }
        }
    }
    fprintf(stderr, "%s: %s (%d of %d sequences differ; %d of %d draft tokens accepted)\n", name, n_diff == 0 ? "OK" : "FAIL", n_diff, N_SEQ, n_tok, N_SEQ*N_ROUNDS*N_DRAFT);
    return n_diff == 0 ? 0 : 1;
}

static int compare(const char * name, const tokens_by_step & ref, const tokens_by_step & got) {
    int n_diff = 0;
    for (size_t step = 0; step < ref.size(); ++step) {
        for (int s = 0; s < N_SEQ; ++s) {
            if (ref[step][s] != got[step][s]) {
                if (n_diff++ < 4) {
                    fprintf(stderr, "%s: step %zu seq %d: %d != %d\n", name, step, s, ref[step][s], got[step][s]);
                }
            }
        }
    }
    fprintf(stderr, "%s: %s (%d of %d tokens differ)\n", name, n_diff == 0 ? "OK" : "FAIL", n_diff, (int) ref.size() * N_SEQ);
    return n_diff == 0 ? 0 : 1;
}

int main(int argc, char ** argv) {
    std::string model_path = argc > 1 ? argv[1] : common_get_model_or_exit(1, argv);

    if (!std::ifstream(model_path).is_open()) {
        fprintf(stderr, "no model '%s' found\n", model_path.c_str());
        return EXIT_FAILURE;
    }

    llama_backend_init();

    auto mparams = llama_model_default_params();
    llama_model_ptr model(llama_model_load_from_file(model_path.c_str(), mparams));
    if (!model) {
        fprintf(stderr, "failed to load '%s'\n", model_path.c_str());
        return EXIT_FAILURE;
    }

    int n_fail = 0;

    common_params_sampling greedy;
    greedy.temp = 0.0f;

    common_params_sampling stochastic;
    stochastic.temp           = 0.9f;
    stochastic.penalty_repeat = 1.1f;

    // every CPU sampler the server can put in a chain
    common_params_sampling full = stochastic;
    full.temp               = 0.8f;
    full.top_k              = 40;
    full.top_p              = 0.9f;
    full.min_p              = 0.02f;
    full.typ_p              = 0.95f;
    full.penalty_freq       = 0.1f;
    full.penalty_present    = 0.1f;
    full.dry_multiplier     = 0.8f;
    full.xtc_probability    = 0.5f;
    full.xtc_threshold      = 0.05f;
    full.logit_bias         = { { 13, -2.0f }, { 279, 1.5f } };

    common_params_sampling mirostat = stochastic;
    mirostat.mirostat = 2;

    common_params_sampling grammar = stochastic;
    grammar.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, "root ::= [ a-zA-Z,.]+");

    tokens_by_step guess;
    {
        const auto ref = generate(model.get(), greedy, BACKEND_NONE, 0);
        n_fail += compare("greedy multi x1", ref, generate(model.get(), greedy, BACKEND_NONE, 1));
        n_fail += compare("greedy multi x4", ref, generate(model.get(), greedy, BACKEND_NONE, 4));
        n_fail += compare("greedy backend chain multi x4", ref, generate(model.get(), greedy, BACKEND_CHAIN, 4));
        guess = ref;
    }
    {
        const auto ref = generate(model.get(), stochastic, BACKEND_NONE, 0);
        n_fail += compare("stochastic multi x3", ref, generate(model.get(), stochastic, BACKEND_NONE, 3));
        n_fail += compare("stochastic multi x8", ref, generate(model.get(), stochastic, BACKEND_NONE, 8));
    }
    for (const auto & [name, sp] : std::vector<std::pair<std::string, common_params_sampling>>{
             { "full chain", full }, { "mirostat v2", mirostat }, { "grammar", grammar } }) {
        const auto ref = generate(model.get(), sp, BACKEND_NONE, 0);
        n_fail += compare((name + " multi x8").c_str(), ref, generate(model.get(), sp, BACKEND_NONE, 8));
    }
    for (const auto & [name, sp] : std::vector<std::pair<std::string, common_params_sampling>>{
             { "draft greedy", greedy }, { "draft stochastic", stochastic }, { "draft full chain", full }, { "draft grammar", grammar } }) {
        const auto ref = generate_draft(model.get(), sp, 0, guess);
        n_fail += compare_draft((name + " multi x1").c_str(), ref, generate_draft(model.get(), sp, 1, guess));
        n_fail += compare_draft((name + " multi x4").c_str(), ref, generate_draft(model.get(), sp, 4, guess));
    }

    llama_backend_free();

    return n_fail == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
