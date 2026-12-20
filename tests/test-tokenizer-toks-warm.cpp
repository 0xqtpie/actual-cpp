// Regression test for the toks bridge warm state, cross-thread scratch sharing, prefix-stable chunking,
// concurrent safety, batch tokenization, and parallel exactness.
// Fails if warm segment-memo / piece-cache state is lost across sequential calls or across worker threads.

#include "common.h"
#include "llama-toks.h"
#include "llama-vocab.h"
#include "llama.h"
#include "toks.h"
#include "toks-scr-inspect.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

std::string make_turn_text(int idx, size_t min_bytes) {
    static const char * k_blocks[] = {
        "The quick brown fox jumps over the lazy dog while computing hash digests and checking cache lines.\n",
        "int compute_offset(uint64_t pos, uint64_t stride) { return (int)((pos + stride) & 0xffffu); }\n",
        "In a multi-turn conversation, earlier messages repeat byte-for-byte on every subsequent request.\n",
        "{\"tool\":\"search\",\"args\":{\"query\":\"segment memo ring\",\"limit\":25,\"strict\":true}}\n",
    };
    std::string out = "Turn " + std::to_string(idx) + ":\n";
    int k = idx;
    while (out.size() < min_bytes) {
        out += k_blocks[k % 4];
        out += "entry_" + std::to_string(idx) + "_" + std::to_string(k) + " ";
        ++k;
    }
    return out;
}

std::vector<std::string> build_growing_chat(const toks_ctx * ctx, int n_turns) {
    // Pick two real special tokens from this vocab (e.g. <|im_start|>/<|im_end|> or <|start_header_id|>/<|eot_id|>)
    // so the conversation uses authentic turn boundaries for any model family.
    std::string delim_a, delim_b;
    for (uint32_t i = 0;; ++i) {
        const void * content = nullptr;
        uint64_t len = 0;
        uint32_t id = 0;
        const int64_t f = toks_added(ctx, i, &content, &len, &id);
        if (f < 0) {
            break;
        }
        if ((f & TOKS_ID_SPECIAL) && len >= 3 && len <= 32) {
            std::string s(static_cast<const char *>(content), (size_t) len);
            if (delim_a.empty()) {
                delim_a = s;
            } else if (delim_b.empty() && s != delim_a) {
                delim_b = s;
                break;
            }
        }
    }
    if (delim_a.empty()) {
        delim_a = "<|im_start|>";
    }
    if (delim_b.empty()) {
        delim_b = delim_a;
    }

    std::vector<std::string> turns;
    turns.reserve((size_t) n_turns);
    std::string acc = delim_a + "system\n" + make_turn_text(0, 3200) + delim_b + "\n";
    for (int t = 0; t < n_turns; ++t) {
        acc += delim_a + "user\n" + make_turn_text(10 + t, 900) + delim_b + "\n" + delim_a + "assistant\n";
        turns.push_back(acc);
        acc += make_turn_text(100 + t, 1400) + delim_b + "\n";
    }
    return turns;
}

bool direct_encode(const toks_ctx * ctx, const std::string & text, bool parse_special, std::vector<llama_token> & out) {
    const uint32_t flags = TOKS_NO_POSTPROCESS | (parse_special ? TOKS_ADDED_ALL : TOKS_ADDED_NONSPECIAL);
    const uint64_t cap = toks_encode_bound(ctx, text.size()) + 64;
    const uint64_t sb  = toks_scratch_bytes(ctx, text.size(), 0);
    std::vector<uint8_t> scr(sb);
    if (toks_scratch_init(ctx, scr.data(), scr.size(), 0) != 0) {
        return false;
    }
    out.resize((size_t) cap);
    const int64_t n = toks_encode(ctx, text.data(), text.size(), flags,
                                  reinterpret_cast<uint32_t *>(out.data()), cap, scr.data());
    if (n < 0 || (uint64_t) n > cap) {
        return false;
    }
    out.resize((size_t) n);
    return true;
}

bool check_ids_equal(const char * what, const std::vector<llama_token> & want, const std::vector<llama_token> & got) {
    if (want != got) {
        fprintf(stderr, "FAIL [%s]: id mismatch (want %zu ids, got %zu ids)\n", what, want.size(), got.size());
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <vocab.gguf>\n", argv[0]);
        return 2;
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        fprintf(stderr, "FAIL: could not load %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const toks_ctx * raw = vocab->toks_raw_ctx();
    if (!raw) {
        fprintf(stderr, "FAIL: toks did not activate for %s\n", argv[1]);
        llama_model_free(model);
        return 1;
    }

    const std::vector<std::string> chat = build_growing_chat(raw, 16);

    // 1. Single-thread growing chat: scratch must initialize once and stay warm (zero re-inits, strong memo hits).
    {
        vocab->toks_clear_scratch();
        std::vector<llama_token> buf;
        for (const auto & turn : chat) {
            buf.resize(turn.size() + 64);
            const int32_t n = llama_tokenize(vocab, turn.data(), (int32_t) turn.size(),
                                             buf.data(), (int32_t) buf.size(), false, true);
            if (n < 0) {
                fprintf(stderr, "FAIL [1t-chat]: llama_tokenize returned %d\n", n);
                return 1;
            }
        }
        const auto st = vocab->toks_scratch_stats();
        toks_scr_counters cnt = {};
        if (!toks_scr_inspect(st.scratch_ptr, &cnt)) {
            fprintf(stderr, "FAIL [1t-chat]: could not inspect scratch header\n");
            return 1;
        }
        if (st.init_count != 1 || st.once_count != 0 || cnt.memo_hits < 100) {
            fprintf(stderr, "FAIL [1t-chat]: warm state lost (init_count=%llu once_count=%llu memo_hits=%llu)\n",
                    (unsigned long long) st.init_count,
                    (unsigned long long) st.once_count,
                    (unsigned long long) cnt.memo_hits);
            return 1;
        }
        printf("PASS [1t-chat]: inits=%llu once=%llu memo_hits=%llu\n",
               (unsigned long long) st.init_count,
               (unsigned long long) st.once_count,
               (unsigned long long) cnt.memo_hits);
    }

    // 2. Cross-thread growing chat: every single turn runs on a brand-new OS thread (16 distinct thread IDs).
    //    Per-vocab scratch pool must keep slot 0 warm with init_count == 1 and memo_hits >= 100.
    {
        vocab->toks_clear_scratch();
        std::vector<llama_token> last_got;
        for (const auto & turn : chat) {
            bool ok = false;
            std::vector<llama_token> got;
            std::thread worker([&]() {
                got.resize(turn.size() + 64);
                const int32_t n = llama_tokenize(vocab, turn.data(), (int32_t) turn.size(),
                                                 got.data(), (int32_t) got.size(), false, true);
                if (n >= 0) {
                    got.resize((size_t) n);
                    ok = true;
                }
            });
            worker.join();
            if (!ok) {
                fprintf(stderr, "FAIL [cross-thread-chat]: worker tokenize failed\n");
                return 1;
            }
            last_got = std::move(got);
        }
        std::vector<llama_token> want;
        if (!direct_encode(raw, chat.back(), true, want) || !check_ids_equal("cross-thread-chat", want, last_got)) {
            return 1;
        }
        const auto st = vocab->toks_scratch_stats();
        toks_scr_counters cnt = {};
        if (!toks_scr_inspect(st.scratch_ptr, &cnt)) {
            fprintf(stderr, "FAIL [cross-thread-chat]: could not inspect scratch header\n");
            return 1;
        }
        if (st.init_count != 1 || st.once_count != 0 || cnt.memo_hits < 100) {
            fprintf(stderr, "FAIL [cross-thread-chat]: warm state lost across threads (init_count=%llu once_count=%llu memo_hits=%llu)\n",
                    (unsigned long long) st.init_count,
                    (unsigned long long) st.once_count,
                    (unsigned long long) cnt.memo_hits);
            return 1;
        }
        printf("PASS [cross-thread-chat]: 16 distinct threads, inits=%llu once=%llu memo_hits=%llu\n",
               (unsigned long long) st.init_count,
               (unsigned long long) st.once_count,
               (unsigned long long) cnt.memo_hits);
    }

    // 3. Prefix-stable chunked growing text (> 256 KiB): appending a new turn past chunk_bytes must preserve
    //    exact ids and hit the segment memo on the unchanged prefix, even across threads.
    {
        vocab->toks_clear_scratch();
        std::string big = make_turn_text(1, 290 * 1024);
        std::string bigger = big + make_turn_text(2, 24 * 1024);

        std::vector<llama_token> out1(big.size() + 64);
        const int32_t n1 = llama_tokenize(vocab, big.data(), (int32_t) big.size(),
                                          out1.data(), (int32_t) out1.size(), false, true);
        if (n1 < 0) {
            fprintf(stderr, "FAIL [chunked-prefix]: first encode failed (%d)\n", n1);
            return 1;
        }
        const auto st_mid = vocab->toks_scratch_stats();
        toks_scr_counters c_mid = {};
        toks_scr_inspect(st_mid.scratch_ptr, &c_mid);

        std::vector<llama_token> out2;
        int32_t n2 = -1;
        std::thread worker([&]() {
            out2.resize(bigger.size() + 64);
            n2 = llama_tokenize(vocab, bigger.data(), (int32_t) bigger.size(),
                                out2.data(), (int32_t) out2.size(), false, true);
            if (n2 >= 0) {
                out2.resize((size_t) n2);
            }
        });
        worker.join();
        if (n2 < 0) {
            fprintf(stderr, "FAIL [chunked-prefix]: second encode failed (%d)\n", n2);
            return 1;
        }
        std::vector<llama_token> want;
        if (!direct_encode(raw, bigger, true, want) || !check_ids_equal("chunked-prefix", want, out2)) {
            return 1;
        }
        const auto st_end = vocab->toks_scratch_stats();
        toks_scr_counters c_end = {};
        toks_scr_inspect(st_end.scratch_ptr, &c_end);
        if (st_end.init_count != 1 || st_end.once_count != 0 || c_end.memo_hits <= c_mid.memo_hits) {
            fprintf(stderr, "FAIL [chunked-prefix]: prefix memo lost past chunk boundary (inits=%llu once=%llu hits=%llu->%llu)\n",
                    (unsigned long long) st_end.init_count,
                    (unsigned long long) st_end.once_count,
                    (unsigned long long) c_mid.memo_hits,
                    (unsigned long long) c_end.memo_hits);
            return 1;
        }
        printf("PASS [chunked-prefix]: >256 KiB prefix memo hits=%llu->%llu inits=%llu\n",
               (unsigned long long) c_mid.memo_hits,
               (unsigned long long) c_end.memo_hits,
               (unsigned long long) st_end.init_count);
    }

    // 4. Concurrent multi-thread exactness across 12 simultaneous workers (spilling past 8 pool slots).
    {
        constexpr int k_workers = 12;
        std::vector<std::string> inputs(k_workers);
        std::vector<std::vector<llama_token>> refs(k_workers);
        for (int i = 0; i < k_workers; ++i) {
            inputs[i] = make_turn_text(200 + i, 4096 + (size_t) i * 257);
            refs[i]   = common_tokenize(vocab, inputs[i], (i & 1) != 0, (i & 2) != 0);
        }
        std::atomic<bool> failed{false};
        std::vector<std::thread> threads;
        for (int i = 0; i < k_workers; ++i) {
            threads.emplace_back([&, i]() {
                for (int iter = 0; iter < 5; ++iter) {
                    const auto got = common_tokenize(vocab, inputs[i], (i & 1) != 0, (i & 2) != 0);
                    if (got != refs[i]) {
                        failed.store(true);
                        return;
                    }
                }
            });
        }
        for (auto & th : threads) {
            th.join();
        }
        if (failed.load()) {
            fprintf(stderr, "FAIL [concurrent]: mismatch under 12-thread contention\n");
            return 1;
        }
        printf("PASS [concurrent]: 12 threads x 5 iters exact\n");
    }

    // 5. Batch tokenization (toks_par_encode_batch) + short-buffer retry + empty string + >= 2 MiB toks_par_encode
    //    + llama_vocab_set_tokenize_threads(1) exactness.
    {
        std::vector<std::string> docs;
        docs.reserve(32);
        docs.push_back("");
        for (int i = 1; i < 32; ++i) {
            docs.push_back(make_turn_text(300 + i, 8192));
        }

        for (const bool add_sp : { false, true }) {
            for (const bool parse_sp : { false, true }) {
                const auto batch_got = common_tokenize_batch(vocab, docs, add_sp, parse_sp);
                if (batch_got.size() != docs.size()) {
                    fprintf(stderr, "FAIL [batch]: wrong size\n");
                    return 1;
                }
                for (size_t i = 0; i < docs.size(); ++i) {
                    const auto want = common_tokenize(vocab, docs[i], add_sp, parse_sp);
                    if (!check_ids_equal("batch", want, batch_got[i])) {
                        return 1;
                    }
                }
            }
        }

        // Verify negative required-length return when a batch item's output buffer is intentionally too small.
        {
            std::vector<const char *> ptrs(docs.size());
            std::vector<int32_t>      lens(docs.size());
            std::vector<std::vector<llama_token>> bufs(docs.size());
            std::vector<llama_token *> dsts(docs.size());
            std::vector<int32_t>      caps(docs.size());
            std::vector<int32_t>      nout(docs.size(), 0);
            for (size_t i = 0; i < docs.size(); ++i) {
                ptrs[i] = docs[i].data();
                lens[i] = (int32_t) docs[i].size();
                caps[i] = (i == 5) ? 4 : (int32_t) (docs[i].size() + 64);
                bufs[i].resize((size_t) caps[i]);
                dsts[i] = bufs[i].data();
            }
            llama_tokenize_batch(vocab, ptrs.data(), lens.data(), docs.size(),
                                 dsts.data(), caps.data(), nout.data(), true, true);
            const auto want5 = common_tokenize(vocab, docs[5], true, true);
            if (nout[5] != -((int32_t) want5.size())) {
                fprintf(stderr, "FAIL [batch-short-cap]: expected %d got %d\n", -((int32_t) want5.size()), nout[5]);
                return 1;
            }
        }

        // Verify >= 2 MiB single input via toks_par_encode matches both direct toks_encode and n_threads=1 serial.
        {
            std::string huge = make_turn_text(500, 2150 * 1024);
            std::vector<llama_token> got_par = common_tokenize(vocab, huge, false, true);
            llama_vocab_set_tokenize_threads(vocab, 1);
            std::vector<llama_token> got_1t  = common_tokenize(vocab, huge, false, true);
            llama_vocab_set_tokenize_threads(vocab, 0);
            std::vector<llama_token> want;
            if (!direct_encode(raw, huge, true, want) ||
                !check_ids_equal("huge-par-vs-direct", want, got_par) ||
                !check_ids_equal("huge-1t-vs-direct",  want, got_1t)) {
                return 1;
            }
        }
        printf("PASS [batch+par]: 32-doc batch, short-cap retry, and 2.1 MiB parallel exact\n");
    }

    // 6. Native fallback (ACI_TOKS=0): llama_tokenize_batch must fall back cleanly and match llama_tokenize.
    {
#if defined(_WIN32)
        _putenv_s("ACI_TOKS", "0");
#else
        setenv("ACI_TOKS", "0", 1);
#endif
        llama_model * model_nat = llama_model_load_from_file(argv[1], mparams);
#if defined(_WIN32)
        _putenv_s("ACI_TOKS", "");
#else
        unsetenv("ACI_TOKS");
#endif
        if (!model_nat) {
            fprintf(stderr, "FAIL [native-batch]: could not load model with ACI_TOKS=0\n");
            return 1;
        }
        const llama_vocab * vocab_nat = llama_model_get_vocab(model_nat);
        if (vocab_nat->toks_raw_ctx() != nullptr) {
            fprintf(stderr, "FAIL [native-batch]: toks stayed active under ACI_TOKS=0\n");
            llama_model_free(model_nat);
            return 1;
        }
        std::vector<std::string> docs = { "", "hello world", "int x = 42;\n", "batch native fallback test" };
        const auto batch_nat = common_tokenize_batch(vocab_nat, docs, true, true);
        for (size_t i = 0; i < docs.size(); ++i) {
            const auto single_nat = common_tokenize(vocab_nat, docs[i], true, true);
            if (!check_ids_equal("native-batch", single_nat, batch_nat[i])) {
                llama_model_free(model_nat);
                return 1;
            }
        }
        llama_model_free(model_nat);
        printf("PASS [native-batch]: ACI_TOKS=0 batch fallback exact\n");
    }

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
