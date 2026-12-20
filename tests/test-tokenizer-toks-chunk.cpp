// The toks bridge encodes a long text in parts and may hand it to a thread pool. Either way llama_tokenize must
// return the ids of one toks_encode call over the whole text. This test compares the two on texts built to make
// cutting hard, at sizes around every threshold of the bridge.
//
// usage: test-tokenizer-toks-chunk <vocab gguf> [info]
//
// The vocab must load on the toks backend. ACI_TOKS_CHUNK_BYTES (the ctest entries set several) moves the part size,
// so that a small text crosses many cuts. With "info" the test only prints what the bridge would do per text size.
//
// Texts:
//   - mixed pieces: words, CJK, combining marks, emoji sequences, whitespace runs, digits, the vocab's own added
//     tokens whole and cut short, with and without spaces between them
//   - runs without any whitespace, as long as several parts
//   - a filler with one structure laid across each offset where a cut is first tried: an added token, a combining
//     sequence, a whitespace run, a run of CJK
// Sizes: just under, at and just over one part, the planner's tail allowance, several parts, and the size from which
// one text is spread over threads.
//
// Also checked: llama_tokenize_batch returns for every item what llama_tokenize returns for it, whatever the buffer
// sizes; threads beyond the scratches the bridge keeps return the same ids; no text falls back to the native tokenizer.

#include "../src/llama-toks.h"
#include "../src/llama-vocab.h"

#include "llama.h"
#include "toks.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

struct rng {
    uint64_t s;
    explicit rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    size_t below(size_t n) { return (size_t) (next() % n); }
};

const char * const k_words[] = {
    "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "Hello", "World", "tokenizer", "don't", "we'll",
    "it's", "I'm", "naive", "internationalization", "x", "A", "of", "return", "int", "uint64_t", "0xffff", "3.14159",
    "1234567890", "2026-12-19", "foo_bar", "fooBar", "FOO", "http://example.com/a?b=c&d=e", "a@b.co", "...", "!!!",
    "?!", "(", ")", "{}", "[]", "->", "==", "<=", "::", "#", "$", "%", "\"quoted\"", "'single'", "`code`", "~", "^",
};

const char * const k_wide[] = {
    "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e\xe3\x81\xae\xe3\x83\x86\xe3\x82\xad\xe3\x82\xb9\xe3\x83\x88",   // Japanese
    "\xe4\xb8\xad\xe6\x96\x87\xe6\x96\x87\xe6\x9c\xac\xe6\xb2\xa1\xe6\x9c\x89\xe7\xa9\xba\xe6\xa0\xbc",   // Chinese
    "\xed\x95\x9c\xea\xb5\xad\xec\x96\xb4",                                                               // Hangul
    "\xe1\x84\x92\xe1\x85\xa1\xe1\x86\xab",                                                               // Hangul jamo
    "e\xcc\x81", "a\xcc\x88\xcc\xa3", "A\xcc\x8a", "o\xcc\x82\xcc\x81", "\xcc\x81",                       // combining
    "caf\xc3\xa9", "na\xc3\xafve", "\xc3\x85ngstr\xc3\xb6m", "\xc3\x9f", "\xce\xb1\xce\xb2\xce\xb3",
    "\xd0\x9f\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82", "\xd7\xa9\xd7\x9c\xd7\x95\xd7\x9d",
    "\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7", "\xe0\xa4\x95\xe0\xa5\x8d\xe0\xa4\xb7\xe0\xa4\xbf",
    "\xe0\xb8\xaa\xe0\xb8\xa7\xe0\xb8\xb1\xe0\xb8\xaa\xe0\xb8\x94\xe0\xb8\xb5",
    "\xf0\x9f\x98\x80", "\xf0\x9f\x87\xba\xf0\x9f\x87\xb8",
    "\xf0\x9f\x91\xa8\xe2\x80\x8d\xf0\x9f\x91\xa9\xe2\x80\x8d\xf0\x9f\x91\xa7",                           // ZWJ family
    "\xef\xac\x81", "\xef\xbc\xa1\xef\xbc\xa2", "\xe2\x84\xa2", "\xc2\xbd", "\xef\xb7\xba",               // compatibility
    "\xe2\x96\x81", "\xe2\x96\x81\xe2\x96\x81",                                                           // U+2581
};

const char * const k_space[] = {
    " ", " ", " ", "  ", "   ", "\n", "\n\n", "\n\n\n", "\t", "\r\n", " \n", "\n ", " \t ", "\xc2\xa0", "\xe3\x80\x80",
    "\xe2\x80\xa8", "        ", "\n    ", ". ", ", ", "; ", ": ",
};

template <size_t N>
const char * pick(rng & r, const char * const (&a)[N]) {
    return a[r.below(N)];
}

struct vocab_info {
    std::vector<std::string> added;      // the vocab's added tokens, whole
    std::vector<std::string> added_cut;  // and cut short
};

// mixed pieces; spaced: how many of 8 joins get whitespace
std::string mixed(rng & r, const vocab_info & v, size_t n, unsigned spaced) {
    std::string out;
    out.reserve(n + 64);
    while (out.size() < n) {
        const size_t k = r.below(16);
        if (k < 8) {
            out += pick(r, k_words);
        } else if (k < 13) {
            out += pick(r, k_wide);
        } else if (k < 14 && !v.added.empty()) {
            out += v.added[r.below(v.added.size())];
        } else if (k < 15 && !v.added_cut.empty()) {
            out += v.added_cut[r.below(v.added_cut.size())];
        } else {
            out += std::to_string(r.next() % 100000);
        }
        if (r.below(8) < spaced) {
            out += pick(r, k_space);
        }
    }
    return out;
}

// n bytes with no whitespace at all: letters, digits and CJK
std::string unbroken(rng & r, size_t n, bool wide) {
    std::string out;
    out.reserve(n + 16);
    while (out.size() < n) {
        if (wide && r.below(4) != 0) {
            out += k_wide[r.below(3)];
        } else {
            out.push_back((char) ('a' + r.below(26)));
        }
    }
    return out;
}

// plain spaced words up to n bytes
std::string filler(rng & r, size_t n) {
    std::string out;
    out.reserve(n + 32);
    while (out.size() < n) {
        out += pick(r, k_words);
        out.push_back(r.below(12) == 0 ? '\n' : ' ');
    }
    out.resize(n);
    return out;
}

struct checker {
    const llama_vocab * vocab = nullptr;
    const toks_ctx    * ctx   = nullptr;
    uint64_t            bytes = 0;
    size_t              texts = 0;
    size_t              failed = 0;

    // one toks_encode call over the whole text
    bool whole(const std::string & text, bool parse_special, std::vector<llama_token> & out) const {
        const uint32_t flags = TOKS_NO_POSTPROCESS | TOKS_NO_TRUNCATE | TOKS_NO_PAD |
                               (parse_special ? TOKS_ADDED_ALL : TOKS_ADDED_NONSPECIAL);
        const uint64_t cap = toks_encode_bound(ctx, text.size()) + 8;
        const uint64_t sb  = toks_scratch_bytes(ctx, text.size(), 0);
        std::unique_ptr<uint8_t[]> scr(new uint8_t[sb]);
        if (toks_scratch_init(ctx, scr.get(), sb, 0) != 0) {
            return false;
        }
        out.resize((size_t) cap);
        const int64_t n = toks_encode(ctx, text.data(), text.size(), flags, reinterpret_cast<uint32_t *>(out.data()), cap, scr.get());
        if (n < 0 || (uint64_t) n > cap) {
            return false;
        }
        out.resize((size_t) n);
        return true;
    }

    bool same(const char * what, const std::string & text) {
        texts++;
        bytes += text.size();
        for (const bool parse_special : { true, false }) {
            std::vector<llama_token> want;
            if (!whole(text, parse_special, want)) {
                fprintf(stderr, "FAIL [%s, %zu bytes]: toks did not encode the whole text\n", what, text.size());
                failed++;
                return false;
            }
            // a buffer of exactly the right size, then one that is one id short
            std::vector<llama_token> got(want.size() + 1, -7);
            const int32_t n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), got.data(), (int32_t) want.size(), false, parse_special);
            if (n != (int32_t) want.size() || got.back() != -7 || memcmp(got.data(), want.data(), want.size() * sizeof(llama_token)) != 0) {
                size_t at = 0;
                while (at < want.size() && n >= 0 && at < (size_t) n && got[at] == want[at]) {
                    at++;
                }
                fprintf(stderr, "FAIL [%s, %zu bytes, parse_special %d]: llama_tokenize returned %d, the whole text has %zu ids; "
                        "first difference at id %zu\n", what, text.size(), (int) parse_special, n, want.size(), at);
                failed++;
                return false;
            }
            if (!want.empty()) {
                const int32_t m = llama_tokenize(vocab, text.data(), (int32_t) text.size(), got.data(), (int32_t) want.size() - 1, false, parse_special);
                if (m != -(int32_t) want.size()) {
                    fprintf(stderr, "FAIL [%s, %zu bytes]: a buffer one id short returned %d, not %d\n", what, text.size(), m,
                            -(int32_t) want.size());
                    failed++;
                    return false;
                }
            }
        }
        return true;
    }
};

std::vector<llama_token> one(const llama_vocab * vocab, const std::string & text, bool add_special, bool parse_special, int32_t & n) {
    std::vector<llama_token> ids(text.size() + 8);
    n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), ids.data(), (int32_t) ids.size(), add_special, parse_special);
    ids.resize(n < 0 ? 0 : n);
    return ids;
}

} // namespace

#define CHECK(cond, ...)                  \
    do {                                  \
        if (!(cond)) {                    \
            fprintf(stderr, "FAIL: ");    \
            fprintf(stderr, __VA_ARGS__); \
            fprintf(stderr, "\n");        \
            return 1;                     \
        }                                 \
    } while (0)

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <vocab gguf> [info]\n", argv[0]);
        return 2;
    }
    const bool info_only = argc > 2 && strcmp(argv[2], "info") == 0;

    llama_log_set([](enum ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_WARN) {
            fputs(text, stderr);
        }
    }, nullptr);
    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    CHECK(model, "failed to load %s", argv[1]);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const toks_ctx * ctx = vocab->toks_raw_ctx();
    CHECK(ctx, "the vocab is not on the toks backend");

    uint64_t chunk = 256ull << 10;
    if (const char * env = getenv("ACI_TOKS_CHUNK_BYTES")) {
        if (strtoull(env, nullptr, 10) >= 256) {
            chunk = strtoull(env, nullptr, 10);
        }
    }
    const bool production = chunk == (256ull << 10);

    vocab_info v;
    size_t longest_added = 0;
    for (uint32_t i = 0;; ++i) {
        const void * content = nullptr;
        uint64_t     len     = 0;
        uint32_t     id      = 0;
        if (toks_added(ctx, i, &content, &len, &id) < 0) {
            break;
        }
        longest_added = std::max<size_t>(longest_added, (size_t) len);
        if (len >= 2 && len <= 48 && v.added.size() < 24) {
            v.added.emplace_back(static_cast<const char *>(content), (size_t) len);
            // cut short at a character boundary
            size_t cut = (size_t) len - 1;
            while (cut > 1 && ((uint8_t) v.added.back()[cut] & 0xC0) == 0x80) {
                cut--;
            }
            v.added_cut.push_back(v.added.back().substr(0, cut));
        }
    }

    {
        const uint32_t flags = TOKS_NO_POSTPROCESS | TOKS_NO_TRUNCATE | TOKS_NO_PAD;
        rng r(1);
        const std::string sample = filler(r, 64 << 10);
        uint64_t cut = 0;
        const int64_t cuts_all  = toks_split_points(ctx, sample.data(), sample.size(), flags | TOKS_ADDED_ALL, 2, &cut, 1, nullptr);
        const int64_t cuts_nons = toks_split_points(ctx, sample.data(), sample.size(), flags | TOKS_ADDED_NONSPECIAL, 2, &cut, 1, nullptr);
        printf("%s\n  part size %llu bytes, %zu added tokens (the longest %zu bytes), certified cuts in spaced text: %s "
               "(parse_special), %s (not)\n", argv[1], (unsigned long long) chunk, v.added.size(), longest_added,
               cuts_all > 0 ? "yes" : "no", cuts_nons > 0 ? "yes" : "no");
        printf("  scratch for one call of");
        for (const uint64_t n : { 4096ull, 256ull << 10, 1ull << 20, 4ull << 20, 8ull << 20, 16ull << 20, 64ull << 20 }) {
            printf(" %llu KiB: %.1f MiB,", (unsigned long long) (n >> 10), (double) toks_scratch_bytes(ctx, n, 0) / 1048576.0);
        }
        printf("\n");
    }
    if (info_only) {
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    checker c;
    c.vocab = vocab;
    c.ctx   = ctx;
    const uint64_t fallbacks_before = llama_toks_fallback_count();

    // 1. mixed pieces at the sizes where the bridge changes what it does
    {
        std::vector<size_t> sizes = {
            1, 63, 4095, (size_t) chunk - 1, (size_t) chunk, (size_t) chunk + 1, (size_t) chunk + 1023, (size_t) chunk + 1024,
            (size_t) chunk + 1025, (size_t) chunk + 1026, (size_t) chunk + 4097, 2 * (size_t) chunk - 1, 2 * (size_t) chunk + 1025,
            3 * (size_t) chunk + 777, 5 * (size_t) chunk + 3,
        };
        if (!production) {
            sizes.push_back(40 * (size_t) chunk + 11);
        }
        uint64_t seed = 100;
        for (const size_t n : sizes) {
            for (const unsigned spaced : { 6u, 2u, 0u }) {
                rng r(seed++);
                std::string text = mixed(r, v, n, spaced);
                // the size counts: cut the text there, at a character boundary
                size_t end = std::min(n, text.size());
                while (end > 0 && end < text.size() && ((uint8_t) text[end] & 0xC0) == 0x80) {
                    end--;
                }
                text.resize(std::max<size_t>(end, 1));
                c.same("mixed", text);
            }
        }
    }

    // 2. no whitespace anywhere, up to several parts long: no cut may be invented
    {
        uint64_t seed = 200;
        for (const size_t n : { (size_t) chunk + 1, (size_t) chunk + 5000, 2 * (size_t) chunk + 99, 4 * (size_t) chunk + 1 }) {
            for (const bool wide : { false, true }) {
                rng r(seed++);
                c.same("unbroken", unbroken(r, n, wide));
            }
        }
    }

    // 3. spaced text with one unbroken run laid over the place of the first cut, shorter and longer than the
    //    distance the planner searches
    {
        uint64_t seed = 300;
        for (const size_t run : { (size_t) 600, (size_t) 3000, (size_t) 9000, (size_t) 40000 }) {
            for (const bool wide : { false, true }) {
                rng r(seed++);
                const size_t at = (size_t) chunk > run / 2 ? (size_t) chunk - run / 2 : 0;
                std::string text = filler(r, at) + unbroken(r, run, wide) + " " + filler(r, 2 * (size_t) chunk + 333);
                c.same("run over the cut", text);
            }
        }
    }

    // 4. one structure across each offset around the first place a cut is tried, and around the second
    {
        std::vector<std::string> structures = {
            "e\xcc\x81", "a\xcc\x88\xcc\xa3\xcc\x81", "\xe1\x84\x92\xe1\x85\xa1\xe1\x86\xab", "\xf0\x9f\x91\xa8\xe2\x80\x8d\xf0\x9f\x91\xa9",
            "   ", "\n\n\n", " \n \n ", "\r\n\r\n", "don't", "it's", "12345678", "...", "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e",
            "\xe2\x96\x81\xe2\x96\x81", "\xc2\xa0\xc2\xa0", "x  y", "a\n", " ", "\xef\xac\x81\xef\xac\x81",
        };
        for (size_t i = 0; i < v.added.size() && i < 6; ++i) {
            structures.push_back(v.added[i]);
            structures.push_back(v.added[i] + v.added[i]);
            structures.push_back(" " + v.added[i] + " ");
            structures.push_back(v.added_cut[i]);
        }
        uint64_t seed = 400;
        for (const std::string & s : structures) {
            // the structure starts 0 .. its length bytes before the offset, so that every byte of it sits there once
            const size_t step = production ? std::max<size_t>(1, s.size() / 3) : 1;
            for (size_t before = 0; before <= s.size(); before += step) {
                rng r(seed++);
                std::string text = filler(r, (size_t) chunk - before);
                text += s;
                text += filler(r, (size_t) chunk + 2000);
                c.same("structure over the cut", text);
            }
        }
    }

    // 5. the same text growing: every earlier answer must still be right
    {
        rng r(500);
        std::string text = mixed(r, v, (size_t) chunk - 300, 5);
        for (int turn = 0; turn < 12; ++turn) {
            text += mixed(r, v, 97 + (size_t) turn * 131, 5);
            c.same("growing", text);
        }
    }

    // 6. texts long enough for the thread pool, and the same with the pool off
    if (production) {
        uint64_t seed = 600;
        for (const size_t n : { (size_t) (2u << 20) - 1, (size_t) (2u << 20), (size_t) (2u << 20) + 1, (size_t) (5u << 20) + 12345 }) {
            rng r(seed++);
            const std::string text = mixed(r, v, n, 5).substr(0, n - 3) + "end";
            c.same("long, pool on", text);
            llama_vocab_set_tokenize_threads(vocab, 1);
            c.same("long, pool off", text);
            llama_vocab_set_tokenize_threads(vocab, 0);
        }
        // a long text whose middle cannot be cut: the pool must not be handed a part the serial path refuses
        rng r(seed++);
        const std::string text = filler(r, 1u << 20) + unbroken(r, 3u << 20, false) + " " + filler(r, 1u << 20);
        c.same("long with an unbroken middle", text);
    }

    // 7. a text that cannot be cut and needs more than 128 MiB of scratch, the size from which such texts once went
    //    to the native tokenizer: it is toks's as well
    if (production) {
        size_t n = (size_t) chunk;
        while (toks_scratch_bytes(ctx, n, 0) < (160ull << 20)) {
            n += (size_t) chunk;
        }
        rng r(650);
        c.same("unbroken, a large scratch", unbroken(r, n, true));
    }

    CHECK(c.failed == 0, "%zu texts differ from one toks_encode call", c.failed);
    CHECK(llama_toks_fallback_count() == fallbacks_before, "%llu of the texts above fell back to the native tokenizer",
          (unsigned long long) (llama_toks_fallback_count() - fallbacks_before));
    printf("  %zu texts, %.1f MiB: llama_tokenize returns the ids of one toks_encode call, no fallback\n", c.texts,
           (double) c.bytes / 1048576.0);

    // 8. llama_tokenize_batch against llama_tokenize, item by item, with buffers that fit, are short, are null
    {
        rng r(700);
        std::vector<std::string> docs;
        docs.push_back("");
        docs.push_back("a");
        for (int i = 0; i < 40; ++i) {
            docs.push_back(mixed(r, v, 1 + r.below(i % 5 == 0 ? 70000 : 3000), (unsigned) r.below(8)));
        }
        docs.push_back("");
        docs.push_back(mixed(r, v, (1u << 20) + 4096, 5));   // over the size the batch path takes
        for (const size_t n_docs : { (size_t) 1, (size_t) 3, (size_t) 4, docs.size() }) {
            for (const bool add_special : { false, true }) {
                for (const bool parse_special : { false, true }) {
                    std::vector<const char *>             ptrs(n_docs);
                    std::vector<int32_t>                  lens(n_docs);
                    std::vector<std::vector<llama_token>> bufs(n_docs);
                    std::vector<llama_token *>            dsts(n_docs);
                    std::vector<int32_t>                  caps(n_docs);
                    std::vector<int32_t>                  n_out(n_docs, 12345);
                    std::vector<int32_t>                  want_n(n_docs);
                    std::vector<std::vector<llama_token>> want(n_docs);
                    for (size_t i = 0; i < n_docs; ++i) {
                        want[i] = one(vocab, docs[i], add_special, parse_special, want_n[i]);
                        CHECK(want_n[i] >= 0, "llama_tokenize failed on a batch item");
                        ptrs[i] = docs[i].data();
                        lens[i] = (int32_t) docs[i].size();
                        switch (i % 5) {
                            case 1:  caps[i] = want_n[i] > 0 ? want_n[i] - 1 : 0; break;   // one id short
                            case 2:  caps[i] = 0; break;                                   // no room, a buffer
                            case 3:  caps[i] = -1; break;                                  // no buffer at all
                            default: caps[i] = want_n[i]; break;                           // exactly enough
                        }
                        bufs[i].assign((size_t) std::max(caps[i], 0) + 1, -7);
                        dsts[i] = caps[i] < 0 ? nullptr : bufs[i].data();
                        caps[i] = std::max(caps[i], 0);
                    }
                    llama_tokenize_batch(vocab, ptrs.data(), lens.data(), n_docs, dsts.data(), caps.data(), n_out.data(), add_special, parse_special);
                    for (size_t i = 0; i < n_docs; ++i) {
                        const int32_t single = llama_tokenize(vocab, ptrs[i], lens[i], nullptr, 0, add_special, parse_special);
                        const int32_t expect = caps[i] >= want_n[i] ? want_n[i] : -want_n[i];
                        CHECK(want_n[i] == 0 || single == -want_n[i], "llama_tokenize without a buffer returned %d for %d ids", single, want_n[i]);
                        CHECK(n_out[i] == expect, "batch of %zu, item %zu (%d bytes, room for %d): returned %d, llama_tokenize returns %d",
                              n_docs, i, lens[i], caps[i], n_out[i], expect);
                        CHECK(bufs[i].back() == -7, "batch item %zu wrote past its buffer", i);
                        if (expect >= 0) {
                            CHECK(memcmp(bufs[i].data(), want[i].data(), (size_t) expect * sizeof(llama_token)) == 0,
                                  "batch of %zu, item %zu: other ids than llama_tokenize", n_docs, i);
                        }
                    }
                }
            }
        }
        printf("  llama_tokenize_batch returns what llama_tokenize returns for each of %zu items, whatever the buffers\n", docs.size());
    }

    // 9. many threads at once, more than the bridge keeps scratches for: every answer is still the single-thread one
    {
        const int n_threads = 24;
        std::vector<std::string>              texts(n_threads);
        std::vector<std::vector<llama_token>> want(n_threads);
        for (int i = 0; i < n_threads; ++i) {
            rng r(800 + (uint64_t) i);
            texts[i] = mixed(r, v, i % 6 == 0 ? (size_t) chunk + 4000 : 200 + (size_t) i * 331, 5);
            int32_t n = 0;
            want[i] = one(vocab, texts[i], (i & 1) != 0, (i & 2) != 0, n);
        }
        std::vector<int>         bad(n_threads, 0);
        std::vector<std::thread> threads;
        for (int i = 0; i < n_threads; ++i) {
            threads.emplace_back([&, i]() {
                for (int iter = 0; iter < 20; ++iter) {
                    int32_t n = 0;
                    if (one(vocab, texts[i], (i & 1) != 0, (i & 2) != 0, n) != want[i]) {
                        bad[i]++;
                    }
                }
            });
        }
        for (auto & t : threads) {
            t.join();
        }
        CHECK(std::count(bad.begin(), bad.end(), 0) == n_threads, "threads returned other ids than one thread does");
        printf("  %d threads at once return the single-thread ids\n", n_threads);
    }

    CHECK(llama_toks_fallback_count() == fallbacks_before, "a text of the batch or thread checks fell back to the native tokenizer");

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
