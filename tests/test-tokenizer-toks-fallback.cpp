// A text toks does not encode is tokenized natively: it must be counted and reported, never silent.
//
// usage: test-tokenizer-toks-fallback <vocab gguf> <same|differs>
//
// Run with ACI_TOKS_FALLBACK_OVER_BYTES=96 (the ctest entries set it): every text over 96 bytes takes the native path
// as if toks had failed on it. The vocab must load on the toks backend. Then:
//   - a short text is encoded by toks: no fallback is counted or logged
//   - a long text falls back: the counter (llama_toks_fallback_count) goes up by one and a warning names the size and
//     the reason
//   - of 100 more, only those numbered by a power of two are logged, and all are counted
//   - the long texts of a llama_tokenize_batch call and of the library's own vector form are counted the same way
//   same     the native ids of the long text must be those toks returns for it (a byte-level BPE vocab)
//   differs  they must not be, and the warning must say that they can differ from Hugging Face's (a WordPiece vocab
//            served from its embedded tokenizer.json)

#include "../src/llama-toks.h"
#include "../src/llama-vocab.h"

#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::string              g_backend;
static std::vector<std::string> g_warnings;

static void log_capture(enum ggml_log_level, const char * text, void *) {
    const char * key = "tokenizer backend = ";
    const char * p = strstr(text, key);
    if (p && g_backend.empty()) {
        g_backend = p + strlen(key);
    }
    if (strstr(text, "toks did not encode a text")) {
        g_warnings.push_back(text);
    }
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    std::vector<llama_token> ids(text.size() + 16);
    const int n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), ids.data(), (int32_t) ids.size(), false, true);
    ids.resize(n < 0 ? 0 : n);
    return ids;
}

#define CHECK(cond, ...)                 \
    do {                                 \
        if (!(cond)) {                   \
            fprintf(stderr, __VA_ARGS__); \
            fprintf(stderr, "\n");       \
            return 1;                    \
        }                                \
    } while (0)

int main(int argc, char ** argv) {
    if (argc != 3 || (strcmp(argv[2], "same") != 0 && strcmp(argv[2], "differs") != 0)) {
        fprintf(stderr, "usage: %s <vocab gguf> <same|differs>\n", argv[0]);
        return 2;
    }
    const bool differs = strcmp(argv[2], "differs") == 0;
    const char * over = getenv("ACI_TOKS_FALLBACK_OVER_BYTES");
    CHECK(over && strcmp(over, "96") == 0, "run with ACI_TOKS_FALLBACK_OVER_BYTES=96");

    llama_log_set(log_capture, nullptr);
    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    CHECK(model, "failed to load %s", argv[1]);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    CHECK(g_backend.rfind("toks ", 0) == 0, "the vocab is not on the toks backend: %s", g_backend.c_str());

    const uint64_t before = llama_toks_fallback_count();
    const std::string short_text = "unaffable unwanted WORDS, naive cafe";
    const std::string word = " H\xc3\xa9llo W\xc3\xb6rld na\xc3\xafve caf\xc3\xa9 \xc3\x80\xc3\x89\xc3\x8e pneumonoultramicroscopicsilicovolcanoconiosis";
    // differs: a word over WordPiece's 100 characters is [UNK] (id 100 in this vocab) for Hugging Face and for toks
    // (text 177 of tests/toks-fixtures/embedded has 300 of them), and pieces for the native tokenizer
    const std::string long_text = differs ? std::string(150, 'x') : word + word;
    CHECK(short_text.size() <= 96 && word.size() <= 96 && long_text.size() > 96, "bad test texts");

    const std::vector<llama_token> short_ids = tokenize(vocab, short_text);
    CHECK(!short_ids.empty() && llama_toks_fallback_count() == before && g_warnings.empty(),
          "a text toks encodes was counted or reported as a fallback");

    // same: what toks returns for the long text. Its halves are under the limit and, split before a space,
    // concatenate to it
    std::vector<llama_token> by_toks = { 100 };
    if (!differs) {
        by_toks = tokenize(vocab, word);
        const std::vector<llama_token> again = tokenize(vocab, word);
        by_toks.insert(by_toks.end(), again.begin(), again.end());
    }
    CHECK(llama_toks_fallback_count() == before, "a text under the limit fell back");

    const std::vector<llama_token> native_ids = tokenize(vocab, long_text);
    CHECK(llama_toks_fallback_count() == before + 1, "the fallback was not counted");
    CHECK(g_warnings.size() == 1, "the fallback logged %zu warnings, not one", g_warnings.size());
    const std::string size = "a text of " + std::to_string(long_text.size()) + " bytes";
    CHECK(g_warnings[0].find(size) != std::string::npos && g_warnings[0].find("ACI_TOKS_FALLBACK_OVER_BYTES") != std::string::npos &&
          g_warnings[0].find("tokenized natively") != std::string::npos,
          "the warning does not name the size and the reason: %s", g_warnings[0].c_str());
    const bool says_differs = g_warnings[0].find("can differ from Hugging Face's") != std::string::npos;
    CHECK(says_differs == differs, "the warning %s that native ids can differ: %s", differs ? "does not say" : "says",
          g_warnings[0].c_str());
    CHECK(!native_ids.empty() && (native_ids != by_toks) == differs, "the native ids of the long text %s toks's",
          differs ? "are" : "are not");

    for (int i = 0; i < 100; ++i) {
        tokenize(vocab, long_text + std::to_string(i));
    }
    CHECK(llama_toks_fallback_count() == before + 101, "101 fallbacks were counted as %llu",
          (unsigned long long) (llama_toks_fallback_count() - before));
    // logged: fallbacks 1, 2, 3, then 4, 8, 16, 32, 64 (when this process had none before the test)
    size_t want = 0;
    for (uint64_t n = before + 1; n <= before + 101; ++n) {
        want += llama_toks_fallback_logged(n) ? 1 : 0;
    }
    CHECK(g_warnings.size() == want && (before != 0 || want == 8), "%zu warnings for 101 fallbacks, expected %zu",
          g_warnings.size(), want);

    // every way into the tokenizer counts: the batch call item by item, and the vector form the library uses itself
    {
        const uint64_t base = llama_toks_fallback_count();
        std::vector<std::string> docs = { short_text, long_text + "a", "", long_text + "b", word, long_text + "c", short_text, long_text + "d" };
        std::vector<const char *>             ptrs;
        std::vector<int32_t>                  lens;
        std::vector<std::vector<llama_token>> bufs(docs.size());
        std::vector<llama_token *>            dsts;
        std::vector<int32_t>                  caps;
        std::vector<int32_t>                  n_out(docs.size(), -1);
        for (size_t i = 0; i < docs.size(); ++i) {
            bufs[i].resize(docs[i].size() + 16);
            ptrs.push_back(docs[i].data());
            lens.push_back((int32_t) docs[i].size());
            dsts.push_back(bufs[i].data());
            caps.push_back((int32_t) bufs[i].size());
        }
        llama_tokenize_batch(vocab, ptrs.data(), lens.data(), docs.size(), dsts.data(), caps.data(), n_out.data(), false, true);
        CHECK(llama_toks_fallback_count() == base + 4, "a batch with 4 long texts counted %llu fallbacks",
              (unsigned long long) (llama_toks_fallback_count() - base));
        for (size_t i = 0; i < docs.size(); ++i) {
            bufs[i].resize(n_out[i] < 0 ? 0 : n_out[i]);
            CHECK(n_out[i] >= 0 && bufs[i] == tokenize(vocab, docs[i]), "batch item %zu differs from llama_tokenize", i);
        }
        const uint64_t base_vector = llama_toks_fallback_count();
        const std::vector<llama_token> by_vector = vocab->tokenize(long_text, false, true);
        CHECK(llama_toks_fallback_count() == base_vector + 1, "the vector form did not count its fallback");
        CHECK(by_vector == native_ids, "the vector form returned other ids than llama_tokenize for the long text");
        CHECK(vocab->tokenize(short_text, false, true) == short_ids && llama_toks_fallback_count() == base_vector + 1,
              "the vector form fell back on a text toks encodes");
    }

    printf("%s: backend = %s\n101 fallbacks counted, %zu reported; native ids %s toks's on the long text\n", argv[1],
           g_backend.c_str(), g_warnings.size(), differs ? "differ from" : "equal");
    printf("first report: %s", g_warnings[0].c_str());
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
