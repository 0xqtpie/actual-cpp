// Judges llama_tokenize against a frozen toks challenge (tests/toks-fixtures/v1/README.md).
//
// usage: test-tokenizer-toks <challenge dir> <family> <vocab gguf> <expectation> [<reason> [<fallback>]]
//        test-tokenizer-toks --skip <reason>   (prints the reason and exits 77)
//
//   toks          the vocab must load with the toks backend and match every expected id in every mode; a planted
//                 corruption of one expected id must be caught
//   native-fails  ACI_TOKS=0: the native tokenizer must load and must miss at least one text, proving the challenge
//                 can tell the two apart
//   golden-rejects ACI_TOKS_CORRUPT_GOLDEN=1: for a vocab with golden canary probes, one wrong golden id must keep the
//                 vocab on the native tokenizer
//   embedded      as toks, and the backend must be the GGUF's embedded tokenizer.json
//                 (tests/toks-fixtures/embedded/README.md)
//   embedded-refused  the GGUF embeds a tokenizer.json that must not be used: the load must log the refusal with
//                 <reason> in it and fall back to <fallback>: "native", or "family" for the rebuilt toks route, where
//                 every id must still be exact
//   native        ACI_TOKS=0: the vocab must load with the native tokenizer
//
// The ctest wrapper (check.cmake) verifies the challenge's pinned root and checksums before this runs.

#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static std::string g_backend;
static std::string g_refusal;

static void log_capture(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    const char * key = "tokenizer backend = ";
    const char * p = strstr(text, key);
    if (p && g_backend.empty()) {
        g_backend = p + strlen(key);
        while (!g_backend.empty() && (g_backend.back() == '\n' || g_backend.back() == '\r')) {
            g_backend.pop_back();
        }
    }
    const char * refused = "embedded tokenizer.json not used (";
    const char * r = strstr(text, refused);
    if (r && g_refusal.empty()) {
        g_refusal = r + strlen(refused);
        while (!g_refusal.empty() && (g_refusal.back() == '\n' || g_refusal.back() == '\r' || g_refusal.back() == ')')) {
            g_refusal.pop_back();
        }
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static bool read_file(const std::string & path, std::vector<uint8_t> & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        return false;
    }
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

static uint32_t read_u32(const std::vector<uint8_t> & b, size_t & off) {
    uint32_t v = 0;
    memcpy(&v, b.data() + off, 4);
    off += 4;
    return v;
}

static bool read_texts(const std::string & path, std::vector<std::string> & texts) {
    std::vector<uint8_t> b;
    if (!read_file(path, b) || b.size() < 4) {
        return false;
    }
    size_t off = 0;
    const uint32_t n = read_u32(b, off);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t len = read_u32(b, off);
        texts.emplace_back(reinterpret_cast<const char *>(b.data() + off), len);
        off += len;
    }
    return off == b.size();
}

static bool read_ids(const std::string & path, size_t n, std::vector<std::vector<llama_token>> & rows) {
    std::vector<uint8_t> b;
    if (!read_file(path, b)) {
        return false;
    }
    size_t off = 0;
    rows.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t k = read_u32(b, off);
        rows[i].resize(k);
        memcpy(rows[i].data(), b.data() + off, 4ull * k);
        off += 4ull * k;
    }
    return off == b.size();
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, bool add_special, bool parse_special) {
    std::vector<llama_token> out(text.size() + 16);
    int32_t n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), out.data(), (int32_t) out.size(), add_special, parse_special);
    if (n < 0) {
        out.resize(-n);
        n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), out.data(), (int32_t) out.size(), add_special, parse_special);
    }
    out.resize(n < 0 ? 0 : n);
    return out;
}

// texts whose ids differ from the expectation
static size_t count_misses(const std::vector<std::vector<llama_token>> & got, const std::vector<std::vector<llama_token>> & want, size_t & first) {
    size_t misses = 0;
    first = SIZE_MAX;
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != want[i]) {
            if (first == SIZE_MAX) {
                first = i;
            }
            misses++;
        }
    }
    return misses;
}

int main(int argc, char ** argv) {
    // a family whose vocab is not in the tree, in a build configured without ACI_TOKS_VOCAB_DIR: ctest reports the
    // test as skipped (SKIP_RETURN_CODE), not as passed
    if (argc == 3 && strcmp(argv[1], "--skip") == 0) {
        printf("skipped: %s\n", argv[2]);
        return 77;
    }
    if (argc < 5 || argc > 7) {
        fprintf(stderr, "usage: %s <challenge dir> <family> <vocab gguf> "
                "<toks|native-fails|golden-rejects|embedded|embedded-refused|native> [<reason> [<fallback>]]\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    const std::string fam = argv[2];
    const std::string gguf = argv[3];
    const std::string expect = argv[4];
    const std::string reason = argc > 5 ? argv[5] : "";
    const std::string fallback = argc > 6 ? argv[6] : "native";
    if (expect != "toks" && expect != "native-fails" && expect != "golden-rejects" && expect != "embedded" &&
        expect != "embedded-refused" && expect != "native") {
        fprintf(stderr, "unknown expectation '%s'\n", expect.c_str());
        return 2;
    }
    if (expect == "native-fails" || expect == "golden-rejects" || expect == "native") {
        const char * key = expect == "golden-rejects" ? "ACI_TOKS_CORRUPT_GOLDEN" : "ACI_TOKS";
        const char * val = expect == "golden-rejects" ? "1" : "0";
#ifdef _WIN32
        _putenv_s(key, val);
#else
        setenv(key, val, 1);
#endif
    }

    llama_log_set(log_capture, nullptr);
    llama_backend_init();

    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(gguf.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", gguf.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<std::string> texts;
    if (!read_texts(dir + "/corpus.bin", texts)) {
        fprintf(stderr, "bad corpus\n");
        return 1;
    }

    struct mode {
        const char * name;
        bool add_special;
        bool parse_special;
    };
    const mode modes[] = {
        { "plain",         false, true  },
        { "nonspecial",    false, false },
        { "llama_default", true,  true  },
    };

    printf("%s: backend = %s, %zu texts\n", fam.c_str(), g_backend.c_str(), texts.size());

    size_t total_misses = 0;
    bool caught_plant = false;
    for (const auto & m : modes) {
        std::vector<std::vector<llama_token>> want;
        if (!read_ids(dir + "/expected/" + fam + "_" + m.name + ".bin", texts.size(), want)) {
            fprintf(stderr, "bad expected ids for %s %s\n", fam.c_str(), m.name);
            return 1;
        }
        std::vector<std::vector<llama_token>> got(texts.size());
        for (size_t i = 0; i < texts.size(); ++i) {
            got[i] = tokenize(vocab, texts[i], m.add_special, m.parse_special);
        }
        size_t first = 0;
        const size_t misses = count_misses(got, want, first);
        total_misses += misses;
        printf("  %-13s (add_special=%d, parse_special=%d): %zu/%zu exact", m.name, m.add_special, m.parse_special,
                texts.size() - misses, texts.size());
        if (misses) {
            printf(", first miss at text %zu", first);
        }
        printf("\n");

        // planted bug: one corrupted expected id must turn a match into a miss
        if (!caught_plant) {
            for (size_t i = 0; i < want.size(); ++i) {
                if (!want[i].empty() && got[i] == want[i]) {
                    want[i][want[i].size() / 2] ^= 1;
                    size_t f2 = 0;
                    caught_plant = count_misses(got, want, f2) == misses + 1;
                    break;
                }
            }
        }
    }

    llama_model_free(model);
    llama_backend_free();

    const bool embedded = g_backend.rfind("toks ", 0) == 0 && g_backend.find("embedded tokenizer.json") != std::string::npos;
    if (expect == "embedded-refused") {
        const bool refused  = !embedded && !g_refusal.empty() && g_refusal.find(reason) != std::string::npos;
        const bool rebuilt  = g_backend.rfind("toks ", 0) == 0 && g_backend.find("family ") != std::string::npos;
        const bool fell     = fallback == "family" ? rebuilt && total_misses == 0 : g_backend.rfind("native", 0) == 0;
        printf("%s: embedded tokenizer.json %s (%s), fallback to %s %s\n", fam.c_str(),
                refused ? "refused" : "NOT REFUSED as expected", g_refusal.c_str(),
                fallback == "family" ? "the rebuilt toks route with every id exact" : "native", fell ? "as expected" : "DID NOT HAPPEN");
        return refused && fell ? 0 : 1;
    }
    if (expect == "native") {
        const bool on_native = g_backend.rfind("native", 0) == 0;
        printf("%s: native backend %s\n", fam.c_str(), on_native ? "loaded" : "NOT loaded");
        return on_native ? 0 : 1;
    }
    if (expect == "toks" || expect == "embedded") {
        const bool on_toks = expect == "embedded" ? embedded : g_backend.rfind("toks ", 0) == 0;
        printf("%s: %s, %s, planted corruption %s\n", fam.c_str(),
                on_toks ? "toks backend" : "NOT on the toks backend",
                total_misses == 0 ? "every id exact" : "MISSES",
                caught_plant ? "caught" : "NOT CAUGHT");
        return on_toks && total_misses == 0 && caught_plant ? 0 : 1;
    }

    const bool on_native = g_backend.rfind("native", 0) == 0;
    if (expect == "golden-rejects") {
        printf("%s: corrupted golden canary %s\n", fam.c_str(), on_native ? "kept the native backend" : "DID NOT reject toks");
        return on_native ? 0 : 1;
    }
    printf("%s: native backend %s, %zu misses (the challenge must reject it)\n", fam.c_str(),
            on_native ? "loaded" : "NOT loaded", total_misses);
    return on_native && total_misses > 0 ? 0 : 1;
}
