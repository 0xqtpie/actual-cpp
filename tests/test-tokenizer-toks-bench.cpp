// Benchmark comparing direct toks_encode, llama_tokenize through the toks bridge, and native llama_tokenize (ACI_TOKS=0).
// Measures cold / pass / warm states across input sizes (64 B .. 16 MiB), model load time, resident memory,
// a growing multi-turn chat workload on one thread and on the server's real httplib::ThreadPool, and batch/long inputs.
//
// Usage:
//   test-tokenizer-toks-bench --gguf <vocab.gguf> [--toks-json <tokenizer.json>] --name <label>
//       --corpus <name:f1,f2,...> [--other <f1,f2,...>]
//       [--sizes 64,512,4096,32768,1048576,16777216] [--reps 5] [--native-reps 3]
//       [--no-native] [--common] [--chat] [--batch] [--load-reps 3] [--http-threads N] [--par-threads N]
//       [--concurrent 1,8,16,200] [--concurrent-doc-bytes 4096]

#include "common.h"
#include "gguf.h"
#include "llama.h"
#include "../src/llama-toks.h"
#include "../src/llama-vocab.h"
#include "toks.h"
#include "toks-scr-inspect.h"

#ifdef LLAMA_TOKS_BENCH_HTTPLIB
#include <cpp-httplib/httplib.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <iterator>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_time.h>
#elif defined(__linux__)
#include <time.h>
#include <unistd.h>
#endif

#if !defined(_WIN32)
#include <stdlib.h>
#endif

namespace {

uint64_t now_ns() {
#if defined(__APPLE__)
    static mach_timebase_info_data_t tb = { 0, 0 };
    if (tb.denom == 0) {
        mach_timebase_info(&tb);
    }
    return (uint64_t) ((__uint128_t) mach_absolute_time() * tb.numer / tb.denom);
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t) t.tv_sec * 1000000000ull + (uint64_t) t.tv_nsec;
#endif
}

double measure_ghz() {
    uint64_t x = 0;
    const uint64_t iters = 20000000;
    const uint64_t a = now_ns();
    for (uint64_t i = 0; i < iters; ++i) {
#if defined(__aarch64__)
        __asm__ volatile(
            "add %0, %0, #1\n\tadd %0, %0, #1\n\tadd %0, %0, #1\n\tadd %0, %0, #1\n\t"
            "add %0, %0, #1\n\tadd %0, %0, #1\n\tadd %0, %0, #1\n\tadd %0, %0, #1"
            : "+r"(x));
#elif defined(__x86_64__)
        __asm__ volatile(
            "add $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\t"
            "add $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0"
            : "+r"(x));
#else
        x += 8;
#endif
    }
    const uint64_t d = now_ns() - a;
    return d > 0 ? (double) (8 * iters) / (double) d : 0.0;
}

double loadavg_1m() {
#if !defined(_WIN32)
    double avg[3] = { -1.0, -1.0, -1.0 };
    if (getloadavg(avg, 3) >= 1) {
        return avg[0];
    }
#endif
    return -1.0;
}

uint64_t current_rss_bytes() {
#if defined(__APPLE__)
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t) &info, &count) == KERN_SUCCESS) {
        return (uint64_t) info.resident_size;
    }
    return 0;
#elif defined(__linux__)
    FILE * f = fopen("/proc/self/statm", "r");
    if (!f) {
        return 0;
    }
    unsigned long long size = 0, resident = 0;
    const int got = fscanf(f, "%llu %llu", &size, &resident);
    fclose(f);
    if (got == 2) {
        return (uint64_t) resident * (uint64_t) sysconf(_SC_PAGESIZE);
    }
    return 0;
#else
    return 0;
#endif
}

// minimal SHA-256 for exactness and corpus receipts
struct sha256_ctx {
    uint32_t st[8];
    uint64_t nbits;
    uint8_t  buf[64];
    size_t   blen;
};

static inline uint32_t rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32 - n));
}

void sha256_init(sha256_ctx * c) {
    c->st[0] = 0x6a09e667u; c->st[1] = 0xbb67ae85u; c->st[2] = 0x3c6ef372u; c->st[3] = 0xa54ff53au;
    c->st[4] = 0x510e527fu; c->st[5] = 0x9b05688cu; c->st[6] = 0x1f83d9abu; c->st[7] = 0x5be0cd19u;
    c->nbits = 0;
    c->blen  = 0;
}

void sha256_block(sha256_ctx * c, const uint8_t b[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t) b[4*i] << 24) | ((uint32_t) b[4*i+1] << 16) |
               ((uint32_t) b[4*i+2] << 8) | (uint32_t) b[4*i+3];
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
        const uint32_t s1 = rotr32(w[i-2], 17) ^ rotr32(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a = c->st[0], b0 = c->st[1], c0 = c->st[2], d = c->st[3];
    uint32_t e = c->st[4], f = c->st[5], g = c->st[6], h = c->st[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = h + S1 + ch + k[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b0) ^ (a & c0) ^ (b0 & c0);
        const uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1; d = c0; c0 = b0; b0 = a; a = t1 + t2;
    }
    c->st[0] += a; c->st[1] += b0; c->st[2] += c0; c->st[3] += d;
    c->st[4] += e; c->st[5] += f;  c->st[6] += g;  c->st[7] += h;
}

void sha256_update(sha256_ctx * c, const void * data, size_t len) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    c->nbits += (uint64_t) len * 8;
    while (len > 0) {
        const size_t take = std::min<size_t>(len, 64 - c->blen);
        memcpy(c->buf + c->blen, p, take);
        c->blen += take;
        p += take;
        len -= take;
        if (c->blen == 64) {
            sha256_block(c, c->buf);
            c->blen = 0;
        }
    }
}

std::string sha256_final_hex(sha256_ctx * c) {
    c->buf[c->blen++] = 0x80;
    if (c->blen > 56) {
        memset(c->buf + c->blen, 0, 64 - c->blen);
        sha256_block(c, c->buf);
        c->blen = 0;
    }
    memset(c->buf + c->blen, 0, 56 - c->blen);
    for (int i = 0; i < 8; ++i) {
        c->buf[56 + i] = (uint8_t) (c->nbits >> (56 - 8 * i));
    }
    sha256_block(c, c->buf);
    char hex[65];
    for (int i = 0; i < 8; ++i) {
        snprintf(hex + 8 * i, 9, "%08x", c->st[i]);
    }
    return std::string(hex, 64);
}

std::string sha256_hex(const void * data, size_t len) {
    sha256_ctx c;
    sha256_init(&c);
    sha256_update(&c, data, len);
    return sha256_final_hex(&c);
}

std::vector<std::string> split_csv(const std::string & s) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t comma = s.find(',', pos);
        if (comma == std::string::npos) {
            if (pos < s.size()) {
                out.push_back(s.substr(pos));
            }
            break;
        }
        out.push_back(s.substr(pos, comma - pos));
        pos = comma + 1;
    }
    return out;
}

std::string read_files_concat(const std::vector<std::string> & paths) {
    std::string out;
    for (const auto & p : paths) {
        std::ifstream f(p, std::ios::binary);
        if (!f) {
            fprintf(stderr, "error: cannot open corpus file %s\n", p.c_str());
            exit(1);
        }
        f.seekg(0, std::ios::end);
        const std::streamoff sz = f.tellg();
        f.seekg(0, std::ios::beg);
        const size_t old = out.size();
        out.resize(old + (size_t) sz);
        if (sz > 0 && !f.read(&out[old], sz)) {
            fprintf(stderr, "error: short read on %s\n", p.c_str());
            exit(1);
        }
    }
    return out;
}

// Expand a corpus deterministically to at least min_bytes without creating identical 32 KiB duplicate segments
// (so a single-pass encode over 16 MiB does not get spurious segment-memo hits when split into chunks).
std::string expand_corpus_nonrepeating(const std::string & src, size_t min_bytes) {
    if (src.size() >= min_bytes) {
        return src;
    }
    std::vector<std::pair<size_t, size_t>> lines;
    size_t pos = 0;
    while (pos < src.size()) {
        size_t nl = src.find('\n', pos);
        if (nl == std::string::npos) {
            lines.emplace_back(pos, src.size() - pos);
            break;
        }
        lines.emplace_back(pos, nl + 1 - pos);
        pos = nl + 1;
    }
    std::string out = src;
    out.reserve(min_bytes + 4096);
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    auto next_u64 = [&]() {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 0x2545f4914f6cdd1dull;
    };
    while (out.size() < min_bytes) {
        std::vector<size_t> idx(lines.size());
        std::iota(idx.begin(), idx.end(), 0);
        for (size_t i = idx.size(); i > 1; --i) {
            const size_t j = next_u64() % i;
            std::swap(idx[i - 1], idx[j]);
        }
        for (const size_t k : idx) {
            out.append(src.data() + lines[k].first, lines[k].second);
            if (out.size() >= min_bytes) {
                break;
            }
        }
    }
    return out;
}

struct chunk_slice {
    size_t off;
    size_t len;
};

// Cut buffer into chunks targeting chunk_bytes, never splitting a UTF-8 code point.
// For 4 KiB and 32 KiB, break after the first '\n' at or past chunk_bytes (matching toks e2e.c, capped at +1024 B).
// For 1 MiB and 16 MiB, emit one whole chunk of chunk_bytes (extended to UTF-8 boundary) to measure single-call speed.
std::vector<chunk_slice> make_chunks(const std::string & buf, size_t chunk_bytes) {
    std::vector<chunk_slice> out;
    if (chunk_bytes >= (1u << 20)) {
        size_t e = std::min(buf.size(), chunk_bytes);
        while (e < buf.size() && ((uint8_t) buf[e] & 0xc0u) == 0x80u) {
            ++e;
        }
        out.push_back({ 0, e });
        return out;
    }
    size_t p = 0;
    while (p < buf.size()) {
        size_t e = std::min(buf.size(), p + chunk_bytes);
        if (chunk_bytes >= 4096 && e < buf.size()) {
            const size_t nl_limit = std::min(buf.size(), e + 1024);
            size_t q = e;
            while (q < nl_limit && buf[q - 1] != '\n') {
                ++q;
            }
            if (q < nl_limit || (q == nl_limit && buf[q - 1] == '\n')) {
                e = q;
            }
        }
        while (e < buf.size() && ((uint8_t) buf[e] & 0xc0u) == 0x80u) {
            ++e;
        }
        out.push_back({ p, e - p });
        p = e;
    }
    return out;
}

struct stats_summary {
    double min_s    = 0.0;
    double med_s    = 0.0;
    double max_s    = 0.0;
    double spread_p = 0.0;
    std::vector<double> reps_s;
};

stats_summary summarize(std::vector<double> v) {
    stats_summary s;
    s.reps_s = v;
    if (v.empty()) {
        return s;
    }
    std::sort(v.begin(), v.end());
    s.min_s = v.front();
    s.max_s = v.back();
    s.med_s = v.size() % 2 == 1 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    s.spread_p = s.med_s > 0.0 ? (s.max_s - s.min_s) / s.med_s * 100.0 : 0.0;
    return s;
}

std::string fmt_reps(const std::vector<double> & reps) {
    std::ostringstream os;
    for (size_t i = 0; i < reps.size(); ++i) {
        if (i) {
            os << ',';
        }
        char b[32];
        snprintf(b, sizeof(b), "%.6f", reps[i]);
        os << b;
    }
    return os.str();
}

const char * tier_name(uint32_t tier) {
    switch (tier) {
        case TOKS_TIER_SCALAR: return "scalar";
        case TOKS_TIER_NEON:   return "neon";
        case TOKS_TIER_AVX2:   return "avx2";
        case TOKS_TIER_AVX512: return "avx512";
        default:               return "unknown";
    }
}

void set_env_var(const char * key, const char * val) {
#if defined(_WIN32)
    _putenv_s(key, val ? val : "");
#else
    if (val) {
        setenv(key, val, 1);
    } else {
        unsetenv(key);
    }
#endif
}

static std::string g_captured_backend;

void quiet_log(enum ggml_log_level level, const char * text, void *) {
    const char * key = "tokenizer backend = ";
    const char * p = strstr(text, key);
    if (p && g_captured_backend.empty()) {
        g_captured_backend = p + strlen(key);
        while (!g_captured_backend.empty() && (g_captured_backend.back() == '\n' || g_captured_backend.back() == '\r')) {
            g_captured_backend.pop_back();
        }
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

// Extract embedded tokenizer.huggingface.json from a GGUF if present.
bool extract_embedded_json(const std::string & gguf_path, std::string & out) {
    gguf_init_params gp = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    gguf_context * g = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!g) {
        return false;
    }
    const int64_t id = gguf_find_key(g, "tokenizer.huggingface.json");
    bool ok = false;
    if (id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_STRING) {
        out = gguf_get_val_str(g, id);
        ok = true;
    }
    gguf_free(g);
    return ok;
}

struct direct_ctx_holder {
    toks_ctx * ctx   = nullptr;
    bool       owned = false;
    ~direct_ctx_holder() {
        if (owned && ctx) {
            toks_unload(ctx);
        }
    }
};

struct chat_turn {
    struct part {
        std::string text;
        bool        parse_special;
    };
    std::string       whole;
    std::vector<part> parts;
};

// Build a realistic growing 20-turn coding-assistant conversation from corpus text.
// Turn k contains the system prompt + tool schema + all user/assistant turns 0..k.
std::vector<chat_turn> build_chat_turns(const std::string & corpus, const llama_vocab * vocab) {
    std::string text = expand_corpus_nonrepeating(corpus, 128u << 10);
    // Pick special markers that exist in this vocab (if any), else standard ChatML text.
    std::string im_start = "<|im_start|>";
    std::string im_end   = "<|im_end|>";
    if (vocab->text_to_token(im_start) == LLAMA_TOKEN_NULL) {
        if (vocab->text_to_token("<|turn>") != LLAMA_TOKEN_NULL) {
            im_start = "<|turn>";
            im_end   = "<turn|>";
        } else if (vocab->text_to_token("<start_of_turn>") != LLAMA_TOKEN_NULL) {
            im_start = "<start_of_turn>";
            im_end   = "<end_of_turn>";
        } else if (vocab->text_to_token("<|start_header_id|>") != LLAMA_TOKEN_NULL) {
            im_start = "<|start_header_id|>";
            im_end   = "<|eot_id|>";
        } else if (vocab->text_to_token("<\xef\xbd\x9cUser\xef\xbd\x9c>") != LLAMA_TOKEN_NULL) {
            im_start = "<\xef\xbd\x9cUser\xef\xbd\x9c>";
            im_end   = "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>";
        }
    }

    size_t cursor = 0;
    auto take_utf8 = [&](size_t n) {
        size_t s = cursor;
        size_t e = std::min(text.size(), s + n);
        while (e < text.size() && ((uint8_t) text[e] & 0xc0u) == 0x80u) {
            ++e;
        }
        cursor = e;
        return text.substr(s, e - s);
    };

    std::string sys_body =
        "You are a helpful software engineering assistant.\n"
        "# Tools\n"
        "{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"path\":{\"type\":\"string\"},\"offset\":{\"type\":\"integer\"},\"limit\":{\"type\":\"integer\"}},"
        "\"required\":[\"path\"]}}}\n"
        "{\"type\":\"function\",\"function\":{\"name\":\"edit_file\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"path\":{\"type\":\"string\"},\"old\":{\"type\":\"string\"},\"new\":{\"type\":\"string\"}},"
        "\"required\":[\"path\",\"old\",\"new\"]}}}\n\n";
    sys_body += take_utf8(3600);

    std::vector<chat_turn> turns;
    std::vector<chat_turn::part> running_parts;
    running_parts.push_back({ im_start + "system\n" + sys_body + im_end + "\n", true });

    const size_t user_sizes[20] = {
        420, 680, 950, 512, 1400, 620, 880, 1100, 480, 1600,
        740, 920, 560, 1300, 820, 1050, 640, 1500, 780, 1200
    };
    const size_t asst_sizes[20] = {
        900, 1200, 1600, 850, 2100, 1100, 1450, 1800, 950, 2400,
        1150, 1500, 1050, 1950, 1350, 1700, 1100, 2200, 1400, 1850
    };

    for (int t = 0; t < 20; ++t) {
        running_parts.push_back({ im_start + "user\n", true });
        running_parts.push_back({ take_utf8(user_sizes[t]), false });
        running_parts.push_back({ im_end + "\n" + im_start + "assistant\n", true });

        chat_turn ct;
        ct.parts = running_parts;
        for (const auto & p : ct.parts) {
            ct.whole += p.text;
        }
        turns.push_back(std::move(ct));

        // Append assistant reply for next turn's history
        running_parts.push_back({ take_utf8(asst_sizes[t]), false });
        running_parts.push_back({ im_end + "\n", true });
    }
    return turns;
}

struct corpus_spec {
    std::string              name;
    std::vector<std::string> files;
};

} // namespace

int main(int argc, char ** argv) {
    std::string gguf_path;
    std::string toks_json_path;
    std::string label;
    std::vector<corpus_spec> corpora;
    std::vector<std::string> other_files;
    std::vector<size_t> sizes = { 64, 512, 4096, 32768, 1048576, 16777216 };
    int reps        = 5;
    int native_reps = 3;
    int load_reps   = 3;
    int http_threads = std::max(8, (int) std::thread::hardware_concurrency() - 1);
    int par_threads  = 0;
    int tok_threads  = 0;
    bool run_native = true;
    bool run_common = false;
    bool run_chat   = false;
    bool run_batch  = false;
    bool parse_special = true;
    std::vector<int> conc_threads;
    size_t conc_doc_bytes = 4096;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_val = [&](const char * opt) -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", opt);
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--gguf") {
            gguf_path = need_val("--gguf");
        } else if (a == "--toks-json") {
            toks_json_path = need_val("--toks-json");
        } else if (a == "--name") {
            label = need_val("--name");
        } else if (a == "--corpus") {
            const std::string spec = need_val("--corpus");
            const size_t colon = spec.find(':');
            corpus_spec cs;
            if (colon != std::string::npos) {
                cs.name  = spec.substr(0, colon);
                cs.files = split_csv(spec.substr(colon + 1));
            } else {
                cs.name  = "corpus";
                cs.files = split_csv(spec);
            }
            corpora.push_back(std::move(cs));
        } else if (a == "--other") {
            other_files = split_csv(need_val("--other"));
        } else if (a == "--sizes") {
            sizes.clear();
            for (const auto & tok : split_csv(need_val("--sizes"))) {
                sizes.push_back(strtoull(tok.c_str(), nullptr, 10));
            }
        } else if (a == "--reps") {
            reps = atoi(need_val("--reps").c_str());
        } else if (a == "--native-reps") {
            native_reps = atoi(need_val("--native-reps").c_str());
        } else if (a == "--load-reps") {
            load_reps = atoi(need_val("--load-reps").c_str());
        } else if (a == "--http-threads") {
            http_threads = atoi(need_val("--http-threads").c_str());
        } else if (a == "--par-threads") {
            par_threads = atoi(need_val("--par-threads").c_str());
        } else if (a == "--tokenize-threads") {
            tok_threads = atoi(need_val("--tokenize-threads").c_str());
        } else if (a == "--no-native") {
            run_native = false;
        } else if (a == "--common") {
            run_common = true;
        } else if (a == "--chat") {
            run_chat = true;
        } else if (a == "--batch") {
            run_batch = true;
        } else if (a == "--concurrent") {
            std::stringstream ss(need_val("--concurrent"));
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (atoi(item.c_str()) > 0) {
                    conc_threads.push_back(atoi(item.c_str()));
                }
            }
        } else if (a == "--concurrent-doc-bytes") {
            conc_doc_bytes = (size_t) strtoull(need_val("--concurrent-doc-bytes").c_str(), nullptr, 10);
        } else if (a == "--parse-special") {
            parse_special = atoi(need_val("--parse-special").c_str()) != 0;
        } else {
            fprintf(stderr, "unknown option: %s\n", a.c_str());
            return 2;
        }
    }

    if (gguf_path.empty() || corpora.empty()) {
        fprintf(stderr, "usage: %s --gguf <vocab.gguf> [--toks-json <tokenizer.json>] --corpus <name:f1,f2,...> [options]\n", argv[0]);
        return 2;
    }
    if (label.empty()) {
        label = gguf_path;
    }

    llama_log_set(quiet_log, nullptr);
    llama_backend_init();

    // ---- 1. Load time measurement --------------------------------------------------------------------
    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;

    std::string embedded_json;
    const bool has_embedded_json = extract_embedded_json(gguf_path, embedded_json);

    std::vector<double> load_direct_s, load_bridge_s, load_native_s;
    for (int r = 0; r < load_reps; ++r) {
        if (!toks_json_path.empty() || has_embedded_json) {
            toks_ctx * c = nullptr;
            const uint64_t t0 = now_ns();
            const int64_t rc = !toks_json_path.empty()
                ? toks_load(&c, toks_json_path.c_str(), nullptr)
                : toks_load_mem_copy(&c, embedded_json.data(), embedded_json.size(), nullptr);
            const uint64_t dt = now_ns() - t0;
            if (rc != 0) {
                fprintf(stderr, "error: direct toks_load failed (%lld)\n", (long long) rc);
                return 1;
            }
            load_direct_s.push_back((double) dt * 1e-9);
            toks_unload(c);
        }
        set_env_var("ACI_TOKS", nullptr);
        {
            const uint64_t t0 = now_ns();
            llama_model * m = llama_model_load_from_file(gguf_path.c_str(), mparams);
            const uint64_t dt = now_ns() - t0;
            if (!m) {
                fprintf(stderr, "error: failed to load %s\n", gguf_path.c_str());
                return 1;
            }
            load_bridge_s.push_back((double) dt * 1e-9);
            llama_model_free(m);
        }
        if (run_native) {
            set_env_var("ACI_TOKS", "0");
            const uint64_t t0 = now_ns();
            llama_model * m = llama_model_load_from_file(gguf_path.c_str(), mparams);
            const uint64_t dt = now_ns() - t0;
            if (!m) {
                fprintf(stderr, "error: failed to load native %s\n", gguf_path.c_str());
                return 1;
            }
            load_native_s.push_back((double) dt * 1e-9);
            llama_model_free(m);
        }
    }

    // Load persistent models for timing
    set_env_var("ACI_TOKS", nullptr);
    g_captured_backend.clear();
    llama_model * model_toks = llama_model_load_from_file(gguf_path.c_str(), mparams);
    if (!model_toks) {
        fprintf(stderr, "error: failed to load %s\n", gguf_path.c_str());
        return 1;
    }
    const llama_vocab * vocab_toks = llama_model_get_vocab(model_toks);
    const std::string backend_toks = g_captured_backend;
    if (vocab_toks->toks_raw_ctx() == nullptr) {
        fprintf(stderr, "error: %s did not activate toks backend (got: %s)\n", gguf_path.c_str(), backend_toks.c_str());
        return 1;
    }
    if (tok_threads > 0) {
        llama_vocab_set_tokenize_threads(vocab_toks, tok_threads);
    }

    llama_model * model_native = nullptr;
    const llama_vocab * vocab_native = nullptr;
    if (run_native) {
        set_env_var("ACI_TOKS", "0");
        model_native = llama_model_load_from_file(gguf_path.c_str(), mparams);
        if (!model_native) {
            fprintf(stderr, "error: failed to load native %s\n", gguf_path.c_str());
            return 1;
        }
        vocab_native = llama_model_get_vocab(model_native);
        set_env_var("ACI_TOKS", nullptr);
    }

    direct_ctx_holder direct_holder;
    if (!toks_json_path.empty()) {
        if (toks_load(&direct_holder.ctx, toks_json_path.c_str(), nullptr) != 0) {
            fprintf(stderr, "error: toks_load(%s) failed\n", toks_json_path.c_str());
            return 1;
        }
        direct_holder.owned = true;
    } else if (has_embedded_json) {
        if (toks_load_mem_copy(&direct_holder.ctx, embedded_json.data(), embedded_json.size(), nullptr) != 0) {
            fprintf(stderr, "error: toks_load_mem_copy(embedded) failed\n");
            return 1;
        }
        direct_holder.owned = true;
    } else {
        direct_holder.ctx   = const_cast<toks_ctx *>(vocab_toks->toks_raw_ctx());
        direct_holder.owned = false;
    }

    toks_info tinfo = {};
    tinfo.size = sizeof(tinfo);
    toks_get_info(direct_holder.ctx, &tinfo);

    const uint32_t direct_flags = TOKS_NO_POSTPROCESS | TOKS_NO_TRUNCATE | TOKS_NO_PAD |
                                  (parse_special ? TOKS_ADDED_ALL : TOKS_ADDED_NONSPECIAL);

    const double ghz0 = measure_ghz();
    printf("META vocab=%s tier=%s toks_ver=%s backend=\"%s\" parse_special=%d ghz0=%.3f load1m=%.2f rss_mib=%.2f\n",
           label.c_str(), tier_name(tinfo.tier), toks_version(), backend_toks.c_str(),
           parse_special ? 1 : 0, ghz0, loadavg_1m(), (double) current_rss_bytes() / 1048576.0);

    if (load_reps > 0) {
        const auto sb = summarize(load_bridge_s);
        const auto sn = summarize(load_native_s);
        const auto sd = summarize(load_direct_s);
        printf("LOAD vocab=%s direct_med_ms=%.2f direct_min_ms=%.2f bridge_med_ms=%.2f bridge_min_ms=%.2f bridge_max_ms=%.2f "
               "native_med_ms=%.2f native_min_ms=%.2f delta_toks_ms=%.2f\n",
               label.c_str(),
               sd.med_s * 1e3, sd.min_s * 1e3,
               sb.med_s * 1e3, sb.min_s * 1e3, sb.max_s * 1e3,
               sn.med_s * 1e3, sn.min_s * 1e3,
               run_native ? (sb.med_s - sn.med_s) * 1e3 : 0.0);
    }

    std::string other_text;
    std::vector<chunk_slice> other_chunks;
    if (!other_files.empty()) {
        other_text   = read_files_concat(other_files);
        other_chunks = make_chunks(other_text, 4096);
    }

    // ---- 2. Per-(corpus, size) benchmark across cold / pass / warm -----------------------------------
    for (const auto & cs : corpora) {
        const std::string raw_corpus = read_files_concat(cs.files);
        const std::string raw_sha = sha256_hex(raw_corpus.data(), raw_corpus.size());
        printf("CORPUS name=%s raw_bytes=%zu raw_sha=%.16s\n", cs.name.c_str(), raw_corpus.size(), raw_sha.c_str());

        for (const size_t sz : sizes) {
            const std::string buf = expand_corpus_nonrepeating(raw_corpus, sz);
            const std::vector<chunk_slice> chunks = make_chunks(buf, sz);
            size_t total_bytes = 0;
            size_t max_chunk = 0;
            for (const auto & ch : chunks) {
                total_bytes += ch.len;
                max_chunk = std::max(max_chunk, ch.len);
            }
            size_t direct_max_len = max_chunk;
            for (const auto & ch : other_chunks) {
                direct_max_len = std::max(direct_max_len, ch.len);
            }

            const std::string input_sha = sha256_hex(buf.data(), total_bytes);
            const uint64_t out_cap = std::max<uint64_t>(toks_encode_bound(direct_holder.ctx, direct_max_len) + 64, 1024);
            std::vector<uint32_t> out_direct(out_cap);
            std::vector<llama_token> out_bridge(out_cap);
            std::vector<llama_token> out_native(run_native ? out_cap : 1);

            const uint64_t scr_bytes = toks_scratch_bytes(direct_holder.ctx, direct_max_len, 0);
            std::vector<uint8_t> direct_scr(scr_bytes);
            if (toks_scratch_init(direct_holder.ctx, direct_scr.data(), direct_scr.size(), 0) != 0) {
                fprintf(stderr, "error: direct toks_scratch_init failed for size %zu (scr_bytes=%llu)\n",
                        sz, (unsigned long long) scr_bytes);
                return 1;
            }

            // Exactness check outside timers: direct vs bridge must match every single id
            sha256_ctx sha_dir, sha_br, sha_nat;
            sha256_init(&sha_dir);
            sha256_init(&sha_br);
            sha256_init(&sha_nat);
            uint64_t total_ids_dir = 0, total_ids_br = 0;
            bool exact_br = true;
            bool exact_nat = true;
            size_t first_diff_br = SIZE_MAX;

            vocab_toks->toks_clear_scratch();
            for (size_t k = 0; k < chunks.size(); ++k) {
                const char * ptr = buf.data() + chunks[k].off;
                const size_t len = chunks[k].len;

                const int64_t nd = toks_encode(direct_holder.ctx, ptr, len, direct_flags, out_direct.data(), out_cap, direct_scr.data());
                if (nd < 0 || (uint64_t) nd > out_cap) {
                    fprintf(stderr, "error: direct toks_encode failed (%lld) at chunk %zu\n", (long long) nd, k);
                    return 1;
                }
                const int32_t nb = llama_tokenize(vocab_toks, ptr, (int32_t) len, out_bridge.data(), (int32_t) out_cap, false, parse_special);
                if (nb < 0) {
                    fprintf(stderr, "error: bridge llama_tokenize failed (%d) at chunk %zu (cap=%llu)\n", nb, k, (unsigned long long) out_cap);
                    return 1;
                }
                if ((int64_t) nb != nd || (nd > 0 && memcmp(out_direct.data(), out_bridge.data(), (size_t) nd * 4) != 0)) {
                    exact_br = false;
                    if (first_diff_br == SIZE_MAX) {
                        first_diff_br = k;
                    }
                }
                sha256_update(&sha_dir, out_direct.data(), (size_t) nd * 4);
                sha256_update(&sha_br,  out_bridge.data(), (size_t) nb * 4);
                total_ids_dir += (uint64_t) nd;
                total_ids_br  += (uint64_t) nb;

                if (run_native && sz <= (1u << 20)) {
                    const int32_t nn = llama_tokenize(vocab_native, ptr, (int32_t) len, out_native.data(), (int32_t) out_cap, false, parse_special);
                    if (nn < 0) {
                        fprintf(stderr, "error: native llama_tokenize failed (%d) at chunk %zu\n", nn, k);
                        return 1;
                    }
                    if ((int64_t) nn != nd || (nd > 0 && memcmp(out_direct.data(), out_native.data(), (size_t) nd * 4) != 0)) {
                        exact_nat = false;
                    }
                    sha256_update(&sha_nat, out_native.data(), (size_t) nn * 4);
                }
            }
            const std::string hex_dir = sha256_final_hex(&sha_dir);
            const std::string hex_br  = sha256_final_hex(&sha_br);
            (void) sha256_final_hex(&sha_nat);
            if (!exact_br || total_ids_dir != total_ids_br || hex_dir != hex_br) {
                fprintf(stderr, "VOID EXACTNESS MISMATCH vocab=%s corpus=%s size=%zu first_diff_chunk=%zu dir_ids=%llu br_ids=%llu\n",
                        label.c_str(), cs.name.c_str(), sz, first_diff_br,
                        (unsigned long long) total_ids_dir, (unsigned long long) total_ids_br);
                return 1;
            }

            const double load_before = loadavg_1m();

            // Helper: flush CPU caches with OTHER text (untimed)
            auto flush_direct_other = [&]() {
                if (other_chunks.empty()) {
                    return;
                }
                toks_scratch_init(direct_holder.ctx, direct_scr.data(), direct_scr.size(), 0);
                for (const auto & ch : other_chunks) {
                    (void) toks_encode(direct_holder.ctx, other_text.data() + ch.off, ch.len, direct_flags,
                                       out_direct.data(), out_cap, direct_scr.data());
                }
            };
            auto flush_bridge_other = [&]() {
                if (other_chunks.empty()) {
                    return;
                }
                for (const auto & ch : other_chunks) {
                    (void) llama_tokenize(vocab_toks, other_text.data() + ch.off, (int32_t) ch.len,
                                          out_bridge.data(), (int32_t) out_cap, false, parse_special);
                }
            };

            // ---- COLD state (interleaved direct vs bridge; scratch re-inited before EVERY call outside timer)
            // Ensure bridge scratch is allocated at max_chunk before cold starts (for sizes <= kept limit)
            std::vector<double> cold_dir(reps), cold_br(reps), cold_com(run_common ? reps : 0);
            uint64_t cold_br_inits_last = 0, cold_br_once_last = 0;

            auto run_cold_direct = [&]() -> double {
                uint64_t t = 0;
                for (const auto & ch : chunks) {
                    toks_scratch_init(direct_holder.ctx, direct_scr.data(), direct_scr.size(), 0);
                    const uint64_t a = now_ns();
                    const int64_t m = toks_encode(direct_holder.ctx, buf.data() + ch.off, ch.len, direct_flags,
                                                  out_direct.data(), out_cap, direct_scr.data());
                    t += now_ns() - a;
                    if (m < 0) {
                        exit(1);
                    }
                }
                return (double) t * 1e-9;
            };
            auto run_cold_bridge = [&]() -> double {
                // Prime bridge scratch once on longest chunk outside timer so cold measures empty-cache encode + bridge overhead
                size_t longest_idx = 0;
                for (size_t k = 1; k < chunks.size(); ++k) {
                    if (chunks[k].len > chunks[longest_idx].len) {
                        longest_idx = k;
                    }
                }
                (void) llama_tokenize(vocab_toks, buf.data() + chunks[longest_idx].off, (int32_t) chunks[longest_idx].len,
                                      out_bridge.data(), (int32_t) out_cap, false, parse_special);
                const auto st0 = vocab_toks->toks_scratch_stats();
                uint64_t t = 0;
                for (const auto & ch : chunks) {
                    (void) vocab_toks->toks_reinit_scratch();
                    const uint64_t a = now_ns();
                    const int32_t m = llama_tokenize(vocab_toks, buf.data() + ch.off, (int32_t) ch.len,
                                                     out_bridge.data(), (int32_t) out_cap, false, parse_special);
                    t += now_ns() - a;
                    if (m < 0) {
                        exit(1);
                    }
                }
                const auto st1 = vocab_toks->toks_scratch_stats();
                cold_br_inits_last = st1.init_count - st0.init_count;
                cold_br_once_last  = st1.once_count - st0.once_count;
                return (double) t * 1e-9;
            };
            auto run_cold_common = [&]() -> double {
                std::vector<std::string> strs;
                strs.reserve(chunks.size());
                for (const auto & ch : chunks) {
                    strs.emplace_back(buf.data() + ch.off, ch.len);
                }
                uint64_t t = 0;
                uint64_t sink_n = 0;
                for (const auto & s : strs) {
                    (void) vocab_toks->toks_reinit_scratch();
                    const uint64_t a = now_ns();
                    auto v = common_tokenize(vocab_toks, s, false, parse_special);
                    t += now_ns() - a;
                    sink_n += v.size();
                }
                if (sink_n != total_ids_dir) {
                    fprintf(stderr, "error: common_tokenize cold id count mismatch (%llu != %llu)\n",
                            (unsigned long long) sink_n, (unsigned long long) total_ids_dir);
                    exit(1);
                }
                return (double) t * 1e-9;
            };

            // Warm up CPU frequency and page tables once outside timed cold reps
            (void) run_cold_direct();
            (void) run_cold_bridge();

            for (int r = 0; r < reps; ++r) {
                if ((r & 1) == 0) {
                    cold_dir[r] = run_cold_direct();
                    cold_br[r]  = run_cold_bridge();
                } else {
                    cold_br[r]  = run_cold_bridge();
                    cold_dir[r] = run_cold_direct();
                }
                if (run_common) {
                    cold_com[r] = run_cold_common();
                }
            }

            // ---- PASS + WARM states (interleaved direct vs bridge) ----------------------------------
            // For bridge pass: start from OTHER-text state (if given, then reinit outside timer) or cleared scratch,
            // so pass faithfully measures any mid-pass growth/re-init defect in the bridge, and warm runs right after!
            std::vector<double> pass_dir(reps), warm_dir(reps);
            std::vector<double> pass_br(reps),  warm_br(reps);
            std::vector<double> pass_com(run_common ? reps : 0), warm_com(run_common ? reps : 0);

            uint64_t pass_br_inits = 0, pass_br_once = 0, warm_br_inits = 0, warm_br_once = 0;
            uint64_t warm_dir_memo = 0, warm_br_memo = 0, br_scr_bytes = 0;

            auto run_pw_direct = [&](int r) {
                flush_direct_other();
                toks_scratch_init(direct_holder.ctx, direct_scr.data(), direct_scr.size(), 0);
                uint64_t a = now_ns();
                for (const auto & ch : chunks) {
                    const int64_t m = toks_encode(direct_holder.ctx, buf.data() + ch.off, ch.len, direct_flags,
                                                  out_direct.data(), out_cap, direct_scr.data());
                    if (m < 0) {
                        exit(1);
                    }
                }
                pass_dir[r] = (double) (now_ns() - a) * 1e-9;

                toks_scr_counters c0 = {}, c1 = {};
                toks_scr_inspect(direct_scr.data(), &c0);
                a = now_ns();
                for (const auto & ch : chunks) {
                    const int64_t m = toks_encode(direct_holder.ctx, buf.data() + ch.off, ch.len, direct_flags,
                                                  out_direct.data(), out_cap, direct_scr.data());
                    if (m < 0) {
                        exit(1);
                    }
                }
                warm_dir[r] = (double) (now_ns() - a) * 1e-9;
                toks_scr_inspect(direct_scr.data(), &c1);
                warm_dir_memo = c1.memo_hits - c0.memo_hits;
            };

            auto run_pw_bridge = [&](int r) {
                vocab_toks->toks_clear_scratch();
                if (!other_chunks.empty()) {
                    flush_bridge_other();
                    (void) vocab_toks->toks_reinit_scratch();
                } else {
                    // Prime with a small 64 B call then reinit so the first call doesn't just measure initial 6 MiB page fault
                    // while STILL exposing growth re-inits when chunks exceed 64 B!
                    const size_t p_len = std::min<size_t>(64, buf.size());
                    (void) llama_tokenize(vocab_toks, buf.data(), (int32_t) p_len, out_bridge.data(), (int32_t) out_cap, false, parse_special);
                    (void) vocab_toks->toks_reinit_scratch();
                }
                const auto st0 = vocab_toks->toks_scratch_stats();
                uint64_t a = now_ns();
                for (const auto & ch : chunks) {
                    const int32_t m = llama_tokenize(vocab_toks, buf.data() + ch.off, (int32_t) ch.len,
                                                     out_bridge.data(), (int32_t) out_cap, false, parse_special);
                    if (m < 0) {
                        exit(1);
                    }
                }
                pass_br[r] = (double) (now_ns() - a) * 1e-9;
                const auto st1 = vocab_toks->toks_scratch_stats();
                pass_br_inits = st1.init_count - st0.init_count;
                pass_br_once  = st1.once_count - st0.once_count;

                toks_scr_counters c0 = {}, c1 = {};
                toks_scr_inspect(st1.scratch_ptr, &c0);
                a = now_ns();
                for (const auto & ch : chunks) {
                    const int32_t m = llama_tokenize(vocab_toks, buf.data() + ch.off, (int32_t) ch.len,
                                                     out_bridge.data(), (int32_t) out_cap, false, parse_special);
                    if (m < 0) {
                        exit(1);
                    }
                }
                warm_br[r] = (double) (now_ns() - a) * 1e-9;
                const auto st2 = vocab_toks->toks_scratch_stats();
                warm_br_inits = st2.init_count - st1.init_count;
                warm_br_once  = st2.once_count - st1.once_count;
                br_scr_bytes  = st2.scratch_bytes;
                toks_scr_inspect(st2.scratch_ptr, &c1);
                warm_br_memo = c1.memo_hits >= c0.memo_hits ? c1.memo_hits - c0.memo_hits : c1.memo_hits;
            };

            auto run_pw_common = [&](int r) {
                std::vector<std::string> strs;
                strs.reserve(chunks.size());
                for (const auto & ch : chunks) {
                    strs.emplace_back(buf.data() + ch.off, ch.len);
                }
                vocab_toks->toks_clear_scratch();
                if (!other_chunks.empty()) {
                    flush_bridge_other();
                    (void) vocab_toks->toks_reinit_scratch();
                } else {
                    const size_t p_len = std::min<size_t>(64, buf.size());
                    (void) llama_tokenize(vocab_toks, buf.data(), (int32_t) p_len, out_bridge.data(), (int32_t) out_cap, false, parse_special);
                    (void) vocab_toks->toks_reinit_scratch();
                }
                uint64_t a = now_ns();
                uint64_t sink_n = 0;
                for (const auto & s : strs) {
                    auto v = common_tokenize(vocab_toks, s, false, parse_special);
                    sink_n += v.size();
                }
                pass_com[r] = (double) (now_ns() - a) * 1e-9;
                if (sink_n != total_ids_dir) {
                    fprintf(stderr, "error: common_tokenize pass id count mismatch\n");
                    exit(1);
                }
                a = now_ns();
                sink_n = 0;
                for (const auto & s : strs) {
                    auto v = common_tokenize(vocab_toks, s, false, parse_special);
                    sink_n += v.size();
                }
                warm_com[r] = (double) (now_ns() - a) * 1e-9;
                if (sink_n != total_ids_dir) {
                    fprintf(stderr, "error: common_tokenize warm id count mismatch\n");
                    exit(1);
                }
            };

            for (int r = 0; r < reps; ++r) {
                if ((r & 1) == 0) {
                    run_pw_direct(r);
                    run_pw_bridge(r);
                } else {
                    run_pw_bridge(r);
                    run_pw_direct(r);
                }
                if (run_common) {
                    run_pw_common(r);
                }
            }

            // ---- NATIVE (ACI_TOKS=0) ----------------------------------------------------------------
            std::vector<double> nat_times;
            if (run_native) {
                const int nreps = sz >= (16u << 20) ? 1 : (sz >= (1u << 20) ? std::min(native_reps, 2) : native_reps);
                for (int r = 0; r < nreps; ++r) {
                    const uint64_t a = now_ns();
                    for (const auto & ch : chunks) {
                        const int32_t m = llama_tokenize(vocab_native, buf.data() + ch.off, (int32_t) ch.len,
                                                         out_native.data(), (int32_t) out_cap, false, parse_special);
                        if (m < 0) {
                            exit(1);
                        }
                    }
                    nat_times.push_back((double) (now_ns() - a) * 1e-9);
                }
            }

            const double load_after = loadavg_1m();
            const double mb = (double) total_bytes / 1e6;

            auto print_state = [&](const char * st_name, const std::vector<double> & vd, const std::vector<double> & vb,
                                   const std::vector<double> & vc, uint64_t inits, uint64_t once,
                                   uint64_t dir_memo, uint64_t br_memo) {
                const auto sd = summarize(vd);
                const auto sb = summarize(vb);
                const auto sn = summarize(nat_times);
                const double d_mbs = mb / sd.med_s;
                const double b_mbs = mb / sb.med_s;
                const double n_mbs = !nat_times.empty() ? mb / sn.med_s : 0.0;
                const double ovh_pct = (sb.med_s / sd.med_s - 1.0) * 100.0;
                const double ratio = b_mbs / d_mbs;
                printf("CELL vocab=%s corpus=%s size=%zu bytes=%zu calls=%zu ids=%llu sha=%.16s in_sha=%.16s state=%s "
                       "direct_mbs=%.2f direct_best_mbs=%.2f direct_spread=%.1f%% "
                       "bridge_mbs=%.2f bridge_best_mbs=%.2f bridge_spread=%.1f%% "
                       "ovh_pct=%+.1f%% br_over_dir=%.3f "
                       "native_mbs=%.2f native_exact=%s "
                       "br_inits=%llu br_once=%llu dir_memo=%llu br_memo=%llu br_scr_mib=%.2f "
                       "load=%.2f->%.2f dir_reps=%s br_reps=%s",
                       label.c_str(), cs.name.c_str(), sz, total_bytes, chunks.size(),
                       (unsigned long long) total_ids_dir, hex_dir.c_str(), input_sha.c_str(), st_name,
                       d_mbs, mb / sd.min_s, sd.spread_p,
                       b_mbs, mb / sb.min_s, sb.spread_p,
                       ovh_pct, ratio,
                       n_mbs, run_native ? (sz <= (1u << 20) ? (exact_nat ? "yes" : "no") : "unchecked") : "off",
                       (unsigned long long) inits, (unsigned long long) once,
                       (unsigned long long) dir_memo, (unsigned long long) br_memo,
                       (double) br_scr_bytes / 1048576.0,
                       load_before, load_after, fmt_reps(sd.reps_s).c_str(), fmt_reps(sb.reps_s).c_str());
                if (run_common && !vc.empty()) {
                    const auto sc = summarize(vc);
                    printf(" common_mbs=%.2f common_ovh_pct=%+.1f%%", mb / sc.med_s, (sc.med_s / sd.med_s - 1.0) * 100.0);
                }
                printf("\n");
                fflush(stdout);
            };

            print_state("cold", cold_dir, cold_br, cold_com, cold_br_inits_last, cold_br_once_last, 0, 0);
            print_state("pass", pass_dir, pass_br, pass_com, pass_br_inits, pass_br_once, 0, 0);
            print_state("warm", warm_dir, warm_br, warm_com, warm_br_inits, warm_br_once, warm_dir_memo, warm_br_memo);
        }
    }

    // ---- 3. Realistic growing multi-turn server chat benchmark ---------------------------------------
    if (run_chat) {
        const std::string base_corpus = read_files_concat(corpora[0].files);
        const auto turns = build_chat_turns(base_corpus, vocab_toks);

        size_t total_whole_bytes = 0, max_whole_bytes = 0;
        size_t total_parts_bytes = 0, max_part_bytes = 0, total_parts_calls = 0;
        for (const auto & ct : turns) {
            total_whole_bytes += ct.whole.size();
            max_whole_bytes = std::max(max_whole_bytes, ct.whole.size());
            for (const auto & p : ct.parts) {
                total_parts_bytes += p.text.size();
                max_part_bytes = std::max(max_part_bytes, p.text.size());
                total_parts_calls++;
            }
        }
        const uint64_t chat_cap = toks_encode_bound(direct_holder.ctx, std::max(max_whole_bytes, max_part_bytes)) + 64;
        const uint64_t chat_scr_bytes = toks_scratch_bytes(direct_holder.ctx, std::max(max_whole_bytes, max_part_bytes), 0);

        // Exactness check for chat-whole and chat-parts
        {
            std::vector<uint8_t> scr(chat_scr_bytes);
            toks_scratch_init(direct_holder.ctx, scr.data(), scr.size(), 0);
            std::vector<uint32_t> od(chat_cap);
            std::vector<llama_token> ob(chat_cap);
            for (size_t i = 0; i < turns.size(); ++i) {
                const int64_t nd = toks_encode(direct_holder.ctx, turns[i].whole.data(), turns[i].whole.size(),
                                               TOKS_NO_POSTPROCESS | TOKS_NO_TRUNCATE | TOKS_NO_PAD | TOKS_ADDED_ALL,
                                               od.data(), chat_cap, scr.data());
                const int32_t nb = llama_tokenize(vocab_toks, turns[i].whole.data(), (int32_t) turns[i].whole.size(),
                                                  ob.data(), (int32_t) chat_cap, false, true);
                if (nd < 0 || nb != nd || (nd > 0 && memcmp(od.data(), ob.data(), (size_t) nd * 4) != 0)) {
                    fprintf(stderr, "VOID CHAT-WHOLE MISMATCH at turn %zu (nd=%lld nb=%d)\n", i, (long long) nd, nb);
                    return 1;
                }
            }
        }

        const double load_chat_0 = loadavg_1m();
        // Run both chat-whole (1 call/turn) and chat-parts (tokenize_chat_prompt loop)
        for (int mode = 0; mode < 2; ++mode) {
            const char * mode_name = mode == 0 ? "chat-whole" : "chat-parts";
            const size_t mode_bytes = mode == 0 ? total_whole_bytes : total_parts_bytes;

            std::vector<double> t_direct_1t(reps), t_bridge_1t(reps), t_native_1t;
            uint64_t dir_memo = 0, br1_inits = 0, br1_memo = 0;

            for (int r = 0; r < reps; ++r) {
                // Direct 1 thread (persistent scratch sized once, flags 0)
                {
                    std::vector<uint8_t> scr(chat_scr_bytes);
                    std::vector<uint32_t> out(chat_cap);
                    toks_scratch_init(direct_holder.ctx, scr.data(), scr.size(), 0);
                    const uint64_t a = now_ns();
                    for (const auto & ct : turns) {
                        if (mode == 0) {
                            (void) toks_encode(direct_holder.ctx, ct.whole.data(), ct.whole.size(),
                                               TOKS_NO_POSTPROCESS | TOKS_NO_TRUNCATE | TOKS_NO_PAD | TOKS_ADDED_ALL,
                                               out.data(), chat_cap, scr.data());
                        } else {
                            for (const auto & p : ct.parts) {
                                const uint32_t fl = TOKS_NO_POSTPROCESS | TOKS_NO_TRUNCATE | TOKS_NO_PAD |
                                                    (p.parse_special ? TOKS_ADDED_ALL : TOKS_ADDED_NONSPECIAL);
                                (void) toks_encode(direct_holder.ctx, p.text.data(), p.text.size(), fl,
                                                   out.data(), chat_cap, scr.data());
                            }
                        }
                    }
                    t_direct_1t[r] = (double) (now_ns() - a) * 1e-9;
                    toks_scr_counters sc = {};
                    toks_scr_inspect(scr.data(), &sc);
                    dir_memo = sc.memo_hits;
                }

                // Bridge 1 thread (starts fresh, like a new worker handling a growing conversation)
                {
                    vocab_toks->toks_clear_scratch();
                    // One tiny primer call so initial 6 MiB OS page fault isn't mixed in, while growing turns still exercise growth!
                    llama_token tmp_tok[32];
                    (void) llama_tokenize(vocab_toks, "hi", 2, tmp_tok, 32, false, true);
                    (void) vocab_toks->toks_reinit_scratch();
                    const auto st0 = vocab_toks->toks_scratch_stats();

                    std::vector<llama_token> out(chat_cap);
                    const uint64_t a = now_ns();
                    for (const auto & ct : turns) {
                        if (mode == 0) {
                            (void) llama_tokenize(vocab_toks, ct.whole.data(), (int32_t) ct.whole.size(),
                                                  out.data(), (int32_t) chat_cap, false, true);
                        } else {
                            for (const auto & p : ct.parts) {
                                (void) llama_tokenize(vocab_toks, p.text.data(), (int32_t) p.text.size(),
                                                      out.data(), (int32_t) chat_cap, false, p.parse_special);
                            }
                        }
                    }
                    t_bridge_1t[r] = (double) (now_ns() - a) * 1e-9;
                    const auto st1 = vocab_toks->toks_scratch_stats();
                    br1_inits = st1.init_count - st0.init_count;
                    toks_scr_counters sc = {};
                    toks_scr_inspect(st1.scratch_ptr, &sc);
                    br1_memo = sc.memo_hits;
                }
            }

            if (run_native) {
                std::vector<llama_token> out(chat_cap);
                for (int r = 0; r < std::min(native_reps, 2); ++r) {
                    const uint64_t a = now_ns();
                    for (const auto & ct : turns) {
                        if (mode == 0) {
                            (void) llama_tokenize(vocab_native, ct.whole.data(), (int32_t) ct.whole.size(),
                                                  out.data(), (int32_t) chat_cap, false, true);
                        } else {
                            for (const auto & p : ct.parts) {
                                (void) llama_tokenize(vocab_native, p.text.data(), (int32_t) p.text.size(),
                                                      out.data(), (int32_t) chat_cap, false, p.parse_special);
                            }
                        }
                    }
                    t_native_1t.push_back((double) (now_ns() - a) * 1e-9);
                }
            }

            const auto sd = summarize(t_direct_1t);
            const auto sb = summarize(t_bridge_1t);
            const auto sn = summarize(t_native_1t);
            const double mb = (double) mode_bytes / 1e6;
            printf("CHAT vocab=%s mode=%s turns=%zu bytes=%zu calls=%zu "
                   "direct_1t_ms=%.3f direct_1t_mbs=%.1f direct_memo=%llu "
                   "bridge_1t_ms=%.3f bridge_1t_mbs=%.1f bridge_1t_ovh=%+.1f%% bridge_1t_inits=%llu bridge_1t_memo=%llu "
                   "native_1t_ms=%.3f native_1t_mbs=%.1f load=%.2f->%.2f\n",
                   label.c_str(), mode_name, turns.size(), mode_bytes,
                   mode == 0 ? turns.size() : total_parts_calls,
                   sd.med_s * 1e3, mb / sd.med_s, (unsigned long long) dir_memo,
                   sb.med_s * 1e3, mb / sb.med_s, (sb.med_s / sd.med_s - 1.0) * 100.0,
                   (unsigned long long) br1_inits, (unsigned long long) br1_memo,
                   !t_native_1t.empty() ? sn.med_s * 1e3 : 0.0,
                   !t_native_1t.empty() ? mb / sn.med_s : 0.0,
                   load_chat_0, loadavg_1m());

#ifdef LLAMA_TOKS_BENCH_HTTPLIB
            // Real server threading: httplib::ThreadPool(n_threads_http, n_threads_http + 1024)
            // Measure (a) sequential 20-turn single session, and (b) 4 concurrent sessions interleaved on the pool.
            // Also measure RSS before pool creation, after 1 thread active, and after all http_threads active!
            {
                const uint64_t rss_before_pool = current_rss_bytes();
                httplib::ThreadPool pool((size_t) http_threads, (size_t) http_threads + 1024);

                // (a) Sequential single-client 20-turn chat through httplib::ThreadPool
                std::vector<double> t_pool_seq(reps);
                size_t seq_distinct_threads = 0;
                uint64_t seq_total_inits = 0, seq_total_memo = 0;

                for (int r = 0; r < reps; ++r) {
                    // Start each cold pool rep with an empty pool so turn 0 is genuinely unseen (matches direct_1t).
                    vocab_toks->toks_clear_scratch();
                    std::mutex tid_mu;
                    std::set<std::thread::id> seen_tids;
                    std::atomic<uint64_t> rep_inits{0};
                    std::atomic<uint64_t> rep_memo{0};

                    // Dispatch sequential turns: each turn waits for completion before next turn arrives
                    uint64_t total_ns = 0;
                    for (size_t ti = 0; ti < turns.size(); ++ti) {
                        auto done = std::make_shared<std::promise<uint64_t>>();
                        auto fut = done->get_future();
                        pool.enqueue([&, ti, done]() {
                            {
                                std::lock_guard<std::mutex> lk(tid_mu);
                                seen_tids.insert(std::this_thread::get_id());
                            }
                            const auto st0 = vocab_toks->toks_scratch_stats();
                            toks_scr_counters c0 = {}, c1 = {};
                            toks_scr_inspect(st0.scratch_ptr, &c0);
                            std::vector<llama_token> out(chat_cap);
                            const uint64_t a = now_ns();
                            if (mode == 0) {
                                (void) llama_tokenize(vocab_toks, turns[ti].whole.data(), (int32_t) turns[ti].whole.size(),
                                                      out.data(), (int32_t) chat_cap, false, true);
                            } else {
                                for (const auto & part : turns[ti].parts) {
                                    (void) llama_tokenize(vocab_toks, part.text.data(), (int32_t) part.text.size(),
                                                          out.data(), (int32_t) chat_cap, false, part.parse_special);
                                }
                            }
                            const uint64_t dt = now_ns() - a;
                            const auto st1 = vocab_toks->toks_scratch_stats();
                            toks_scr_inspect(st1.scratch_ptr, &c1);
                            rep_inits.fetch_add(st1.init_count - st0.init_count);
                            if (st1.init_count == st0.init_count && c1.memo_hits >= c0.memo_hits) {
                                rep_memo.fetch_add(c1.memo_hits - c0.memo_hits);
                            } else {
                                rep_memo.fetch_add(c1.memo_hits);
                            }
                            done->set_value(dt);
                        });
                        total_ns += fut.get();
                    }
                    t_pool_seq[r] = (double) total_ns * 1e-9;
                    seq_distinct_threads = seen_tids.size();
                    seq_total_inits = rep_inits.load();
                    seq_total_memo  = rep_memo.load();
                }

                // Touch all http_threads with one request each to measure worst-case steady-state pool RSS
                {
                    std::atomic<int> ready{0};
                    std::promise<void> go_p;
                    auto go_f = go_p.get_future().share();
                    std::vector<std::future<void>> futs;
                    futs.reserve(http_threads);
                    for (int ti = 0; ti < http_threads; ++ti) {
                        auto done = std::make_shared<std::promise<void>>();
                        futs.push_back(done->get_future());
                        pool.enqueue([&, done]() {
                            std::vector<llama_token> out(chat_cap);
                            (void) llama_tokenize(vocab_toks, turns.back().whole.data(), (int32_t) turns.back().whole.size(),
                                                  out.data(), (int32_t) chat_cap, false, true);
                            ready.fetch_add(1);
                            go_f.wait();
                            done->set_value();
                        });
                    }
                    while (ready.load() < http_threads) {
                        std::this_thread::yield();
                    }
                    go_p.set_value();
                    for (auto & f : futs) {
                        f.wait();
                    }
                }
                const uint64_t rss_after_all_http = current_rss_bytes();

                // (b) Steady-state sequential 20-turn chat AFTER all pool threads are warmed up (still bouncing across threads!)
                // Note: run on a second distinct conversation text so turn 0 is genuinely unseen while pool threads are already allocated.
                std::vector<double> t_pool_steady(reps);
                size_t steady_distinct_threads = 0;
                uint64_t steady_inits = 0, steady_memo = 0;
                for (int r = 0; r < reps; ++r) {
                    // Salt every user/assistant message uniquely per rep so every turn's new message is unseen
                    // while earlier turns of THIS conversation hit the memo (same 380 hits as direct_1t, zero cross-rep inflation).
                    std::vector<chat_turn> salted = turns;
                    const std::string salt = "[s=" + std::to_string(r) + "] ";
                    for (auto & ct : salted) {
                        ct.whole.clear();
                        for (size_t pi = 0; pi < ct.parts.size(); ++pi) {
                            if (pi == 0 || !ct.parts[pi].parse_special) {
                                ct.parts[pi].text.insert(0, salt);
                            }
                            ct.whole += ct.parts[pi].text;
                        }
                    }
                    std::mutex tid_mu;
                    std::set<std::thread::id> seen_tids;
                    std::atomic<uint64_t> rep_inits{0};
                    std::atomic<uint64_t> rep_memo{0};
                    uint64_t total_ns = 0;
                    for (size_t ti = 0; ti < salted.size(); ++ti) {
                        auto done = std::make_shared<std::promise<uint64_t>>();
                        auto fut = done->get_future();
                        pool.enqueue([&, ti, done]() {
                            {
                                std::lock_guard<std::mutex> lk(tid_mu);
                                seen_tids.insert(std::this_thread::get_id());
                            }
                            const auto st0 = vocab_toks->toks_scratch_stats();
                            toks_scr_counters c0 = {}, c1 = {};
                            toks_scr_inspect(st0.scratch_ptr, &c0);
                            std::vector<llama_token> out(chat_cap);
                            const uint64_t a = now_ns();
                            if (mode == 0) {
                                (void) llama_tokenize(vocab_toks, salted[ti].whole.data(), (int32_t) salted[ti].whole.size(),
                                                      out.data(), (int32_t) chat_cap, false, true);
                            } else {
                                for (const auto & part : salted[ti].parts) {
                                    (void) llama_tokenize(vocab_toks, part.text.data(), (int32_t) part.text.size(),
                                                          out.data(), (int32_t) chat_cap, false, part.parse_special);
                                }
                            }
                            const uint64_t dt = now_ns() - a;
                            const auto st1 = vocab_toks->toks_scratch_stats();
                            toks_scr_inspect(st1.scratch_ptr, &c1);
                            rep_inits.fetch_add(st1.init_count - st0.init_count);
                            if (st1.init_count == st0.init_count && c1.memo_hits >= c0.memo_hits) {
                                rep_memo.fetch_add(c1.memo_hits - c0.memo_hits);
                            } else {
                                rep_memo.fetch_add(c1.memo_hits);
                            }
                            done->set_value(dt);
                        });
                        total_ns += fut.get();
                    }
                    t_pool_steady[r] = (double) total_ns * 1e-9;
                    steady_distinct_threads = seen_tids.size();
                    steady_inits = rep_inits.load();
                    steady_memo  = rep_memo.load();
                }

                pool.shutdown();

                const auto sp_seq = summarize(t_pool_seq);
                const auto sp_std = summarize(t_pool_steady);
                printf("CHAT_POOL vocab=%s mode=%s http_threads=%d "
                       "pool_cold_ms=%.3f pool_cold_mbs=%.1f pool_cold_tids=%zu pool_cold_inits=%llu pool_cold_memo=%llu "
                       "pool_steady_ms=%.3f pool_steady_mbs=%.1f pool_steady_ovh=%+.1f%% pool_steady_tids=%zu pool_steady_inits=%llu pool_steady_memo=%llu "
                       "rss_before_mib=%.2f rss_all_http_mib=%.2f rss_delta_mib=%.2f rss_per_thr_mib=%.2f\n",
                       label.c_str(), mode_name, http_threads,
                       sp_seq.med_s * 1e3, mb / sp_seq.med_s, seq_distinct_threads,
                       (unsigned long long) seq_total_inits, (unsigned long long) seq_total_memo,
                       sp_std.med_s * 1e3, mb / sp_std.med_s, (sp_std.med_s / sd.med_s - 1.0) * 100.0,
                       steady_distinct_threads, (unsigned long long) steady_inits, (unsigned long long) steady_memo,
                       (double) rss_before_pool / 1048576.0,
                       (double) rss_after_all_http / 1048576.0,
                       (double) (rss_after_all_http > rss_before_pool ? rss_after_all_http - rss_before_pool : 0) / 1048576.0,
                       (double) (rss_after_all_http > rss_before_pool ? rss_after_all_http - rss_before_pool : 0) / 1048576.0 / (double) http_threads);
                fflush(stdout);
            }
#endif
        }
    }

    // ---- 4. Batch & long-prompt toks_par comparison --------------------------------------------------
    if (run_batch) {
        const std::string base_corpus = read_files_concat(corpora[0].files);
        toks_par * par = nullptr;
        if (toks_par_create(&par, direct_holder.ctx, (uint32_t) par_threads, 0) != 0) {
            fprintf(stderr, "error: toks_par_create failed\n");
            return 1;
        }
        toks_par_info pinfo = {};
        pinfo.size = sizeof(pinfo);
        toks_par_get_info(par, &pinfo);

        struct batch_case {
            const char * name;
            size_t       n_docs;
            size_t       doc_bytes;
        };
        const batch_case cases[] = {
            { "batch-64x4k",  64,   4096 },
            { "batch-256x4k", 256,  4096 },
            { "single-1M",    1,    1048576 },
            { "single-16M",   1,    16777216 },
        };
        for (const auto & bc : cases) {
            const std::string buf = expand_corpus_nonrepeating(base_corpus, bc.n_docs * bc.doc_bytes + 4096);
            std::vector<chunk_slice> docs;
            size_t pos = 0;
            for (size_t i = 0; i < bc.n_docs; ++i) {
                size_t e = std::min(buf.size(), pos + bc.doc_bytes);
                while (e < buf.size() && ((uint8_t) buf[e] & 0xc0u) == 0x80u) {
                    ++e;
                }
                docs.push_back({ pos, e - pos });
                pos = e;
            }
            size_t total_bytes = 0, max_doc = 0;
            for (const auto & d : docs) {
                total_bytes += d.len;
                max_doc = std::max(max_doc, d.len);
            }
            const uint64_t cap = toks_encode_bound(direct_holder.ctx, max_doc) + 64;
            std::vector<std::vector<uint32_t>> par_outs(docs.size(), std::vector<uint32_t>(cap));
            std::vector<toks_par_item> items(docs.size());
            for (size_t i = 0; i < docs.size(); ++i) {
                items[i].text = buf.data() + docs[i].off;
                items[i].len  = docs[i].len;
                items[i].out  = par_outs[i].data();
                items[i].cap  = cap;
                items[i].n    = 0;
            }

            const uint64_t sb = toks_scratch_bytes(direct_holder.ctx, max_doc, 0);
            std::vector<uint8_t> dscr(sb);
            std::vector<uint32_t> dout(cap);
            std::vector<std::vector<llama_token>> br_outs(docs.size(), std::vector<llama_token>(cap));
            std::vector<const char *>  br_ptrs(docs.size());
            std::vector<int32_t>       br_lens(docs.size());
            std::vector<llama_token *> br_dsts(docs.size());
            std::vector<int32_t>       br_caps(docs.size(), (int32_t) cap);
            std::vector<int32_t>       br_nout(docs.size(), 0);
            for (size_t i = 0; i < docs.size(); ++i) {
                br_lens[i] = (int32_t) docs[i].len;
                br_dsts[i] = br_outs[i].data();
            }

            // Warm up both direct toks_par and bridge's lazy toks_par on a disjoint slice so timed pass sees unseen text
            {
                const std::string warm_buf = expand_corpus_nonrepeating(base_corpus, std::min<size_t>(total_bytes, 1u << 20));
                std::vector<uint32_t> wout(toks_encode_bound(direct_holder.ctx, warm_buf.size()) + 64);
                (void) toks_par_encode(par, warm_buf.data(), warm_buf.size(), direct_flags, wout.data(), wout.size());
                if (docs.size() > 1) {
                    const size_t n_warm = 8;
                    const size_t part = warm_buf.size() / n_warm;
                    std::vector<const char *>  wp(n_warm);
                    std::vector<int32_t>       wl(n_warm, (int32_t) part);
                    std::vector<std::vector<llama_token>> wo(n_warm, std::vector<llama_token>(part + 64));
                    std::vector<llama_token *> wd(n_warm);
                    std::vector<int32_t>       wc(n_warm, (int32_t) (part + 64));
                    std::vector<int32_t>       wn(n_warm, 0);
                    for (size_t i = 0; i < n_warm; ++i) {
                        wp[i] = warm_buf.data() + i * part;
                        wd[i] = wo[i].data();
                    }
                    llama_tokenize_batch(vocab_toks, wp.data(), wl.data(), n_warm, wd.data(), wc.data(), wn.data(), false, parse_special);
                } else if (total_bytes >= (2u << 20)) {
                    const std::string warm2 = expand_corpus_nonrepeating(base_corpus, 2u << 20);
                    std::vector<llama_token> w2(toks_encode_bound(direct_holder.ctx, warm2.size()) + 64);
                    (void) llama_tokenize(vocab_toks, warm2.data(), (int32_t) warm2.size(), w2.data(), (int32_t) w2.size(), false, parse_special);
                }
            }

            std::vector<double> t_ser(reps), t_par(reps), t_br(reps);
            std::vector<double> t_ser_w(reps), t_par_w(reps), t_br_w(reps);
            uint32_t last_k = 0;
            for (int r = 0; r < reps; ++r) {
                // Salt every 16 KiB within each document per rep so pass-state reps never hit earlier reps' memos
                std::string rep_buf = buf;
                const char tag = (char) ('A' + (r % 26));
                for (const auto & d : docs) {
                    for (size_t off = d.off; off < d.off + d.len; off += 16384) {
                        size_t p = off;
                        while (p < d.off + d.len && ((uint8_t) rep_buf[p] & 0x80u) != 0u) {
                            ++p;
                        }
                        if (p < d.off + d.len) {
                            rep_buf[p] = tag;
                        }
                    }
                }
                for (size_t i = 0; i < docs.size(); ++i) {
                    items[i].text = rep_buf.data() + docs[i].off;
                    br_ptrs[i]    = rep_buf.data() + docs[i].off;
                }

                // Direct serial (pass then warm)
                toks_scratch_init(direct_holder.ctx, dscr.data(), dscr.size(), 0);
                uint64_t a = now_ns();
                for (const auto & d : docs) {
                    (void) toks_encode(direct_holder.ctx, rep_buf.data() + d.off, d.len, direct_flags, dout.data(), cap, dscr.data());
                }
                t_ser[r] = (double) (now_ns() - a) * 1e-9;
                a = now_ns();
                for (const auto & d : docs) {
                    (void) toks_encode(direct_holder.ctx, rep_buf.data() + d.off, d.len, direct_flags, dout.data(), cap, dscr.data());
                }
                t_ser_w[r] = (double) (now_ns() - a) * 1e-9;

                // Direct toks_par (pass then warm)
                a = now_ns();
                if (docs.size() == 1) {
                    (void) toks_par_encode(par, items[0].text, items[0].len, direct_flags, items[0].out, items[0].cap);
                } else {
                    (void) toks_par_encode_batch(par, items.data(), items.size(), direct_flags);
                }
                t_par[r] = (double) (now_ns() - a) * 1e-9;
                toks_par_get_info(par, &pinfo);
                last_k = pinfo.last;
                a = now_ns();
                if (docs.size() == 1) {
                    (void) toks_par_encode(par, items[0].text, items[0].len, direct_flags, items[0].out, items[0].cap);
                } else {
                    (void) toks_par_encode_batch(par, items.data(), items.size(), direct_flags);
                }
                t_par_w[r] = (double) (now_ns() - a) * 1e-9;

                // Bridge (llama_tokenize_batch for multi-doc batches, llama_tokenize for single docs; pass then warm)
                (void) vocab_toks->toks_reinit_scratch();
                a = now_ns();
                if (docs.size() == 1) {
                    br_nout[0] = llama_tokenize(vocab_toks, br_ptrs[0], br_lens[0], br_dsts[0], br_caps[0], false, parse_special);
                } else {
                    llama_tokenize_batch(vocab_toks, br_ptrs.data(), br_lens.data(), docs.size(),
                                         br_dsts.data(), br_caps.data(), br_nout.data(), false, parse_special);
                }
                t_br[r] = (double) (now_ns() - a) * 1e-9;
                if (r == 0) {
                    for (size_t i = 0; i < docs.size(); ++i) {
                        const int64_t want_n = docs.size() == 1
                            ? toks_encode(direct_holder.ctx, items[0].text, items[0].len, direct_flags, dout.data(), cap, dscr.data())
                            : items[i].n;
                        const uint32_t * want_p = docs.size() == 1 ? dout.data() : items[i].out;
                        if ((int64_t) br_nout[i] != want_n || (want_n > 0 && memcmp(want_p, br_dsts[i], (size_t) want_n * 4) != 0)) {
                            fprintf(stderr, "VOID BATCH EXACTNESS MISMATCH vocab=%s case=%s doc=%zu want=%lld got=%d\n",
                                    label.c_str(), bc.name, i, (long long) want_n, br_nout[i]);
                            return 1;
                        }
                    }
                }
                a = now_ns();
                if (docs.size() == 1) {
                    (void) llama_tokenize(vocab_toks, br_ptrs[0], br_lens[0], br_dsts[0], br_caps[0], false, parse_special);
                } else {
                    llama_tokenize_batch(vocab_toks, br_ptrs.data(), br_lens.data(), docs.size(),
                                         br_dsts.data(), br_caps.data(), br_nout.data(), false, parse_special);
                }
                t_br_w[r] = (double) (now_ns() - a) * 1e-9;
            }
            const auto ss = summarize(t_ser);
            const auto sp = summarize(t_par);
            const auto sb_sum = summarize(t_br);
            const auto ssw = summarize(t_ser_w);
            const auto spw = summarize(t_par_w);
            const auto sbw = summarize(t_br_w);
            const double mb = (double) total_bytes / 1e6;
            printf("BATCH vocab=%s case=%s docs=%zu bytes=%zu par_threads=%u par_last_k=%u "
                   "pass_ser_mbs=%.1f pass_par_mbs=%.1f pass_br_mbs=%.1f pass_par_x=%.2fx "
                   "warm_ser_mbs=%.1f warm_par_mbs=%.1f warm_br_mbs=%.1f load=%.2f\n",
                   label.c_str(), bc.name, docs.size(), total_bytes, pinfo.threads, last_k,
                   mb / ss.med_s, mb / sp.med_s, mb / sb_sum.med_s, ss.med_s / sp.med_s,
                   mb / ssw.med_s, mb / spw.med_s, mb / sbw.med_s, loadavg_1m());
            fflush(stdout);
        }
        toks_par_destroy(par);
    }

    // Many threads tokenizing at the same moment, as a server under load does: T persistent threads, each with its
    // own documents, none of which any thread has seen (a fresh stretch of line-shuffled corpus per thread and rep).
    // Reports the bytes all threads got through per second of wall time, and what the process keeps afterwards.
    if (!conc_threads.empty() && conc_doc_bytes > 0) {
        const std::string base_corpus = read_files_concat(corpora[0].files);
        for (const int n_thr : conc_threads) {
            const size_t per_thread = std::max<size_t>(conc_doc_bytes * 16, std::min<size_t>(8u << 20, (192u << 20) / (size_t) n_thr));
            const size_t n_docs     = per_thread / conc_doc_bytes;
            const size_t rep_bytes  = (size_t) n_thr * n_docs * conc_doc_bytes;
            const int    n_reps     = reps + 1;   // the first rep warms the piece caches and is not reported
            const std::string buf   = expand_corpus_nonrepeating(base_corpus, rep_bytes * (size_t) n_reps + 4096);

            vocab_toks->toks_clear_scratch();
            const uint64_t rss0  = current_rss_bytes();
            const uint64_t once0 = vocab_toks->toks_scratch_stats().once_count;

            std::mutex              mu;
            std::condition_variable cv;
            int                     go_rep   = -1;
            int                     n_done   = 0;
            bool                    quit     = false;
            std::atomic<uint64_t>   n_ids{0};
            std::vector<std::thread> threads;
            for (int ti = 0; ti < n_thr; ++ti) {
                threads.emplace_back([&, ti]() {
                    std::vector<llama_token> out(conc_doc_bytes + 64);
                    int seen = -1;
                    for (;;) {
                        int r;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv.wait(lk, [&]() { return quit || go_rep != seen; });
                            if (quit) {
                                return;
                            }
                            r = seen = go_rep;
                        }
                        const char * base = buf.data() + (size_t) r * rep_bytes + (size_t) ti * n_docs * conc_doc_bytes;
                        uint64_t ids = 0;
                        for (size_t d = 0; d < n_docs; ++d) {
                            const int32_t n = llama_tokenize(vocab_toks, base + d * conc_doc_bytes, (int32_t) conc_doc_bytes,
                                                             out.data(), (int32_t) out.size(), false, parse_special);
                            ids += n > 0 ? (uint64_t) n : 0u;
                        }
                        n_ids.fetch_add(ids);
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            n_done++;
                        }
                        cv.notify_all();
                    }
                });
            }
            std::vector<double> t_wall;
            const double load0 = loadavg_1m();
            for (int r = 0; r < n_reps; ++r) {
                const uint64_t a = now_ns();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    n_done = 0;
                    go_rep = r;
                }
                cv.notify_all();
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&]() { return n_done == n_thr; });
                }
                if (r > 0) {
                    t_wall.push_back((double) (now_ns() - a) * 1e-9);
                }
            }
            const uint64_t rss1  = current_rss_bytes();
            const auto     st    = vocab_toks->toks_scratch_stats();
            {
                std::lock_guard<std::mutex> lk(mu);
                quit = true;
            }
            cv.notify_all();
            for (auto & th : threads) {
                th.join();
            }
            const auto   sw = summarize(t_wall);
            const double mb = (double) rep_bytes / 1e6;
            const double rss_delta = (double) (rss1 > rss0 ? rss1 - rss0 : 0) / 1048576.0;
            printf("CONC vocab=%s threads=%d doc_bytes=%zu docs_per_thread=%zu reps=%d agg_mbs=%.1f agg_best_mbs=%.1f spread=%.1f%% "
                   "per_thread_mbs=%.1f once_scratches=%llu kept_scratches=%llu rss_delta_mib=%.2f rss_per_thr_mib=%.2f ids=%llu "
                   "load=%.2f->%.2f\n",
                   label.c_str(), n_thr, conc_doc_bytes, n_docs, reps, mb / sw.med_s, mb / sw.min_s, sw.spread_p,
                   mb / sw.med_s / (double) n_thr, (unsigned long long) (st.once_count - once0), (unsigned long long) st.active_slots,
                   rss_delta, rss_delta / (double) n_thr, (unsigned long long) n_ids.load(), load0, loadavg_1m());
            fflush(stdout);
        }
    }

    printf("DONE vocab=%s ghz1=%.3f load1m=%.2f rss_mib=%.2f\n",
           label.c_str(), measure_ghz(), loadavg_1m(), (double) current_rss_bytes() / 1048576.0);

    if (model_native) {
        llama_model_free(model_native);
    }
    llama_model_free(model_toks);
    llama_backend_free();
    return 0;
}
