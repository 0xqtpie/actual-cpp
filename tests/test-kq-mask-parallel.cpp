// test-kq-mask-parallel.cpp - the KQ mask is filled on several threads once it has 4M cells or more
// (set_input_kq_mask_impl in src/llama-kv-cache.cpp). The rows must hold exactly the bytes of the serial fill.
//
// Four sequences share one unified KV cache. Both contexts decode the same 17 batches of 512 tokens (128 per sequence);
// by the last batch the cache holds 8192 cells, so its mask has 8704 x 512 cells and takes the parallel fill. One
// context runs with LLAMA_KQ_MASK_THREADS=1 (the serial twin), the other with 4 threads, and the logits of every row
// of the last batch must be bit-identical. Fixtures are the synthetic random-weight models of
// test-state-save-load-exact.cpp: llama (causal mask), gemma3 (causal + sliding window) and qwen35 (hybrid).
#include "common.h"
#include "log.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"

#include "../src/llama-arch.h"
#include "../src/llama-ext.h"
#include "../src/llama-model-saver.h"

#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static bool silent_model_load_progress(float /*progress*/, void * /*user_data*/) {
    return true;
}

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    size_t seed = *(const size_t *) userdata;
    std::hash<std::string> hasher;
    seed ^= hasher(tensor->name);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dis(0.0f, 1.0e-2f);

    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp(ne);
        for (int64_t i = 0; i < ne; i++) {
            tmp[i] = dis(gen);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(ne);
        for (int64_t i = 0; i < ne; i++) {
            tmp[i] = ggml_fp32_to_fp16(dis(gen));
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("fatal error");
    }
}

// writes arch-resolved GGUF keys into the fixture context, the test-side equivalent of llama_model_saver
struct kv_writer {
    struct gguf_context * gguf_ctx;
    const llm_arch        arch;

    kv_writer(enum llm_arch arch, struct gguf_context * gguf_ctx) : gguf_ctx(gguf_ctx), arch(arch) {}

    void add_kv(enum llm_kv key, uint32_t     value) { gguf_set_val_u32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, int32_t      value) { gguf_set_val_i32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, uint64_t     value) { gguf_set_val_u64 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, float        value) { gguf_set_val_f32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, bool         value) { gguf_set_val_bool(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, const char * value) { gguf_set_val_str (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }

    template <typename T>
    void add_kv(enum llm_kv key, const std::vector<T> & value) {
        if (value.empty()) {
            return;
        }
        if (std::is_same<T, uint32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT32, value.data(), value.size());
        } else if (std::is_same<T, int32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_INT32, value.data(), value.size());
        } else if (std::is_same<T, uint64_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT64, value.data(), value.size());
        } else if (std::is_same<T, float>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_FLOAT32, value.data(), value.size());
        } else {
            GGML_ABORT("fatal error");
        }
    }

    void add_kv(enum llm_kv key, const std::vector<std::string> & value) {
        std::vector<const char *> tmp(value.size());
        for (size_t i = 0; i < value.size(); ++i) {
            tmp[i] = value[i].c_str();
        }
        gguf_set_arr_str(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), tmp.data(), tmp.size());
    }
};

// Same fixture hyperparameters test-llama-archs / test-rs-rollback-exact use.
static gguf_context_ptr get_gguf_ctx(llm_arch arch) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(arch, ret.get());

    const uint32_t n_ctx   = 128;
    const uint32_t n_vocab = 128;
    const uint32_t n_embd  = 256;
    const uint32_t n_head  = 2;
    const uint32_t n_ff    = 384;
    const uint32_t n_layer = 2;

    const uint32_t n_embd_head = n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,     llm_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,               n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,           n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,         n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,              n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,      n_ff);
    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,    false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,               1.0f);
    ms.add_kv(LLM_KV_TIME_MIX_EXTRA_DIM,       uint32_t(64));
    ms.add_kv(LLM_KV_TIME_DECAY_EXTRA_DIM,     uint32_t(128));
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,  uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,     n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,  n_head);
    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, 8.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,  1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,   1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS, uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,    uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,   uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW, n_ctx/8);
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,   uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, uint32_t(1));
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,         "no_vocab");
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,          uint32_t(256));
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,         uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,          uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,       n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,          uint32_t(2));
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,             uint32_t(128));
    ms.add_kv(LLM_KV_WKV_HEAD_SIZE,            n_embd/n_head);
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,        uint32_t(3));
    ms.add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,  n_embd);
    ms.add_kv(LLM_KV_POSNET_BLOCK_COUNT,       n_layer);
    ms.add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, n_embd);
    ms.add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,     n_layer);
    ms.add_kv(LLM_KV_XIELU_ALPHA_N,            1.0f);
    ms.add_kv(LLM_KV_XIELU_ALPHA_P,            1.0f);
    ms.add_kv(LLM_KV_XIELU_BETA,               1.0f);
    ms.add_kv(LLM_KV_XIELU_EPS,                1.0e-7f);

    for (uint32_t il = 0; il < n_layer; il++) {
        ggml_tensor t;
        memset(&t, 0, sizeof(t));
        t.type = GGML_TYPE_F16;
        ggml_format_name(&t, "conv%" PRIu32 "d.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv1.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv2.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "convnext.%" PRIu32 ".dw.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
    }
    return ret;
}


static void set_mask_threads(const char * n) {
#if defined(_WIN32)
    _putenv_s("LLAMA_KQ_MASK_THREADS", n);
#else
    setenv("LLAMA_KQ_MASK_THREADS", n, 1);
#endif
}

constexpr uint32_t n_seq     = 4;
constexpr uint32_t n_per_seq = 128;
constexpr uint32_t n_batch   = n_seq*n_per_seq;
constexpr uint32_t n_batches = 17;

static std::vector<float> run(struct gguf_context * gguf_ctx, const size_t seed, const char * n_threads_mask) {
    set_mask_threads(n_threads_mask);

    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;

    size_t tmp = seed;
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx, set_tensor_data, &tmp, model_params));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = n_batches*n_batch + 256;
    ctx_params.n_batch         = n_batch;
    ctx_params.n_ubatch        = n_batch;
    ctx_params.n_threads       = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_seq_max       = n_seq;
    ctx_params.kv_unified      = true;

    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    std::mt19937 gen(seed);
    std::uniform_int_distribution<> dis(0, n_vocab - 1);

    std::vector<float> logits;
    common_batch batch(lctx.get());
    for (uint32_t b = 0; b < n_batches; ++b) {
        const bool last = b + 1 == n_batches;
        batch.clear();
        for (uint32_t s = 0; s < n_seq; ++s) {
            for (uint32_t i = 0; i < n_per_seq; ++i) {
                batch.add(dis(gen), (llama_pos) (b*n_per_seq + i), (llama_seq_id) s, last);
            }
        }
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            throw std::runtime_error("decode failed");
        }
    }

    for (uint32_t i = 0; i < n_batch; ++i) {
        const float * row = llama_get_logits_ith(lctx.get(), (int32_t) i);
        if (row == nullptr) {
            throw std::runtime_error("no logits returned");
        }
        logits.insert(logits.end(), row, row + n_vocab);
    }
    return logits;
}

int main(int argc, char ** argv) {
    common_init();

    size_t seed = 1068021971;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) {
            if (i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            }
        }
    }

    bool all_ok = true;
    for (const llm_arch arch : { LLM_ARCH_LLAMA, LLM_ARCH_GEMMA3, LLM_ARCH_QWEN35 }) {
        try {
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch);
            const std::vector<float> serial   = run(gguf_ctx.get(), seed, "1");
            const std::vector<float> parallel = run(gguf_ctx.get(), seed, "4");

            size_t n_diff = serial.size() == parallel.size() ? 0 : 1;
            bool   finite = true;
            for (size_t i = 0; i < serial.size() && i < parallel.size(); ++i) {
                n_diff += memcmp(&serial[i], &parallel[i], sizeof(float)) != 0;
                finite  = finite && std::isfinite(serial[i]);
            }
            if (n_diff != 0 || !finite || serial.empty()) {
                printf("%s: FAIL: %s: %zu of %zu logits differ between the serial and the parallel mask fill (finite %d)\n",
                        __func__, llm_arch_name(arch), n_diff, serial.size(), (int) finite);
                all_ok = false;
            } else {
                printf("%s: %s: %zu logits bit-identical between the serial and the parallel mask fill\n", __func__,
                        llm_arch_name(arch), serial.size());
            }
        } catch (const std::exception & err) {
            printf("%s: FAILED: %s: %s\n", __func__, llm_arch_name(arch), err.what());
            all_ok = false;
        }
    }

    printf("%s: %s\n", __func__, all_ok ? "PASS" : "FAIL");

    return all_ok ? 0 : 1;
}
