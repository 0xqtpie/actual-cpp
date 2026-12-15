#include "common.h"
#include "log.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"

// TODO: replace with #include "llama-ext.h" in the future
#include "../src/llama-arch.h"
#include "../src/llama-ext.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#include <cinttypes>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < a.size(); i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    size_t seed = *(const size_t *) userdata;
    std::hash<std::string> hasher;
    seed ^= hasher(tensor->name);
    std::mt19937 gen(seed);
    // Near-zero MTP input gains collapse the synthetic activations into FP16
    // subnormals on simdgroup Metal kernels. Use unit-centered RMSNorm gains.
    const bool mtp_input_norm = strstr(tensor->name, ".nextn.enorm.weight") ||
                                strstr(tensor->name, ".nextn.hnorm.weight");
    std::normal_distribution<float> dis(mtp_input_norm ? 1.0f : 0.0f, 1.0e-2f);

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

static void usage(char ** argv) {
    printf("Usage: %s [-a/--arch arch] [-s/--seed seed] [-v/--verbose] [--extract-test] [--backend-sampling-test] [--ssm-ab-test] [--nextn-src-test] [--rs-keep-test] [--multi-seq-mm-test] [--merged-layout-test] [--scattered-seq-test [-m/--model model.gguf [-ngl/--n-gpu-layers n] [-nkvo/--no-kv-offload] [--n-tail n] [--n-steps n] [--n-prompt n] [--n-seq-max n] [--seq-ids a,b,..]]]\n", argv[0]);
}

static std::vector<llama_token> get_tokens(const uint32_t n_tokens, const uint32_t n_vocab, const size_t seed){
    std::mt19937 gen(seed);
    std::uniform_int_distribution<> dis(0, n_vocab - 1);
    std::vector<llama_token> ret;
    ret.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; i++) {
        ret.push_back(dis(gen));
    }
    return ret;
}

static gguf_context_ptr get_gguf_ctx(const llm_arch arch, const bool moe, const bool mtp = false) {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(arch, ret.get());
    const uint32_t n_ctx = 128;

    uint32_t n_vocab = 128;
    uint32_t n_embd  = 256;
    uint32_t n_head  = 2;
    uint32_t n_ff    = 384;
    uint32_t n_layer = mtp ? 3 : 2;
    if (arch == LLM_ARCH_LLAMA4) {
        n_layer = 4; // hparams.n_no_rope_layer_step is hard-coded to 4
    } else if (arch == LLM_ARCH_GEMMA4) {
        n_embd = 128;
        n_head = 2;
        n_ff   = 192;
        n_layer = 5; // need at least 5 for swa_pattern (every 5th is full_attention)
    } else if (arch == LLM_ARCH_GEMMA3N) {
        n_embd = 64;
        n_head = 1;
        n_ff   = 96;
        n_layer = 22; // hparams.n_layer_kv_from_start = 20 is hardcoded
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_MISTRAL4) {
        n_embd = 128;
        n_head = 1;
        n_ff   = 192;
    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_CHAMELEON) {
        n_vocab = 10240;
    } else if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        n_embd  = 128;
        n_head  = 4;
        n_ff    = 24;
        n_layer = 3;
    }

    const uint32_t n_embd_head = n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llm_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));

    if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        std::vector<uint32_t> n_ff_per_layer;
        n_ff_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_ff_per_layer.push_back(il <= 1 ? 0 : n_ff);
        }
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff_per_layer);
    } else {
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,   false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,             1.0f);
    ms.add_kv(LLM_KV_TIME_MIX_EXTRA_DIM,      uint32_t(64));
    ms.add_kv(LLM_KV_TIME_DECAY_EXTRA_DIM,    uint32_t(128));
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(2));

    if (arch == LLM_ARCH_PLAMO2 || arch == LLM_ARCH_JAMBA || arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE ||
            arch == LLM_ARCH_GRANITE_HYBRID || arch == LLM_ARCH_LFM2 || arch == LLM_ARCH_LFM2MOE || arch == LLM_ARCH_KIMI_LINEAR) {
        GGML_ASSERT(n_layer >= 2);
        std::vector<uint32_t> n_head_per_layer;
        n_head_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_head_per_layer.push_back(il == 1 ? 0 : n_head);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head_per_layer);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_per_layer);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head);
    }

    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, 8.0f);
    if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_MISTRAL4) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       uint32_t(576));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
    } else if (arch == LLM_ARCH_MINIMAX_M3) {
        // partial rotary: n_rot must not exceed the indexer key length (64)
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
    }
    ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV,              1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,       uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,            uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,           uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,         n_ctx/8);

    if (arch == LLM_ARCH_GEMMA4) {
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,      n_embd/2);
        ms.add_kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS,      uint32_t(0));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,        n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,      n_embd_head);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        // SWA pattern: every 5th layer is full attention (matches E2B layer_types)
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(5));
    } else if (arch == LLM_ARCH_COHERE2MOE || arch == LLM_ARCH_MIMO2 || arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_ERGO) {
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back(il % 2);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    }

    // MSA requires one indexer head per GQA (KV) head, unlike the DSA archs where the
    // indexer head count is independent of the main attention head count.
    if (arch == LLM_ARCH_QWEN4EXP) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,    uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, uint32_t(8));
        // without this the QSA layers fall back to dense and go uncovered
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(n_layer, 4));

        if (mtp) {
            ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS, uint32_t(1));

            // The virtual model loader uses tensor presence to distinguish a combined
            // target+MTP file from an MTP-only sidecar.
            ggml_tensor t;
            memset(&t, 0, sizeof(ggml_tensor));
            t.type = GGML_TYPE_F16;
            ggml_set_name(&t, "blk.0.hc_attn_norm.weight");
            gguf_add_tensor(ms.gguf_ctx, &t);
        }
    }

    if ((arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE) && mtp) {
        ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS, uint32_t(1));
    }

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   arch == LLM_ARCH_MINIMAX_M3 ? n_head : uint32_t(1));
    // qwen4exp ropes indexer keys with the main rotary width, so its head can't be < n_rot
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,
              arch == LLM_ARCH_QWEN4EXP ? n_embd_head : uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, uint32_t(1));
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,         "no_vocab");

    if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        // no_vocab takes its size from the vocab size key, so the padded and unpadded sizes are equal here
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,   uint32_t(16));
        ms.add_kv(LLM_KV_ATTENTION_QK_CLIP,           0.25f);
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP,     0.1f);
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,   0.1f);
        // the inkling2_loop core boundaries must be multiples of the block size
        ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(arch == LLM_ARCH_INKLING2_LOOP ? 1 : 2));
        ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(4));
        ms.add_kv(LLM_KV_VOCAB_SIZE_UNPADDED,         n_vocab);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        0.2f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 0.3f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,        8.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     30.0f);
        std::vector<uint8_t> pattern(n_layer);
        for (uint32_t i = 0; i < n_layer; ++i) {
            pattern[i] = i % 2 == 0;
        }
        gguf_set_arr_data(ret.get(), LLM_KV(arch)(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(), GGUF_TYPE_BOOL, pattern.data(), pattern.size());
        if (arch == LLM_ARCH_INKLING2_LOOP) {
            // prelude 0, core 1, coda 2; the loader adds slot 3 for the second pass over the core
            ms.add_kv(LLM_KV_LOOP_START,     uint32_t(1));
            ms.add_kv(LLM_KV_LOOP_END,       uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_COUNT,     uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_GATE_RANK, uint32_t(8));
            ms.add_kv(LLM_KV_LOOP_VARYING,   false);
        }
    }
    // ms.add_kv(LLM_KV_DENSE_2_FEAT_OUT,     n_embd);
    // ms.add_kv(LLM_KV_DENSE_3_FEAT_IN,      n_embd);

    if (moe) {
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,  uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_COUNT,               uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,          uint32_t(1));
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,        uint32_t(1));
        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,         uint32_t(2)); // sigmoid
        ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,         1.0f);
        ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,          uint32_t(1));
    }

    if (arch == LLM_ARCH_ERGO) {
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,              2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,               true);
    }

    ms.add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,   n_embd);
    ms.add_kv(LLM_KV_POSNET_BLOCK_COUNT,        n_layer);
    ms.add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, n_embd);
    ms.add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,      n_layer);
    ms.add_kv(LLM_KV_XIELU_ALPHA_N,             1.0f);
    ms.add_kv(LLM_KV_XIELU_ALPHA_P,             1.0f);
    ms.add_kv(LLM_KV_XIELU_BETA,                1.0f);
    ms.add_kv(LLM_KV_XIELU_EPS,                 1.0e-7f);
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,            arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP ? 256 : 2*n_embd);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,           uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,            uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,        n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,           arch == LLM_ARCH_PLAMO2 ? 0 : uint32_t(2));
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,              uint32_t(128));
    ms.add_kv(LLM_KV_WKV_HEAD_SIZE,             n_embd/n_head);
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,         uint32_t(3));

    for (uint32_t il = 0; il < n_layer; il++) {
        ggml_tensor t;
        memset(&t, 0, sizeof(ggml_tensor));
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

static bool silent_model_load_progress(float /*progress*/, void * /*user_data*/) {
    return true;
}

static std::pair<llama_model_ptr, llama_context_ptr> get_model_and_ctx(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER, bool encode = false, bool mtp = false) {
    GGML_ASSERT((gguf_ctx == nullptr) != (file == nullptr));
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    std::vector<ggml_backend_dev_t> devs_copy = devs;
    devs_copy.push_back(nullptr);
    model_params.devices = devs_copy.data();
    model_params.split_mode = split_mode;
    model_params.load_mtp = mtp;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 0;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.ctx_type = mtp ? LLAMA_CONTEXT_TYPE_MTP : LLAMA_CONTEXT_TYPE_DEFAULT;
    if (!encode) {
        ctx_params.n_ubatch = 64;
    }

    size_t tmp = seed;
    llama_model_ptr model(gguf_ctx != nullptr ?
        llama_model_init_from_user(gguf_ctx, set_tensor_data, &tmp, model_params) :
        llama_model_load_from_file_ptr(file, model_params));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }
    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return std::make_pair(std::move(model), std::move(lctx));
}

static std::vector<float> get_mtp_logits(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, const size_t seed) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_ctx    = llama_n_ctx(lctx);
    const uint32_t n_tokens = tokens.size();
    const int32_t  n_embd   = llama_model_n_embd_out(model);
    GGML_ASSERT(n_tokens <= n_ctx);

    llama_batch batch = llama_batch_init(n_ctx, n_embd, 1);
    // MTP batches carry the next token and the target model's hidden row.
    batch.token = (llama_token *) malloc(sizeof(llama_token) * n_ctx);

    std::mt19937 gen(seed);
    std::normal_distribution<float> dis(0.0f, 1.0e-2f);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        batch.token[i] = tokens[i];
        for (int32_t j = 0; j < n_embd; ++j) {
            batch.embd[(size_t) i * n_embd + j] = dis(gen);
        }
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    batch.n_tokens = n_tokens;

    if (llama_decode(lctx, batch)) {
        llama_batch_free(batch);
        throw std::runtime_error("failed to decode MTP batch");
    }

    std::vector<float> ret;
    ret.reserve(n_tokens*n_vocab);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        for (uint32_t j = 0; j < n_vocab; ++j) {
            ret.push_back(logits_ith[j]);
        }
    }
    llama_batch_free(batch);
    return ret;
}

static std::vector<float> get_logits(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens,
        bool encode = false, bool embeddings_nextn = false) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_ctx    = llama_n_ctx(lctx);
    const uint32_t n_tokens = tokens.size();
    llama_batch batch = llama_batch_init(n_ctx, 0, 1);
    GGML_ASSERT(n_tokens <= n_ctx);
    for (uint32_t pos = 0; pos < n_tokens; pos++) {
        common_batch_add(batch, tokens[pos], pos, {0}, true);
    }
    batch.n_tokens = n_tokens;
    llama_set_embeddings_nextn(lctx, embeddings_nextn, false);
    if (encode) {
        if (llama_encode(lctx, batch)) {
            llama_batch_free(batch);
            throw std::runtime_error("failed to encode batch");
        }
    }
    if (llama_decode(lctx, batch)) {
        llama_batch_free(batch);
        throw std::runtime_error("failed to decode batch");
    }

    if (embeddings_nextn) {
        GGML_ASSERT(llama_get_embeddings_nextn(lctx) != nullptr);
        GGML_ASSERT(llama_get_embeddings_nextn_ith(lctx, n_tokens - 1) != nullptr);
    }

    std::vector<float> ret;
    ret.reserve(n_tokens*n_vocab);
    for (uint32_t i = 0; i < n_tokens; i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        for (uint32_t j = 0; j < n_vocab; j++) {
            ret.push_back(logits_ith[j]);
        }
    }
    llama_batch_free(batch);
    return ret;
}

// Qwen3.5-family models must produce bitwise identical beta/gate activations and logits whether ssm_beta
// and ssm_alpha run as one row-stacked projection (default) or as two (LLAMA_SSM_AB_SEPARATE=1), at decode
// and prefill widths. The activations are compared directly because the synthetic weights are too small
// for the logits alone to expose a wrong alpha or beta.
static void set_ssm_ab_separate(bool separate) {
#ifdef _WIN32
    _putenv_s("LLAMA_SSM_AB_SEPARATE", separate ? "1" : "");
#else
    if (separate) {
        setenv("LLAMA_SSM_AB_SEPARATE", "1", 1);
    } else {
        unsetenv("LLAMA_SSM_AB_SEPARATE");
    }
#endif
}

struct ssm_ab_capture {
    std::vector<std::pair<std::string, std::vector<uint8_t>>> tensors;
};

static bool ssm_ab_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    const char * name = ggml_get_name(t);
    const bool want = strncmp(name, "beta_sigmoid-", 13) == 0 || strncmp(name, "gate-", 5) == 0;
    if (ask) {
        return want;
    }
    if (want) {
        auto * cap = (ssm_ab_capture *) user_data;
        std::vector<uint8_t> data(ggml_nbytes(t));
        ggml_backend_tensor_get(t, data.data(), 0, data.size());
        cap->tensors.emplace_back(name, std::move(data));
    }
    return true;
}

static int test_ssm_beta_alpha_cat(const size_t seed) {
    static int n_cat_logs = 0;
    llama_log_set([](ggml_log_level /*level*/, const char * text, void * /*user_data*/) {
        if (strstr(text, "run ssm_beta and ssm_alpha as one projection")) {
            n_cat_logs++;
        }
    }, nullptr);

    int n_fail = 0;
    for (const llm_arch arch : { LLM_ARCH_QWEN35, LLM_ARCH_QWEN35MOE }) {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, arch == LLM_ARCH_QWEN35MOE);
        std::vector<std::pair<std::string, std::vector<ggml_backend_dev_t>>> configs = { { "CPU", {} } };
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
            if ((type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) &&
                    strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0) {
                configs.push_back({ ggml_backend_dev_name(dev), { dev } });
            }
        }
        for (const auto & [label, devs] : configs) {
            for (const uint32_t n_tokens : { 1u, 5u, 128u }) {
                const std::vector<llama_token> tokens = get_tokens(n_tokens, 128, seed);
                std::vector<float> logits[2];
                ssm_ab_capture cap[2];
                int cat_logs[2];
                for (int separate = 0; separate < 2; separate++) {
                    if (separate) {
                        set_ssm_ab_separate(true);
                    } else {
                        set_ssm_ab_separate(false);
                    }
                    const int before = n_cat_logs;
                    llama_model_params model_params = llama_model_default_params();
                    model_params.progress_callback = silent_model_load_progress;
                    std::vector<ggml_backend_dev_t> devs_copy = devs;
                    devs_copy.push_back(nullptr);
                    model_params.devices = devs_copy.data();
                    size_t tmp = seed;
                    llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tmp, model_params));
                    if (!model) {
                        throw std::runtime_error("failed to create llama model");
                    }
                    llama_context_params ctx_params = llama_context_default_params();
                    ctx_params.n_ctx = 0;
                    ctx_params.n_threads = 4;
                    ctx_params.n_threads_batch = 4;
                    ctx_params.n_ubatch = 64;
                    ctx_params.cb_eval = ssm_ab_eval_cb;
                    ctx_params.cb_eval_user_data = &cap[separate];
                    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
                    if (!lctx) {
                        throw std::runtime_error("failed to create llama context");
                    }
                    cat_logs[separate] = n_cat_logs - before;
                    cap[separate].tensors.clear();
                    logits[separate] = get_logits(model.get(), lctx.get(), tokens);
                }
                set_ssm_ab_separate(false);
                const bool used_cat = cat_logs[0] > 0 && cat_logs[1] == 0;
                const bool bitwise = logits[0].size() == logits[1].size() &&
                    memcmp(logits[0].data(), logits[1].data(), logits[0].size()*sizeof(float)) == 0;
                const bool acts = !cap[0].tensors.empty() && cap[0].tensors == cap[1].tensors;
                printf("%-10s %-6s n_tokens=%3u concat_used=%s activations=%zu bitwise_activations=%s bitwise_logits=%s\n",
                    llm_arch_name(arch), label.c_str(), n_tokens, used_cat ? "yes" : "NO", cap[0].tensors.size(),
                    acts ? "yes" : "NO", bitwise ? "yes" : "NO");
                n_fail += !(used_cat && bitwise && acts);
            }
        }
    }
    printf("ssm_beta_alpha_cat: %s\n", n_fail == 0 ? "OK" : "FAIL");
    return n_fail == 0 ? 0 : 1;
}

static bool moe_mandatory(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_GROK:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_RND1:
        case LLM_ARCH_PADDLEOCR:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
        case LLM_ARCH_ERGO:
            return true;
        default:
            return false;
    }
}

static bool moe_implemented(const llm_arch arch) {
    if (moe_mandatory(arch)) {
        return true;
    }
    switch (arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_QWEN4EXP:
            return true;
        default:
            return false;
    }
}

static bool arch_supported(const llm_arch arch) {
    if (arch == LLM_ARCH_LAYA) {
        return false; // Laya executes through tools/laya, not llama_decode.
    }
    if (arch == LLM_ARCH_CLIP || arch == LLM_ARCH_GPTJ || arch == LLM_ARCH_UNKNOWN) {
        return false; // These models don't have usable implementations.
    }
    if (arch == LLM_ARCH_CHAMELEON) {
        return false; // Only half-implemented and to be removed in the future.
    }
    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        return false; // FIXME CUDA backend crashes.
    }
    if (arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        return false; // FIXME @ngxson
    }
    if (arch == LLM_ARCH_LLAMA_EMBED || arch == LLM_ARCH_GEMMA_EMBEDDING || arch == LLM_ARCH_T5ENCODER) {
        return false; // FIXME Embedding (?) models produce inconsistent results.
    }
    if (arch == LLM_ARCH_RWKV6 || arch == LLM_ARCH_RWKV6QWEN2 || arch == LLM_ARCH_RWKV7 || arch == LLM_ARCH_ARWKV7) {
        return false; // FIXME RWKV models hang indefinitely.
    }
    if (arch == LLM_ARCH_BERT || arch == LLM_ARCH_MODERN_BERT || arch == LLM_ARCH_NOMIC_BERT || arch == LLM_ARCH_NOMIC_BERT_MOE ||
            arch == LLM_ARCH_NEO_BERT || arch == LLM_ARCH_JINA_BERT_V2 || arch == LLM_ARCH_JINA_BERT_V3 || arch == LLM_ARCH_EUROBERT) {
        return false; // TODO vocab
    }
    if (arch == LLM_ARCH_PLM) {
        return false; // TODO tensor shapes
    }
    if (arch == LLM_ARCH_DEEPSEEK2OCR) {
        return false;
    }
    if (arch == LLM_ARCH_DEEPSEEK4) {
        return false;
    }

    // FIXME: these hit scheduler/view-backed-output issues with WebGPU on CI.
#ifdef GGML_USE_WEBGPU
    if (arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA || arch == LLM_ARCH_MINIMAX_M3) {
        return false;
    }
#endif // GGML_USE_WEBGPU

    return true;
}

// Every recurrent or hybrid arch is held to the rule. An exemption names the arch, the weight it covers (nullptr: every
// weight of the arch) and why the rule does not or cannot yet hold; -a ARCH checks an exempted arch anyway.
struct multi_seq_mm_exemption {
    llm_arch     arch;
    const char * weight;
    const char * reason;
};

static const multi_seq_mm_exemption multi_seq_mm_exemptions[] = {
    { LLM_ARCH_KIMI_LINEAR, "attn_v_b",
      "with non-unified KV the MLA value decompression multiplies this weight once per KV stream, so each stream "
      "re-reads it; not fixed here" },
    { LLM_ARCH_PLAMO2, nullptr,
      "ssm_in, ssm_x, ssm_dt and ssm_out still take [n, n_seq_tokens, n_seqs] activations (plamo2.cpp has its own "
      "mamba layer); no PLaMo-2 GGUF was available to verify the change" },
};

static const multi_seq_mm_exemption * multi_seq_mm_find_exemption(const llm_arch arch, const char * weight) {
    for (const auto & e : multi_seq_mm_exemptions) {
        if (e.arch != arch) {
            continue;
        }
        if (e.weight == nullptr || (weight != nullptr && strstr(weight, e.weight) != nullptr)) {
            return &e;
        }
    }
    return nullptr;
}

// A projection whose activations arrive as [n_embd, n_seq_tokens, n_seqs] makes the backends treat each sequence as
// its own matrix-vector product and re-read the weight once per sequence, so batched decode slows with every added
// stream. Every MUL_MAT on a weight must therefore see its activations as one 2-D [n_embd, n_tokens] matrix when a
// ubatch spans several sequences.
struct weight_mm_capture {
    llm_arch arch = LLM_ARCH_UNKNOWN;
    bool apply_exemptions = true;
    std::vector<std::string> broadcast;
    int n_weight_mm = 0;
    int n_exempt = 0;
};

static bool weight_mm_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    if (!ask || t->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * w = t->src[0]->view_src ? t->src[0]->view_src : t->src[0];
    if (w->buffer == nullptr || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    auto * cap = (weight_mm_capture *) user_data;
    cap->n_weight_mm++;
    const ggml_tensor * x = t->src[1];
    if (x->ne[2] * x->ne[3] > 1 && w->ne[2] * w->ne[3] == 1) {
        if (cap->apply_exemptions && multi_seq_mm_find_exemption(cap->arch, w->name) != nullptr) {
            cap->n_exempt++;
            return false;
        }
        cap->broadcast.push_back(std::string(ggml_get_name(t)) + " (" + w->name + ", src1 " +
            std::to_string(x->ne[0]) + "x" + std::to_string(x->ne[1]) + "x" + std::to_string(x->ne[2]) + "x" +
            std::to_string(x->ne[3]) + ")");
    }
    return false;
}

static int test_multi_seq_weight_mm(const llm_arch target_arch, const size_t seed) {
    llama_log_set([](ggml_log_level /*level*/, const char * /*text*/, void * /*user_data*/) {}, nullptr);

    const uint32_t n_seqs = 4;
    int n_fail = 0;
    int n_checked = 0;
    for (const llm_arch arch : llm_arch_all()) {
        if (target_arch != LLM_ARCH_UNKNOWN && arch != target_arch) {
            continue;
        }
        if (arch == LLM_ARCH_UNKNOWN || !arch_supported(arch) || arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH) {
            continue;
        }
        if (!llm_arch_is_recurrent(arch) && !llm_arch_is_hybrid(arch)) {
            continue; // only recurrent memory splits a ubatch into equal per-sequence slices
        }
        const multi_seq_mm_exemption * whole = multi_seq_mm_find_exemption(arch, nullptr);
        if (whole != nullptr && target_arch == LLM_ARCH_UNKNOWN) {
            printf("%-14s exempt: %s\n", llm_arch_name(arch), whole->reason);
            continue;
        }
        const bool moe = moe_mandatory(arch);
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);

        llama_model_params model_params = llama_model_default_params();
        model_params.progress_callback = silent_model_load_progress;
        std::vector<ggml_backend_dev_t> devs = { nullptr }; // CPU: the property is in the graph, not a backend
        model_params.devices = devs.data();
        size_t tmp = seed;
        llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tmp, model_params));
        if (!model) {
            throw std::runtime_error("failed to create llama model");
        }

        for (const uint32_t n_seq_tokens : { 1u, 2u }) {
            weight_mm_capture cap;
            cap.arch = arch;
            cap.apply_exemptions = target_arch == LLM_ARCH_UNKNOWN;
            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx = 0;
            ctx_params.n_seq_max = n_seqs;
            ctx_params.n_threads = 4;
            ctx_params.n_threads_batch = 4;
            ctx_params.n_ubatch = 64;
            ctx_params.cb_eval = weight_mm_eval_cb;
            ctx_params.cb_eval_user_data = &cap;
            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            if (!lctx) {
                throw std::runtime_error("failed to create llama context");
            }

            const std::vector<llama_token> tokens = get_tokens(n_seqs * n_seq_tokens, 128, seed);
            llama_batch batch = llama_batch_init(n_seqs * n_seq_tokens, 0, 1);
            for (uint32_t s = 0; s < n_seqs; s++) {
                for (uint32_t i = 0; i < n_seq_tokens; i++) {
                    common_batch_add(batch, tokens[s * n_seq_tokens + i], i, { (llama_seq_id) s }, i == n_seq_tokens - 1);
                }
            }
            const int ret = llama_decode(lctx.get(), batch);
            llama_batch_free(batch);
            if (ret != 0) {
                throw std::runtime_error(std::string("failed to decode a multi-sequence batch for ") + llm_arch_name(arch));
            }

            const bool ok = cap.n_weight_mm > 0 && cap.broadcast.empty();
            printf("%-14s n_seqs=%u n_seq_tokens=%u weight_mul_mats=%d per_sequence=%zu exempt=%d %s\n", llm_arch_name(arch),
                n_seqs, n_seq_tokens, cap.n_weight_mm, cap.broadcast.size(), cap.n_exempt, ok ? "OK" : "FAIL");
            for (size_t i = 0; i < cap.broadcast.size() && i < 4; i++) {
                printf("    %s\n", cap.broadcast[i].c_str());
            }
            n_fail += !ok;
            n_checked++;
        }
    }
    printf("multi_seq_weight_mm: %d configs, %s\n", n_checked, n_fail == 0 && n_checked > 0 ? "OK" : "FAIL");
    return n_fail == 0 && n_checked > 0 ? 0 : 1;
}

// A qwen3.5 GGUF in the layout upstream llama.cpp v1.0.0 converts to, with [attn_qkv | attn_gate] and
// [ssm_beta | ssm_alpha] stored as one weight each, must load and run bitwise identically to the same model with
// the four separate weights. A file that mixes the layouts or lacks a half must fail at load naming the tensor.
enum merged_layout_variant {
    MERGED_LAYOUT_OK,
    MERGED_LAYOUT_SWAPPED,      // halves in the wrong order: loads, must compute something else
    MERGED_LAYOUT_MIXED,        // merged attn_qkv_gate next to a separate attn_gate
    MERGED_LAYOUT_SHORT,        // merged attn_qkv_gate without the gate rows
    MERGED_LAYOUT_MISSING_HALF, // separate ssm_beta, no ssm_alpha, no merged weight
};

static bool name_has_suffix(const std::string & name, const char * suffix) {
    const size_t n = strlen(suffix);
    return name.size() >= n && name.compare(name.size() - n, n, suffix) == 0;
}

// rewrites the separate-layout GGUF at path_in and returns the number of weights written merged
static int write_merged_layout(const std::string & path_in, const std::string & path_out, const merged_layout_variant variant) {
    ggml_context * ctx_data_raw = nullptr;
    gguf_init_params gip = { /*.no_alloc =*/ false, /*.ctx =*/ &ctx_data_raw };
    gguf_context_ptr src(gguf_init_from_file(path_in.c_str(), gip));
    ggml_context_ptr ctx_data(ctx_data_raw);
    if (!src || !ctx_data) {
        throw std::runtime_error("failed to read " + path_in);
    }

    gguf_context_ptr dst(gguf_init_empty());
    gguf_set_kv(dst.get(), src.get());

    const int64_t n_tensors = gguf_get_n_tensors(src.get());
    ggml_init_params ip = { (size_t) n_tensors*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx_new(ggml_init(ip));
    std::vector<std::vector<uint8_t>> storage;

    static const struct { const char * first; const char * second; const char * merged; } pairs[] = {
        { ".attn_qkv.weight", ".attn_gate.weight",  ".attn_qkv_gate.weight"  },
        { ".ssm_beta.weight", ".ssm_alpha.weight",  ".ssm_beta_alpha.weight" },
    };

    int n_merged = 0;
    for (int64_t i = 0; i < n_tensors; i++) {
        const std::string name = gguf_get_tensor_name(src.get(), i);
        ggml_tensor * t = ggml_get_tensor(ctx_data.get(), name.c_str());
        GGML_ASSERT(t != nullptr);

        bool handled = false;
        for (const auto & pair : pairs) {
            const bool is_qkv = strcmp(pair.first, ".attn_qkv.weight") == 0;
            if (name_has_suffix(name, pair.second)) {
                const std::string first = name.substr(0, name.size() - strlen(pair.second)) + pair.first;
                if (ggml_get_tensor(ctx_data.get(), first.c_str()) == nullptr) {
                    break; // not half of a pair (the gate of a full-attention arch), keep it
                }
                handled = !(variant == MERGED_LAYOUT_MIXED && is_qkv);
                break;
            }
            if (!name_has_suffix(name, pair.first)) {
                continue;
            }
            const std::string prefix = name.substr(0, name.size() - strlen(pair.first));
            ggml_tensor * t2 = ggml_get_tensor(ctx_data.get(), (prefix + pair.second).c_str());
            if (t2 == nullptr) {
                break;
            }
            GGML_ASSERT(t->type == t2->type && t->ne[0] == t2->ne[0]);
            if (variant == MERGED_LAYOUT_MISSING_HALF && !is_qkv) {
                break; // keep ssm_beta as it is; ssm_alpha is dropped above
            }

            const ggml_tensor * a = variant == MERGED_LAYOUT_SWAPPED ? t2 : t;
            const ggml_tensor * b = variant == MERGED_LAYOUT_SWAPPED ? t  : t2;
            const bool drop_second = variant == MERGED_LAYOUT_SHORT && is_qkv;
            std::vector<uint8_t> data(ggml_nbytes(a) + (drop_second ? 0 : ggml_nbytes(b)));
            memcpy(data.data(), a->data, ggml_nbytes(a));
            if (!drop_second) {
                memcpy(data.data() + ggml_nbytes(a), b->data, ggml_nbytes(b));
            }

            ggml_tensor * m = ggml_new_tensor_2d(ctx_new.get(), t->type, t->ne[0], a->ne[1] + (drop_second ? 0 : b->ne[1]));
            ggml_set_name(m, (prefix + pair.merged).c_str());
            storage.push_back(std::move(data));
            m->data = storage.back().data();
            gguf_add_tensor(dst.get(), m);
            n_merged++;
            handled = true;
            break;
        }
        if (!handled) {
            gguf_add_tensor(dst.get(), t);
        }
    }

    if (!gguf_write_to_file(dst.get(), path_out.c_str(), false)) {
        throw std::runtime_error("failed to write " + path_out);
    }
    return n_merged;
}

struct merged_layout_run {
    bool loaded = false;
    std::vector<float> logits;
    ssm_ab_capture cap;
};

static bool merged_layout_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    const char * name = ggml_get_name(t);
    const bool want = strncmp(name, "beta_sigmoid-", 13) == 0 || strncmp(name, "gate-", 5) == 0 ||
                      strncmp(name, "z-", 2) == 0 || strncmp(name, "linear_attn_qkv_mixed-", 22) == 0;
    if (ask) {
        return want;
    }
    if (want) {
        auto * cap = (ssm_ab_capture *) user_data;
        std::vector<uint8_t> data(ggml_nbytes(t));
        ggml_backend_tensor_get(t, data.data(), 0, data.size());
        cap->tensors.emplace_back(name, std::move(data));
    }
    return true;
}

static merged_layout_run merged_layout_load_and_run(
        const std::string & path, const std::vector<ggml_backend_dev_t> & devs, const llama_load_mode load_mode,
        const std::vector<llama_token> & tokens) {
    merged_layout_run ret;
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    std::vector<ggml_backend_dev_t> devs_copy = devs;
    devs_copy.push_back(nullptr);
    model_params.devices  = devs_copy.data();
    model_params.load_mode = load_mode;
    llama_model_ptr model(llama_model_load_from_file(path.c_str(), model_params));
    if (!model) {
        return ret;
    }
    ret.loaded = true;
    if (tokens.empty()) {
        return ret;
    }
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 0;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch = 64;
    ctx_params.cb_eval = merged_layout_eval_cb;
    ctx_params.cb_eval_user_data = &ret.cap;
    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    ret.cap.tensors.clear();
    ret.logits = get_logits(model.get(), lctx.get(), tokens);
    return ret;
}

static int test_merged_layout(const size_t seed) {
    static std::string log_text;
    static int n_split_logs = 0;
    llama_log_set([](ggml_log_level /*level*/, const char * text, void * /*user_data*/) {
        log_text += text;
        if (strstr(text, "merged attn_qkv_gate/ssm_beta_alpha weights")) {
            n_split_logs++;
        }
    }, nullptr);

    const std::string base = (std::filesystem::temp_directory_path() /
        ("test-merged-layout-" + std::to_string(seed) + "-" + std::to_string(std::random_device()()))).string();
    const std::string path_separate = base + "-separate.gguf";
    const std::string path_merged   = base + "-merged.gguf";
    const std::string path_swapped  = base + "-swapped.gguf";
    const std::string path_bad      = base + "-bad.gguf";
    struct cleanup {
        std::vector<std::string> paths;
        ~cleanup() {
            for (const auto & p : paths) {
                std::remove(p.c_str());
            }
        }
    } files { { path_separate, path_merged, path_swapped, path_bad } };

    {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN35, false);
        auto model_and_ctx = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, {});
        llama_model_save_to_file(model_and_ctx.first.get(), path_separate.c_str());
    }

    int n_fail = 0;
    const int n_merged = write_merged_layout(path_separate, path_merged, MERGED_LAYOUT_OK);
    write_merged_layout(path_separate, path_swapped, MERGED_LAYOUT_SWAPPED);
    printf("merged weights written: %d\n", n_merged);
    n_fail += n_merged < 2 || n_merged % 2 != 0;

    std::vector<std::pair<std::string, std::vector<ggml_backend_dev_t>>> configs = { { "CPU", {} } };
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            configs.push_back({ ggml_backend_dev_name(dev), { dev } });
        }
    }

    for (const auto & [label, devs] : configs) {
        for (const llama_load_mode load_mode : { LLAMA_LOAD_MODE_MMAP, LLAMA_LOAD_MODE_NONE, LLAMA_LOAD_MODE_DIRECT_IO }) {
            for (const uint32_t n_tokens : { 1u, 5u, 64u }) {
                const std::vector<llama_token> tokens = get_tokens(n_tokens, 128, seed);
                const merged_layout_run separate = merged_layout_load_and_run(path_separate, devs, load_mode, tokens);
                const int before = n_split_logs;
                const merged_layout_run merged   = merged_layout_load_and_run(path_merged,   devs, load_mode, tokens);
                const bool split = n_split_logs - before == 1;
                const merged_layout_run swapped  = merged_layout_load_and_run(path_swapped,  devs, load_mode, tokens);

                const bool loaded = separate.loaded && merged.loaded && swapped.loaded;
                const bool logits = loaded && !separate.logits.empty() && separate.logits.size() == merged.logits.size() &&
                    memcmp(separate.logits.data(), merged.logits.data(), separate.logits.size()*sizeof(float)) == 0;
                const bool acts = loaded && !separate.cap.tensors.empty() && separate.cap.tensors == merged.cap.tensors;
                // the negative control: a split at the wrong row must not go unnoticed by this comparison
                const bool control = loaded && separate.cap.tensors != swapped.cap.tensors;
                printf("%-10s load=%-9s n_tokens=%2u loaded=%s split=%s activations=%zu bitwise_activations=%s bitwise_logits=%s swapped_differs=%s\n",
                    label.c_str(), llama_load_mode_name(load_mode), n_tokens, loaded ? "yes" : "NO", split ? "yes" : "NO", separate.cap.tensors.size(),
                    acts ? "yes" : "NO", logits ? "yes" : "NO", control ? "yes" : "NO");
                n_fail += !(loaded && split && logits && acts && control);
            }
        }
    }

    static const struct { merged_layout_variant variant; const char * label; std::vector<const char *> expect; } bad[] = {
        { MERGED_LAYOUT_MIXED,        "mixed",        { "blk.0.attn_gate.weight", "blk.0.attn_qkv_gate.weight" } },
        { MERGED_LAYOUT_SHORT,        "short",        { "blk.0.attn_qkv_gate.weight", "wrong shape" } },
        { MERGED_LAYOUT_MISSING_HALF, "missing half", { "blk.0.ssm_alpha.weight" } },
    };
    for (const auto & b : bad) {
        write_merged_layout(path_separate, path_bad, b.variant);
        for (const llama_load_mode load_mode : { LLAMA_LOAD_MODE_MMAP, LLAMA_LOAD_MODE_NONE, LLAMA_LOAD_MODE_DIRECT_IO }) {
            log_text.clear();
            const merged_layout_run run = merged_layout_load_and_run(path_bad, {}, load_mode, {});
            bool named = true;
            for (const char * e : b.expect) {
                named = named && log_text.find(e) != std::string::npos;
            }
            printf("%-12s load=%-9s refused=%s names_tensor=%s\n", b.label, llama_load_mode_name(load_mode), run.loaded ? "NO" : "yes", named ? "yes" : "NO");
            n_fail += run.loaded || !named;
        }
    }

    printf("merged_layout: %s\n", n_fail == 0 ? "OK" : "FAIL");
    return n_fail == 0 ? 0 : 1;
}

// A batch of several sequences must give bitwise identical logits whether its sequences sit in consecutive
// streams of a per-sequence KV cache (one view covers them) or in scattered ones (the attention picks each stream
// by index), and the scattered sequences must share one ubatch. A server reuses whichever slots are free, so the
// sequences that decode together rarely have consecutive ids. Without flash attention nothing reads streams by
// index: sequences with an attention cache then decode in separate ubatches, as they did before.
struct scattered_seq_run {
    std::vector<float> logits;
    int n_ubatch_joint = 0;
};

static bool scattered_seq_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    if (ask && strcmp(t->name, "result_output") == 0) {
        ++*(int *) user_data;
    }
    return false;
}

static scattered_seq_run scattered_seq_decode(
        llama_model * model, const std::vector<llama_seq_id> & ids, const uint32_t n_seq_max, const uint32_t n_rs_seq,
        const bool flash_attn, const uint32_t n_prompt, const uint32_t n_ubatch, const size_t seed,
        const uint32_t n_tail, const bool kv_offload, const uint32_t n_steps = 3) {
    const uint32_t n_seqs  = ids.size();
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    int n_ubatch_seen = 0;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx             = n_seq_max*(n_prompt + 4*n_seqs + n_steps + n_tail + 64);
    ctx_params.n_batch           = std::max(n_ubatch, n_prompt + 4*n_seqs);
    ctx_params.n_ubatch          = n_ubatch;
    ctx_params.n_seq_max         = n_seq_max;
    ctx_params.n_rs_seq          = n_rs_seq;
    ctx_params.kv_unified        = false;
    ctx_params.offload_kqv       = kv_offload;
    ctx_params.flash_attn_type   = flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    ctx_params.n_threads         = 4;
    ctx_params.n_threads_batch   = 4;
    ctx_params.cb_eval           = scattered_seq_eval_cb;
    ctx_params.cb_eval_user_data = &n_ubatch_seen;
    llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }

    scattered_seq_run ret;
    auto keep = [&](const int32_t i) {
        const float * logits = llama_get_logits_ith(lctx.get(), i);
        ret.logits.insert(ret.logits.end(), logits, logits + n_vocab);
    };

    const std::vector<llama_token> tokens = get_tokens(n_seqs*(n_prompt + 4*n_seqs + n_steps + n_tail), std::min(n_vocab, 32000u), seed);
    size_t i_token = 0;
    std::vector<llama_pos> pos(n_seqs, 0);

    llama_batch batch = llama_batch_init(ctx_params.n_batch, 0, 1);
    auto decode = [&]() {
        if (llama_decode(lctx.get(), batch) != 0) {
            llama_batch_free(batch);
            throw std::runtime_error("failed to decode batch");
        }
    };

    // each sequence gets a prompt of its own length, alone in its batch
    for (uint32_t s = 0; s < n_seqs; s++) {
        const uint32_t n = n_prompt + 4*s;
        common_batch_clear(batch);
        for (uint32_t i = 0; i < n; i++) {
            common_batch_add(batch, tokens[i_token++], pos[s]++, { ids[s] }, i == n - 1);
        }
        decode();
        keep(-1);
    }

    // then all of them decode together, listed last sequence first as a server lists its slots in any order:
    // one token each for n_steps batches, then n_tail tokens each
    n_ubatch_seen = 0;
    for (uint32_t step = 0; step < n_steps + 1; step++) {
        const uint32_t n = step < n_steps ? 1 : n_tail;
        common_batch_clear(batch);
        for (uint32_t r = 0; r < n_seqs; r++) {
            const uint32_t s = n_seqs - 1 - r;
            for (uint32_t i = 0; i < n; i++) {
                common_batch_add(batch, tokens[i_token++], pos[s]++, { ids[s] }, i == n - 1);
            }
        }
        decode();
        for (uint32_t r = 0; r < n_seqs; r++) {
            keep(r*n + n - 1);
        }
    }
    ret.n_ubatch_joint = n_ubatch_seen;

    llama_batch_free(batch);
    return ret;
}

// what a configuration has to do with scattered sequences besides giving the logits of consecutive ones
enum scattered_seq_expect {
    SCATTERED_SEQ_JOINS, // one ubatch per joint batch
    SCATTERED_SEQ_SPLITS, // more ubatches than joint batches: nothing reads the streams by index
    SCATTERED_SEQ_EITHER, // joins or splits, depending on where the layers of the model are
};

// the batches of a run with a model file
struct scattered_seq_params {
    int32_t  n_gpu_layers = 999;
    bool     kv_offload   = true;
    uint32_t n_tail       = 4;   // tokens per sequence in the last joint batch
    uint32_t n_steps      = 3;   // joint batches of one token per sequence
    uint32_t n_prompt     = 300;
    uint32_t n_seq_max    = 8;
    std::vector<llama_seq_id> ids; // the scattered sequences, default: three sets of four
};

static int test_scattered_seq(const llm_arch target_arch, const size_t seed, const std::string & model_path, const scattered_seq_params & params) {
    llama_log_set([](ggml_log_level /*level*/, const char * /*text*/, void * /*user_data*/) {}, nullptr);

    const uint32_t n_seq_max = params.n_seq_max;
    std::vector<llama_seq_id> ids_ref = { 0, 1, 2, 3 };
    std::vector<std::vector<llama_seq_id>> ids_scattered = { { 1, 3, 4, 6 }, { 0, 2, 3, 7 }, { 2, 3, 5, 6 } };
    if (!params.ids.empty()) {
        ids_scattered = { params.ids };
        ids_ref.resize(params.ids.size());
        for (size_t s = 0; s < ids_ref.size(); s++) {
            ids_ref[s] = s;
        }
    }

    int n_fail = 0;
    int n_checked = 0;

    auto check = [&](llama_model * model, const char * label, const uint32_t n_rs_seq, const bool flash_attn,
            const uint32_t n_prompt, const uint32_t n_ubatch, const scattered_seq_expect expect,
            const uint32_t n_tail = 4, const bool kv_offload = true, const uint32_t n_steps = 3) {
        const int n_joint = n_steps + 1;
        const scattered_seq_run ref = scattered_seq_decode(model, ids_ref, n_seq_max, n_rs_seq, flash_attn, n_prompt, n_ubatch, seed, n_tail, kv_offload, n_steps);
        for (const auto & ids : ids_scattered) {
            const scattered_seq_run cur = scattered_seq_decode(model, ids, n_seq_max, n_rs_seq, flash_attn, n_prompt, n_ubatch, seed, n_tail, kv_offload, n_steps);
            size_t n_diff = 0;
            for (size_t i = 0; i < ref.logits.size(); i++) {
                n_diff += memcmp(&ref.logits[i], &cur.logits[i], sizeof(float)) != 0;
            }
            // one ubatch per joint batch: the scattered sequences were not decoded one by one
            const bool ok = cur.logits.size() == ref.logits.size() && ref.n_ubatch_joint == n_joint &&
                (expect == SCATTERED_SEQ_JOINS  ? n_diff == 0 && cur.n_ubatch_joint == n_joint :
                 expect == SCATTERED_SEQ_SPLITS ? cur.n_ubatch_joint > n_joint :
                 cur.n_ubatch_joint > n_joint || n_diff == 0);
            std::string seqs;
            for (const llama_seq_id id : ids) {
                seqs += (seqs.empty() ? "" : ",") + std::to_string(id);
            }
            printf("%-14s n_rs_seq=%u fa=%d seqs={%s} logits=%zu differing=%zu joint_ubatches=%d (consecutive: %d) %s\n",
                label, n_rs_seq, flash_attn, seqs.c_str(), cur.logits.size(), n_diff,
                cur.n_ubatch_joint, ref.n_ubatch_joint, ok ? "OK" : "FAIL");
            n_fail += !ok;
            n_checked++;
        }
    };

    if (!model_path.empty()) {
        // a real model on the default devices
        llama_model_params model_params = llama_model_default_params();
        model_params.progress_callback = silent_model_load_progress;
        model_params.n_gpu_layers = params.n_gpu_layers;
        llama_model_ptr model(llama_model_load_from_file(model_path.c_str(), model_params));
        if (!model) {
            throw std::runtime_error("failed to load " + model_path);
        }
        for (const uint32_t n_rs_seq : { 0u, 4u }) {
            // a cache that is not on the device of its layer, or layers on the host next to a device, keep the split
            const bool one_dev = params.kv_offload && params.n_gpu_layers > llama_model_n_layer(model.get());
            check(model.get(), "model", n_rs_seq, true, params.n_prompt, 2048, one_dev ? SCATTERED_SEQ_JOINS : SCATTERED_SEQ_EITHER,
                params.n_tail, params.kv_offload, params.n_steps);
        }
    } else {
        for (const llm_arch arch : llm_arch_all()) {
            if (target_arch != LLM_ARCH_UNKNOWN && arch != target_arch) {
                continue;
            }
            if (arch == LLM_ARCH_UNKNOWN || !arch_supported(arch) || arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH) {
                continue;
            }
            if (!llm_arch_is_recurrent(arch) && !llm_arch_is_hybrid(arch)) {
                continue; // the memories that join scattered sequences
            }
            if (arch == LLM_ARCH_LFM2 || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
                // llama_memory_hybrid_iswa and llama_memory_hybrid_idx split without join_scattered
                printf("%-14s exempt: its hybrid memory variant does not join scattered sequences\n", llm_arch_name(arch));
                continue;
            }
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe_mandatory(arch));

            llama_model_params model_params = llama_model_default_params();
            model_params.progress_callback = silent_model_load_progress;
            std::vector<ggml_backend_dev_t> devs = { nullptr };
            model_params.devices = devs.data();
            size_t tmp = seed;
            llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tmp, model_params));
            if (!model) {
                throw std::runtime_error("failed to create llama model");
            }
            for (const bool flash_attn : { true, false }) {
                check(model.get(), llm_arch_name(arch), 0, flash_attn, 9, 64,
                    flash_attn || llm_arch_is_recurrent(arch) ? SCATTERED_SEQ_JOINS : SCATTERED_SEQ_SPLITS);
            }
        }

        // a tensor-split device does not read streams by index: the cache has to keep the split there
        std::vector<ggml_backend_dev_t> devs_meta;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                devs_meta.push_back(dev);
            }
        }
        const llm_arch arch_meta = LLM_ARCH_QWEN35;
        if (!devs_meta.empty() && (target_arch == LLM_ARCH_UNKNOWN || target_arch == arch_meta)) {
            devs_meta.push_back(nullptr);
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch_meta, moe_mandatory(arch_meta));

            llama_model_params model_params = llama_model_default_params();
            model_params.progress_callback = silent_model_load_progress;
            model_params.devices = devs_meta.data();
            model_params.split_mode = LLAMA_SPLIT_MODE_TENSOR;
            size_t tmp = seed;
            llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tmp, model_params));
            if (!model) {
                throw std::runtime_error("failed to create llama model");
            }
            check(model.get(), "qwen35/meta", 0, true, 9, 64, SCATTERED_SEQ_SPLITS);
        }

        // the scheduler copies a cache to the device of the attention as views that hold the first streams only.
        // it does so when the cache is kept on the host next to offloaded layers, and when a batch of 32 rows
        // offloads the matmuls of host layers. the cache has to keep the split in both cases
        std::vector<ggml_backend_dev_t> devs_gpu;
        for (ggml_backend_dev_t dev : devs_meta) {
            if (dev != nullptr) {
                devs_gpu.push_back(dev);
            }
        }
        if (!devs_gpu.empty() && (target_arch == LLM_ARCH_UNKNOWN || target_arch == arch_meta)) {
            devs_gpu.resize(1);
            devs_gpu.push_back(nullptr);
            for (const bool partial : { false, true }) {
                gguf_context_ptr gguf_ctx = get_gguf_ctx(arch_meta, moe_mandatory(arch_meta));

                llama_model_params model_params = llama_model_default_params();
                model_params.progress_callback = silent_model_load_progress;
                model_params.devices = devs_gpu.data();
                model_params.n_gpu_layers = partial ? 1 : 999; // partial: every repeating layer stays on the host
                size_t tmp = seed;
                llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tmp, model_params));
                if (!model) {
                    throw std::runtime_error("failed to create llama model");
                }
                check(model.get(), partial ? "qwen35/partial" : "qwen35/nkvo", 0, true, 9, 64, SCATTERED_SEQ_SPLITS, 8, partial);
            }
        }
    }
    printf("scattered_seq: %d configs, %s\n", n_checked, n_fail == 0 && n_checked > 0 ? "OK" : "FAIL");
    return n_fail == 0 && n_checked > 0 ? 0 : 1;
}

static int save_models(const llm_arch target_arch, const size_t seed, const ggml_log_level log_level, const std::string & dir) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } original_logger;
        ggml_log_level min_level; // prints below this log level go to debug log
    };
    user_data_t ud;
    llama_log_get(&ud.original_logger.callback, &ud.original_logger.user_data);
    ud.min_level = log_level;

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        const ggml_log_level level_eff = level >= ud->min_level ? level : GGML_LOG_LEVEL_DEBUG;
        ud->original_logger.callback(level_eff, text, ud->original_logger.user_data);
    }, &ud);

    for (const llm_arch & arch : llm_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (target_arch != LLM_ARCH_UNKNOWN && arch != target_arch) {
            continue;
        }
        if (arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue; // FIXME: ISWA KV cache initialization needs more fixture params
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            if (!llama_model_saver_supports_arch(arch) || !arch_supported(arch)) {
                LOG_INF("%s: %s model (%s) is unsupported, skipping\n", __func__, llm_arch_name(arch), moe ? "MoE" : "dense");
                continue;
            }
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            auto model_and_ctx = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, {});
            const std::string path = dir + "/" + llm_arch_name(arch) + (moe ? "-moe.gguf" : "-dense.gguf");
            LOG_INF("%s: Saving %s model (%s) to %s...\n", __func__, llm_arch_name(arch), moe ? "MoE" : "dense", path.c_str());
            llama_model_save_to_file(model_and_ctx.first.get(), path.c_str());
        }
    }
    llama_log_set(ud.original_logger.callback, ud.original_logger.user_data);
    return 0;
}

// [T1] arch/extraction consistency: every arch in llm_arch_extracts_layer_inp must build a
// graph that produces all requested layer-input taps (0..n_layer-1, and n_layer exactly for
// the archs in llm_arch_extracts_layer_inp_final), and an arch outside the extracts list
// must be refused (llama_model_extracts_layer_inp == false). Pins M1 (allow-list out of
// sync with the graphs) and M2 (id == n_layer admitted but unpublished).
static int test_layer_inp_extraction(const llm_arch target_arch, const size_t seed, const ggml_log_level log_level) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } original_logger;
        ggml_log_level min_level;
    };
    user_data_t ud;
    llama_log_get(&ud.original_logger.callback, &ud.original_logger.user_data);
    ud.min_level = log_level;

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        const ggml_log_level level_eff = level >= ud->min_level ? level : GGML_LOG_LEVEL_DEBUG;
        ud->original_logger.callback(level_eff, text, ud->original_logger.user_data);
    }, &ud);

    bool all_ok = true;

    for (const llm_arch & arch : llm_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (target_arch != LLM_ARCH_UNKNOWN && arch != target_arch) {
            continue;
        }

        const bool extracts = llm_arch_extracts_layer_inp(arch);

        if (!extracts) {
            // an arch outside the list must be reported as non-extracting
            // (the drafter refuses it by name at load); spot-check a few
            if (arch == LLM_ARCH_QWEN2 || arch == LLM_ARCH_GRANITE || arch == LLM_ARCH_FALCON) {
                printf("%-24s| not in extracts list (expected)\n", llm_arch_name(arch));
            }
            continue;
        }

        // dflash/eagle3 are excluded from model fixtures entirely (no usable decode graphs)
        if (arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_EAGLE3) {
            continue;
        }

        const bool moe = moe_mandatory(arch) && moe_implemented(arch);
        if (!arch_supported(arch)) {
            printf("%-24s| fixture unsupported, SKIPPED (extracts = %d)\n", llm_arch_name(arch), extracts);
            continue;
        }
        if (moe_mandatory(arch) && !moe_implemented(arch)) {
            printf("%-24s| MoE fixture unsupported, SKIPPED\n", llm_arch_name(arch));
            continue;
        }

        printf("%-24s| extracting taps...\n", llm_arch_name(arch));
        fflush(stdout);

        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
        auto model_and_ctx = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, {});
        auto * lctx = model_and_ctx.second.get();

        const uint32_t n_layer = llama_model_n_layer(model_and_ctx.first.get());

        // request every tap: 0..n_layer-1 always, n_layer only where the arch claims it
        const bool final_ok = llm_arch_extracts_layer_inp_final(arch);
        for (uint32_t lid = 0; lid <= n_layer; ++lid) {
            const bool requested = lid < n_layer || final_ok;
            if (!requested) {
                continue;
            }
            llama_set_embeddings_layer_inp(lctx, lid, true);
        }

        const std::vector<llama_token> tokens = get_tokens(8, 128, seed);
        llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
        for (uint32_t pos = 0; pos < tokens.size(); pos++) {
            common_batch_add(batch, tokens[pos], pos, {0}, false);
        }
        batch.n_tokens = tokens.size();

        if (llama_decode(lctx, batch) != 0) {
            printf("%-24s| \033[1;31mFAIL\033[0m decode failed (taps 0..%u%s)\n",
                    llm_arch_name(arch), n_layer - 1, final_ok ? "+final" : "");
            all_ok = false;
            llama_batch_free(batch);
            continue;
        }

        for (uint32_t lid = 0; lid <= n_layer; ++lid) {
            const bool requested = lid < n_layer || final_ok;
            if (!requested) {
                continue;
            }
            const float * embd = llama_get_embeddings_layer_inp(lctx, lid);
            if (embd == nullptr) {
                printf("%-24s| \033[1;31mFAIL\033[0m layer %u input not extracted\n", llm_arch_name(arch), lid);
                all_ok = false;
                continue;
            }
            // a random-weight model still produces finite activations; all-NaN means
            // the tap is wired to an uninitialized tensor
            bool finite = false;
            const size_t n_floats = (size_t) llama_model_n_embd(model_and_ctx.first.get()) * tokens.size();
            for (size_t i = 0; i < n_floats; i++) {
                if (std::isfinite(embd[i])) {
                    finite = true;
                    break;
                }
            }
            if (!finite) {
                printf("%-24s| \033[1;31mFAIL\033[0m layer %u input is all non-finite\n", llm_arch_name(arch), lid);
                all_ok = false;
            }
        }
        printf("%-24s| \033[1;32mOK\033[0m (taps 0..%u%s)\n", llm_arch_name(arch), n_layer - 1, final_ok ? "+final" : "");

        llama_batch_free(batch);
    }

    llama_log_set(ud.original_logger.callback, ud.original_logger.user_data);
    return all_ok ? 0 : 1;
}

// [T2/B1 regression] backend sampling + multiple outputs per sequence: llama_decode must
// fail cleanly (return -1, no abort) when a backend sampler chain is attached and a batch
// marks more than one position of a sequence as output. This pins the guard that the block
// drafters (dflash/dspark) relied on before the chains were gated off - with the chains
// attached, every draft() round would hit exactly this path and produce zero draft tokens.
static int test_backend_sampling_multi_output(const size_t seed, const ggml_log_level log_level) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } original_logger;
        ggml_log_level min_level;
    };
    user_data_t ud;
    llama_log_get(&ud.original_logger.callback, &ud.original_logger.user_data);
    ud.min_level = log_level;

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        const ggml_log_level level_eff = level >= ud->min_level ? level : GGML_LOG_LEVEL_DEBUG;
        ud->original_logger.callback(level_eff, text, ud->original_logger.user_data);
    }, &ud);

    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_LLAMA, false);
    auto model_and_ctx = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, {});
    auto * lctx = model_and_ctx.second.get();

    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

    if (!llama_set_sampler(lctx, /*seq_id=*/0, chain)) {
        printf("backend sampling test:      | \033[1;33mSKIP\033[0m (backend sampler not attachable on this device)\n");
        llama_sampler_free(chain);
        llama_log_set(ud.original_logger.callback, ud.original_logger.user_data);
        return 0;
    }

    const std::vector<llama_token> tokens = get_tokens(8, 128, seed);
    llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
    // DFlash-style noise block: multiple output positions in one sequence
    for (uint32_t pos = 0; pos < tokens.size(); pos++) {
        common_batch_add(batch, tokens[pos], pos, {0}, /*logits=*/ true);
    }
    batch.n_tokens = tokens.size();

    const int rc = llama_decode(lctx, batch);

    printf("backend sampling test:      | %s (decode returned %d, expected -1: at most one output per seq with a backend sampler)\n",
            rc == -1 ? "\033[1;32mOK\033[0m" : "\033[1;31mFAIL\033[0m", rc);

    llama_batch_free(batch);
    llama_set_sampler(lctx, 0, nullptr);
    llama_sampler_free(chain);

    llama_log_set(ud.original_logger.callback, ud.original_logger.user_data);
    return rc == -1 ? 0 : 1;
}

// The MTP catch-up decode must give bitwise identical logits and draft hidden rows whether the draft context reads
// the target nextn rows in place on the device (llama_set_embeddings_nextn_src) or from batch.embd via the host.
struct nextn_src_out {
    std::vector<float> logits;
    std::vector<float> h;
};

static void mtp_catch_up_launch(
        llama_context * ctx_dft, llama_context * ctx_tgt, const std::vector<llama_token> & tokens, int32_t p0, int32_t p1,
        const std::vector<int32_t> & ids, const std::vector<float> & pending, bool on_device) {
    const int32_t n_tokens = p1 - p0;
    const int32_t n_embd   = llama_model_n_embd_out(llama_get_model(ctx_dft));

    llama_batch batch = llama_batch_init(n_tokens, n_embd, 1);
    batch.token = (llama_token *) malloc(sizeof(llama_token) * n_tokens);
    for (int32_t i = 0; i < n_tokens; ++i) {
        batch.token[i]     = tokens[p0 + i];
        batch.pos[i]       = p0 + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = 1;
    }
    batch.n_tokens = n_tokens;

    llama_batch batch_dft = batch;
    if (on_device) {
        if (!llama_set_embeddings_nextn_src(ctx_dft, ctx_tgt, ids.data(), n_tokens, pending.data(), 1)) {
            llama_batch_free(batch);
            throw std::runtime_error("nextn rows are not readable on the device");
        }
        batch_dft.embd = nullptr;
    } else {
        const float * h_tgt = llama_get_embeddings_nextn(ctx_tgt);
        for (int32_t i = 0; i < n_tokens; ++i) {
            const float * row = ids[i] >= 0 ? h_tgt + (size_t) ids[i] * n_embd : pending.data();
            memcpy(batch.embd + (size_t) i * n_embd, row, n_embd * sizeof(float));
        }
    }

    const int rc = llama_decode(ctx_dft, batch_dft);
    llama_set_embeddings_nextn_src(ctx_dft, nullptr, nullptr, 0, nullptr, 0);
    llama_batch_free(batch);
    if (rc != 0) {
        throw std::runtime_error("failed to decode MTP catch-up batch");
    }
}

static nextn_src_out mtp_collect(llama_context * ctx_dft, int32_t n_tokens) {
    const int32_t n_embd  = llama_model_n_embd_out(llama_get_model(ctx_dft));
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_dft)));

    nextn_src_out res;
    for (int32_t i = 0; i < n_tokens; ++i) {
        const float * logits = llama_get_logits_ith(ctx_dft, i);
        const float * h      = llama_get_embeddings_nextn_ith(ctx_dft, i);
        res.logits.insert(res.logits.end(), logits, logits + n_vocab);
        res.h.insert(res.h.end(), h, h + n_embd);
    }
    return res;
}

static nextn_src_out mtp_catch_up(
        llama_context * ctx_dft, llama_context * ctx_tgt, const std::vector<llama_token> & tokens, int32_t p0, int32_t p1,
        const std::vector<int32_t> & ids, const std::vector<float> & pending, bool on_device) {
    mtp_catch_up_launch(ctx_dft, ctx_tgt, tokens, p0, p1, ids, pending, on_device);
    return mtp_collect(ctx_dft, p1 - p0);
}

static int test_nextn_src(const size_t seed, const ggml_log_level log_level) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } original_logger;
        ggml_log_level min_level;
    };
    user_data_t ud;
    llama_log_get(&ud.original_logger.callback, &ud.original_logger.user_data);
    ud.min_level = log_level;

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        const ggml_log_level level_eff = level >= ud->min_level ? level : GGML_LOG_LEVEL_DEBUG;
        ud->original_logger.callback(level_eff, text, ud->original_logger.user_data);
    }, &ud);

    std::vector<std::pair<std::string, std::vector<ggml_backend_dev_t>>> configs = { { "CPU", {} } };
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            configs.push_back({ ggml_backend_dev_name(dev), { dev } });
        }
    }

    // prompt batches [0, 40) and [40, 64), then a 4-token verify batch with logits on every row
    const std::vector<llama_token> tokens = get_tokens(68, 128, seed);
    const std::vector<std::pair<int32_t, int32_t>> spans = { { 0, 40 }, { 40, 64 }, { 64, 68 } };

    int n_fail = 0;
    for (const llm_arch arch : { LLM_ARCH_QWEN35, LLM_ARCH_QWEN35MOE }) {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, arch == LLM_ARCH_QWEN35MOE, /*mtp=*/ true);
        for (const auto & [label, devs] : configs) {
            llama_model_params mparams = llama_model_default_params();
            mparams.progress_callback = silent_model_load_progress;
            std::vector<ggml_backend_dev_t> devs_copy = devs;
            devs_copy.push_back(nullptr);
            mparams.devices  = devs_copy.data();
            mparams.load_mtp = true;

            size_t tmp = seed;
            llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tmp, mparams));
            if (!model) {
                throw std::runtime_error("failed to create llama model");
            }

            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx           = 0;
            cparams.n_batch         = 64;
            cparams.n_ubatch        = 16;
            cparams.n_threads       = 4;
            cparams.n_threads_batch = 4;
            llama_context_ptr ctx_tgt(llama_init_from_model(model.get(), cparams));

            cparams.ctx_type  = LLAMA_CONTEXT_TYPE_MTP;
            cparams.ctx_other = ctx_tgt.get();
            llama_context_ptr ctx_dev (llama_init_from_model(model.get(), cparams));
            llama_context_ptr ctx_host(llama_init_from_model(model.get(), cparams));
            if (!ctx_tgt || !ctx_dev || !ctx_host) {
                throw std::runtime_error("failed to create llama contexts");
            }

            llama_set_embeddings_nextn(ctx_tgt.get(),  true, /*masked*/ false);
            llama_set_embeddings_nextn(ctx_dev.get(),  true, /*masked*/ true);
            llama_set_embeddings_nextn(ctx_host.get(), true, /*masked*/ true);

            const int32_t n_embd = llama_model_n_embd_out(model.get());
            std::vector<float> pending(n_embd, 0.0f);

            // the target keeps device rows only after a reader names it
            bool ok = !llama_set_embeddings_nextn_src(ctx_dev.get(), ctx_tgt.get(), nullptr, 0, nullptr, 0);
            bool planted_ok = true;

            // the device catch-up of span s is read after the target decodes span s + 1 over the same rows
            int32_t            n_dev_pending = 0;
            nextn_src_out      host_pending;
            for (size_t s = 0; s < spans.size(); ++s) {
                const auto [p0, p1] = spans[s];
                const bool verify = s + 1 == spans.size();

                llama_batch batch = llama_batch_init(p1 - p0, 0, 1);
                for (int32_t p = p0; p < p1; ++p) {
                    common_batch_add(batch, tokens[p], p, { 0 }, verify || p == p1 - 1);
                }
                if (llama_decode(ctx_tgt.get(), batch) != 0) {
                    llama_batch_free(batch);
                    throw std::runtime_error("failed to decode target batch");
                }
                llama_batch_free(batch);

                if (n_dev_pending > 0) {
                    const nextn_src_out out_dev = mtp_collect(ctx_dev.get(), n_dev_pending);
                    ok = ok && out_dev.logits == host_pending.logits && out_dev.h == host_pending.h;
                    n_dev_pending = 0;
                }

                // single rows read before the whole buffer must match it (row 0 has no logits in a prompt batch)
                const float * h_first = llama_get_embeddings_nextn_ith(ctx_tgt.get(), 0);
                const std::vector<float> h_first_row(h_first, h_first + n_embd);
                const float * h_last = llama_get_embeddings_nextn_ith(ctx_tgt.get(), p1 - p0 - 1);
                const std::vector<float> h_last_row(h_last, h_last + n_embd);

                // row i pairs token i with the target row of token i - 1, row 0 with the pending row
                std::vector<int32_t> ids(p1 - p0);
                for (int32_t i = 0; i < p1 - p0; ++i) {
                    ids[i] = i - 1;
                }

                const nextn_src_out out_host = mtp_catch_up(ctx_host.get(), ctx_tgt.get(), tokens, p0, p1, ids, pending, false);

                // planted bug: a missing shift must change the result
                if (s == 0) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dev.get()), 0, p0, -1);
                    std::vector<int32_t> ids_bad(p1 - p0);
                    for (int32_t i = 0; i < p1 - p0; ++i) {
                        ids_bad[i] = i == 0 ? -1 : i;
                    }
                    const nextn_src_out out_bad = mtp_catch_up(ctx_dev.get(), ctx_tgt.get(), tokens, p0, p1, ids_bad, pending, true);
                    planted_ok = out_bad.logits != out_host.logits;

                    llama_memory_seq_rm(llama_get_memory(ctx_dev.get()), 0, p0, -1);
                    const nextn_src_out out_again = mtp_catch_up(ctx_dev.get(), ctx_tgt.get(), tokens, p0, p1, ids, pending, true);
                    ok = ok && out_again.logits == out_host.logits && out_again.h == out_host.h;

                    llama_memory_seq_rm(llama_get_memory(ctx_dev.get()), 0, p0, -1);
                }

                const float * h_all = llama_get_embeddings_nextn(ctx_tgt.get());
                ok = ok && memcmp(h_first_row.data(), h_all, n_embd * sizeof(float)) == 0;
                ok = ok && memcmp(h_last_row.data(), h_all + (size_t) (p1 - p0 - 1) * n_embd, n_embd * sizeof(float)) == 0;

                mtp_catch_up_launch(ctx_dev.get(), ctx_tgt.get(), tokens, p0, p1, ids, pending, true);
                n_dev_pending = p1 - p0;
                host_pending  = out_host;

                pending = h_last_row;
            }
            {
                const nextn_src_out out_dev = mtp_collect(ctx_dev.get(), n_dev_pending);
                ok = ok && out_dev.logits == host_pending.logits && out_dev.h == host_pending.h;
            }

            // a host rows draft step after the device rows decodes must match too
            {
                const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
                std::vector<float> logits[2];
                llama_context * ctxs[2] = { ctx_dev.get(), ctx_host.get() };
                for (int c = 0; c < 2; ++c) {
                    llama_batch batch = llama_batch_init(1, n_embd, 1);
                    batch.token = (llama_token *) malloc(sizeof(llama_token));
                    batch.token[0]     = tokens[0];
                    batch.pos[0]       = (llama_pos) tokens.size();
                    batch.n_seq_id[0]  = 1;
                    batch.seq_id[0][0] = 0;
                    batch.logits[0]    = 1;
                    batch.n_tokens     = 1;
                    memcpy(batch.embd, pending.data(), n_embd * sizeof(float));
                    const int rc = llama_decode(ctxs[c], batch);
                    llama_batch_free(batch);
                    if (rc != 0) {
                        throw std::runtime_error("failed to decode MTP draft step");
                    }
                    const float * l = llama_get_logits_ith(ctxs[c], 0);
                    logits[c].assign(l, l + n_vocab);
                }
                ok = ok && logits[0] == logits[1];
            }

            const bool pass = ok && planted_ok;
            n_fail += !pass;
            printf("nextn src test: %-10s %-12s | %s (device == host: %s, planted shift bug detected: %s)\n",
                    llm_arch_name(arch), label.c_str(), pass ? "\033[1;32mOK\033[0m" : "\033[1;31mFAIL\033[0m",
                    ok ? "yes" : "no", planted_ok ? "yes" : "no");
        }
    }

    llama_log_set(ud.original_logger.callback, ud.original_logger.user_data);
    return n_fail == 0 ? 0 : 1;
}

// Speculative verification is exact only if the logits of a row do not depend on how many rows of its
// sequence share the batch: a draft of n tokens is verified as 1 + n rows, the same tokens without a draft
// are decoded one row at a time, and both must sample the same token. Checks, bitwise, on a context with
// rollback snapshots (n_rs_seq = 4): a continuation decoded in batches of 2..5 rows, and verify batches
// whose rejected rows are rolled back, against the same continuation decoded one row at a time.
static int test_verify_rows(const size_t seed, const ggml_log_level log_level, const std::string & model_path) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } original_logger;
        ggml_log_level min_level;
    };
    user_data_t ud;
    llama_log_get(&ud.original_logger.callback, &ud.original_logger.user_data);
    ud.min_level = log_level;

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        const ggml_log_level level_eff = level >= ud->min_level ? level : GGML_LOG_LEVEL_DEBUG;
        ud->original_logger.callback(level_eff, text, ud->original_logger.user_data);
    }, &ud);

    const bool real = !model_path.empty();

    std::vector<std::pair<std::string, std::vector<ggml_backend_dev_t>>> configs;
    if (!real) {
        configs.push_back({ "CPU", {} });
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            configs.push_back({ ggml_backend_dev_name(dev), { dev } });
        }
    }
    if (configs.empty()) {
        configs.push_back({ "CPU", {} });
    }

    const int32_t n_prompt = real ? 300 : 40;
    const int32_t n_cont   = 40;
    const int32_t n_rs     = 4;

    int n_fail = 0;

    std::vector<llm_arch> archs = { LLM_ARCH_QWEN35, LLM_ARCH_QWEN35MOE };
    if (real) {
        archs = { LLM_ARCH_UNKNOWN };
    }

    for (const llm_arch arch : archs) {
        gguf_context_ptr gguf_ctx;
        if (!real) {
            gguf_ctx = get_gguf_ctx(arch, arch == LLM_ARCH_QWEN35MOE);
        }
        for (const auto & [label, devs] : configs) {
            llama_model_params mparams = llama_model_default_params();
            mparams.progress_callback = silent_model_load_progress;
            std::vector<ggml_backend_dev_t> devs_copy = devs;
            devs_copy.push_back(nullptr);
            mparams.devices = devs_copy.data();
            if (real) {
                mparams.n_gpu_layers = 999;
            }

            size_t tmp = seed;
            llama_model_ptr model(real ?
                llama_model_load_from_file(model_path.c_str(), mparams) :
                llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tmp, mparams));
            if (!model) {
                throw std::runtime_error("failed to create llama model");
            }

            const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

            std::vector<llama_token> tokens;
            {
                std::mt19937 gen(seed);
                std::uniform_int_distribution<llama_token> dis(real ? 1000 : 0, std::min<uint32_t>(n_vocab, real ? 60000 : n_vocab) - 1);
                for (int32_t i = 0; i < n_prompt + n_cont + n_rs + 1; ++i) {
                    tokens.push_back(dis(gen));
                }
            }

            for (const bool kv_unified : { false, true }) {
                const auto new_ctx = [&](ggml_backend_sched_eval_callback cb_eval = nullptr, void * cb_eval_user_data = nullptr) {
                    llama_context_params cparams = llama_context_default_params();
                    cparams.cb_eval           = cb_eval;
                    cparams.cb_eval_user_data = cb_eval_user_data;
                    cparams.n_ctx           = real ? 2048 : 256;
                    cparams.n_batch         = real ? 2048 : 64;
                    cparams.n_ubatch        = real ? 2048 : 64;
                    cparams.n_seq_max       = kv_unified ? 4 : 1;
                    cparams.n_rs_seq        = n_rs;
                    cparams.kv_unified      = kv_unified;
                    cparams.n_threads       = 4;
                    cparams.n_threads_batch = 4;
                    if (real) {
                        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                    }

                    llama_context_ptr lctx(llama_init_from_model(model.get(), cparams));
                    if (!lctx) {
                        throw std::runtime_error("failed to create llama context");
                    }

                    llama_batch batch = llama_batch_init(n_prompt, 0, 1);
                    for (int32_t i = 0; i < n_prompt; ++i) {
                        common_batch_add(batch, tokens[i], i, { 0 }, i == n_prompt - 1);
                    }
                    const int32_t rc = llama_decode(lctx.get(), batch);
                    llama_batch_free(batch);
                    if (rc != 0) {
                        throw std::runtime_error("failed to decode the prompt");
                    }
                    return lctx;
                };

                // rows [pos, pos + toks.size()) with logits; returns the logits of the first n_keep rows
                const auto decode_rows = [&](llama_context * lctx, int32_t pos, const std::vector<llama_token> & toks, int32_t n_keep) {
                    llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
                    for (int32_t i = 0; i < (int32_t) toks.size(); ++i) {
                        common_batch_add(batch, toks[i], pos + i, { 0 }, true);
                    }
                    const int32_t rc = llama_decode(lctx, batch);
                    llama_batch_free(batch);
                    if (rc != 0) {
                        throw std::runtime_error("failed to decode rows");
                    }
                    std::vector<float> res;
                    for (int32_t i = 0; i < n_keep; ++i) {
                        const float * l = llama_get_logits_ith(lctx, i);
                        res.insert(res.end(), l, l + n_vocab);
                    }
                    return res;
                };

                if (getenv("VERIFY_ROWS_TRACE") != nullptr) {
                    // diagnostic: first column of every named node, 1 row against 1 + n_rs rows
                    struct cap_t {
                        int64_t n_cols;
                        std::vector<std::pair<std::string, std::vector<uint8_t>>> nodes;
                        std::vector<std::string> ops;
                    };
                    const auto cb = [](struct ggml_tensor * t, bool ask, void * user_data) -> bool {
                        cap_t * cap = (cap_t *) user_data;
                        const bool want = t->name[0] != 0 && t->type == GGML_TYPE_F32 && ggml_n_dims(t) <= 2 &&
                            t->ne[1] == cap->n_cols && t->ne[2] == 1 && t->ne[3] == 1;
                        if (ask) {
                            return want;
                        }
                        if (want) {
                            std::vector<uint8_t> col(t->ne[0]*sizeof(float));
                            ggml_backend_tensor_get(t, col.data(), 0, col.size());
                            cap->nodes.emplace_back(t->name, std::move(col));
                            cap->ops.push_back(ggml_op_desc(t));
                        }
                        return true;
                    };
                    cap_t cap1 = { 1, {}, {} };
                    cap_t capn = { 1 + n_rs, {}, {} };
                    for (cap_t * cap : { &cap1, &capn }) {
                        cap->n_cols = -1; // the prompt is not captured
                        llama_context_ptr lctx = new_ctx(cb, cap);
                        cap->n_cols = cap == &cap1 ? 1 : 1 + n_rs;
                        const std::vector<llama_token> toks(tokens.begin() + n_prompt, tokens.begin() + n_prompt + cap->n_cols);
                        decode_rows(lctx.get(), n_prompt, toks, 1);
                    }
                    printf("trace %s kv_unified=%d: %zu nodes with 1 row, %zu with %d rows\n", label.c_str(), (int) kv_unified,
                            cap1.nodes.size(), capn.nodes.size(), 1 + n_rs);
                    int n_shown = 0;
                    size_t j = 0;
                    for (size_t i = 0; i < cap1.nodes.size() && n_shown < 40; ++i) {
                        size_t k = j;
                        while (k < capn.nodes.size() && capn.nodes[k].first != cap1.nodes[i].first) {
                            ++k;
                        }
                        if (k == capn.nodes.size()) {
                            continue;
                        }
                        j = k + 1;
                        if (cap1.nodes[i].second != capn.nodes[k].second) {
                            printf("  differs: %-28s 1 row: %-16s %d rows: %s\n", cap1.nodes[i].first.c_str(), cap1.ops[i].c_str(),
                                    1 + n_rs, capn.ops[k].c_str());
                            n_shown++;
                        }
                    }
                    continue;
                }

                // one row at a time
                std::vector<float> ref;
                {
                    llama_context_ptr lctx = new_ctx();
                    for (int32_t r = 0; r < n_cont; ++r) {
                        const auto l = decode_rows(lctx.get(), n_prompt + r, { tokens[n_prompt + r] }, 1);
                        ref.insert(ref.end(), l.begin(), l.end());
                    }
                }

                const auto compare = [&](const char * what, int32_t r0, const std::vector<float> & got) {
                    const int32_t n_rows = (int32_t) (got.size() / n_vocab);
                    int32_t n_diff = 0;
                    float   d_max  = 0.0f;
                    for (int32_t i = 0; i < n_rows; ++i) {
                        const float * a = ref.data() + (size_t) (r0 + i) * n_vocab;
                        const float * b = got.data() + (size_t) i * n_vocab;
                        if (std::memcmp(a, b, n_vocab * sizeof(float)) != 0) {
                            n_diff++;
                            for (uint32_t j = 0; j < n_vocab; ++j) {
                                d_max = std::max(d_max, std::fabs(a[j] - b[j]));
                            }
                        }
                    }
                    if (n_diff > 0) {
                        printf("    %s, rows from %d: %d of %d rows differ from one row at a time, max |d| %.3g\n", what, r0, n_diff, n_rows, d_max);
                    }
                    return n_diff;
                };

                int n_diff_total = 0;

                // batches of 2..5 rows
                for (int32_t n_rows = 2; n_rows <= 1 + n_rs; ++n_rows) {
                    llama_context_ptr lctx = new_ctx();
                    int n_diff = 0;
                    for (int32_t r = 0; r + n_rows <= n_cont; r += n_rows) {
                        const std::vector<llama_token> toks(tokens.begin() + n_prompt + r, tokens.begin() + n_prompt + r + n_rows);
                        n_diff += compare("batch", r, decode_rows(lctx.get(), n_prompt + r, toks, n_rows));
                    }
                    printf("  %s %s kv_unified=%d: batches of %d rows: %s\n", real ? "model" : llm_arch_name(arch), label.c_str(),
                            (int) kv_unified, n_rows, n_diff == 0 ? "bitwise equal" : "DIFFERENT");
                    n_diff_total += n_diff;
                }

                // verify batches of 1 + n_rs rows of which the first 1 + n_acc hold, the others are rolled back
                {
                    llama_context_ptr lctx = new_ctx();
                    int n_diff = 0;
                    int32_t r = 0;
                    for (int32_t step = 0; r + 1 + n_rs <= n_cont; ++step) {
                        const int32_t n_acc = step % (n_rs + 1);
                        std::vector<llama_token> toks(tokens.begin() + n_prompt + r, tokens.begin() + n_prompt + r + 1 + n_rs);
                        for (int32_t i = 1 + n_acc; i < 1 + n_rs; ++i) {
                            toks[i] = (toks[i] + 1) % n_vocab; // a draft token the target does not confirm
                        }
                        n_diff += compare("verify", r, decode_rows(lctx.get(), n_prompt + r, toks, 1 + n_acc));
                        if (n_acc < n_rs && !llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, n_prompt + r + 1 + n_acc, -1)) {
                            throw std::runtime_error("failed to roll back the rejected rows");
                        }
                        r += 1 + n_acc;
                    }
                    printf("  %s %s kv_unified=%d: verify batches with rollback: %s\n", real ? "model" : llm_arch_name(arch), label.c_str(),
                            (int) kv_unified, n_diff == 0 ? "bitwise equal" : "DIFFERENT");
                    n_diff_total += n_diff;
                }

                n_fail += n_diff_total > 0;
            }
        }
    }

    llama_log_set(ud.original_logger.callback, ud.original_logger.user_data);

    printf("%s: %s\n", __func__, n_fail == 0 ? "OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}

// The unmasked nextn rows of a decode are read by batch index (the MTP catch-up pairs row k with batch token k),
// whatever the order in which the ubatches took the tokens. Decodes batches whose sequences are listed in an
// order the splitter does not keep and checks that every row is the row of its own token: closer to that token's
// row from a decode of its sequence alone than to the row of any other token.
// A target whose MTP head is paused must cost no more than a target without a drafter on prompt ubatches: with
// the nextn extraction off, a prompt-wide ubatch of a context with a rollback window builds the graph of a context
// without one (no rollback snapshots, last layer narrowed to the output rows) and computes the same logits, and the
// recurrent memory refuses a rollback into such a ubatch. Verify-wide ubatches keep their snapshots.
static int test_rs_keep(const size_t seed) {
    int n_fail = 0;
    for (const llm_arch arch : { LLM_ARCH_QWEN35, LLM_ARCH_QWEN35MOE }) {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, arch == LLM_ARCH_QWEN35MOE, /*mtp=*/ true);
        llama_model_params mparams = llama_model_default_params();
        mparams.progress_callback = silent_model_load_progress;
        std::vector<ggml_backend_dev_t> devs = { nullptr }; // CPU
        mparams.devices  = devs.data();
        mparams.load_mtp = true;

        size_t tmp = seed;
        llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tmp, mparams));
        if (!model) {
            throw std::runtime_error("failed to create llama model");
        }
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

        const auto new_ctx = [&](uint32_t n_rs_seq) {
            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx           = 256;
            cparams.n_batch         = 64;
            cparams.n_ubatch        = 64;
            cparams.n_rs_seq        = n_rs_seq;
            cparams.n_threads       = 4;
            cparams.n_threads_batch = 4;
            llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
            if (!ctx) {
                throw std::runtime_error("failed to create llama context");
            }
            return ctx;
        };
        llama_context_ptr ctx_none = new_ctx(0);
        llama_context_ptr ctx_mtp  = new_ctx(4);

        const auto n_nodes = [](llama_context * ctx, uint32_t n_tokens, uint32_t n_outputs) {
            ggml_cgraph * gf = llama_graph_reserve(ctx, n_tokens, 1, n_outputs);
            if (!gf) {
                throw std::runtime_error("graph reserve failed");
            }
            // node count and elements computed (views excluded: the state views span every rollback slot of
            // the memory); narrowing keeps the node count but shrinks the last layer
            int64_t n_elem = 0;
            for (int k = 0; k < ggml_graph_n_nodes(gf); ++k) {
                const ggml_tensor * t = ggml_graph_node(gf, k);
                if (t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_PERMUTE && t->op != GGML_OP_TRANSPOSE && t->op != GGML_OP_NONE) {
                    n_elem += ggml_nelements(t);
                }
            }
            return std::make_pair(ggml_graph_n_nodes(gf), n_elem);
        };

        const char * name = llm_arch_name(arch);
        const auto check = [&](bool ok, const char * what) {
            printf("rs keep test: %-10s %-58s %s\n", name, what, ok ? "OK" : "FAIL");
            n_fail += !ok;
        };

        llama_set_embeddings_nextn(ctx_mtp.get(), true, /*masked*/ false);
        const auto n_none   = n_nodes(ctx_none.get(), 40, 1);
        const auto n_active = n_nodes(ctx_mtp.get(), 40, 1);
        llama_set_embeddings_nextn(ctx_mtp.get(), false, /*masked*/ false);
        const auto n_paused = n_nodes(ctx_mtp.get(), 40, 1);
        printf("rs keep test: %-10s nodes/elements none %d/%lld paused %d/%lld extracting %d/%lld\n", name,
                n_none.first, (long long) n_none.second, n_paused.first, (long long) n_paused.second,
                n_active.first, (long long) n_active.second);
        check(n_paused == n_none, "paused prompt ubatch: same graph as no drafter");
        check(n_active.second > n_paused.second, "extracting prompt ubatch: wider graph than paused");
        check(n_nodes(ctx_mtp.get(), 5, 5).first > n_nodes(ctx_none.get(), 5, 5).first, "verify-wide ubatch keeps its snapshots");

        // the same prompt gives the same logits, and the rollback window covers verify ubatches only
        const std::vector<llama_token> tokens = get_tokens(45, n_vocab, seed);
        std::vector<llama_token> prompt(tokens.begin(), tokens.begin() + 40);
        std::vector<llama_token> verify(tokens.begin() + 40, tokens.end());
        std::vector<float> logits[2];
        int i = 0;
        for (llama_context * ctx : { ctx_none.get(), ctx_mtp.get() }) {
            if (llama_decode(ctx, llama_batch_get_one(prompt.data(), (int32_t) prompt.size())) != 0) {
                throw std::runtime_error("prompt decode failed");
            }
            const float * l = llama_get_logits_ith(ctx, -1);
            logits[i++].assign(l, l + n_vocab);
        }
        check(logits[0] == logits[1], "paused prompt logits bitwise equal to no drafter");

        llama_memory_t mem = llama_get_memory(ctx_mtp.get());
        check(!llama_memory_seq_rm(mem, 0, 38, -1), "no rollback into a prompt-wide ubatch");
        if (llama_decode(ctx_mtp.get(), llama_batch_get_one(verify.data(), (int32_t) verify.size())) != 0) {
            throw std::runtime_error("verify decode failed");
        }
        check(llama_memory_seq_rm(mem, 0, 42, -1), "rollback inside a verify-wide ubatch");
    }

    // A Qwen4 MTP draft has attention/indexer tensors but no recurrent layers. Its empty
    // recurrent module still tracks sequence positions and must accept rejected-tail removal.
    {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true, /*mtp=*/ true);
        auto model = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, {}, LLAMA_SPLIT_MODE_LAYER, false, true).first;
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx       = 256;
        cparams.n_batch     = 64;
        cparams.n_ubatch    = 64;
        cparams.n_seq_max   = 16;
        cparams.kv_unified  = true;
        cparams.ctx_type    = LLAMA_CONTEXT_TYPE_MTP;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        if (!ctx) {
            throw std::runtime_error("failed to create Qwen4 MTP context");
        }
        const auto tokens = get_tokens(8, llama_vocab_n_tokens(llama_model_get_vocab(model.get())), seed);
        llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
        for (size_t i = 0; i < tokens.size(); ++i) {
            common_batch_add(batch, tokens[i], i, { 15 }, true);
        }
        if (llama_decode(ctx.get(), batch) != 0) {
            throw std::runtime_error("Qwen4 MTP decode failed");
        }
        llama_batch_free(batch);
        const bool ok = llama_memory_seq_rm(llama_get_memory(ctx.get()), 15, 4, -1);
        printf("rs keep test: qwen4exp   empty MTP recurrent module accepts tail removal       %s\n", ok ? "OK" : "FAIL");
        n_fail += !ok;
    }
    return n_fail == 0 ? 0 : 1;
}

static int test_nextn_order(const size_t seed) {
    std::vector<std::pair<std::string, std::vector<ggml_backend_dev_t>>> configs = { { "CPU", {} } };
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            configs.push_back({ ggml_backend_dev_name(dev), { dev } });
        }
    }

    // sequence id and length, in batch order
    using layout_t = std::vector<std::pair<llama_seq_id, int32_t>>;
    const std::vector<layout_t> layouts = {
        { { 1, 10 }, { 0, 6 } },
        { { 0, 10 }, { 1, 6 } },
        { { 2, 5 }, { 0, 5 }, { 1, 7 } },
        { { 3, 4 }, { 2, 9 }, { 1, 4 }, { 0, 9 } },
    };

    int n_fail = 0;
    for (const llm_arch arch : { LLM_ARCH_QWEN35, LLM_ARCH_QWEN35MOE }) {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, arch == LLM_ARCH_QWEN35MOE, /*mtp=*/ true);
        for (const auto & [label, devs] : configs) {
            llama_model_params mparams = llama_model_default_params();
            mparams.progress_callback = silent_model_load_progress;
            std::vector<ggml_backend_dev_t> devs_copy = devs;
            devs_copy.push_back(nullptr);
            mparams.devices  = devs_copy.data();
            mparams.load_mtp = true;

            size_t tmp = seed;
            llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tmp, mparams));
            if (!model) {
                throw std::runtime_error("failed to create llama model");
            }

            const int32_t  n_embd  = llama_model_n_embd_out(model.get());
            const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

            for (const bool kv_unified : { false, true }) {
                for (const bool all_logits : { false, true }) {
                    for (size_t l = 0; l < layouts.size(); ++l) {
                        const layout_t & layout = layouts[l];

                        // contexts: the batch, and one per sequence decoded alone
                        const auto new_ctx = [&]() {
                            llama_context_params cparams = llama_context_default_params();
                            cparams.n_ctx           = 256;
                            cparams.n_batch         = 64;
                            cparams.n_ubatch        = 64;
                            cparams.n_seq_max       = 4;
                            cparams.kv_unified      = kv_unified;
                            cparams.n_threads       = 4;
                            cparams.n_threads_batch = 4;
                            llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
                            if (!ctx) {
                                throw std::runtime_error("failed to create llama context");
                            }
                            llama_set_embeddings_nextn(ctx.get(), true, /*masked*/ false);
                            return ctx;
                        };

                        std::vector<std::vector<llama_token>> toks;
                        for (size_t q = 0; q < layout.size(); ++q) {
                            toks.push_back(get_tokens(layout[q].second, n_vocab, seed + 17*q + 1));
                        }

                        // rows of each sequence decoded alone
                        std::vector<std::vector<float>> ref;
                        for (size_t q = 0; q < layout.size(); ++q) {
                            llama_context_ptr ctx = new_ctx();
                            llama_batch batch = llama_batch_init(layout[q].second, 0, 1);
                            for (int32_t k = 0; k < layout[q].second; ++k) {
                                common_batch_add(batch, toks[q][k], k, { layout[q].first }, all_logits || k == layout[q].second - 1);
                            }
                            const int32_t rc = llama_decode(ctx.get(), batch);
                            llama_batch_free(batch);
                            if (rc != 0) {
                                throw std::runtime_error("failed to decode a sequence alone");
                            }
                            for (int32_t k = 0; k < layout[q].second; ++k) {
                                const float * h = llama_get_embeddings_nextn_ith(ctx.get(), k);
                                ref.emplace_back(h, h + n_embd);
                            }
                        }

                        // the batch; a second context reads the rows from the device buffer
                        for (const bool dev_rows : { false, true }) {
                            llama_context_ptr ctx = new_ctx();
                            llama_context_ptr ctx_reader;
                            if (dev_rows) {
                                llama_context_params cparams = llama_context_default_params();
                                cparams.n_ctx     = 256;
                                cparams.n_batch   = 64;
                                cparams.n_ubatch  = 64;
                                cparams.n_seq_max = 4;
                                cparams.ctx_type  = LLAMA_CONTEXT_TYPE_MTP;
                                cparams.ctx_other = ctx.get();
                                ctx_reader.reset(llama_init_from_model(model.get(), cparams));
                                if (!ctx_reader) {
                                    throw std::runtime_error("failed to create the reader context");
                                }
                                // names the target, which then keeps its rows on the device
                                llama_set_embeddings_nextn_src(ctx_reader.get(), ctx.get(), nullptr, 0, nullptr, 0);
                            }

                            int32_t n_tokens = 0;
                            for (const auto & sq : layout) {
                                n_tokens += sq.second;
                            }

                            llama_batch batch = llama_batch_init(n_tokens, 0, 1);
                            for (size_t q = 0; q < layout.size(); ++q) {
                                for (int32_t k = 0; k < layout[q].second; ++k) {
                                    common_batch_add(batch, toks[q][k], k, { layout[q].first }, all_logits || k == layout[q].second - 1);
                                }
                            }
                            const int32_t rc = llama_decode(ctx.get(), batch);
                            llama_batch_free(batch);
                            if (rc != 0) {
                                throw std::runtime_error("failed to decode the batch");
                            }

                            int n_wrong = 0;
                            for (int32_t i = 0; i < n_tokens; ++i) {
                                const float * h = llama_get_embeddings_nextn_ith(ctx.get(), i);
                                int32_t j_best = -1;
                                double  d_best = 0.0;
                                for (int32_t j = 0; j < n_tokens; ++j) {
                                    double d = 0.0;
                                    for (int32_t e = 0; e < n_embd; ++e) {
                                        const double x = (double) h[e] - ref[j][e];
                                        d += x*x;
                                    }
                                    if (j_best < 0 || d < d_best) {
                                        j_best = j;
                                        d_best = d;
                                    }
                                }
                                n_wrong += j_best != i;
                            }

                            if (n_wrong > 0) {
                                printf("  %s %s kv_unified=%d all_logits=%d layout %zu %s rows: %d of %d rows belong to another token\n",
                                        llm_arch_name(arch), label.c_str(), (int) kv_unified, (int) all_logits, l,
                                        dev_rows ? "device" : "host", n_wrong, n_tokens);
                                n_fail++;
                            }
                        }
                    }
                }
            }
        }
    }

    printf("%s: %s\n", __func__, n_fail == 0 ? "OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}

static int test_backends(const llm_arch target_arch, const size_t seed, const ggml_log_level log_level) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } original_logger;
        ggml_log_level min_level; // prints below this log level go to debug log
    };
    user_data_t ud;
    llama_log_get(&ud.original_logger.callback, &ud.original_logger.user_data);
    ud.min_level = log_level;

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        const ggml_log_level level_eff = level >= ud->min_level ? level : GGML_LOG_LEVEL_DEBUG;
        ud->original_logger.callback(level_eff, text, ud->original_logger.user_data);
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);

    struct device_config {
        std::vector<ggml_backend_dev_t> devs;
        std::string                     label;
        llama_split_mode                split_mode;

        device_config(std::vector<ggml_backend_dev_t> devs, std::string name, llama_split_mode split_mode)
            : devs(std::move(devs)), label(std::move(name)), split_mode(split_mode) {}
    };

    std::vector<device_config> dev_configs;
    size_t max_device_label_length = 4;
    {
        std::vector<ggml_backend_dev_t> devices_meta;
        {
            const size_t device_count = ggml_backend_dev_count();
            for (size_t i = 0; i < device_count; i++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{dev}, ggml_backend_dev_description(dev), LLAMA_SPLIT_MODE_LAYER);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());

                // cpu-based devices cannot be used in tensor split mode
                if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                    devices_meta.push_back(dev);
                }
            }
        }

        dev_configs.emplace_back(devices_meta, "Meta", LLAMA_SPLIT_MODE_TENSOR);
    }

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llm_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llm_arch_name(arch)));
    }

    const std::string template_header  = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|%15s|%9s|\n";
    const std::string template_row_cfg = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|";
    const std::string template_row_res = "%15s %10s|%20s|\n";

    bool all_ok = true;
    common_log_flush(common_log_main());
    printf(template_header.c_str(), "Model arch.", "Device", "Config", "NMSE vs. CPU", "Roundtrip");
    printf("|");
    for (size_t i = 0; i < max_arch_name_length; i++) {
        printf("-");
    }
    printf("|");
    for (size_t i = 0; i < max_device_label_length; i++) {
        printf("-");
    }
    printf("|------|---------------|---------|\n");
    for (const llm_arch & arch : llm_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (target_arch != LLM_ARCH_UNKNOWN && arch != target_arch) {
            continue;
        }
        if (arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue; // FIXME: ISWA KV cache initialization needs more fixture params
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH) {
            continue;
        }

        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        const bool embeddings_nextn = arch == LLM_ARCH_QWEN4EXP;
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const std::string config_name = moe ? "MoE" : "Dense";
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_cpu;
            std::vector<float> logits_cpu;
            for (device_config & dc : dev_configs) {
                // print test config first; should anything fail during model loading or inference, at least we know which test case caused it
                printf(template_row_cfg.c_str(),
                    llm_arch_name(arch), dc.label.c_str(), config_name.c_str());
                fflush(stdout);

                std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_dev;
                std::vector<float> logits_dev;
                std::string status_nmse      = "\033[1;33mSKIP\033[0m";
                std::string status_roundtrip = "\033[1;33mSKIP\033[0m";
                char nmse_str[12] = {0};
                bool skip = !arch_supported(arch) || (dc.split_mode == LLAMA_SPLIT_MODE_TENSOR && dc.devs.empty());
                if (!skip) {
                    if (logits_cpu.empty()) {
                        model_and_ctx_cpu = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, {}, LLAMA_SPLIT_MODE_LAYER, encode);
                        logits_cpu = get_logits(
                            model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, encode, embeddings_nextn);
                    }
                    if (dc.split_mode != LLAMA_SPLIT_MODE_TENSOR || llm_arch_supports_sm_tensor(arch)) {
                        model_and_ctx_dev = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, dc.devs, dc.split_mode, encode);
                        logits_dev = get_logits(
                            model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens, encode, embeddings_nextn);
                        const double nmse_val = nmse(logits_cpu, logits_dev);
                        snprintf(nmse_str, sizeof(nmse_str), "(%.2e)", nmse_val);
                        status_nmse = "\033[1;32mOK\033[0m";
                        if (nmse_val > 1e-4) {
                            all_ok = false;
                            status_nmse = "\033[1;31mFAIL\033[0m";
                        }
                    }

                    FILE * file = tmpfile(); // Can be null on Windows without administrator privileges.
                    // FIXME: when adding a tensor to a gguf_context a copy is made, this changes the pointer which the meta backend
                    //     in turn uses to map the tensors to their simple equivalents - this is fundamentally incompatible
                    if (file != nullptr && llama_model_saver_supports_arch(arch) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                        GGML_ASSERT(model_and_ctx_dev.first && model_and_ctx_dev.second);
                        llama_model_saver ms = llama_model_saver(model_and_ctx_dev.first.get());
                        ms.add_kv_from_model();
                        ms.add_tensors_from_model();
                        ms.save(file);
                        rewind(file);

                        auto model_and_ctx_roundtrip = get_model_and_ctx(nullptr, file, seed, dc.devs, dc.split_mode, encode);
                        const std::vector<float> logits_roundtrip = get_logits(
                            model_and_ctx_roundtrip.first.get(), model_and_ctx_roundtrip.second.get(), tokens, encode, embeddings_nextn);
                        status_roundtrip = "\033[1;32mOK\033[0m";
                        GGML_ASSERT(logits_roundtrip.size() == logits_dev.size());
                        for (size_t i = 0; i < logits_roundtrip.size(); i++) {
                            if (logits_roundtrip[i] != logits_dev[i]) {
                                all_ok = false;
                                status_roundtrip = "\033[1;31mFAIL\033[0m";
                                break;
                            }
                        }
                    }
                }

                // log the results for this test case
                printf(template_row_res.c_str(),
                    status_nmse.c_str(), nmse_str, status_roundtrip.c_str());
            }
        }

        if (arch == LLM_ARCH_QWEN4EXP) {
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true, true);
            std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_cpu;
            std::vector<float> logits_cpu;
            for (device_config & dc : dev_configs) {
                printf(template_row_cfg.c_str(), llm_arch_name(arch), dc.label.c_str(), "MTP");
                fflush(stdout);

                std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_dev;
                std::vector<float> logits_dev;
                std::string status_nmse      = "\033[1;33mSKIP\033[0m";
                std::string status_roundtrip = "\033[1;33mSKIP\033[0m";
                char nmse_str[12] = {0};
                bool skip = !arch_supported(arch) || (dc.split_mode == LLAMA_SPLIT_MODE_TENSOR && dc.devs.empty());
                if (!skip) {
                    if (logits_cpu.empty()) {
                        model_and_ctx_cpu = get_model_and_ctx(
                            gguf_ctx.get(), nullptr, seed, {}, LLAMA_SPLIT_MODE_LAYER, false, true);
                        logits_cpu = get_mtp_logits(
                            model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, seed);
                    }
                    if (dc.split_mode != LLAMA_SPLIT_MODE_TENSOR || llm_arch_supports_sm_tensor(arch)) {
                        model_and_ctx_dev = get_model_and_ctx(
                            gguf_ctx.get(), nullptr, seed, dc.devs, dc.split_mode, false, true);
                        logits_dev = get_mtp_logits(
                            model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens, seed);
                        const double nmse_val = nmse(logits_cpu, logits_dev);
                        snprintf(nmse_str, sizeof(nmse_str), "(%.2e)", nmse_val);
                        status_nmse = "\033[1;32mOK\033[0m";
                        if (nmse_val > 1e-4) {
                            all_ok = false;
                            status_nmse = "\033[1;31mFAIL\033[0m";
                        }
                    }

                    FILE * file = tmpfile();
                    if (file != nullptr && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                        GGML_ASSERT(model_and_ctx_dev.first && model_and_ctx_dev.second);
                        llama_model_saver ms = llama_model_saver(model_and_ctx_dev.first.get());
                        ms.add_kv_from_model();
                        ms.add_tensors_from_model();
                        ms.save(file);
                        rewind(file);

                        auto model_and_ctx_roundtrip = get_model_and_ctx(
                            nullptr, file, seed, dc.devs, dc.split_mode, false, true);
                        const std::vector<float> logits_roundtrip = get_mtp_logits(
                            model_and_ctx_roundtrip.first.get(), model_and_ctx_roundtrip.second.get(), tokens, seed);
                        status_roundtrip = "\033[1;32mOK\033[0m";
                        GGML_ASSERT(logits_roundtrip.size() == logits_dev.size());
                        for (size_t i = 0; i < logits_roundtrip.size(); i++) {
                            if (logits_roundtrip[i] != logits_dev[i]) {
                                all_ok = false;
                                status_roundtrip = "\033[1;31mFAIL\033[0m";
                                break;
                            }
                        }
                    }
                }

                printf(template_row_res.c_str(),
                    status_nmse.c_str(), nmse_str, status_roundtrip.c_str());
            }
        }
    }
    llama_log_set(ud.original_logger.callback, ud.original_logger.user_data);
    return all_ok ? 0 : 1;
}

int main(int argc, char ** argv) {
    // FIXME these tests are disabled in the CI for macOS-latest-cmake-arm64 because they are segfaulting
    common_init();
    std::random_device rd;

    llm_arch arch = LLM_ARCH_UNKNOWN;
    size_t seed = rd();
    ggml_log_level log_level = GGML_LOG_LEVEL_ERROR;
    std::string out;
    bool extract_test = false;
    bool backend_sampling_test = false;
    bool ssm_ab_test = false;
    bool nextn_src_test = false;
    bool multi_seq_mm_test = false;
    bool merged_layout_test = false;
    bool verify_rows_test = false;
    bool nextn_order_test = false;
    bool rs_keep_test = false;
    bool scattered_seq_test = false;
    std::string model_path;
    scattered_seq_params scattered_seq;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-a") == 0 || strcmp(argv[i], "--arch") == 0) {
            if (i + 1 < argc) {
                const std::string arch_name = argv[++i];
                arch = llm_arch_from_string(arch_name);
                if (arch == LLM_ARCH_UNKNOWN) {
                    LOG_ERR("%s: unkown LLM architecture: %s\n", __func__, arch_name.c_str());
                    return 1;
                }
            } else {
                usage(argv);
                return 1;
            }
        }
        if (strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) {
            if (i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        }
        if (strcmp(argv[i], "-v") == 0 || strcmp(argv[i], "--verbose") == 0) {
            log_level = GGML_LOG_LEVEL_INFO;
            continue;
        }
        if (strcmp(argv[i], "--extract-test") == 0) {
            extract_test = true;
            continue;
        }
        if (strcmp(argv[i], "--backend-sampling-test") == 0) {
            backend_sampling_test = true;
            continue;
        }
        if (strcmp(argv[i], "--ssm-ab-test") == 0) {
            ssm_ab_test = true;
            continue;
        }
        if (strcmp(argv[i], "--nextn-src-test") == 0) {
            nextn_src_test = true;
            continue;
        }
        if (strcmp(argv[i], "--multi-seq-mm-test") == 0) {
            multi_seq_mm_test = true;
            continue;
        }
        if (strcmp(argv[i], "--merged-layout-test") == 0) {
            merged_layout_test = true;
            continue;
        }
        if (strcmp(argv[i], "--rs-keep-test") == 0) {
            rs_keep_test = true;
            continue;
        }
        if (strcmp(argv[i], "--nextn-order-test") == 0) {
            nextn_order_test = true;
            continue;
        }
        if (strcmp(argv[i], "--verify-rows-test") == 0) {
            verify_rows_test = true;
            continue;
        }
        if (strcmp(argv[i], "--scattered-seq-test") == 0) {
            scattered_seq_test = true;
            continue;
        }
        if (strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) {
            if (i + 1 < argc) {
                model_path = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        }
        if (strcmp(argv[i], "-ngl") == 0 || strcmp(argv[i], "--n-gpu-layers") == 0) {
            if (i + 1 < argc) {
                scattered_seq.n_gpu_layers = std::stoi(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
            continue;
        }
        if (strcmp(argv[i], "-nkvo") == 0 || strcmp(argv[i], "--no-kv-offload") == 0) {
            scattered_seq.kv_offload = false;
            continue;
        }
        {
            uint32_t * dst =
                strcmp(argv[i], "--n-tail")    == 0 ? &scattered_seq.n_tail :
                strcmp(argv[i], "--n-steps")   == 0 ? &scattered_seq.n_steps :
                strcmp(argv[i], "--n-prompt")  == 0 ? &scattered_seq.n_prompt :
                strcmp(argv[i], "--n-seq-max") == 0 ? &scattered_seq.n_seq_max : nullptr;
            if (dst) {
                if (i + 1 < argc) {
                    *dst = std::stoul(argv[++i]);
                } else {
                    usage(argv);
                    return 1;
                }
                continue;
            }
        }
        if (strcmp(argv[i], "--seq-ids") == 0) {
            if (i + 1 < argc) {
                std::string list = argv[++i];
                for (size_t b = 0; b < list.size(); b = list.find(',', b) == std::string::npos ? list.size() : list.find(',', b) + 1) {
                    scattered_seq.ids.push_back(std::stoi(list.substr(b)));
                }
            } else {
                usage(argv);
                return 1;
            }
            continue;
        }
        if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) {
            if (i + 1 < argc) {
                out = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        }
    }
    printf("%s: using seed %zu\n", __func__, seed);

    try {
        if (!out.empty()) {
            return save_models(arch, seed, log_level, out);
        }
        if (extract_test) {
            return test_layer_inp_extraction(arch, seed, log_level);
        }
        if (backend_sampling_test) {
            return test_backend_sampling_multi_output(seed, log_level);
        }
        if (ssm_ab_test) {
            return test_ssm_beta_alpha_cat(seed);
        }
        if (nextn_src_test) {
            return test_nextn_src(seed, log_level);
        }
        if (multi_seq_mm_test) {
            return test_multi_seq_weight_mm(arch, seed);
        }
        if (merged_layout_test) {
            return test_merged_layout(seed);
        }
        if (rs_keep_test) {
            return test_rs_keep(seed);
        }
        if (nextn_order_test) {
            return test_nextn_order(seed);
        }
        if (verify_rows_test) {
            return test_verify_rows(seed, log_level, model_path);
        }
        if (scattered_seq_test) {
            return test_scattered_seq(arch, seed, model_path, scattered_seq);
        }
        return test_backends(arch, seed, log_level);
    } catch (const std::exception & err) {
        fprintf(stderr, "encountered runtime error: %s\n", err.what());
        return -1;
    }
}
