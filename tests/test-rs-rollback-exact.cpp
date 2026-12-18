// rs-rollback-exact.cpp - regression test for byte-exact partial-accept
// recurrent-state rollback across every arch on the RS rollback allow-list.
//
// For each allow-listed arch (llm_arch_supports_rs_rollback, src/llama-arch.cpp)
// the check uses the real DFlash/MTP verification shape with a batching-
// consistent reference (the test isolates ROLLBACK, not batch composition):
//
//   victim:     decode the prompt [0, n_pre) in one batch, then the verify
//               batch [n_pre, n_all) (the sampled token and its drafts, no
//               wider than the rollback window - what the server decodes;
//               wider ubatches keep no snapshots, see llama_rs_keep), then
//               llama_memory_seq_rm(0, n_pre + n_accept, -1): the partial-
//               accept rollback that restores the recurrent-state snapshot
//               (n_draft - n_accept) positions back (bounded by n_rs_seq),
//               then replay the removed tokens one at a time.
//   reference:  decode [0, n_pre + n_accept) in one batch (batch boundary
//               placed AT the cut, so the recurrent/compressed state at the
//               cut is produced by the same per-token sequential computation
//               the snapshot captured), then the same replay singles.
//
// After every replayed position the FULL serialized sequence state
// (llama_state_seq_get_data) must be byte-identical between the two contexts.
// Random weights make logits insensitive to state corruption (verified in
// lane qwen4-rs: 1.7e-10 logit diff for a 115k-byte state diff), so the
// comparison is on raw state bytes: FAIL on any differing byte.
//
// Matched no-rollback control (runs inside every check, zero extra cost):
// the victim's state right after the one batch - BEFORE seq_rm - is compared
// against the reference's final state. Any difference there is pure batch-
// composition sensitivity of the arch's recurrent/compressed state (e.g.
// deepseek4's compressed-attention/indexer path: no batch layout reproduces
// the snapshot's arithmetic), i.e. the noise floor the rollback comparison
// cannot see below. It calibrates a per-arch tolerance (4x the control's
// max |f32 diff|) applied ONLY to archs the control flags; every other arch
// must stay byte-exact. Tolerance use is always logged.
//
// Standalone control (RS_ROLLBACK_EXACT_CONTROL=1): no rollback at all -
// the same stream decoded as singles vs one batch of n_all; reports the
// arch's batch-vs-single sensitivity (harness limit, not a rollback bug).
//
// Fixtures are synthetic random-weight models built in-process through the
// same llama_model_saver machinery test-llama-archs uses.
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

#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// The recurrent state is stored per-sequence as (1 + n_rs_seq) snapshot slots.
// After a partial rollback of k tokens the serialized state can legitimately be
// SHORTER than the reference one (fewer snapshot slots hold live data), so the
// two dumps are compared over the first min(len_ref, len_vic) bytes.  Any
// state-path corruption (e.g. a conv history written only to slot 0) still
// differs inside that common prefix; the suffix difference alone is reported
// separately so a real regression is not drowned out.
static size_t count_diff_bytes(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b, size_t & first_diff) {
    const size_t n = std::min(a.size(), b.size());
    size_t n_diff = 0;
    first_diff = SIZE_MAX;
    for (size_t k = 0; k < n; ++k) {
        if (a[k] != b[k]) {
            if (first_diff == SIZE_MAX) {
                first_diff = k;
            }
            n_diff++;
        }
    }
    return n_diff;
}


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

// Same fixture hyperparameters test-llama-archs uses (tests/test-llama-archs.cpp get_gguf_ctx).
static gguf_context_ptr get_gguf_ctx(const llm_arch arch, const bool moe) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(arch, ret.get());
    const uint32_t n_ctx = 128;

    uint32_t n_vocab = 128;
    uint32_t n_embd  = 256;
    uint32_t n_head  = 2;
    uint32_t n_ff    = 384;
    uint32_t n_layer = 2;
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
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_DEEPSEEK4) {
        n_embd = 128;
        n_head = 1;
        n_ff   = 192;
    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_CHAMELEON) {
        n_vocab = 10240;
    }

    const uint32_t n_embd_head = n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llm_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,             n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,            n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT,  uint32_t(1));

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
    } else if (arch == LLM_ARCH_DEEPSEEK4) {
        // head_k defaults to n_embd/n_head (128); n_rot must not exceed it
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
    }
    ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV,              1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,     1e-5f);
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
        // SWA pattern: every 5th layer is full attention (matches E2E layer_types)
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(5));
    } else if (arch == LLM_ARCH_COHERE2MOE || arch == LLM_ARCH_MIMO2 || arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_MUSE_GLIMMER) {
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
    }

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   arch == LLM_ARCH_MINIMAX_M3 ? n_head : uint32_t(1));
    // qwen4exp ropes indexer keys with the main rotary width, so its head can't be < n_rot
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,
              arch == LLM_ARCH_QWEN4EXP ? n_embd_head : uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        arch == LLM_ARCH_DEEPSEEK4 ? n_ctx : uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, uint32_t(1));
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,         "no_vocab");
    // ms.add_kv(LLM_KV_DENSE_2_FEAT_OUT,     n_embd);
    // ms.add_kv(LLM_KV_DENSE_3_FEAT_IN,      n_embd);

    if (moe) {
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,  uint32_t(2));
        if (arch == LLM_ARCH_NEMOTRON_H_MOE) {
            // the nemotron_h MoE loader always reads the shared-expert FFN length
            ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
        }
        ms.add_kv(LLM_KV_EXPERT_COUNT,               uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,          uint32_t(1));
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,        uint32_t(1));
        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,         uint32_t(2)); // sigmoid
        ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,         1.0f);
        ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,          uint32_t(1));
    }

    if (arch == LLM_ARCH_DEEPSEEK4) {
        // required by llama_model_deepseek4::load_arch_hparams but absent from the
        // shared fixture (deepseek4 is skipped by test-llama-archs: arch_supported() = false)
        const LLM_KV kv(arch);
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE, 10000.0f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,            uint32_t(4)); // deepseek4 graph hard-asserts hc == 4
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,           1e-4f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                   uint32_t(0));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,       uint32_t(1));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,         uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,          std::vector<uint32_t>(n_layer, 4));
        gguf_set_arr_data(ms.gguf_ctx, kv(LLM_KV_SWIGLU_CLAMP_EXP).c_str(),   GGUF_TYPE_FLOAT32, std::vector<float>(n_layer, 0.0f).data(), n_layer);
        gguf_set_arr_data(ms.gguf_ctx, kv(LLM_KV_SWIGLU_CLAMP_SHEXP).c_str(), GGUF_TYPE_FLOAT32, std::vector<float>(n_layer, 0.0f).data(), n_layer);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,               1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                true);
        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,                 uint32_t(4)); // sqrt softplus
    }

    ms.add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,   n_embd);
    ms.add_kv(LLM_KV_POSNET_BLOCK_COUNT,        n_layer);
    ms.add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, n_embd);
    ms.add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,      n_layer);
    ms.add_kv(LLM_KV_XIELU_ALPHA_N,             1.0f);
    ms.add_kv(LLM_KV_XIELU_ALPHA_P,             1.0f);
    ms.add_kv(LLM_KV_XIELU_BETA,               1.0f);
    ms.add_kv(LLM_KV_XIELU_EPS,                1.0e-7f);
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

struct user_data_t {
    struct {
        ggml_log_callback callback;
        void * user_data;
    } original_logger;
    ggml_log_level min_level; // prints below this log level go to debug log
};

static std::pair<llama_model_ptr, llama_context_ptr> get_model_and_ctx(
        struct gguf_context * gguf_ctx, const size_t seed, const uint32_t n_rs_seq) {
    GGML_ASSERT(gguf_ctx != nullptr);
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    std::vector<ggml_backend_dev_t> devs = {nullptr};
    model_params.devices = devs.data();

    size_t tmp = seed;
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx, set_tensor_data, &tmp, model_params));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 0;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_seq_max = 1;
    ctx_params.n_rs_seq = n_rs_seq;
    // the trailing (1 + n_rs_seq) tokens of each seq must fit in one ubatch
    ctx_params.n_batch  = std::max(ctx_params.n_batch,  n_rs_seq + 1);
    ctx_params.n_ubatch = std::max(ctx_params.n_ubatch, n_rs_seq + 1);

    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return std::make_pair(std::move(model), std::move(lctx));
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

static std::vector<uint8_t> dump_state(llama_context * ctx, llama_seq_id seq) {
    const size_t sz = llama_state_seq_get_size(ctx, seq);
    std::vector<uint8_t> buf(sz);
    const size_t got = llama_state_seq_get_data(ctx, buf.data(), buf.size(), seq);
    if (got != sz) {
        throw std::runtime_error("state save size mismatch: " + std::to_string(got) + " != " + std::to_string(sz));
    }
    return buf;
}

static void decode_one(llama_context * ctx, const llama_token tok, const llama_pos pos) {
    common_batch batch(ctx);
    batch.add(tok, pos, 0, false);
    const bool ok = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
    if (!ok) {
        throw std::runtime_error("decode failed at pos " + std::to_string(pos));
    }
}

// Max |f32| difference over the common prefix of two state dumps, and the
// count of compared f32 lanes that are non-finite in either dump.
static void state_f32_diff(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b,
        double & max_f32, size_t & n_nonfinite) {
    max_f32 = 0.0;
    n_nonfinite = 0;
    const size_t n = std::min(a.size(), b.size()) & ~size_t(3);
    for (size_t k = 0; k < n; k += 4) {
        float fr, fv;
        memcpy(&fr, &a[k], 4);
        memcpy(&fv, &b[k], 4);
        const double ar = fr, av = fv;
        if (!std::isfinite(ar) || !std::isfinite(av)) {
            n_nonfinite++;
            continue;
        }
        max_f32 = std::max(max_f32, std::fabs(ar - av));
    }
}

// Batch-decode n tokens taken from toks[start .. start+n) at positions start .. start+n-1.
static void decode_batch_at(llama_context * ctx, const std::vector<llama_token> & toks,
        const uint32_t start, const uint32_t n) {
    common_batch batch(ctx);
    for (uint32_t k = 0; k < n; ++k) {
        batch.add(toks[start + k], (llama_pos) (start + k), 0, false);
    }
    const bool ok = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
    if (!ok) {
        throw std::runtime_error("batch decode failed at pos " + std::to_string(start));
    }
}

// Batch-sensitivity control for one (arch, n_rs_seq): the same stream decoded as
//   ref: [batch n_pre] + [singles n_draft]   (the rollback reference layout)
//   vic: [batch n_pre] + [batch n_draft]     (the rollback victim layout)
// with NO rollback at all. Any difference is pure batch-composition sensitivity
// of the arch's recurrent/compressed state (e.g. deepseek4's indexer path), i.e.
// the noise floor the rollback comparison cannot see below. It is NOT a rollback
// bug; it calibrates the tolerance used for the partial-accept scenarios.
static bool control_batch(llama_model * model, const std::vector<llama_token> & toks,
        const uint32_t n_pre, const uint32_t n_draft, const uint32_t n_rs_seq,
        const std::string & arch_name, double & max_f32) {
    const uint32_t n_all = n_pre + n_draft;

    llama_context_params cp = llama_context_default_params();
    {
        const char * env = getenv("RS_ROLLBACK_EXACT_THREADS");
        cp.n_threads = env ? atoi(env) : 1;
    }
    cp.n_threads_batch = cp.n_threads;
    cp.n_seq_max = 1;
    cp.n_rs_seq  = n_rs_seq;
    cp.n_batch   = std::max(cp.n_batch,  n_all);
    cp.n_ubatch  = std::max(cp.n_ubatch, n_all);

    llama_context_ptr ctx_ref(llama_init_from_model(model, cp));
    llama_context_ptr ctx_vic(llama_init_from_model(model, cp));
    if (!ctx_ref || !ctx_vic) {
        throw std::runtime_error("failed to create contexts");
    }

    decode_batch_at(ctx_ref.get(), toks, 0, n_pre);
    decode_batch_at(ctx_vic.get(), toks, 0, n_pre);

    for (uint32_t p = n_pre; p < n_all; ++p) {
        decode_one(ctx_ref.get(), toks[p], (llama_pos) p);
    }
    decode_batch_at(ctx_vic.get(), toks, n_pre, n_draft);

    const auto s_ref = dump_state(ctx_ref.get(), 0);
    const auto s_vic = dump_state(ctx_vic.get(), 0);
    size_t first_diff = SIZE_MAX;
    const size_t n_diff = count_diff_bytes(s_ref, s_vic, first_diff);
    size_t n_nonfinite;
    state_f32_diff(s_ref, s_vic, max_f32, n_nonfinite);
    printf("%s: CONTROL %s: n_rs_seq=%u: batch-vs-single: %zu differing bytes (of %zu compared), max |f32 diff| %.3e\n", __func__,
            arch_name.c_str(), n_rs_seq, n_diff, std::min(s_ref.size(), s_vic.size()), max_f32);
    return n_diff == 0;
}

// One rollback-exactness check, real DFlash/MTP verification shape:
//  vic: decode [0, n_pre), then the verify batch [n_pre, n_all),
//       llama_memory_seq_rm(0, p_cut, -1)
//       (the partial-accept rollback: restores the recurrent-state snapshot
//       n_draft - n_accept positions back, bounded by n_rs_seq), then replay
//       the removed tokens one at a time.
//  ref: decode [0, p_cut) in one batch (batch boundary at the cut), then the
//       same replay singles, capturing the serialized state after each
//       position. The trailing (1 + n_rs_seq) tokens of the victim's batch
//       straddle the cut exactly as the snapshot machinery requires.
// A matched no-rollback control (the victim's batches vs batch [0, p_cut) +
// singles) calibrates the per-arch tolerance when the arch's recurrent state
// is batch-composition sensitive.
static bool check_rollback_exact(llama_model * model, const std::vector<llama_token> & toks,
        const uint32_t n_pre, const uint32_t n_draft, const uint32_t n_accept, const uint32_t n_rs_seq,
        const std::string & arch_name, size_t & total_diff_bytes, bool & used_tolerance) {
    GGML_ASSERT(n_pre >= 1);
    GGML_ASSERT(n_draft >= 1);
    GGML_ASSERT(n_accept < n_draft); // full rejection is n_accept == 0
    GGML_ASSERT(n_draft - n_accept <= n_rs_seq); // rollback depth fits the snapshots

    const uint32_t n_all = n_pre + n_draft;
    const uint32_t p_cut = n_pre + n_accept; // first removed / replayed position
    const uint32_t depth = n_draft - n_accept; // rollback distance in positions

    llama_context_params cp = llama_context_default_params();
    // single-threaded by default: multi-threaded batch decode can partition work
    // differently for N>1 vs N=1 and break bit-exactness for reasons unrelated
    // to rollback (override with RS_ROLLBACK_EXACT_THREADS)
    {
        const char * env = getenv("RS_ROLLBACK_EXACT_THREADS");
        cp.n_threads = env ? atoi(env) : 1;
    }
    cp.n_threads_batch = cp.n_threads;
    cp.n_seq_max = 1;
    cp.n_rs_seq  = n_rs_seq;
    cp.n_batch   = std::max(cp.n_batch,  n_all);
    cp.n_ubatch  = std::max(cp.n_ubatch, n_all);

    llama_context_ptr ctx_ref(llama_init_from_model(model, cp));
    llama_context_ptr ctx_vic(llama_init_from_model(model, cp));
    if (!ctx_ref || !ctx_vic) {
        throw std::runtime_error("failed to create contexts");
    }

    if (llama_n_rs_seq(ctx_ref.get()) != n_rs_seq) {
        LOG_ERR("%s: %s: n_rs_seq requested %u but got %u\n", __func__,
                arch_name.c_str(), n_rs_seq, llama_n_rs_seq(ctx_ref.get()));
        return false;
    }

    // reference: batch boundary AT the cut, then the same replay singles the
    // victim sees after the rollback
    decode_batch_at(ctx_ref.get(), toks, 0, p_cut);
    std::map<llama_pos, std::vector<uint8_t>> ref_states;
    for (uint32_t p = p_cut; p < n_all; ++p) {
        decode_one(ctx_ref.get(), toks[p], (llama_pos) p);
        ref_states[(llama_pos) p] = dump_state(ctx_ref.get(), 0);
    }

    // victim: the prompt, one verification batch spanning the cut, then the
    // partial-accept rollback and the replay singles
    decode_batch_at(ctx_vic.get(), toks, 0, n_pre);
    decode_batch_at(ctx_vic.get(), toks, n_pre, n_draft);

    // matched no-rollback control: victim's post-batch state vs the reference's
    // final state. Same stream, no rollback - any difference is pure
    // batch-composition sensitivity of the arch, i.e. the noise floor below
    // which the rollback comparison cannot see. Calibrates `tol`.
    double tol = 0.0;
    {
        const auto & s_ref = ref_states[(llama_pos) (n_all - 1)];
        const auto s_ctl = dump_state(ctx_vic.get(), 0);
        size_t first_diff = SIZE_MAX;
        const size_t n_diff_ctl = count_diff_bytes(s_ref, s_ctl, first_diff);
        double max_f32_ctl;
        size_t n_nonfinite_ctl;
        state_f32_diff(s_ref, s_ctl, max_f32_ctl, n_nonfinite_ctl);
        if (n_diff_ctl > 0) {
            tol = 4.0 * max_f32_ctl;
            LOG_WRN("%s: %s: batch-sensitive arch: no-rollback control differs by %zu bytes, max |f32 diff| %.3e "
                    "-> tolerance %.3e (n_rs_seq=%u, depth=%u)\n", __func__,
                    arch_name.c_str(), n_diff_ctl, max_f32_ctl, tol, n_rs_seq, depth);
        }
    }

    if (!llama_memory_seq_rm(llama_get_memory(ctx_vic.get()), 0, (llama_pos) p_cut, -1)) {
        LOG_ERR("%s: %s: rollback (n_rs_seq=%u, depth=%u) failed\n", __func__,
                arch_name.c_str(), n_rs_seq, depth);
        return false;
    }

    bool ok = true;
    for (uint32_t p = p_cut; p < n_all; ++p) {
        decode_one(ctx_vic.get(), toks[p], (llama_pos) p);

        const auto & s_ref = ref_states[(llama_pos) p];
        const auto s_vic = dump_state(ctx_vic.get(), 0);
        size_t first_diff = SIZE_MAX;
        const size_t n_diff = count_diff_bytes(s_ref, s_vic, first_diff);
        double max_f32;
        size_t n_nonfinite;
        state_f32_diff(s_ref, s_vic, max_f32, n_nonfinite);
        if (s_ref.size() != s_vic.size()) {
            // size-only note: the recurrent state holds (1 + n_rs_seq) snapshot
            // slots per sequence, so a legitimately shorter post-rollback dump is
            // not by itself a failure; the common-prefix bytes decide.
            LOG_WRN("%s: %s: note: state sizes differ %zu vs %zu (n_rs_seq=%u, pos=%d) - comparing common prefix\n", __func__,
                    arch_name.c_str(), s_ref.size(), s_vic.size(), n_rs_seq, p);
        }
        const bool byte_exact = n_diff == 0;
        const bool within_tol = tol > 0.0 && n_nonfinite == 0 && max_f32 <= tol;
        if (!byte_exact && !within_tol) {
            LOG_ERR("%s: %s: %zu differing state bytes (first at byte %zu of %zu compared, max |f32 diff| %.3e) "
                    "after replaying pos %d (n_rs_seq=%u, rollback depth=%u)\n", __func__,
                    arch_name.c_str(), n_diff, first_diff, std::min(s_ref.size(), s_vic.size()), max_f32, p, n_rs_seq, depth);
            ok = false;
        } else if (!byte_exact) {
            used_tolerance = true;
            LOG_WRN("%s: %s: within tolerance (batch-sensitive arch), not byte-exact: %zu differing bytes, max |f32 diff| %.3e "
                    "after replaying pos %d (n_rs_seq=%u, rollback depth=%u)\n", __func__,
                    arch_name.c_str(), n_diff, max_f32, p, n_rs_seq, depth);
        }
        total_diff_bytes += n_diff;
    }
    return ok;
}

struct arch_case {
    llm_arch arch;
    bool     moe;
};

// Every arch in llm_arch_supports_rs_rollback (src/llama-arch.cpp).
static const std::vector<arch_case> rs_rollback_archs = {
    { LLM_ARCH_QWEN35,        false },
    { LLM_ARCH_QWEN35MOE,     true  },
    { LLM_ARCH_QWEN4EXP,      true  },
    { LLM_ARCH_DEEPSEEK4,     true  },
    { LLM_ARCH_NEMOTRON_H,    false },
    { LLM_ARCH_NEMOTRON_H_MOE, true },
    // kimi-linear is no longer on the rollback list (n_rs_seq resolves to 0)
};

int main(int argc, char ** argv) {
    common_init();

    llm_arch target_arch = LLM_ARCH_UNKNOWN;
    size_t seed = 1068021971;
    ggml_log_level log_level = GGML_LOG_LEVEL_ERROR;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-a") == 0 || strcmp(argv[i], "--arch") == 0) {
            if (i + 1 < argc) {
                const std::string arch_name = argv[++i];
                target_arch = llm_arch_from_string(arch_name);
                if (target_arch == LLM_ARCH_UNKNOWN) {
                    LOG_ERR("%s: unknown LLM architecture: %s\n", __func__, arch_name.c_str());
                    return 1;
                }
            } else {
                return 1;
            }
        } else if (strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) {
            if (i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else {
                return 1;
            }
        } else if (strcmp(argv[i], "-v") == 0 || strcmp(argv[i], "--verbose") == 0) {
            log_level = GGML_LOG_LEVEL_INFO;
        }
    }

    user_data_t ud;
    llama_log_get(&ud.original_logger.callback, &ud.original_logger.user_data);
    ud.min_level = log_level;

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        const ggml_log_level level_eff = level >= ud->min_level ? level : GGML_LOG_LEVEL_DEBUG;
        ud->original_logger.callback(level_eff, text, ud->original_logger.user_data);
    }, &ud);

    // token stream long enough for n_pre + max cut with slack
    const std::vector<llama_token> toks = get_tokens(64, 128, seed);

    bool all_ok = true;
    size_t total_diff_bytes = 0;

    const bool control_mode = getenv("RS_ROLLBACK_EXACT_CONTROL") != nullptr;

    for (const arch_case & ac : rs_rollback_archs) {
        if (target_arch != LLM_ARCH_UNKNOWN && ac.arch != target_arch) {
            continue;
        }

        const std::string arch_name = llm_arch_name(ac.arch);
        printf("%s: testing %s\n", __func__, arch_name.c_str());
        fflush(stdout);

        bool arch_ok = true;
        bool arch_tol = false;
        const char * status = "PASS";

        gguf_context_ptr gguf_ctx;
        llama_model_ptr model;
        try {
            gguf_ctx = get_gguf_ctx(ac.arch, ac.moe);
            model = get_model_and_ctx(gguf_ctx.get(), seed, 1).first;
        } catch (const std::exception & err) {
            // fixture gaps on some archs are reported, not silently skipped
            printf("%s: %s: FAILED to construct fixture: %s\n", __func__, arch_name.c_str(), err.what());
            fflush(stdout);
            all_ok = false;
            continue;
        }

        for (const uint32_t n_rs_seq : {1u, 3u, 7u}) {
            if (control_mode) {
                // standalone control: NO rollback - the same stream decoded
                // [batch n_pre] + [singles n_draft] vs [batch n_all]
                double max_f32 = 0.0;
                control_batch(model.get(), toks, 8, 8, n_rs_seq, arch_name, max_f32);
                continue;
            }

            // full-draft rejection and partial accepts: rollback depths
            // 1..n_rs_seq, all with the cut inside the single verification batch
            for (uint32_t depth = 1; depth <= n_rs_seq; depth++) {
                const uint32_t n_pre = 8;
                const uint32_t n_draft = n_rs_seq + 1; // verify window: the sampled token and n_rs_seq drafts
                const uint32_t n_accept = n_draft - depth;
                try {
                    if (!check_rollback_exact(model.get(), toks, n_pre, n_draft, n_accept, n_rs_seq,
                                arch_name, total_diff_bytes, arch_tol)) {
                        arch_ok = false;
                    }
                } catch (const std::exception & err) {
                    printf("%s: %s: FAILED (n_rs_seq=%u, depth=%u): %s\n", __func__,
                            arch_name.c_str(), n_rs_seq, depth, err.what());
                    fflush(stdout);
                    arch_ok = false;
                }
            }
        }

        if (!arch_ok) {
            status = "FAIL";
            all_ok = false;
        }
        printf("%s: %s: %s%s\n", __func__, arch_name.c_str(), status,
                arch_tol ? " (byte-exact except batch-sensitive tolerance)" : " (byte-exact)");
        fflush(stdout);
    }

    llama_log_set(ud.original_logger.callback, ud.original_logger.user_data);

    printf("%s: %s (%zu differing state bytes in total)\n", __func__,
            all_ok ? "PASS" : "FAIL", total_diff_bytes);

    return all_ok ? 0 : 1;
}
