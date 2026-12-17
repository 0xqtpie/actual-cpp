// test-state-save-load-exact.cpp - regression test for the batched/pinned
// prompt-state save & restore path.
//
// The state io writers/readers (llama_io_write_host / llama_io_read_host in
// src/llama-context.cpp) now batch per-tensor host copies into asynchronous
// backend transfers followed by a single per-backend synchronization, and the
// server prompt cache can back its entries with pinned host memory. This test
// pins down the two invariants that must not change:
//
//   1. byte-identical state: saving the same sequence twice (and saving into
//      both a pageable and - when available - a pinned host buffer) must
//      produce identical bytes. The io layer must not alter the serialized
//      layout under any routing.
//   2. exact round trip: save -> clear -> load -> decode one more token must
//      yield bit-identical logits (and thus identical outputs) compared to a
//      reference context that decoded the same stream without the round trip.
//
// Fixtures are synthetic random-weight models built in-process through the
// same machinery test-rs-rollback-exact.cpp uses: qwen35 (hybrid recurrent +
// KV, whose ~150 MB/sequence recurrent state motivated the fast path), llama
// (KV only) and gemma3 (iswa). A CPU-only or Metal build exercises the sync
// fallback of the same io classes.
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

static std::pair<llama_model_ptr, llama_context_ptr> get_model_and_ctx(
        struct gguf_context * gguf_ctx, const size_t seed, const uint32_t n_rs_seq = 0) {
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    // default devices: on a GPU build the state lives in device memory, so the batched async io and the pinned
    // destination are exercised; on a CPU-only build this covers the synchronous fallback

    size_t tmp = seed;
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx, set_tensor_data, &tmp, model_params));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 0;
    ctx_params.n_threads = 1;
    ctx_params.n_threads_batch = 1;
    ctx_params.n_seq_max = 1;
    ctx_params.n_rs_seq = n_rs_seq;

    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return std::make_pair(std::move(model), std::move(lctx));
}

static std::vector<llama_token> get_tokens(const uint32_t n_tokens, const uint32_t n_vocab, const size_t seed) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<> dis(0, n_vocab - 1);
    std::vector<llama_token> ret;
    ret.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; i++) {
        ret.push_back(dis(gen));
    }
    return ret;
}

static void decode_batch(llama_context * ctx, const std::vector<llama_token> & toks, const uint32_t n) {
    common_batch batch(ctx);
    for (uint32_t k = 0; k < n; ++k) {
        batch.add(toks[k], (llama_pos) k, 0, false);
    }
    const bool ok = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
    if (!ok) {
        throw std::runtime_error("decode failed");
    }
}

static std::vector<uint8_t> dump_state(llama_context * ctx, llama_seq_id seq) {
    const size_t sz = llama_state_seq_get_size_ext(ctx, seq, LLAMA_STATE_SEQ_FLAGS_NONE);
    std::vector<uint8_t> buf(sz);
    const size_t got = llama_state_seq_get_data_ext(ctx, buf.data(), buf.size(), seq, LLAMA_STATE_SEQ_FLAGS_NONE);
    if (got != sz) {
        throw std::runtime_error("state save size mismatch: " + std::to_string(got) + " != " + std::to_string(sz));
    }
    return buf;
}

// RAII pinned host buffer obtained through the new public API, with a
// pageable fallback so the test runs on any backend.
struct host_buffer {
    ggml_backend_buffer_ptr pinned;
    std::vector<uint8_t> fallback;
    uint8_t * ptr = nullptr;
    size_t size = 0;

    static host_buffer alloc(llama_context * ctx, size_t sz) {
        host_buffer hb;
        if (sz == 0) {
            return hb;
        }

        auto * buft = llama_state_host_buffer_type(ctx);
        if (buft != nullptr) {
            ggml_backend_buffer_t buf = nullptr;
            try {
                buf = ggml_backend_buft_alloc_buffer(buft, sz);
            } catch (const std::exception &) {
                buf = nullptr;
            }
            if (buf != nullptr) {
                hb.pinned.reset(buf);
                hb.ptr = (uint8_t *) ggml_backend_buffer_get_base(buf);
                hb.size = sz;
                return hb;
            }
        }

        hb.fallback.resize(sz);
        hb.ptr = hb.fallback.data();
        hb.size = sz;
        return hb;
    }
};

static bool test_arch(llm_arch arch, size_t seed) {
    bool all_ok = true;

    gguf_context_ptr gguf_ctx;
    llama_model_ptr model;
    try {
        gguf_ctx = get_gguf_ctx(arch);
        model = get_model_and_ctx(gguf_ctx.get(), seed).first;
    } catch (const std::exception & err) {
        printf("%s: FAILED to construct fixture: %s\n", __func__, err.what());
        return false;
    }

    const uint32_t n_prompt = 24;
    const std::vector<llama_token> toks = get_tokens(n_prompt + 1, 128, seed);

    // ---- check 1: repeated saves are byte-identical, pageable vs (pinned when
    // available) destinations are byte-identical -----------------------------
    try {
        auto mc = get_model_and_ctx(gguf_ctx.get(), seed, 0);
        llama_context_ptr ctx = std::move(mc.second);
        decode_batch(ctx.get(), toks, n_prompt);

        const auto save_a = dump_state(ctx.get(), 0);
        const auto save_b = dump_state(ctx.get(), 0);

        if (save_a.size() != save_b.size() || memcmp(save_a.data(), save_b.data(), save_a.size()) != 0) {
            printf("%s: FAIL: two consecutive saves of the same sequence differ\n", __func__);
            all_ok = false;
        }

        // save again, this time into a buffer obtained from
        // llama_state_host_buffer_type (falls back to pageable when absent)
        host_buffer hb = host_buffer::alloc(ctx.get(), save_a.size());
        const size_t got = llama_state_seq_get_data_ext(ctx.get(), hb.ptr, hb.size, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
        if (got != save_a.size() || memcmp(hb.ptr, save_a.data(), save_a.size()) != 0) {
            printf("%s: FAIL: host-buffer-type destination produced different bytes (%s)\n", __func__,
                    hb.pinned ? "pinned" : "pageable fallback");
            all_ok = false;
        } else {
            printf("%s: repeated saves byte-identical; %s destination byte-identical (%zu bytes)\n", __func__,
                    hb.pinned ? "pinned" : "pageable-fallback", save_a.size());
        }

        // the file writer (llama_io_write_file) still uses one synchronous tensor_get per tensor: the batched host
        // path must produce exactly the bytes it does
        const std::string path = "test-state-save-load-exact.seq.bin";
        if (llama_state_seq_save_file(ctx.get(), path.c_str(), 0, toks.data(), n_prompt) == 0) {
            throw std::runtime_error("llama_state_seq_save_file failed");
        }
        std::vector<uint8_t> file_bytes;
        {
            FILE * f = fopen(path.c_str(), "rb");
            if (f == nullptr) {
                throw std::runtime_error("cannot reopen " + path);
            }
            uint8_t chunk[1 << 16];
            size_t n;
            while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0) {
                file_bytes.insert(file_bytes.end(), chunk, chunk + n);
            }
            fclose(f);
            remove(path.c_str());
        }
        // the in-memory format starts with a magic and the seq_id (8 bytes) that the file format does not carry
        const size_t mem_hdr = sizeof(uint32_t) + sizeof(llama_seq_id);
        const size_t body = save_a.size() - mem_hdr;
        if (file_bytes.size() < body ||
                memcmp(file_bytes.data() + file_bytes.size() - body, save_a.data() + mem_hdr, body) != 0) {
            printf("%s: FAIL: batched host save differs from the synchronous file save (file %zu bytes, state %zu bytes)\n",
                    __func__, file_bytes.size(), save_a.size());
            all_ok = false;
        } else {
            printf("%s: batched host save byte-identical to the synchronous file save (%zu state bytes)\n", __func__, body);
        }

        bool has_gpu = false;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                has_gpu = true;
            }
        }
        printf("%s: gpu=%s pinned host buffer type=%s\n", __func__, has_gpu ? "yes" : "no",
                llama_state_host_buffer_type(ctx.get()) ? "yes" : "no");
    } catch (const std::exception & err) {
        printf("%s: FAILED (save determinism): %s\n", __func__, err.what());
        all_ok = false;
    }

    // ---- check 2: save -> clear -> load -> decode must reproduce bit-identical
    // logits vs a reference that decoded straight through --------------------
    try {
        llama_context_params cp = llama_context_default_params();
        cp.n_threads = 1;
        cp.n_threads_batch = 1;
        cp.n_seq_max = 1;
        cp.n_rs_seq = 0;
        cp.n_batch  = std::max<uint32_t>(cp.n_batch, n_prompt + 1);
        cp.n_ubatch = std::max<uint32_t>(cp.n_ubatch, n_prompt + 1);

        llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cp));
        llama_context_ptr ctx_vic(llama_init_from_model(model.get(), cp));
        if (!ctx_ref || !ctx_vic) {
            throw std::runtime_error("failed to create contexts");
        }

        // reference: decode the whole stream in one context (last token with
        // logits, matching the victim's final decode)
        decode_batch(ctx_ref.get(), toks, n_prompt);
        {
            common_batch batch(ctx_ref.get());
            batch.add(toks[n_prompt], (llama_pos) n_prompt, 0, true);
            if (llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                throw std::runtime_error("reference final decode failed");
            }
        }
        const int n_vocab = 128; // fixture-declared vocab size (no_vocab model)

        // victim: decode the prefix, save the state, wipe the sequence,
        // restore the state, then decode the final token
        decode_batch(ctx_vic.get(), toks, n_prompt);

        const size_t state_sz = llama_state_seq_get_size_ext(ctx_vic.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE);
        host_buffer saved = host_buffer::alloc(ctx_vic.get(), state_sz);
        {
            const size_t got = llama_state_seq_get_data_ext(ctx_vic.get(), saved.ptr, saved.size, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
            if (got != state_sz) {
                throw std::runtime_error("save returned " + std::to_string(got) + " of " + std::to_string(state_sz));
            }
        }

        {
            llama_memory_t mem = llama_get_memory(ctx_vic.get());
            if (!llama_memory_seq_rm(mem, 0, -1, -1)) {
                throw std::runtime_error("seq_rm failed");
            }
        }

        {
            const size_t got = llama_state_seq_set_data_ext(ctx_vic.get(), saved.ptr, saved.size, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
            if (got != state_sz) {
                throw std::runtime_error("restore returned " + std::to_string(got) + " of " + std::to_string(state_sz));
            }
        }

        {
            common_batch batch(ctx_vic.get());
            batch.add(toks[n_prompt], (llama_pos) n_prompt, 0, true);
            if (llama_process(ctx_vic.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                throw std::runtime_error("post-restore decode failed");
            }
        }

        // bit-identical logits on the next decode after the round trip
        const float * logits_ref = llama_get_logits_ith(ctx_ref.get(), -1);
        const float * logits_vic = llama_get_logits_ith(ctx_vic.get(), -1);
        if (logits_ref == nullptr || logits_vic == nullptr) {
            throw std::runtime_error("no logits returned");
        }

        size_t n_diff = 0;
        double max_diff = 0.0;
        for (int i = 0; i < n_vocab; i++) {
            const double d = (double) logits_ref[i] - (double) logits_vic[i];
            if (d != 0.0) {
                n_diff++;
                max_diff = std::max(max_diff, std::fabs(d));
            }
        }

        if (n_diff != 0) {
            printf("%s: FAIL: %zu/%d logits differ after save->clear->load round trip (max |diff| %.3e)\n",
                    __func__, n_diff, n_vocab, max_diff);
            all_ok = false;
        } else {
            printf("%s: save -> clear -> load round trip restores bit-identical logits (%d vocab)\n", __func__, n_vocab);
        }

        // and the post-round-trip state itself must still save identically
        const auto state_ref = dump_state(ctx_ref.get(), 0);
        const auto state_vic = dump_state(ctx_vic.get(), 0);
        if (state_ref.size() == state_vic.size() &&
                memcmp(state_ref.data(), state_vic.data(), state_ref.size()) == 0) {
            printf("%s: post-round-trip serialized state byte-identical (%zu bytes)\n", __func__, state_ref.size());
        } else {
            printf("%s: FAIL: post-round-trip serialized state differs (%zu vs %zu bytes)\n", __func__,
                    state_ref.size(), state_vic.size());
            all_ok = false;
        }
    } catch (const std::exception & err) {
        printf("%s: FAILED (round trip): %s\n", __func__, err.what());
        all_ok = false;
    }

    return all_ok;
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

    // hybrid recurrent + KV, KV only, and iswa (sliding window + full KV)
    for (const llm_arch arch : { LLM_ARCH_QWEN35, LLM_ARCH_LLAMA, LLM_ARCH_GEMMA3 }) {
        printf("%s: arch %s\n", __func__, llm_arch_name(arch));
        all_ok = test_arch(arch, seed) && all_ok;
    }

    printf("%s: %s\n", __func__, all_ok ? "PASS" : "FAIL");

    return all_ok ? 0 : 1;
}
