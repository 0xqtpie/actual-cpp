// test-kv-seq-blocks.cpp - placement of cells in a KV cache shared by several sequences (--kv-unified).
//
// With per-sequence blocks on, every sequence fills blocks of N cells that no other sequence uses, so that flash
// attention can skip the other sequences' cells a whole chunk at a time. The placement is on only where the backend
// skips masked chunks; LLAMA_KV_SEQ_EXTENT=N forces it and LLAMA_KV_SEQ_EXTENT=0 keeps the dense placement.
//
// Without arguments (CPU only, forced blocks of 256 cells):
//   - blocks: each block holds one sequence, in the expected order, also across single-token decode steps;
//   - off: the dense placement is unchanged and the attention width n_kv does not grow;
//   - environment: only decimal integers are read, anything else keeps the default;
//   - tail removal: a sequence whose tail is removed after every step (a rejected speculative draft) stays in the
//     minimum number of blocks and the used extent of the cache does not grow;
//   - release and refill: a follow-up turn on a cached prefix, a released slot, a copied sequence, a context shift
//     and a reloaded session continue in the blocks they have;
//   - capacity: a batch that fits the free cells is placed even when no block is empty (the per-block holes are
//     used), on a full and on a nearly full cache, and the cache refuses exactly the batches the dense placement
//     refuses.
// With the argument "auto" (default devices, variable unset, a fixture with grouped queries): the automatic gate turns
// the placement on where a device reports a flash attention chunk size, and the tail removal and refill cases hold
// there. On a build without such a device it checks that the gate stays off.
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
#include "../src/llama-kv-cache.h"
#include "../src/llama-model.h"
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
static gguf_context_ptr get_gguf_ctx(llm_arch arch, const uint32_t n_head, const uint32_t n_head_kv, const float f_max_alibi_bias) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(arch, ret.get());

    const uint32_t n_ctx   = 128;
    const uint32_t n_vocab = 128;
    const uint32_t n_embd  = 256;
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
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,  n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, f_max_alibi_bias);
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


static void set_seq_extent(const char * v) {
#if defined(_WIN32)
    _putenv_s("LLAMA_KV_SEQ_EXTENT", v);
#else
    if (v[0] == '\0') {
        unsetenv("LLAMA_KV_SEQ_EXTENT");
    } else {
        setenv("LLAMA_KV_SEQ_EXTENT", v, 1);
    }
#endif
}

constexpr uint32_t n_seq = 4;

struct fixture {
    llama_model_ptr   model;
    llama_context_ptr lctx;
    std::vector<llama_pos> pos = std::vector<llama_pos>(n_seq, 0);

    ggml_backend_dev_t no_devices[1] = { nullptr };

    // gpu: the default devices of the build, otherwise CPU only
    fixture(struct gguf_context * gguf_ctx, const uint32_t n_ctx, const char * seq_extent, const bool gpu = false, const uint32_t n_seq_max = n_seq) {
        set_seq_extent(seq_extent);

        llama_model_params model_params = llama_model_default_params();
        model_params.progress_callback = silent_model_load_progress;
        if (!gpu) {
            model_params.devices      = no_devices;
            model_params.n_gpu_layers = 0;
        }
        size_t seed = 1234;
        model.reset(llama_model_init_from_user(gguf_ctx, set_tensor_data, &seed, model_params));
        if (!model) {
            throw std::runtime_error("failed to create llama model");
        }

        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx           = n_ctx;
        ctx_params.n_batch         = 1024;
        ctx_params.n_ubatch        = 1024;
        ctx_params.n_threads       = 4;
        ctx_params.n_threads_batch = 4;
        ctx_params.n_seq_max       = n_seq_max;
        ctx_params.kv_unified      = true;
        lctx.reset(llama_init_from_model(model.get(), ctx_params));
        if (!lctx) {
            throw std::runtime_error("failed to create llama context");
        }
    }

    const llama_kv_cache & kv() const {
        const auto * res = dynamic_cast<const llama_kv_cache *>(llama_get_memory(lctx.get()));
        if (res == nullptr) {
            throw std::runtime_error("the fixture's memory is not a llama_kv_cache");
        }
        return *res;
    }

    llama_memory_t mem() const {
        return llama_get_memory(lctx.get());
    }

    // n[s] tokens of each sequence, sequence 0 first; returns llama_decode's result
    int32_t decode(const std::vector<uint32_t> & n) {
        common_batch batch(lctx.get());
        for (uint32_t s = 0; s < n_seq; ++s) {
            for (uint32_t i = 0; i < n[s]; ++i) {
                batch.add((llama_token) ((s*31 + pos[s] + i) % 128), pos[s] + i, (llama_seq_id) s, false);
            }
        }
        const int32_t ret = llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret == 0) {
            for (uint32_t s = 0; s < n_seq; ++s) {
                pos[s] += n[s];
            }
        }
        return ret;
    }

    // remove the last n positions of sequence s, as the server does with the rejected part of a draft
    void rm_tail(const uint32_t s, const uint32_t n) {
        llama_memory_seq_rm(mem(), s, pos[s] - n, -1);
        pos[s] -= n;
    }

    // one speculative step per round: every sequence decodes 4 tokens and loses the last 2
    bool spec_rounds(const int n_rounds) {
        for (int r = 0; r < n_rounds; ++r) {
            if (decode({ 4, 4, 4, 4 }) != 0) {
                return false;
            }
            for (uint32_t s = 0; s < n_seq; ++s) {
                rm_tail(s, 2);
            }
        }
        return true;
    }

    // owner of every block of n_blk cells: -1 empty, -2 shared by several sequences, else the sequence
    std::vector<int> owners(const uint32_t n_blk) const {
        const llama_kv_cells & cells = kv().get_cells(0);
        std::vector<int> res(cells.size()/n_blk, -1);
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (cells.is_empty(i)) {
                continue;
            }
            for (uint32_t s = 0; s < n_seq; ++s) {
                if (cells.seq_has(i, s)) {
                    int & o = res[i/n_blk];
                    o = o == -1 || o == (int) s ? (int) s : -2;
                }
            }
        }
        return res;
    }

    uint32_t n_cells_of(const uint32_t s) const {
        const llama_kv_cells & cells = kv().get_cells(0);
        uint32_t res = 0;
        for (uint32_t i = 0; i < cells.size(); ++i) {
            res += !cells.is_empty(i) && cells.seq_has(i, s);
        }
        return res;
    }

    // number of blocks of n_blk cells that hold a cell of sequence s
    uint32_t n_blocks_of(const uint32_t s, const uint32_t n_blk) const {
        const llama_kv_cells & cells = kv().get_cells(0);
        std::vector<bool> hit(cells.size()/n_blk + 1, false);
        uint32_t res = 0;
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.is_empty(i) && cells.seq_has(i, s) && !hit[i/n_blk]) {
                hit[i/n_blk] = true;
                res++;
            }
        }
        return res;
    }

    // every sequence sits in the fewest blocks that can hold its cells
    bool min_blocks(const uint32_t n_blk) const {
        bool res = true;
        for (uint32_t s = 0; s < n_seq; ++s) {
            const uint32_t n_have = n_blocks_of(s, n_blk);
            const uint32_t n_want = (n_cells_of(s) + n_blk - 1)/n_blk;
            if (n_have != n_want) {
                printf("      sequence %u: %u cells in %u blocks, minimum %u\n", s, n_cells_of(s), n_have, n_want);
                res = false;
            }
        }
        return res;
    }

    bool exclusive(const uint32_t n_blk) const {
        for (const int o : owners(n_blk)) {
            if (o == -2) {
                return false;
            }
        }
        return true;
    }
};

static bool check(const bool ok, const char * what) {
    printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    return ok;
}

static bool test_blocks(struct gguf_context * gguf_ctx) {
    bool ok = true;

    fixture on(gguf_ctx, 4096, "256");
    ok = check(on.kv().get_n_seq_blk() == 256, "LLAMA_KV_SEQ_EXTENT=256 turns the block placement on") && ok;
    ok = check(on.decode({ 300, 10, 256, 1 }) == 0, "first batch decodes") && ok;
    for (int i = 0; i < 20 && ok; ++i) {
        ok = on.decode({ 1, 1, 1, 1 }) == 0;
    }
    ok = check(ok, "20 single-token steps decode") && ok;
    // sequence 0 fills blocks 0 and 1, 1 starts block 2, 2 fills block 3, 3 starts block 4; sequence 2 then needs
    // a new block at its first single-token step and takes the first empty one
    std::vector<int> want(16, -1);
    want[0] = 0; want[1] = 0; want[2] = 1; want[3] = 2; want[4] = 3; want[5] = 2;
    ok = check(on.owners(256) == want, "every block holds one sequence, in the expected order") && ok;
    ok = check(on.kv().get_cells(0).get_used() == 567 + 80, "no cell is lost or doubled") && ok;

    fixture off(gguf_ctx, 4096, "0");
    ok = check(off.kv().get_n_seq_blk() == 0, "LLAMA_KV_SEQ_EXTENT=0 turns the block placement off") && ok;
    bool ok_off = off.decode({ 300, 10, 256, 1 }) == 0;
    for (int i = 0; i < 20 && ok_off; ++i) {
        ok_off = off.decode({ 1, 1, 1, 1 }) == 0;
    }
    ok = check(ok_off && off.kv().get_cells(0).used_max_p1() == 567 + 80, "the dense placement uses the first 647 cells") && ok;

    // this fixture has one query head per KV head, so no backend skips masked chunks for it and the automatic
    // setting must keep the dense placement on every build
    fixture def(gguf_ctx, 4096, "");
    ok = check(def.kv().get_n_seq_blk() == 0, "unset: off for a model without grouped queries") && ok;

    return ok;
}

// only decimal integers are read; this fixture's default is off, so a value that is not one must leave it off
static bool test_env(struct gguf_context * gguf_ctx) {
    bool ok = true;

    ok = check(fixture(gguf_ctx, 4096, "1").kv().get_n_seq_blk() == 0, "LLAMA_KV_SEQ_EXTENT=1 is the automatic setting") && ok;
    ok = check(fixture(gguf_ctx, 4096, "100").kv().get_n_seq_blk() == 100, "LLAMA_KV_SEQ_EXTENT=100 forces blocks of 100 cells") && ok;
    for (const char * bad : { "256x", "0x100", "+256", "-256", " 256", "256 ", "2.5e2", "1234567890" }) {
        const std::string what = std::string("LLAMA_KV_SEQ_EXTENT=\"") + bad + "\" keeps the default";
        ok = check(fixture(gguf_ctx, 4096, bad).kv().get_n_seq_blk() == 0, what.c_str()) && ok;
    }

    return ok;
}

// the review's case: 40 rounds of "decode 4 tokens per sequence, then remove the last 2 of each"
static bool test_tail_removal(struct gguf_context * gguf_ctx, const char * seq_extent, const bool gpu) {
    fixture f(gguf_ctx, 4096, seq_extent, gpu);

    const uint32_t n_blk = f.kv().get_n_seq_blk();

    bool ok = true;

    ok = check(f.decode({ 300, 10, 256, 1 }) == 0, "tail removal: first batch decodes") && ok;
    ok = check(f.spec_rounds(40), "tail removal: 40 rounds decode") && ok;
    // 380, 90, 336 and 81 cells: 2 + 1 + 2 + 1 blocks
    ok = check(f.n_blocks_of(0, n_blk) == 2, "tail removal: sequence 0 still sits in 2 blocks") && ok;
    ok = check(f.min_blocks(n_blk), "tail removal: every sequence sits in the minimum number of blocks") && ok;
    ok = check(f.exclusive(n_blk), "tail removal: every block holds one sequence") && ok;
    ok = check(f.kv().get_cells(0).used_max_p1() <= 6*n_blk, "tail removal: the used extent is at most 6 blocks") && ok;
    ok = check(f.kv().get_cells(0).get_used() == 567 + 4*80, "tail removal: no cell is lost or doubled") && ok;

    return ok;
}

static bool test_release_refill(struct gguf_context * gguf_ctx, const char * seq_extent, const bool gpu) {
    fixture f(gguf_ctx, 4096, seq_extent, gpu);

    const uint32_t n_blk = f.kv().get_n_seq_blk();

    bool ok = true;

    // 380, 90, 336 and 81 cells in blocks 0-1, 2, 3-4 and 5
    ok = check(f.decode({ 380, 90, 336, 81 }) == 0 && f.min_blocks(n_blk), "refill: first batch decodes") && ok;

    // follow-up turn: the server keeps the cached prefix and removes the rest before the new prompt
    f.rm_tail(0, 280);
    ok = check(f.decode({ 300, 0, 0, 0 }) == 0, "refill: a follow-up turn on a cached prefix decodes") && ok;
    ok = check(f.n_blocks_of(0, n_blk) == 2, "refill: 100 cached + 300 new cells sit in 2 blocks") && ok;

    // a released slot gives its blocks back and the next prompt takes the lowest empty ones
    f.rm_tail(1, f.pos[1]);
    ok = check(f.decode({ 0, 500, 0, 0 }) == 0, "refill: a released slot decodes a new prompt") && ok;
    {
        const auto o = f.owners(n_blk);
        ok = check(o[2] == 1 && o[6] == 1 && f.n_blocks_of(1, n_blk) == 2, "refill: the released block is reused first") && ok;
    }

    // a copied sequence continues in the block of the last cell it shares
    f.rm_tail(3, f.pos[3]);
    llama_memory_seq_cp(f.mem(), 0, 3, -1, -1);
    f.pos[3] = f.pos[0];
    {
        const uint32_t n_before = f.kv().get_cells(0).used_max_p1();
        ok = check(f.decode({ 0, 0, 0, 5 }) == 0, "refill: a copied sequence decodes") && ok;
        ok = check(f.n_blocks_of(3, n_blk) == 2 && f.kv().get_cells(0).used_max_p1() == n_before,
                "refill: a copied sequence continues in the block it shares") && ok;
    }

    // context shift: drop positions [4, 104) of sequence 2 and move the rest down
    llama_memory_seq_rm (f.mem(), 2, 4, 104);
    llama_memory_seq_add(f.mem(), 2, 104, -1, -100);
    f.pos[2] -= 100;
    ok = check(f.decode({ 0, 0, 10, 0 }) == 0, "refill: a shifted sequence decodes") && ok;
    ok = check(f.n_blocks_of(2, n_blk) == 2, "refill: a shifted sequence continues in its last block") && ok;

    // tail removals keep working on this state
    ok = check(f.spec_rounds(10) && f.n_blocks_of(1, n_blk) == 3 && f.n_blocks_of(2, n_blk) == 2,
            "refill: 10 more rounds of tail removal start no block that is not needed") && ok;

    // whole session save, clear and load: the cells come back packed from cell 0, and every sequence continues after
    // its last cell where that block has room
    {
        const uint32_t n_used = f.kv().get_cells(0).get_used();
        std::vector<uint8_t> buf(llama_state_get_size(f.lctx.get()));
        const size_t n_written = llama_state_get_data(f.lctx.get(), buf.data(), buf.size());
        llama_memory_clear(f.mem(), true);
        const size_t n_read = llama_state_set_data(f.lctx.get(), buf.data(), n_written);
        ok = check(n_written > 0 && n_read == n_written && f.kv().get_cells(0).get_used() == n_used &&
                f.kv().get_cells(0).used_max_p1() == n_used, "refill: a session reloads packed") && ok;
        ok = check(f.spec_rounds(10), "refill: a reloaded session decodes") && ok;
        // the 4 sequences need at most one new block each, whatever the number of rounds
        ok = check(f.kv().get_cells(0).used_max_p1() <= (n_used/n_blk + 1 + 4)*n_blk,
                "refill: a reloaded session starts at most one block per sequence") && ok;
    }

    return ok;
}

static bool test_capacity(struct gguf_context * gguf_ctx) {
    bool ok = true;

    for (const char * mode : { "256", "0" }) {
        fixture f(gguf_ctx, 2048, mode);
        const uint32_t n_cells = f.kv().get_cells(0).size();
        bool ok_mode = n_cells == 2048;
        // 1800 cells in eight blocks (with the block placement: two per sequence, 248 free cells left as holes)
        ok_mode = ok_mode && f.decode({ 500, 0, 0, 0 }) == 0 && f.decode({ 0, 500, 0, 0 }) == 0 &&
                             f.decode({ 0, 0, 500, 0 }) == 0 && f.decode({ 0, 0, 0, 300 }) == 0;
        // exactly the free cells: fits, although no block is empty
        ok_mode = ok_mode && f.decode({ 248, 0, 0, 0 }) == 0;
        ok_mode = ok_mode && f.kv().get_cells(0).get_used() == n_cells;
        // one more token cannot be placed
        ok_mode = ok_mode && f.decode({ 0, 1, 0, 0 }) != 0;
        ok = check(ok_mode, mode[0] == '0' ? "dense placement: a full cache takes exactly its free cells"
                                           : "block placement: a full cache takes exactly its free cells") && ok;
    }

    return ok;
}

// a nearly full cache: no block is empty, every sequence has room left in its own last block
static bool test_fallback(struct gguf_context * gguf_ctx) {
    bool ok = true;

    fixture on (gguf_ctx, 2048, "256");
    fixture off(gguf_ctx, 2048, "0");

    // 400 cells per sequence: two blocks each with 112 free cells in the second, 448 free cells in all
    bool ok_fill = true;
    for (fixture * f : { &on, &off }) {
        ok_fill = ok_fill && f->decode({ 400, 400, 0, 0 }) == 0 && f->decode({ 0, 0, 400, 400 }) == 0;
    }
    ok = check(ok_fill && on.min_blocks(256) && on.exclusive(256), "nearly full: four prompts fill the eight blocks, two each") && ok;

    // 20 rounds of tail removal add 40 cells per sequence; each has them in its own block
    ok = check(on.spec_rounds(20) && off.spec_rounds(20), "nearly full: 20 rounds of tail removal decode") && ok;
    ok = check(on.exclusive(256) && on.min_blocks(256), "nearly full: every sequence stays in its own two blocks") && ok;

    // sequence 0 has 72 free cells in its block and asks for 100: no block is empty, so the free cells of the other
    // blocks are used, as in the dense placement
    ok = check(on.decode({ 100, 0, 0, 0 }) == 0 && off.decode({ 100, 0, 0, 0 }) == 0, "nearly full: 100 tokens fit without an empty block") && ok;
    ok = check(on.n_cells_of(0) == 540 && on.kv().get_cells(0).get_used() == 1860 && off.kv().get_cells(0).get_used() == 1860,
            "nearly full: no cell is lost or doubled") && ok;
    // 188 cells are free: 189 tokens are refused and 188 are placed, by both placements
    ok = check(on.decode({ 0, 189, 0, 0 }) != 0 && off.decode({ 0, 189, 0, 0 }) != 0, "nearly full: one token too many is refused by both placements") && ok;
    ok = check(on.kv().get_cells(0).get_used() == 1860, "nearly full: a refused batch leaves the cells as they were") && ok;
    ok = check(on.spec_rounds(5) && off.spec_rounds(5), "nearly full: tail removal keeps decoding after the fallback") && ok;
    {
        const uint32_t n_free = 2048 - on.kv().get_cells(0).get_used();
        ok = check(n_free == 148 && on.decode({ 0, n_free, 0, 0 }) == 0 && off.decode({ 0, n_free, 0, 0 }) == 0 &&
                on.kv().get_cells(0).get_used() == 2048, "nearly full: exactly the free cells are placed by both placements") && ok;
    }

    return ok;
}

// the automatic gate: variable unset, default devices, grouped queries
static bool test_auto(struct gguf_context * gguf_ctx) {
    bool ok = true;

    typedef uint32_t (*fattn_chunk_cells_t)(ggml_backend_dev_t);

    fixture f(gguf_ctx, 4096, "", true);

    // the block size the devices of the model report, 0 if any of them reports none
    uint32_t n_want = 0;
    {
        bool first = true;
        for (const auto & d : f.model->devices) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d.dev);
            const auto fn = reg == nullptr ? nullptr : (fattn_chunk_cells_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_fattn_chunk_cells");
            const uint32_t n = fn == nullptr ? 0 : fn(d.dev);
            n_want = first || n == n_want ? n : 0;
            first  = false;
        }
    }

    if (n_want == 0) {
        printf("note: no device of this build reports a flash attention chunk size, the automatic placement cannot be on\n");
        return check(f.kv().get_n_seq_blk() == 0, "auto: off on a build whose devices do not skip masked chunks");
    }

    ok = check(f.kv().get_n_seq_blk() == n_want, "auto: on with the block size the device reports") && ok;
    ok = test_tail_removal  (gguf_ctx, "", true) && ok;
    ok = test_release_refill(gguf_ctx, "", true) && ok;

    ok = check(fixture(gguf_ctx, 4096, "",   true, 1).kv().get_n_seq_blk() == 0,      "auto: off for a context with one sequence") && ok;
    ok = check(fixture(gguf_ctx, 4096, "0",  true).kv().get_n_seq_blk()    == 0,      "auto: LLAMA_KV_SEQ_EXTENT=0 turns it off") && ok;
    ok = check(fixture(gguf_ctx, 4096, "1",  true).kv().get_n_seq_blk()    == n_want, "auto: LLAMA_KV_SEQ_EXTENT=1 is the automatic setting") && ok;
    ok = check(fixture(gguf_ctx, 4096, "on", true).kv().get_n_seq_blk()    == n_want, "auto: LLAMA_KV_SEQ_EXTENT=on keeps the default") && ok;

    return ok;
}

int main(int argc, char ** argv) {
    common_init();

    const bool run_auto = argc > 1 && strcmp(argv[1], "auto") == 0;

    bool all_ok = true;
    try {
        if (run_auto) {
            gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_LLAMA, 4, 2, 0.0f);
            all_ok = test_auto(gguf_ctx.get()) && all_ok;
        } else {
            gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_LLAMA, 2, 2, 8.0f);
            all_ok = test_blocks(gguf_ctx.get()) && all_ok;
            all_ok = test_env(gguf_ctx.get()) && all_ok;
            all_ok = test_tail_removal  (gguf_ctx.get(), "256", false) && all_ok;
            all_ok = test_release_refill(gguf_ctx.get(), "256", false) && all_ok;
            all_ok = test_capacity(gguf_ctx.get()) && all_ok;
            all_ok = test_fallback(gguf_ctx.get()) && all_ok;
        }
    } catch (const std::exception & err) {
        printf("%s: FAILED: %s\n", __func__, err.what());
        all_ok = false;
    }
    set_seq_extent("");

    printf("%s: %s\n", __func__, all_ok ? "PASS" : "FAIL");

    return all_ok ? 0 : 1;
}
