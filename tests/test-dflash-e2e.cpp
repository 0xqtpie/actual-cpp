// CPU end-to-end test for the DFlash1 / DSpark block drafters:
// the FULL draft -> verify -> accept loop through common_speculative_* against
// tiny synthetic target+draft models, for each of
//   * DFlash1 (draft-dflash)
//   * DSpark, dflash.sample_from_anchor = true  (native anchor-first layout)
//   * DSpark, dflash.sample_from_anchor = false (speculators-format bonus anchor)
//   * DSpark with a markov context (Inkling2 layout): no fc, per-layer context K/V
//     from ctx_mix, mask_embd block input, an rnn markov head that reads f_rnn,
//     the context state of the last committed token, and SWA layers with a
//     block-uniform mask
// and for --spec-draft-backend-sampling both on and off
// (common_params_speculative_draft::backend_sampling; with it on, the block
// drafters sample every block position on the backend and the draft context
// needs n_outputs_max_per_seq = n_max + 1; both settings must behave the same).
//
// Fixture design (all weights are deterministic, no RNG in the accept path):
//
// The target is a synthetic llama arch whose next-token function is an exact
// shift: f(t) = (t + 1) mod 32.  token_embd is the identity matrix and every
// attention/FFN output projection is exactly zero, so the residual stream at
// each position is the one-hot embedding of the token at that position, and
// logits[v] = output.weight[token, v].  output.weight row t has a single 1 at
// column f(t), so the argmax is f(last token), with an exact 1.0 logit gap
// (no ties, and the arithmetic is exact in fp32 for any batch shape: the
// zeroed layer outputs contribute exact zeros, so batched verify and one-token
// decode produce identical logits).  This makes the greedy losslessness check
// exact: any token corrupted by the draft/verify/accept/rollback machinery
// breaks the shift chain and is caught.
//
// The draft is a synthetic dflash arch with the same zeroed-backbone trick,
// sharing the target's token_embd/output through ctx_other.  Its base logits
// at a noise position are therefore lm_head row of the input token (MASK),
// i.e. the constant f(MASK).  The DSpark markov head (w1 = identity,
// w2[prev, next] = 100 * delta(next, prev + 1)) overrides the base logits and
// chains prev -> prev + 1, which reproduces the target's shift exactly in both
// anchor formats, giving near-100% acceptance.  A confidence head with large
// positive weights (sigmoid ~= 1) exercises the p_min truncation path without
// truncating.  DFlash1 has no markov head: its proposals are the constant
// f(MASK), which the shift target accepts once per 32-token cycle, so at
// least one acceptance is guaranteed over 64 tokens (the rejection/rollback
// path is heavily exercised the rest of the time).
//
// The DFlash KV injection (process()) and the noise-block draft (draft()) run
// through the real graphs in src/models/dflash.cpp and the real driver shape
// used by the server and aci-chat (prompt decode + process, per-round draft,
// verify batch, sample_and_accept_n, accept, KV trim on both contexts).

#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <clocale>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

// fixture dimensions
static constexpr uint32_t N_VOCAB  = 32;
// the DSpark markov head packs [token, n_cand, ids, probs] into a state row: 2 + 2*min(64, N_VOCAB) <= N_EMBD
static constexpr uint32_t N_EMBD   = 128;
static constexpr uint32_t N_LAYER  = 2;
static constexpr uint32_t N_HEAD    = 4;
static constexpr uint32_t N_FF      = 64;
static constexpr uint32_t N_CTX     = 512;
static constexpr llama_token MASK_ID = 31; // f(MASK) = 0 == the constant DFlash1 proposal
static constexpr uint32_t BLOCK_SIZE = 8;
static constexpr int32_t  N_DRAFT   = 4;    // < block_size - 1 for every mode
static constexpr uint32_t N_GEN     = 64;

static const std::vector<llama_token> PROMPT = { 1, 2, 3, 4 };

enum class draft_mode {
    DFLASH1,
    DSPARK_ANCHOR,
    DSPARK_BONUS,
    DSPARK_MARKOV_CTX,
};

static const char * draft_mode_name(draft_mode mode) {
    switch (mode) {
        case draft_mode::DFLASH1:      return "dflash1";
        case draft_mode::DSPARK_ANCHOR: return "dspark sample_from_anchor=true";
        case draft_mode::DSPARK_BONUS:  return "dspark sample_from_anchor=false";
        case draft_mode::DSPARK_MARKOV_CTX: return "dspark markov context (inkling2)";
    }
    return "?";
}

static bool silent_progress(float, void *) {
    return true;
}

static void quiet_log(ggml_log_level level, const char * text, void * orig_pair_ptr) {
    // surface warnings and errors, drop the rest
    if (level >= GGML_LOG_LEVEL_WARN) {
        auto * orig_pair = (std::pair<ggml_log_callback, void *> *) orig_pair_ptr;
        if (orig_pair && orig_pair->first) {
            orig_pair->first(level, text, orig_pair->second);
        } else {
            fputs(text, stderr);
        }
    }
}

static void add_tensor(gguf_context * g, const char * name, std::initializer_list<int64_t> ne) {
    ggml_tensor t;
    memset(&t, 0, sizeof(t));
    t.type = GGML_TYPE_F32;
    int d = 0;
    for (int64_t n : ne) {
        t.ne[d++] = n;
    }
    ggml_set_name(&t, name);
    gguf_add_tensor(g, &t);
}

static void set_tokenizer_kv(gguf_context * g) {
    gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
    std::vector<std::string> tokens;
    std::vector<const char *> token_ptrs;
    tokens.reserve(N_VOCAB); // token_ptrs points into the strings
    for (uint32_t i = 0; i < N_VOCAB; ++i) {
        tokens.push_back("t" + std::to_string(i));
        token_ptrs.push_back(tokens.back().c_str());
    }
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", token_ptrs.data(), N_VOCAB);
    std::vector<int32_t> token_types(N_VOCAB, 1); // LLAMA_TOKEN_TYPE_NORMAL
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(), N_VOCAB);
    // no EOG: nothing in this fixture checks it, keep every id a plain token
    gguf_set_val_u32(g, "tokenizer.ggml.mask_token_id", (uint32_t) MASK_ID);
}

static gguf_context * build_target_gguf(uint32_t n_embd = N_EMBD) {
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "llama");
    set_tokenizer_kv(g);
    gguf_set_val_u32(g, "llama.context_length", N_CTX);
    gguf_set_val_u32(g, "llama.embedding_length", n_embd);
    gguf_set_val_u32(g, "llama.block_count", N_LAYER);
    gguf_set_val_u32(g, "llama.feed_forward_length", N_FF);
    gguf_set_val_u32(g, "llama.attention.head_count", N_HEAD);
    gguf_set_val_u32(g, "llama.attention.head_count_kv", N_HEAD);
    gguf_set_val_f32(g, "llama.attention.layer_norm_rms_epsilon", 1e-5f);

    add_tensor(g, "token_embd.weight", { n_embd, N_VOCAB });
    add_tensor(g, "output_norm.weight", { n_embd });
    add_tensor(g, "output.weight", { n_embd, N_VOCAB });
    for (uint32_t i = 0; i < N_LAYER; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        add_tensor(g, (b + "attn_norm.weight").c_str(), { n_embd });
        add_tensor(g, (b + "attn_q.weight").c_str(), { n_embd, n_embd });
        add_tensor(g, (b + "attn_k.weight").c_str(), { n_embd, n_embd });
        add_tensor(g, (b + "attn_v.weight").c_str(), { n_embd, n_embd });
        add_tensor(g, (b + "attn_output.weight").c_str(), { n_embd, n_embd });
        add_tensor(g, (b + "ffn_norm.weight").c_str(), { n_embd });
        add_tensor(g, (b + "ffn_gate.weight").c_str(), { n_embd, N_FF });
        add_tensor(g, (b + "ffn_down.weight").c_str(), { N_FF, n_embd });
        add_tensor(g, (b + "ffn_up.weight").c_str(), { n_embd, N_FF });
    }
    return g;
}


// fill the synthetic target: exact shift model f(t) = (t + 1) mod N_VOCAB
static void fill_target_tensor(struct ggml_tensor * tensor, void *) {
    const std::string name = tensor->name;
    const int64_t ne = ggml_nelements(tensor);
    std::vector<float> v(ne, 0.0f);

    if (name == "token_embd.weight") {
        // identity: embd(t) = one-hot(t) (row t, contiguous dim n_embd)
        const int64_t n_embd = tensor->ne[0];
        for (int64_t i = 0; i < N_VOCAB; ++i) {
            v[i * n_embd + i] = 1.0f;
        }
    } else if (name == "output.weight") {
        // logits[v] = output.weight[t, v]; row t holds f(t) = t + 1 (mod V)
        const int64_t n_embd = tensor->ne[0];
        for (int64_t t = 0; t < N_VOCAB; ++t) {
            v[((t + 1) % N_VOCAB) * n_embd + t] = 1.0f;
        }
    } else if (name == "output_norm.weight" || name.find("attn_norm") != std::string::npos ||
               name.find("ffn_norm") != std::string::npos) {
        for (int64_t i = 0; i < ne; ++i) {
            v[i] = 1.0f;
        }
    } else if (name.find("attn_output") != std::string::npos || name.find("ffn_down") != std::string::npos) {
        // zero the layer outputs: the residual stream stays exactly one-hot
    } else {
        for (int64_t i = 0; i < ne; ++i) {
            v[i] = 0.01f;
        }
    }

    ggml_backend_tensor_set(tensor, v.data(), 0, ggml_nbytes(tensor));
}

// Build the synthetic draft, write it to a real GGUF file and load it through
// llama_model_load_from_file.  A file (not llama_model_init_from_user) is
// required: the DSpark markov/conf head detection in
// llama_model_dflash::load_arch_tensors probes the loader's weights map
// (llama_model_loader::get_tensor_meta), which is only populated from a file,
// so a user-init draft silently loads without its DSpark heads.
static std::string tensor_data_for(const std::string & name, int64_t ne) {
    std::vector<float> v(ne, 0.0f);

    if (name == "fc.weight") {
        for (int64_t i = 0; i < N_EMBD; ++i) {
            v[i * N_EMBD + i] = 1.0f;
        }
    } else if (name == "markov_w1.weight") {
        // w1[:, prev] = one-hot(prev)
        for (int64_t i = 0; i < N_VOCAB; ++i) {
            v[i * N_VOCAB + i] = 1.0f;
        }
    } else if (name == "markov_w2.weight") {
        // bias[v] = w2[prev, v] = 100 * delta(v, prev + 1): a shift transition table
        for (int64_t r = 0; r < N_VOCAB; ++r) {
            v[((r + 1) % N_VOCAB) * N_VOCAB + r] = 100.0f;
        }
    } else if (name == "joint_proj.weight") {
        // rnn head input [state; w1_prev; hidden; f_rnn] (R = N_VOCAB), output [gate | cand | out]:
        // out = 10 * w1_prev, so tanh(out) ~= one-hot(prev) and the w2 shift table chains prev -> prev + 1
        const int64_t n_joint = 2 * N_VOCAB + 2 * N_EMBD;
        for (int64_t k = 0; k < N_VOCAB; ++k) {
            v[(2 * N_VOCAB + k) * n_joint + (N_VOCAB + k)] = 10.0f;
        }
    } else if (name == "joint_proj.bias" || name == "markov_w2.bias") {
        // zero
    } else if (name.find("ctx_mix") != std::string::npos || name.find("ctx_norm") != std::string::npos ||
               name == "token_embd_norm.weight") {
        for (int64_t i = 0; i < ne; ++i) {
            v[i] = 1.0f;
        }
    } else if (name == "conf_proj.weight" || name == "conf_proj.bias") {
        // sigmoid(large positive) ~= 1: never below p_min, but the head runs
        for (int64_t i = 0; i < ne; ++i) {
            v[i] = name == "conf_proj.bias" ? 10.0f : 1.0f;
        }
    } else if (name == "enc.output_norm.weight" || name == "output_norm.weight" ||
               name.find("attn_norm") != std::string::npos || name.find("ffn_norm") != std::string::npos ||
               name.find("attn_q_norm") != std::string::npos || name.find("attn_k_norm") != std::string::npos) {
        for (int64_t i = 0; i < ne; ++i) {
            v[i] = 1.0f;
        }
    } else if (name.find("attn_output") != std::string::npos || name.find("ffn_down") != std::string::npos) {
        // zero the layer outputs: the draft hidden is exactly embd(input token)
    } else {
        for (int64_t i = 0; i < ne; ++i) {
            v[i] = 0.01f;
        }
    }

    return std::string(reinterpret_cast<const char *>( v.data() ), ne * sizeof(float));
}

struct temp_file {
    std::string path;

    temp_file() {
        path = (std::filesystem::temp_directory_path() /
                ("test-dflash-e2e-" + std::to_string(std::random_device{}()) + ".gguf")).string();
    }
    ~temp_file() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

static llama_model * load_draft_model(draft_mode mode, temp_file & file) {
    const bool is_dspark  = mode != draft_mode::DFLASH1;
    const bool markov_ctx = mode == draft_mode::DSPARK_MARKOV_CTX;

    // build through a ggml context holding real tensors (mirrors
    // test-server-task.cpp's temporary_gguf_file, plus data)
    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", "dflash");
    set_tokenizer_kv(gguf);
    gguf_set_val_u32(gguf, "dflash.context_length", N_CTX);
    gguf_set_val_u32(gguf, "dflash.embedding_length", N_EMBD);
    gguf_set_val_u32(gguf, "dflash.block_count", N_LAYER);
    gguf_set_val_u32(gguf, "dflash.feed_forward_length", N_FF);
    gguf_set_val_u32(gguf, "dflash.attention.head_count", N_HEAD);
    gguf_set_val_u32(gguf, "dflash.attention.head_count_kv", N_HEAD);
    gguf_set_val_f32(gguf, "dflash.attention.layer_norm_rms_epsilon", 1e-5f);
    const int32_t target_layers[1] = { 0 };
    gguf_set_arr_data(gguf, "dflash.target_layers", GGUF_TYPE_INT32, target_layers, 1);
    gguf_set_val_u32(gguf, "dflash.block_size", BLOCK_SIZE);
    if (markov_ctx) {
        gguf_set_val_bool(gguf, "dflash.sample_from_anchor", false);
        gguf_set_val_bool(gguf, "dflash.has_confidence_head", false);
        gguf_set_val_bool(gguf, "dflash.has_markov_context", true);
        gguf_set_val_u32(gguf, "dflash.attention.sliding_window", 4);
        const bool swa_pattern[N_LAYER] = { true, false };
        gguf_set_arr_data(gguf, "dflash.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa_pattern, N_LAYER);
    } else if (is_dspark) {
        gguf_set_val_str(gguf, "dflash.sample_from_anchor",
                mode == draft_mode::DSPARK_ANCHOR ? "true" : "false");
    }

    // tensors, sized exactly like the arch creates them
    struct tensor_def {
        std::string name;
        int64_t ne[4];
    };
    std::vector<tensor_def> defs = {
        { "output_norm.weight",            { N_EMBD, 1, 1, 1 } },
    };
    if (!markov_ctx) {
        defs.push_back({ "fc.weight",              { N_EMBD, N_EMBD, 1, 1 } });
        defs.push_back({ "enc.output_norm.weight", { N_EMBD, 1, 1, 1 } });
    }
    for (uint32_t i = 0; i < N_LAYER; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        defs.push_back({ b + "attn_norm.weight",   { N_EMBD, 1, 1, 1 } });
        defs.push_back({ b + "attn_q.weight",       { N_EMBD, N_EMBD, 1, 1 } });
        defs.push_back({ b + "attn_k.weight",      { N_EMBD, N_EMBD, 1, 1 } });
        defs.push_back({ b + "attn_v.weight",      { N_EMBD, N_EMBD, 1, 1 } });
        defs.push_back({ b + "attn_output.weight", { N_EMBD, N_EMBD, 1, 1 } });
        defs.push_back({ b + "attn_q_norm.weight", { N_EMBD / N_HEAD, 1, 1, 1 } });
        defs.push_back({ b + "attn_k_norm.weight", { N_EMBD / N_HEAD, 1, 1, 1 } });
        defs.push_back({ b + "ffn_norm.weight",    { N_EMBD, 1, 1, 1 } });
        defs.push_back({ b + "ffn_gate.weight",    { N_EMBD, N_FF, 1, 1 } });
        defs.push_back({ b + "ffn_down.weight",    { N_FF, N_EMBD, 1, 1 } });
        defs.push_back({ b + "ffn_up.weight",      { N_EMBD, N_FF, 1, 1 } });
        if (markov_ctx) {
            defs.push_back({ b + "ctx_mix.weight",         { 1, 1, 1, 1 } });
            defs.push_back({ b + "ctx_norm.weight",        { N_EMBD, 1, 1, 1 } });
            defs.push_back({ b + "attn_k_ctx.weight",      { N_EMBD, N_EMBD, 1, 1 } });
            defs.push_back({ b + "attn_v_ctx.weight",      { N_EMBD, N_EMBD, 1, 1 } });
            defs.push_back({ b + "attn_k_ctx_norm.weight", { N_EMBD / N_HEAD, 1, 1, 1 } });
        }
    }
    if (markov_ctx) {
        defs.push_back({ "markov_w1.weight",       { N_VOCAB, N_VOCAB, 1, 1 } });
        defs.push_back({ "markov_w2.weight",       { N_VOCAB, N_VOCAB, 1, 1 } });
        defs.push_back({ "markov_w2.bias",         { N_VOCAB, 1, 1, 1 } });
        defs.push_back({ "joint_proj.weight",      { 2 * N_VOCAB + 2 * N_EMBD, 3 * N_VOCAB, 1, 1 } });
        defs.push_back({ "joint_proj.bias",        { 3 * N_VOCAB, 1, 1, 1 } });
        defs.push_back({ "markov_ctx_mix.weight",  { 1, 1, 1, 1 } });
        defs.push_back({ "markov_ctx_norm.weight", { N_EMBD, 1, 1, 1 } });
        defs.push_back({ "mask_embd.weight",       { N_EMBD, BLOCK_SIZE - 1, 1, 1 } });
        defs.push_back({ "token_embd_norm.weight", { N_EMBD, 1, 1, 1 } });
    } else if (is_dspark) {
        defs.push_back({ "markov_w1.weight",  { N_VOCAB, N_VOCAB, 1, 1 } });
        defs.push_back({ "markov_w2.weight",  { N_VOCAB, N_VOCAB, 1, 1 } });
        defs.push_back({ "conf_proj.weight",  { N_EMBD + N_VOCAB, 1, 1, 1 } });
        defs.push_back({ "conf_proj.bias",    { 1, 1, 1, 1 } });
    }

    // the tensors' data lives in the ggml context until the file is written
    ggml_context * tensor_ctx = nullptr;
    {
        size_t ctx_size = defs.size() * ggml_tensor_overhead();
        for (const auto & d : defs) {
            ctx_size += N_VOCAB; // upper bound per-tensor name storage
            int64_t ne = 1;
            for (int i = 0; i < 4; ++i) {
                ne *= std::max<int64_t>(1, d.ne[i]);
            }
            ctx_size += ne * sizeof(float);
        }
        ggml_init_params ip = {};
        ip.mem_size = ctx_size + 64 * (1 << 10);
        tensor_ctx = ggml_init(ip);
    }

    for (const auto & d : defs) {
        ggml_tensor * t = ggml_new_tensor(tensor_ctx, GGML_TYPE_F32, 4, d.ne);
        ggml_set_name(t, d.name.c_str());
        const std::string data = tensor_data_for(d.name, ggml_nelements(t));
        memcpy(t->data, data.data(), data.size());
        gguf_add_tensor(gguf, t);
    }

    gguf_write_to_file(gguf, file.path.c_str(), /*only_meta=*/ false);

    ggml_free(tensor_ctx);
    gguf_free(gguf);

    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    llama_model * model = llama_model_load_from_file(file.path.c_str(), mparams);
    return model;
}

static llama_model * load_model(gguf_context * g, llama_model_set_tensor_data_t fill) {
    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    size_t seed = 1234; // unused by the deterministic fills
    return llama_model_init_from_user(g, fill, &seed, mparams);
}

static llama_context * make_target_ctx(llama_model * model) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = N_CTX;
    cparams.n_batch = 128;
    cparams.n_ubatch = 128;
    cparams.n_seq_max = 1;
    cparams.n_outputs_max = 32;
    cparams.n_threads = 4;
    cparams.n_threads_batch = 4;
    return llama_init_from_model(model, cparams);
}

static llama_context * make_draft_ctx(llama_model * model, llama_context * ctx_tgt, bool backend_sampling = false) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = N_CTX;
    cparams.n_batch = 128;
    cparams.n_ubatch = 128;
    cparams.n_seq_max = 1;
    cparams.n_outputs_max = 32; // the whole noise block decodes as outputs
    if (backend_sampling) {
        // one backend sampler chain per block position, as common_speculative sizes the draft context
        cparams.n_outputs_max_per_seq = N_DRAFT + 1;
    }
    cparams.n_threads = 4;
    cparams.n_threads_batch = 4;
    cparams.ctx_other = ctx_tgt; // share the target's token_embd / output
    return llama_init_from_model(model, cparams);
}

static llama_token argmax_logits(llama_context * ctx, int32_t idx) {
    const float * logits = llama_get_logits_ith(ctx, idx);
    if (logits == nullptr) {
        return -1;
    }
    return (llama_token) std::distance(logits, std::max_element(logits, logits + N_VOCAB));
}

// plain one-token-at-a-time greedy decoding of the target (the reference)
static std::vector<llama_token> plain_greedy(llama_model * model_tgt) {
    llama_context * ctx = make_target_ctx(model_tgt);
    if (ctx == nullptr) {
        return {};
    }

    std::vector<llama_token> out;

    {
        common_batch batch(ctx);
        for (size_t i = 0; i < PROMPT.size(); ++i) {
            batch.add(PROMPT[i], (llama_pos) i, 0, i + 1 == PROMPT.size());
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            llama_free(ctx);
            return {};
        }
    }

    llama_token t = argmax_logits(ctx, (int32_t) PROMPT.size() - 1);
    while ((int32_t) out.size() < (int32_t) N_GEN && t >= 0) {
        out.push_back(t);
        common_batch one = common_batch_get_one(ctx, &t, 1);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, one.get()) != 0) {
            llama_free(ctx);
            return {};
        }
        t = argmax_logits(ctx, 0);
    }

    llama_free(ctx);
    return out;
}

struct run_result {
    std::vector<llama_token> tokens;
    int64_t n_drafted = 0; // total draft tokens produced
    int64_t n_accepted = 0; // total draft tokens accepted
    int64_t rounds = 0;
};

// the full speculative loop: draft -> verify -> accept, through common_speculative_*
static bool run_speculative(
        llama_model * model_tgt,
        llama_model * model_dft,
        common_speculative_type type,
        bool backend_sampling,
        float p_min,
        float temp,
        uint32_t seed,
        run_result & result) {
    llama_context * ctx_tgt = make_target_ctx(model_tgt);
    llama_context * ctx_dft = ctx_tgt ? make_draft_ctx(model_dft, ctx_tgt, backend_sampling) : nullptr;
    if (ctx_tgt == nullptr || ctx_dft == nullptr) {
        fprintf(stderr, "failed to create contexts\n");
        llama_free(ctx_dft); // the draft is a child of the target
        llama_free(ctx_tgt);
        return false;
    }

    common_params_speculative spec_params;
    spec_params.types = { type };
    spec_params.draft.n_max = N_DRAFT;
    spec_params.draft.n_min = 0;
    spec_params.draft.p_min = p_min;
    spec_params.draft.backend_sampling = backend_sampling;
    spec_params.draft.ctx_tgt = ctx_tgt;
    spec_params.draft.ctx_dft = ctx_dft;

    common_speculative * spec = common_speculative_init(spec_params, 1);
    if (spec == nullptr) {
        fprintf(stderr, "common_speculative_init failed\n");
        llama_free(ctx_dft); // the draft is a child of the target
        llama_free(ctx_tgt);
        return false;
    }

    common_params_sampling sparams;
    sparams.seed = seed;
    sparams.temp = temp;
    sparams.top_k = temp > 0.0f ? 10 : 1;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
    sparams.penalty_last_n = 0;
    sparams.no_perf = false;
    common_sampler_ptr smpl(common_sampler_init(model_tgt, sparams));

    // prompt prefill: full prompt on the target, KV injected into the draft
    {
        common_batch batch(ctx_tgt);
        for (size_t i = 0; i < PROMPT.size(); ++i) {
            batch.add(PROMPT[i], (llama_pos) i, 0, i + 1 == PROMPT.size());
        }
        const int rc = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        const bool proc_ok = rc == 0 && common_speculative_process(spec, batch);
        if (!proc_ok) {
            fprintf(stderr, "prompt prefill failed (decode rc=%d)\n", rc);
            common_speculative_free(spec);
            llama_free(ctx_dft); // the draft is a child of the target
            llama_free(ctx_tgt);
            return false;
        }
    }

    common_speculative_begin(spec, 0, PROMPT);

    // first generated token comes from the prompt logits
    llama_tokens committed = PROMPT;
    llama_token id_last = common_sampler_sample(smpl.get(), ctx_tgt, (int32_t) PROMPT.size() - 1);
    common_sampler_accept(smpl.get(), id_last, true);
    result.tokens.push_back(id_last);
    int32_t n_past = (int32_t) PROMPT.size();

    while (result.tokens.size() < N_GEN) {
        llama_tokens draft;
        common_speculative_get_draft_params(spec, 0) = {
            /* .drafting = */ true,
            /* .n_max    = */ (int32_t) N_DRAFT,
            /* .pos0     = */ n_past,
            /* .id_last  = */ id_last,
            /* .prompt   = */ &committed,
            /* .result   = */ &draft,
        };

        common_speculative_draft(spec);
        result.n_drafted += (int64_t) draft.size();
        result.rounds++;

        // roll the draft KV back past the noise block, like the server does
        // (the noise positions are re-injected from the verify batch)
        if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, n_past, -1)) {
            fprintf(stderr, "draft KV rollback failed at n_past=%d\n", n_past);
            common_speculative_free(spec);
            llama_free(ctx_dft); // the draft is a child of the target
            llama_free(ctx_tgt);
            return false;
        }

        // verify: decode [id_last, draft...] on the target, inject into the draft
        common_batch batch(ctx_tgt);
        batch.add(id_last, n_past, 0, true);
        for (size_t i = 0; i < draft.size(); ++i) {
            batch.add(draft[i], n_past + 1 + (llama_pos) i, 0, true);
        }
        const int rc = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        const bool proc_ok = rc == 0 && common_speculative_process(spec, batch);
        if (!proc_ok) {
            fprintf(stderr, "verify decode failed (rc=%d, draft=%zu)\n", rc, draft.size());
            common_speculative_free(spec);
            llama_free(ctx_dft); // the draft is a child of the target
            llama_free(ctx_tgt);
            return false;
        }

        // accept against the target sampler (greedy or sampled)
        llama_tokens ids = common_sampler_sample_and_accept_n(smpl.get(), ctx_tgt, draft);
        if (ids.empty()) {
            fprintf(stderr, "speculative sampling produced no tokens\n");
            common_speculative_free(spec);
            llama_free(ctx_dft); // the draft is a child of the target
            llama_free(ctx_tgt);
            return false;
        }

        if (!draft.empty()) {
            common_speculative_accept(spec, 0, (uint16_t) (ids.size() - 1));
        }

        result.n_accepted += (int64_t) ids.size() - 1;
        for (llama_token id : ids) {
            result.tokens.push_back(id);
        }
        committed.insert(committed.end(), ids.begin(), ids.end());

        id_last = ids.back();
        n_past += (int32_t) ids.size();

        // drop the rejected tail (and the noise block) from both caches
        if (!llama_memory_seq_rm(llama_get_memory(ctx_tgt), 0, n_past, -1) ||
            !llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, n_past, -1)) {
            fprintf(stderr, "KV trim failed at n_past=%d\n", n_past);
            common_speculative_free(spec);
            llama_free(ctx_dft); // the draft is a child of the target
            llama_free(ctx_tgt);
            return false;
        }
    }

    result.tokens.resize(N_GEN);

    common_speculative_free(spec);
    llama_free(ctx_dft); // the draft is a child of the target
    llama_free(ctx_tgt);
    return true;
}

int main() {
    std::setlocale(LC_NUMERIC, "C");
    common_init();
    ggml_backend_load_all();

    // keep the fixture quiet, surface the results
    std::pair<ggml_log_callback, void *> orig_pair;
    llama_log_get(&orig_pair.first, &orig_pair.second);
    llama_log_set(quiet_log, &orig_pair);

    bool all_ok = true;

    gguf_context * gguf_tgt = build_target_gguf();
    llama_model * model_tgt = load_model(gguf_tgt, fill_target_tensor);
    if (model_tgt == nullptr) {
        fprintf(stderr, "failed to load synthetic target\n");
        return 1;
    }

    gguf_context * gguf_tgt_wide  = build_target_gguf(2 * N_EMBD);
    llama_model  * model_tgt_wide = load_model(gguf_tgt_wide, fill_target_tensor);
    if (model_tgt_wide == nullptr) {
        fprintf(stderr, "failed to load synthetic wide target\n");
        return 1;
    }

    const std::vector<llama_token> plain = plain_greedy(model_tgt);
    if (plain.size() != N_GEN) {
        fprintf(stderr, "plain greedy decoding failed (%zu tokens)\n", plain.size());
        return 1;
    }
    printf("plain greedy reference: %u tokens, first=%d last=%d\n",
            N_GEN, plain.front(), plain.back());

    const struct {
        draft_mode mode;
        common_speculative_type type;
        float p_min;
    } configs[] = {
        { draft_mode::DFLASH1,      COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, 0.0f },
        { draft_mode::DSPARK_ANCHOR, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK, 0.5f },
        { draft_mode::DSPARK_BONUS,  COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK, 0.5f },
        { draft_mode::DSPARK_MARKOV_CTX, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK, 0.0f },
    };

    for (const auto & cfg : configs) {
        temp_file draft_file;
        llama_model * model_dft = load_draft_model(cfg.mode, draft_file);
        if (model_dft == nullptr) {
            fprintf(stderr, "failed to load synthetic %s draft\n", draft_mode_name(cfg.mode));
            return 1;
        }

        // the draft shares the target's embeddings: a matching target is accepted, a wider one is refused
        {
            llama_context * ctx_tgt = make_target_ctx(model_tgt);
            llama_context * ctx_dft = ctx_tgt ? make_draft_ctx(model_dft, ctx_tgt) : nullptr;
            const bool ok_match = ctx_dft != nullptr;
            llama_free(ctx_dft);
            llama_free(ctx_tgt);

            ctx_tgt = make_target_ctx(model_tgt_wide);
            ctx_dft = ctx_tgt ? make_draft_ctx(model_dft, ctx_tgt) : nullptr;
            const bool ok_refuse = ctx_tgt != nullptr && ctx_dft == nullptr;
            llama_free(ctx_dft);
            llama_free(ctx_tgt);

            printf("%-34s | shared embeddings: matching target %s, n_embd=%u target %s | %s\n",
                    draft_mode_name(cfg.mode), ok_match ? "accepted" : "REFUSED", 2 * N_EMBD,
                    ok_refuse ? "refused" : "NOT refused",
                    ok_match && ok_refuse ? "\033[1;32mOK\033[0m" : "\033[1;31mFAIL\033[0m");
            all_ok = all_ok && ok_match && ok_refuse;
        }

        for (bool backend_sampling : { false, true }) {
            run_result r;
            if (!run_speculative(model_tgt, model_dft, cfg.type, backend_sampling, cfg.p_min,
                        /*temp=*/ 0.0f, /*seed=*/ 1234, r)) {
                printf("%-34s | backend_sampling=%d | \033[1;31mFAIL\033[0m (run error)\n",
                        draft_mode_name(cfg.mode), (int) backend_sampling);
                all_ok = false;
                continue;
            }

            bool identical = r.tokens == plain;
            bool drafted = r.n_drafted > 0;
            // the markov context chain reproduces the shift exactly: nearly every drafted token is accepted
            bool accepted = cfg.mode == draft_mode::DSPARK_MARKOV_CTX ? r.n_accepted * 10 >= r.n_drafted * 9 && drafted
                                                                       : r.n_accepted > 0;
            if (!identical) {
                printf("%-34s | backend_sampling=%d | \033[1;31mFAIL\033[0m greedy output differs:\n",
                        draft_mode_name(cfg.mode), (int) backend_sampling);
                printf("  plain:");
                for (llama_token t : plain) {
                    printf(" %d", t);
                }
                printf("\n  spec :");
                for (llama_token t : r.tokens) {
                    printf(" %d", t);
                }
                printf("\n");
            }
            if (!drafted || !accepted) {
                printf("%-34s | backend_sampling=%d | \033[1;31mFAIL\033[0m drafted=%" PRId64 " accepted=%" PRId64 "\n",
                        draft_mode_name(cfg.mode), (int) backend_sampling, r.n_drafted, r.n_accepted);
            }

            const double mean_accepted = r.rounds > 0 ? (double) r.n_accepted / (double) r.rounds : 0.0;
            printf("%-34s | backend_sampling=%d | %s greedy identical=%s drafted=%" PRId64
                   " accepted=%" PRId64 " rounds=%" PRId64 " mean_accepted=%.3f\n",
                    draft_mode_name(cfg.mode), (int) backend_sampling,
                    (identical && drafted && accepted) ? "\033[1;32mOK\033[0m" : "\033[1;31mFAIL\033[0m",
                    identical ? "yes" : "NO", r.n_drafted, r.n_accepted, r.rounds, mean_accepted);
            all_ok = all_ok && identical && drafted && accepted;
        }

        // T > 0: the loop must run to completion with valid token ids
        {
            run_result r;
            if (!run_speculative(model_tgt, model_dft, cfg.type, /*backend_sampling=*/ true, cfg.p_min,
                        /*temp=*/ 0.8f, /*seed=*/ 1234, r) || r.tokens.size() != N_GEN) {
                printf("%-34s | temp=0.8                | \033[1;31mFAIL\033[0m (run error)\n",
                        draft_mode_name(cfg.mode));
                all_ok = false;
            } else {
                bool valid = true;
                for (llama_token t : r.tokens) {
                    if (t < 0 || t >= (llama_token) N_VOCAB) {
                        valid = false;
                        break;
                    }
                }
                printf("%-34s | temp=0.8                | %s completed=%zu valid_ids=%s drafted=%" PRId64
                       " accepted=%" PRId64 "\n",
                        draft_mode_name(cfg.mode),
                        valid ? "\033[1;32mOK\033[0m" : "\033[1;31mFAIL\033[0m",
                        r.tokens.size(), valid ? "yes" : "NO", r.n_drafted, r.n_accepted);
                all_ok = all_ok && valid;
            }
        }

        llama_model_free(model_dft);
    }

    llama_model_free(model_tgt);
    gguf_free(gguf_tgt);
    llama_model_free(model_tgt_wide);
    gguf_free(gguf_tgt_wide);

    llama_log_set(orig_pair.first, orig_pair.second);

    printf("\n%s\n", all_ok ? "\033[1;32mALL OK\033[0m" : "\033[1;31mFAILURES\033[0m");
    return all_ok ? 0 : 1;
}
