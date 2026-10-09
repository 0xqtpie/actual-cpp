// DFlash d2t load-time refusal: a malformed reduced-vocab
// drafter (wrong d2t type or wrong d2t length) must be refused by name at model load,
// not GGML_ABORT at the first graph build. A well-formed d2t must pass the check and
// fail later on unrelated grounds (this minimal fixture ships no per-layer tensors).
#include "gguf.h"
#include "llama.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

static int n_fail = 0;

// minimal dflash GGUF: hparams + encoder tensors + a reduced-vocab output head + d2t.
// no per-layer tensors, so a fully well-formed file still fails load at
// "blk.0.attn_norm.weight not found" - which is the control's proof that the d2t
// check itself passed.
static std::string write_dflash_gguf(const std::string & suffix, ggml_type d2t_type, int64_t d2t_len) {
    static int seq = 0;

    const int64_t n_embd        = 4;
    const int64_t n_vocab        = 8;  // dummy tokens via no_vocab + vocab_size
    const int64_t n_target_layer = 2;
    const int64_t n_embd_inp     = n_target_layer * n_embd;
    const int64_t n_vocab_draft  = 4;  // reduced draft vocab

    auto path = (std::filesystem::temp_directory_path() /
        ("test-dflash-d2t-" + std::to_string(seq++) + suffix + ".gguf")).string();

    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", "dflash");
    gguf_set_val_u32(gguf, "general.file_type", (uint32_t) LLAMA_FTYPE_ALL_F32);
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "no_vocab");
    gguf_set_val_u32(gguf, "dflash.vocab_size", n_vocab);
    gguf_set_val_u32(gguf, "dflash.embedding_length", n_embd);
    gguf_set_val_u32(gguf, "dflash.block_count", 1);
    gguf_set_val_u32(gguf, "dflash.context_length", 64);
    const int32_t target_layers[] = { 1, 3 };
    gguf_set_arr_data(gguf, "dflash.target_layers", GGUF_TYPE_INT32, target_layers, 2);
    gguf_set_val_u32(gguf, "dflash.attention.head_count", 1);
    gguf_set_val_u32(gguf, "dflash.feed_forward_length", 8);
    gguf_set_val_f32(gguf, "dflash.attention.layer_norm_rms_epsilon", 1e-5f);

    ggml_context * ctx = nullptr;
    {
        ggml_init_params ip = {};
        ip.mem_size = 16 * 1024 * 1024;
        ctx = ggml_init(ip);

        auto add = [&](const char * name, ggml_type type, std::initializer_list<int64_t> ne) {
            ggml_tensor * t = ggml_new_tensor(ctx, type, (int) ne.size(), ne.begin());
            ggml_set_name(t, name);
            gguf_add_tensor(gguf, t);
            return t;
        };

        add("fc.weight",          GGML_TYPE_F32, { n_embd_inp, n_embd });
        add("enc.output_norm.weight", GGML_TYPE_F32, { n_embd });
        add("output_norm.weight", GGML_TYPE_F32, { n_embd });
        add("output.weight",      GGML_TYPE_F32, { n_embd, n_vocab_draft });
        add("d2t",                d2t_type,      { d2t_len });
    }

    gguf_write_to_file(gguf, path.c_str(), false);

    ggml_free(ctx);
    gguf_free(gguf);
    return path;
}

// loads the model and returns the whole captured llama log from the failed load
// (the named refusal is logged by the loader; some paths also log at non-ERROR levels)
static std::string load_error(const std::string & path) {
    std::string captured;

    // capture the llama log to read the named error from the failed load
    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        if (level >= GGML_LOG_LEVEL_WARN) {
            *static_cast<std::string *>(user_data) += text;
        }
    }, &captured);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    llama_model * model = llama_model_load_from_file(path.c_str(), mparams);
    if (model != nullptr) {
        llama_model_free(model);
    }

    llama_log_set(nullptr, nullptr);

    return captured;
}

static void check(const char * what, bool ok) {
    printf("dflash d2t load: %-52s| %s\n", what, ok ? "\033[1;32mOK\033[0m" : "\033[1;31mFAIL\033[0m");
    if (!ok) {
        n_fail++;
    }
}

int main(void) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    const std::string path_wrong_type   = write_dflash_gguf("wrong-type",   GGML_TYPE_I32, 4);
    const std::string path_wrong_length = write_dflash_gguf("wrong-length", GGML_TYPE_I64, 3);
    const std::string path_control       = write_dflash_gguf("control",      GGML_TYPE_I64, 4);

    {
        const std::string err = load_error(path_wrong_type);
        if (err.find("d2t type is i32 but must be I64") == std::string::npos) {
            printf("captured log (wrong type):\n%s\n", err.c_str());
        }
        check("wrong-type d2t is refused at load",
                err.find("d2t type is i32 but must be I64 (draft-to-target token-id map)") != std::string::npos);
    }
    {
        const std::string err = load_error(path_wrong_length);
        if (err.find("d2t length 3 does not match the draft logits width 4") == std::string::npos) {
            printf("captured log (wrong length):\n%s\n", err.c_str());
        }
        check("wrong-length d2t is refused at load",
                err.find("d2t length 3 does not match the draft logits width 4") != std::string::npos);
    }
    {
        // control: a well-formed d2t passes the d2t check; the minimal fixture then
        // fails on the first missing per-layer tensor instead - proving the refusal
        // above is specific to the d2t validation and not to the fixture shape
        const std::string err = load_error(path_control);
        check("well-formed d2t passes the d2t check (fixture fails later, by name)",
                err.find("d2t") == std::string::npos &&
                err.find("attn_norm") != std::string::npos);
    }

    std::filesystem::remove(path_wrong_type);
    std::filesystem::remove(path_wrong_length);
    std::filesystem::remove(path_control);

    if (n_fail > 0) {
        fprintf(stderr, "dflash d2t load test: %d failure(s)\n", n_fail);
        return 1;
    }
    printf("dflash d2t load test: all checks passed\n");
    return 0;
}
