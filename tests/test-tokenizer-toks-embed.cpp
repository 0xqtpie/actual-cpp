// Builds a vocab-only GGUF that embeds a tokenizer.json, for the embedded-route tests
// (tests/toks-fixtures/embedded/README.md): the base vocab's metadata plus tokenizer.huggingface.json and, from a
// second GGUF, the canary keys the converter records.
//
// usage: test-tokenizer-toks-embed <base vocab gguf> <tokenizer.json> <canary gguf | -> <out gguf> [edit ...]
//
// edits, applied to the base vocab in order (they make the GGUF a variant or a negative control):
//   retype:<id>:<type>   set a token's type (tokenizer.ggml.token_type)
//   rename:<id>:<text>   set a token's text (tokenizer.ggml.tokens)
//   no-space-prefix      set tokenizer.ggml.add_space_prefix to false
//   tab-token=<json>     spell the tokenizer.json's "<0x09>" vocabulary entry as the JSON string body <json> (\t: the tab
//                        itself, as Gemma's file has it)
//   canary-flip          change one recorded hf id
//   unspecial:<id>:      in the embedded tokenizer.json, write the added token's special flag as false
//
// usage: test-tokenizer-toks-embed --types <gguf>
//
// prints, one per line, the token types llama.cpp ends up with after loading the vocab (it retypes some tokens, for
// example an end-of-turn token that is not CONTROL in the file), as tokenizer.ggml.token_type numbers. The challenge
// generator sets the reference tokenizer's special flags from them.

#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static const char * k_tokens = "tokenizer.ggml.tokens";
static const char * k_types  = "tokenizer.ggml.token_type";
static const char * k_json   = "tokenizer.huggingface.json";
static const char * k_ids    = "tokenizer.huggingface.canary.ids";

static gguf_context * open_gguf(const char * path) {
    gguf_init_params params = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    gguf_context * ctx = gguf_init_from_file(path, params);
    if (!ctx) {
        fprintf(stderr, "cannot read %s\n", path);
        exit(1);
    }
    return ctx;
}

static size_t skip_ws(const std::string & s, size_t i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) {
        i++;
    }
    return i;
}

// the position after `"key" :` at or after from, or npos
static size_t find_member(const std::string & s, const char * key, size_t from) {
    const std::string quoted = std::string("\"") + key + "\"";
    for (size_t at = s.find(quoted, from); at != std::string::npos; at = s.find(quoted, at + 1)) {
        const size_t colon = skip_ws(s, at + quoted.size());
        if (colon < s.size() && s[colon] == ':') {
            return skip_ws(s, colon + 1);
        }
    }
    return std::string::npos;
}

// rewrites `"special": true` of the added token with this id
static bool unspecial(std::string & json, size_t id) {
    const std::string want = std::to_string(id);
    for (size_t at = find_member(json, "id", find_member(json, "added_tokens", 0)); at != std::string::npos;
         at = find_member(json, "id", at)) {
        const size_t end = at + want.size();
        if (json.compare(at, want.size(), want) == 0 && end < json.size() && (json[end] < '0' || json[end] > '9')) {
            const size_t flag = find_member(json, "special", end);
            if (flag == std::string::npos || json.compare(flag, 4, "true") != 0) {
                return false;
            }
            json.replace(flag, 4, "false");
            return true;
        }
    }
    return false;
}

static int print_types(const char * path) {
    llama_log_set([](enum ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(path, mparams);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", path);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
        const auto attr = llama_vocab_get_attr(vocab, id);
        printf("%d\n", (attr & LLAMA_TOKEN_ATTR_UNKNOWN) ? 2 : (attr & LLAMA_TOKEN_ATTR_UNUSED) ? 5 :
                       (attr & LLAMA_TOKEN_ATTR_CONTROL) ? 3 : (attr & LLAMA_TOKEN_ATTR_USER_DEFINED) ? 4 :
                       (attr & LLAMA_TOKEN_ATTR_BYTE) ? 6 : (attr & LLAMA_TOKEN_ATTR_NORMAL) ? 1 : 0);
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

int main(int argc, char ** argv) {
    if (argc == 3 && strcmp(argv[1], "--types") == 0) {
        return print_types(argv[2]);
    }
    if (argc < 5) {
        fprintf(stderr, "usage: %s <base vocab gguf> <tokenizer.json> <canary gguf | -> <out gguf> [edit ...]\n", argv[0]);
        return 2;
    }

    gguf_context * base = open_gguf(argv[1]);
    gguf_context * out  = gguf_init_empty();
    gguf_set_kv(out, base);

    std::ifstream f(argv[2], std::ios::binary);
    if (!f) {
        fprintf(stderr, "cannot read %s\n", argv[2]);
        return 1;
    }
    std::string json((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    if (strcmp(argv[3], "-") != 0) {
        gguf_context * canary = open_gguf(argv[3]);
        gguf_set_kv(out, canary);
        gguf_free(canary);
    }

    const int64_t tokens_id = gguf_find_key(out, k_tokens);
    const int64_t types_id  = gguf_find_key(out, k_types);
    if (tokens_id < 0 || types_id < 0) {
        fprintf(stderr, "%s has no vocab\n", argv[1]);
        return 1;
    }
    const size_t n = gguf_get_arr_n(out, tokens_id);
    std::vector<std::string> tokens(n);
    for (size_t i = 0; i < n; ++i) {
        tokens[i] = gguf_get_arr_str(out, tokens_id, i);
    }
    const int32_t * types_data = static_cast<const int32_t *>(gguf_get_arr_data(out, types_id));
    std::vector<int32_t> types(types_data, types_data + gguf_get_arr_n(out, types_id));
    bool vocab_edited = false;

    for (int i = 5; i < argc; ++i) {
        const std::string edit = argv[i];
        if (edit == "canary-flip") {
            const int64_t ids_id = gguf_find_key(out, k_ids);
            if (ids_id < 0 || gguf_get_arr_n(out, ids_id) < 2) {
                fprintf(stderr, "no recorded canary to flip\n");
                return 1;
            }
            const int32_t * data = static_cast<const int32_t *>(gguf_get_arr_data(out, ids_id));
            std::vector<int32_t> ids(data, data + gguf_get_arr_n(out, ids_id));
            ids[1] ^= 1;  // the first id of the first probe
            gguf_set_arr_data(out, k_ids, GGUF_TYPE_INT32, ids.data(), ids.size());
            continue;
        }
        if (edit.rfind("tab-token=", 0) == 0) {
            const std::string from = "\"<0x09>\":";
            const size_t at = json.find(from);
            if (at == std::string::npos) {
                fprintf(stderr, "no \"<0x09>\" vocabulary entry in %s\n", argv[2]);
                return 1;
            }
            json.replace(at, from.size(), "\"" + edit.substr(10) + "\":");
            continue;
        }
        if (edit == "no-space-prefix") {
            gguf_set_val_bool(out, "tokenizer.ggml.add_space_prefix", false);
            continue;
        }
        const size_t a = edit.find(':');
        const size_t b = edit.find(':', a + 1);
        if (a == std::string::npos || b == std::string::npos) {
            fprintf(stderr, "unknown edit '%s'\n", edit.c_str());
            return 2;
        }
        const std::string op  = edit.substr(0, a);
        const size_t      id  = strtoull(edit.substr(a + 1, b - a - 1).c_str(), nullptr, 10);
        const std::string arg = edit.substr(b + 1);
        if (op == "unspecial") {
            if (!unspecial(json, id)) {
                fprintf(stderr, "no special added token %zu in %s\n", id, argv[2]);
                return 1;
            }
            continue;
        }
        if (id >= n || (op != "retype" && op != "rename")) {
            fprintf(stderr, "bad edit '%s'\n", edit.c_str());
            return 2;
        }
        if (op == "retype") {
            types[id] = atoi(arg.c_str());
        } else {
            tokens[id] = arg;
        }
        vocab_edited = true;
    }

    gguf_set_val_str(out, k_json, json.c_str());

    if (vocab_edited) {
        std::vector<const char *> ptrs(n);
        for (size_t i = 0; i < n; ++i) {
            ptrs[i] = tokens[i].c_str();
        }
        gguf_set_arr_str(out, k_tokens, ptrs.data(), n);
        gguf_set_arr_data(out, k_types, GGUF_TYPE_INT32, types.data(), types.size());
    }

    if (!gguf_write_to_file(out, argv[4], /*only_meta =*/ true)) {
        fprintf(stderr, "cannot write %s\n", argv[4]);
        return 1;
    }
    gguf_free(out);
    gguf_free(base);
    return 0;
}
