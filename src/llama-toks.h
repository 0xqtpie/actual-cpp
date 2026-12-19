#pragma once

#include "llama.h"
#include "llama-vocab.h"

#include <memory>
#include <string>
#include <vector>

struct gguf_context;

// A vocab served by the vendored toks library (vendor/toks): exact hf tokenizers ids. Two routes build one:
//   embedded  the GGUF carries its model's own tokenizer.json (tokenizer.huggingface.json), loaded as is after it is
//             proven to describe the GGUF's vocab (llama_toks_init_embedded); no per-model code
//   rebuilt   a tokenizer.json rebuilt from the GGUF's tokenizer metadata plus a per-family template, only for the
//             families and vocab fingerprints listed in llama-toks.cpp (llama_toks_init)
struct llama_toks;

struct llama_toks_deleter {
    void operator()(llama_toks * t) const;
};

using llama_toks_ptr = std::unique_ptr<llama_toks, llama_toks_deleter>;

// nullptr when toks cannot serve this vocab; why names the reason
llama_toks_ptr llama_toks_init(
        const std::string                          & tokenizer_pre,
        const std::vector<llama_vocab::token_data> & id_to_token,
        const gguf_context                         * gguf,
        const std::string                          & merges_key,
        std::string                                & why);

// the GGUF keys of the embedded route
struct llama_toks_embedded_keys {
    std::string json;           // tokenizer.huggingface.json: the bytes of the model's tokenizer.json
    std::string token_type;     // tokenizer.ggml.token_type: the token types as the file has them
    std::string canary_texts;   // tokenizer.huggingface.canary.texts: probe texts recorded by the converter
    std::string canary_ids;     // tokenizer.huggingface.canary.ids: hf tokenizers' ids for them (llama-toks.cpp has the layout)
    std::string canary_source;  // tokenizer.huggingface.canary.source: what computed them, e.g. "tokenizers 0.23.2"
};

// true when ACI_TOKS=0 keeps every vocab on the native tokenizer
bool llama_toks_disabled();

// The embedded route. nullptr, with the reason in why, unless all of these hold:
//   - every GGUF token is the embedded tokenizer's token of the same id (converter rewrites aside, see llama-toks.cpp),
//     every embedded id exists in the GGUF, and every token the GGUF file types as control / user-defined / unknown is
//     an added token
//   - toks loads the file (it refuses what it cannot reproduce) and reports the same added tokens
//   - when the GGUF records hf ids for probe texts: they cover required_probes and toks reproduces every one
// Added tokens' special flags are taken from the GGUF token types (user-defined: not special; control, unknown, unused:
// special), so parse_special == false means what it means natively. When the GGUF records no hf ids the caller must
// run its own canary before serving (llama_toks_canary_recorded is false).
llama_toks_ptr llama_toks_init_embedded(
        enum llama_vocab_type                        type,
        const std::vector<llama_vocab::token_data> & id_to_token,
        const gguf_context                         * gguf,
        const llama_toks_embedded_keys             & keys,
        const std::vector<std::string>             & required_probes,
        std::string                                & why);

// true when the embedded route's canary already passed against the hf ids the GGUF records
bool llama_toks_canary_recorded(const llama_toks & t);

// what computed the recorded hf ids (tokenizer.huggingface.canary.source), empty if the GGUF does not say
std::string llama_toks_canary_source(const llama_toks & t);

// appends the ids of text without BOS/EOS; parse_special == false recognizes only user-defined added tokens
// returns false and leaves out unchanged on any toks error
bool llama_toks_encode(const llama_toks & t, const std::string & text, bool parse_special, std::vector<llama_token> & out);

// false where native and hf tokenize special-token text differently (with parse_special == false): the canary skips it
bool llama_toks_canary_special_text(const llama_toks & t);

// true when this vocab's canary uses hf golden ids instead of the native tokenizer (native is known wrong for it)
bool llama_toks_has_golden(const llama_toks & t);

// the hf ids for one canary probe; false if the vocab has none for this text and mode
bool llama_toks_golden_probe(const llama_toks & t, const std::string & text, bool parse_special, std::vector<llama_token> & out);

std::string llama_toks_describe(const llama_toks & t);
