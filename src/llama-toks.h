#pragma once

#include "llama.h"
#include "llama-vocab.h"

#include <memory>
#include <string>
#include <vector>

struct gguf_context;

// A vocab served by the vendored toks library (vendor/toks): exact hf tokenizers ids, rebuilt from the GGUF's
// tokenizer metadata plus a per-family template. Only the families listed in llama-toks.cpp are built.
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
