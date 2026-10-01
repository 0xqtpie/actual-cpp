/**
 * ACI Chat FFI — session-based inference with KV cache reuse.
 *
 * One session per conversation. JSON in, JSON out.
 */

#include "aci-chat.h"
#include "build-info.h"
#include "chat.h"
#include "common.h"
#include "json-schema-to-grammar.h"
#include "log.h"
#include "oaicompat.h"
#include "sampling.h"
#include "speculative.h"
#include "llama.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <ctime>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <memory>
#include <new>
#include <random>
#include <set>
#include <unordered_map>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

/* ---------- helpers ---------- */

static char * heap_strdup(const std::string & s) {
    char * buf = (char *)malloc(s.size() + 1);
    if (buf) {
        memcpy(buf, s.data(), s.size());
        buf[s.size()] = '\0';
    }
    return buf;
}

static constexpr int32_t ACI_MTP_MAX_DRAFT_TOKENS = 16;

static std::mutex g_aci_context_mutexes_mu;
static std::unordered_map<llama_context *, std::weak_ptr<std::mutex>> g_aci_context_mutexes;

static std::shared_ptr<std::mutex> aci_context_mutex(llama_context * ctx) {
    std::lock_guard<std::mutex> guard(g_aci_context_mutexes_mu);
    auto & weak = g_aci_context_mutexes[ctx];
    auto shared = weak.lock();
    if (!shared) {
        shared = std::make_shared<std::mutex>();
        weak = shared;
    }
    return shared;
}

static std::string aci_random_suffix(size_t len = 24) {
    static constexpr char alphabet[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    static thread_local std::mt19937_64 rng(std::random_device{}());
    std::uniform_int_distribution<size_t> dist(0, sizeof(alphabet) - 2);

    std::string out;
    out.reserve(len);
    for (size_t i = 0; i < len; ++i) {
        out.push_back(alphabet[dist(rng)]);
    }
    return out;
}

static bool str_has_suffix(const std::string & value, const char * suffix) {
    const size_t suffix_len = strlen(suffix);
    return value.size() >= suffix_len &&
           value.compare(value.size() - suffix_len, suffix_len, suffix) == 0;
}

static std::string model_meta_key_by_index(const llama_model * model, int32_t index) {
    size_t buf_size = 256;
    std::vector<char> buf(buf_size);

    int32_t len = llama_model_meta_key_by_index(model, index, buf.data(), buf_size);
    if (len < 0) {
        return {};
    }

    if ((size_t) len >= buf_size) {
        buf_size = (size_t) len + 1;
        buf.assign(buf_size, '\0');
        len = llama_model_meta_key_by_index(model, index, buf.data(), buf_size);
        if (len < 0) {
            return {};
        }
    }

    return std::string(buf.data(), (size_t) len);
}

static std::string model_meta_value_by_index(const llama_model * model, int32_t index) {
    size_t buf_size = 256;
    std::vector<char> buf(buf_size);

    int32_t len = llama_model_meta_val_str_by_index(model, index, buf.data(), buf_size);
    if (len < 0) {
        return {};
    }

    if ((size_t) len >= buf_size) {
        buf_size = (size_t) len + 1;
        buf.assign(buf_size, '\0');
        len = llama_model_meta_val_str_by_index(model, index, buf.data(), buf_size);
        if (len < 0) {
            return {};
        }
    }

    return std::string(buf.data(), (size_t) len);
}

static bool model_supports_mtp(const llama_model * model) {
    const int32_t count = llama_model_meta_count(model);
    for (int32_t i = 0; i < count; ++i) {
        const std::string key = model_meta_key_by_index(model, i);
        if (!str_has_suffix(key, ".nextn_predict_layers")) {
            continue;
        }

        const std::string value = model_meta_value_by_index(model, i);
        if (value.empty()) {
            return true;
        }

        char * end = nullptr;
        const long layers = strtol(value.c_str(), &end, 10);
        return end != value.c_str() ? layers > 0 : true;
    }

    return false;
}

void aci_str_free(const char * str) {
    free(const_cast<char *>(str));
}

/* ---------- internal: chat templates (used by session only) ---------- */

struct aci_chat_templates_internal {
    std::shared_ptr<common_chat_templates> ptr;
};

static aci_chat_templates_internal * chat_templates_init(const llama_model * model) {
    try {
        auto ct = common_chat_templates_init(model, "", "", "");
        if (!ct) return nullptr;
        auto * tmpls = new (std::nothrow) aci_chat_templates_internal;
        if (!tmpls) return nullptr;
        tmpls->ptr = std::move(ct);
        return tmpls;
    } catch (...) {
        return nullptr;
    }
}

static common_oaicompat_usage aci_usage(int n_prompt_tokens, int n_decoded, int n_prompt_tokens_cache) {
    return common_oaicompat_usage {
        n_prompt_tokens,
        n_decoded,
        n_prompt_tokens_cache,
    };
}

static json aci_string_bytes(const std::string & text) {
    json bytes = json::array();
    for (unsigned char byte : text) {
        bytes.push_back(byte);
    }
    return bytes;
}

static json aci_build_oaicompat_chat_response(
        const json & body,
        const common_chat_msg & msg,
        const std::string & finish_reason,
        const json & logprobs_json,
        int n_prompt_tokens,
        int n_decoded,
        int n_prompt_tokens_cache) {
    common_oaicompat_chat_completion_params params;
    params.id                 = body.value("__aci_response_id", std::string("chatcmpl_") + aci_random_suffix());
    params.model              = body.value("model", std::string("unknown"));
    params.system_fingerprint = std::string(llama_build_info());
    params.finish_reason      = finish_reason;
    params.logprobs           = logprobs_json;
    params.usage              = aci_usage(n_prompt_tokens, n_decoded, n_prompt_tokens_cache);
    return common_oaicompat_build_chat_completion(params, msg);
}

static json aci_build_oaicompat_responses_response(
        const json & body,
        const common_chat_msg & msg,
        int n_prompt_tokens,
        int n_decoded,
        int n_prompt_tokens_cache,
        bool limit_stop = false) {
    common_oaicompat_responses_params params;
    params.id         = body.value("__aci_response_id", std::string("resp_") + aci_random_suffix());
    params.model      = body.value("model", std::string("unknown"));
    params.usage      = aci_usage(n_prompt_tokens, n_decoded, n_prompt_tokens_cache);
    params.limit_stop = limit_stop;
    return common_oaicompat_build_responses_response(params, msg, []() {
        return aci_random_suffix();
    });
}

struct aci_oaicompat_stream_state {
    common_oaicompat_chat_stream_state chat;
    common_oaicompat_response_stream_state response;
    bool include_usage = false;
    bool chat_started = false;
};

static bool aci_stream_options_include_usage(const json & body) {
    if (!body.contains("stream_options") || !body.at("stream_options").is_object()) {
        return false;
    }
    const json & options = body.at("stream_options");
    return options.contains("include_usage")
        && options.at("include_usage").is_boolean()
        && options.at("include_usage").get<bool>();
}

static aci_oaicompat_stream_state aci_make_stream_state(const json & body, bool tool_calls_enabled) {
    aci_oaicompat_stream_state state;
    const std::string model   = body.value("model", std::string("unknown"));
    const std::time_t created = std::time(nullptr);

    state.chat.id                 = body.value("__aci_chat_completion_id", std::string("chatcmpl-") + aci_random_suffix());
    state.chat.model              = model;
    state.chat.system_fingerprint = std::string(llama_build_info());
    state.chat.created            = created;

    state.response.model              = model;
    state.response.response_id        = body.value("__aci_response_id", std::string("resp_") + aci_random_suffix());
    state.response.reasoning_id       = body.value("__aci_response_reasoning_id", std::string("rs_") + aci_random_suffix());
    state.response.message_id         = body.value("__aci_response_message_id", std::string("msg_") + aci_random_suffix());
    state.response.created            = created;
    state.response.tool_calls_enabled = tool_calls_enabled;

    state.include_usage = aci_stream_options_include_usage(body);
    return state;
}

static bool aci_emit_json_event(
        aci_stream_callback callback,
        void * user_data,
        const json & value) {
    const std::string payload = value.dump();
    return callback(ACI_DELTA_JSON_EVENT, payload.c_str(), -1, nullptr, user_data);
}

/* ---------- session ---------- */

struct aci_session {
    llama_context *              ctx;    // NOT owned
    llama_model *                model;  // NOT owned
    llama_context *              ctx_mtp; // OWNED when the model exposes an MTP head
    common_speculative *         spec;   // OWNED
    aci_chat_templates_internal * tmpls; // OWNED
    std::shared_ptr<std::mutex>  ctx_mutex;
    std::vector<llama_token>     cached_tokens;
    llama_seq_id                 seq_id;
    int32_t                      mtp_draft_tokens;
};

static void aci_session_init_mtp(aci_session * session) {
    if (!session || !model_supports_mtp(session->model)) {
        return;
    }

    const uint32_t target_rs_seq = llama_n_rs_seq(session->ctx);
    const int32_t n_draft = target_rs_seq > 0
        ? std::min<int32_t>(ACI_MTP_MAX_DRAFT_TOKENS, (int32_t) target_rs_seq)
        : ACI_MTP_MAX_DRAFT_TOKENS;
    if (n_draft <= 0) {
        LOG_WRN("%s: target context has no MTP draft capacity; continuing without MTP\n", __func__);
        return;
    }

    auto cparams = llama_context_default_params();
    cparams.n_ctx           = llama_n_ctx(session->ctx);
    cparams.n_batch         = llama_n_batch(session->ctx);
    cparams.n_ubatch        = llama_n_ubatch(session->ctx);
    cparams.n_seq_max       = llama_n_seq_max(session->ctx);
    // The draft phase decodes id_last at n_past and then removes that transient
    // position plus the drafted tokens before target verification.
    cparams.n_rs_seq        = target_rs_seq > 0 ? (uint32_t) n_draft + 1 : 0;
    cparams.n_threads       = llama_n_threads(session->ctx);
    cparams.n_threads_batch = llama_n_threads_batch(session->ctx);
    cparams.ctx_type        = LLAMA_CONTEXT_TYPE_MTP;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    cparams.kv_unified      = true;
    cparams.swa_full        = false;

    llama_context * ctx_mtp = llama_init_from_model(session->model, cparams);
    if (!ctx_mtp) {
        LOG_WRN("%s: failed to create MTP draft context; continuing without MTP\n", __func__);
        return;
    }

    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    params.draft.n_max   = n_draft;
    params.draft.n_min   = 0;
    params.draft.ctx_tgt = session->ctx;
    params.draft.ctx_dft = ctx_mtp;

    common_speculative * spec = nullptr;
    try {
        spec = common_speculative_init(params, llama_n_seq_max(session->ctx));
    } catch (const std::exception & e) {
        LOG_WRN("%s: failed to initialize MTP speculator: %s\n", __func__, e.what());
        llama_free(ctx_mtp);
        return;
    }

    if (!spec) {
        LOG_WRN("%s: failed to initialize MTP speculator; continuing without MTP\n", __func__);
        llama_free(ctx_mtp);
        return;
    }

    session->ctx_mtp = ctx_mtp;
    session->spec    = spec;
    session->mtp_draft_tokens = n_draft;
    LOG_INF("%s: enabled automatic MTP speculative decoding (draft tokens: %d, target n_rs_seq: %u, draft n_rs_seq: %u)\n",
            __func__, n_draft, target_rs_seq, cparams.n_rs_seq);
}

aci_session * aci_session_init(llama_model * model, llama_context * ctx, int32_t seq_id) {
    try {
        if (!model || !ctx) return nullptr;

        auto * tmpls = chat_templates_init(model);
        if (!tmpls) return nullptr;

        auto * session = new (std::nothrow) aci_session;
        if (!session) { delete tmpls; return nullptr; }

        session->ctx    = ctx;
        session->model  = model;
        session->ctx_mtp = nullptr;
        session->spec    = nullptr;
        session->tmpls  = tmpls;
        session->ctx_mutex = aci_context_mutex(ctx);
        session->seq_id = seq_id;
        session->mtp_draft_tokens = 0;

        aci_session_init_mtp(session);

        return session;
    } catch (...) {
        return nullptr;
    }
}

void aci_session_clear(aci_session * session) {
    if (!session) return;
    std::lock_guard<std::mutex> lock(*session->ctx_mutex);
    auto * mem = llama_get_memory(session->ctx);
    if (mem) llama_memory_seq_rm(mem, session->seq_id, -1, -1);
    if (session->ctx_mtp) {
        auto * mem_mtp = llama_get_memory(session->ctx_mtp);
        if (mem_mtp) llama_memory_seq_rm(mem_mtp, session->seq_id, -1, -1);
    }
    session->cached_tokens.clear();
}

void aci_session_free(aci_session * session) {
    if (!session) return;
    if (session->spec) common_speculative_free(session->spec);
    if (session->ctx_mtp) llama_free(session->ctx_mtp);
    delete session->tmpls;
    delete session;
}

const char * aci_session_chat(
        aci_session * session,
        const char * request_json,
        aci_stream_callback callback,
        void * user_data) {
    return aci_session_chat_with_abort(session, request_json, callback, user_data, nullptr, nullptr);
}

const char * aci_session_chat_with_abort(
        aci_session * session,
        const char * request_json,
        aci_stream_callback callback,
        void * stream_user_data,
        aci_abort_callback abort_callback,
        void * abort_user_data) {
    try {
        if (!session || !session->ctx || !session->model || !session->tmpls || !request_json) {
            return nullptr;
        }

        llama_context * ctx   = session->ctx;
        llama_model *   model = session->model;
        const llama_vocab * vocab = llama_model_get_vocab(model);

        /* ---- 1. Parse request ---- */
        json body = json::parse(request_json);
        const std::string response_format = body.value("__aci_response_format", std::string("chat"));
        json chat_body = response_format == "responses" && body.contains("input")
            ? common_oaicompat_responses_to_chat_completions(body)
            : body;

        int max_tokens          = -1; // no limit — generate until EOS or context full
        float temperature       = 0.7f;
        float top_p             = 0.95f;
        uint32_t seed           = LLAMA_DEFAULT_SEED;

        if (chat_body.contains("max_tokens") && chat_body.at("max_tokens").is_number_integer()) {
            max_tokens = chat_body.at("max_tokens").get<int>();
        } else if (chat_body.contains("max_output_tokens") && chat_body.at("max_output_tokens").is_number_integer()) {
            max_tokens = chat_body.at("max_output_tokens").get<int>();
        }
        if (chat_body.contains("temperature") && chat_body.at("temperature").is_number()) {
            temperature = chat_body.at("temperature").get<float>();
        }
        if (chat_body.contains("top_p") && chat_body.at("top_p").is_number()) {
            top_p = chat_body.at("top_p").get<float>();
        }
        if (chat_body.contains("seed") && chat_body.at("seed").is_number_integer()) {
            seed = chat_body.at("seed").get<uint32_t>();
        }

        bool logprobs       = false;
        int  top_logprobs   = 0;

        if (chat_body.contains("logprobs") && chat_body.at("logprobs").is_boolean()) {
            logprobs = chat_body.at("logprobs").get<bool>();
        }
        if (chat_body.contains("top_logprobs") && chat_body.at("top_logprobs").is_number_integer()) {
            top_logprobs = std::min(chat_body.at("top_logprobs").get<int>(), 20);
            if (top_logprobs > 0) logprobs = true;
        }

        std::string user_grammar;
        if (chat_body.contains("grammar") && chat_body.at("grammar").is_string()) {
            user_grammar = chat_body.at("grammar").get<std::string>();
        }

        std::vector<std::string> stop_sequences;
        if (chat_body.contains("stop")) {
            if (chat_body.at("stop").is_string()) {
                stop_sequences.push_back(chat_body.at("stop").get<std::string>());
            } else if (chat_body.at("stop").is_array()) {
                for (const auto & s : chat_body.at("stop")) {
                    if (s.is_string()) stop_sequences.push_back(s.get<std::string>());
                }
            }
        }

        /* ---- 2. Build template inputs ---- */
        common_chat_templates_inputs inputs;
        inputs.use_jinja = true;
        inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        inputs.enable_thinking  = common_chat_templates_support_enable_thinking(session->tmpls->ptr.get());
        if (chat_body.contains("enable_thinking") && chat_body.at("enable_thinking").is_boolean()) {
            inputs.enable_thinking = chat_body.at("enable_thinking").get<bool>();
        }

        const auto request_kwargs = chat_body.contains("chat_template_kwargs") &&
                                            chat_body.at("chat_template_kwargs").is_object()
                                        ? chat_body.at("chat_template_kwargs")
                                        : json::object();
        for (const auto & item : request_kwargs.items()) {
            inputs.chat_template_kwargs[item.key()] = item.value().dump();
        }
        common_chat_templates_normalize_reasoning_effort(
            session->tmpls->ptr.get(), chat_body, inputs.chat_template_kwargs);

        const auto enable_thinking_it = inputs.chat_template_kwargs.find("enable_thinking");
        if (enable_thinking_it != inputs.chat_template_kwargs.end()) {
            const auto enable_thinking = json::parse(
                enable_thinking_it->second, nullptr, /* allow_exceptions = */ false);
            if (enable_thinking.is_boolean()) {
                inputs.enable_thinking = enable_thinking.get<bool>();
            } else if (enable_thinking.is_string()) {
                throw std::invalid_argument("invalid type for \"enable_thinking\" (expected boolean, got string)");
            }
        }

        if (chat_body.contains("messages")) {
            inputs.messages = common_chat_msgs_parse_oaicompat(chat_body.at("messages"));
        }
        if (chat_body.contains("tools") && !chat_body.at("tools").is_null() && chat_body.at("tools").is_array()) {
            inputs.tools = common_chat_tools_parse_oaicompat(chat_body.at("tools"));
        }
        if (chat_body.contains("tool_choice") && chat_body.at("tool_choice").is_string()) {
            inputs.tool_choice = common_chat_tool_choice_parse_oaicompat(
                chat_body.at("tool_choice").get<std::string>());
        }
        if (chat_body.contains("parallel_tool_calls")) {
            inputs.parallel_tool_calls = chat_body.at("parallel_tool_calls").get<bool>();
        }
        // Pass json_schema through template inputs so the template system can
        // handle grammar + reasoning correctly (same as llama.cpp server).
        if (chat_body.contains("json_schema") && chat_body.at("json_schema").is_object()) {
            inputs.json_schema = chat_body.at("json_schema").dump();
        }

        /* ---- 3. Apply template ---- */
        auto chat_params = common_chat_templates_apply(session->tmpls->ptr.get(), inputs);

        for (const auto & stop : chat_params.additional_stops) {
            stop_sequences.push_back(stop);
        }
        bool has_tools = !inputs.tools.empty() && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
        const bool raw_oaicompat_stream = callback && (response_format == "chat" || response_format == "responses");
        aci_oaicompat_stream_state stream_state = aci_make_stream_state(chat_body, has_tools);
        bool cancelled = false;
        std::string finish_reason = "stop";

        auto should_cancel = [&]() -> bool {
            if (cancelled) {
                return true;
            }
            if (abort_callback && abort_callback(abort_user_data)) {
                cancelled = true;
                finish_reason = "cancelled";
                return true;
            }
            if (callback && !callback(ACI_DELTA_KEEPALIVE, "", -1, nullptr, stream_user_data)) {
                cancelled = true;
                finish_reason = "cancelled";
                return true;
            }
            return false;
        };

        /* ---- 4. Tokenize ---- */
        std::vector<llama_token> new_tokens;
        {
            std::lock_guard<std::mutex> lock(*session->ctx_mutex);
            new_tokens = common_tokenize(ctx, chat_params.prompt, true, true);
        }
        const int n_new = (int)new_tokens.size();

        // Per-session context limit: cap at the model's training context, not the
        // KV pool size (which may be much larger for multi-session capacity).
        const int n_ctx_train = (int)llama_model_n_ctx_train(session->model);
        int n_ctx_pool = 0;
        {
            std::lock_guard<std::mutex> lock(*session->ctx_mutex);
            n_ctx_pool = (int)llama_n_ctx(ctx);
        }
        const int n_ctx = std::min(n_ctx_train, n_ctx_pool);

        // -1 = no limit (generate until EOS or context full), matching llama.cpp
        if (max_tokens < 0 || n_new + max_tokens > n_ctx) {
            max_tokens = n_ctx - n_new;
        }
        if (max_tokens <= 0) {
            json err; err["error"] = "Prompt too long for context window";
            return heap_strdup(err.dump());
        }

        int n_batch = 0;
        {
            std::lock_guard<std::mutex> lock(*session->ctx_mutex);
            n_batch = (int)llama_n_batch(ctx);
        }
        const llama_seq_id sid = session->seq_id;
        bool use_mtp = session->spec && session->ctx_mtp && n_new > 1 && max_tokens > 1 && !logprobs;
        int n_prompt_tokens_cache = 0;

        /* ---- 5. Sampler ---- */
        common_params_sampling sampling;
        sampling.temp  = temperature;
        sampling.top_p = top_p;
        sampling.seed  = seed;

        if (!chat_params.grammar.empty()) {
            sampling.grammar = {COMMON_GRAMMAR_TYPE_TOOL_CALLS, chat_params.grammar};
        } else if (!user_grammar.empty()) {
            sampling.grammar = {COMMON_GRAMMAR_TYPE_USER, user_grammar};
        }
        sampling.grammar_lazy = chat_params.grammar_lazy;

        for (const auto & trigger : chat_params.grammar_triggers) {
            if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
                auto ids = common_tokenize(vocab, trigger.value, false, true);
                if (ids.size() == 1) {
                    common_grammar_trigger t;
                    t.type = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                    t.value = trigger.value;
                    t.token = ids[0];
                    sampling.grammar_triggers.push_back(std::move(t));
                } else {
                    sampling.grammar_triggers.push_back(trigger);
                }
            } else {
                sampling.grammar_triggers.push_back(trigger);
            }
        }

        for (const auto & tok_str : chat_params.preserved_tokens) {
            auto ids = common_tokenize(vocab, tok_str, false, true);
            if (ids.size() == 1) sampling.preserved_tokens.insert(ids[0]);
        }

        sampling.generation_prompt = chat_params.generation_prompt;

        common_sampler * smpl = common_sampler_init(model, sampling);
        if (!smpl) {
            json err; err["error"] = "Failed to initialize sampler";
            return heap_strdup(err.dump());
        }

        llama_token sampled_next = LLAMA_TOKEN_NULL;
        bool has_sampled_next = false;

        auto decode_prompt_normal = [&]() -> const char * {
            /* ---- 6. KV cache reuse ---- */
            size_t n_common = 0;
            {
                size_t n_min = std::min(session->cached_tokens.size(), new_tokens.size());
                while (n_common < n_min && session->cached_tokens[n_common] == new_tokens[n_common]) {
                    n_common++;
                }
            }

            if (n_common < session->cached_tokens.size()) {
                // Try partial truncation. For hybrid/recurrent models (e.g. qwen3.5),
                // partial seq_rm can fail because recurrent state can't be partially
                // erased. Fall back to a full clear, matching the llama.cpp server.
                bool partial_trim_ok = false;
                {
                    std::lock_guard<std::mutex> lock(*session->ctx_mutex);
                    partial_trim_ok = llama_memory_seq_rm(llama_get_memory(ctx), session->seq_id, (llama_pos)n_common, -1);
                    if (!partial_trim_ok) {
                        llama_memory_seq_rm(llama_get_memory(ctx), session->seq_id, -1, -1);
                    }
                }
                if (!partial_trim_ok) {
                    n_common = 0;
                }
                session->cached_tokens.resize(n_common);
            }

            /* ---- 6. Decode new tokens ---- */
            n_prompt_tokens_cache = (int)n_common;
            int n_to_decode = n_new - (int)n_common;

            // A full KV hit still needs fresh logits for this sequence. The
            // llama_context logits buffer is shared across sessions, so another
            // concurrent session may have overwritten it since this slot's last
            // turn. Recompute the final prompt token under the context lock.
            if (n_to_decode == 0 && n_new > 0) {
                n_common = (size_t)n_new - 1;
                bool partial_trim_ok = false;
                {
                    std::lock_guard<std::mutex> lock(*session->ctx_mutex);
                    partial_trim_ok = llama_memory_seq_rm(llama_get_memory(ctx), session->seq_id, (llama_pos)n_common, -1);
                    if (!partial_trim_ok) {
                        llama_memory_seq_rm(llama_get_memory(ctx), session->seq_id, -1, -1);
                    }
                }
                if (!partial_trim_ok) {
                    n_common = 0;
                }
                session->cached_tokens.resize(n_common);
                n_prompt_tokens_cache = (int)n_common;
                n_to_decode = n_new - (int)n_common;
            }

            if (n_to_decode > 0) {
                llama_batch batch = llama_batch_init(n_batch, 0, 1);
                for (int i = 0; i < n_to_decode; i += n_batch) {
                    if (should_cancel()) {
                        llama_batch_free(batch);
                        return nullptr;
                    }
                    int n_tokens = std::min(n_batch, n_to_decode - i);
                    batch.n_tokens = 0;
                    for (int j = 0; j < n_tokens; j++) {
                        int idx = batch.n_tokens;
                        batch.token   [idx] = new_tokens[n_common + i + j];
                        batch.pos     [idx] = (llama_pos)(n_common + i + j);
                        batch.n_seq_id[idx] = 1;
                        batch.seq_id  [idx][0] = sid;
                        batch.logits  [idx] = (j == n_tokens - 1);
                        batch.n_tokens++;
                    }
                    int rc = 0;
                    const bool final_prompt_batch = i + n_tokens >= n_to_decode;
                    {
                        std::lock_guard<std::mutex> lock(*session->ctx_mutex);
                        rc = llama_decode(ctx, batch);
                        if (rc == 0 && final_prompt_batch) {
                            sampled_next = common_sampler_sample(smpl, ctx, -1);
                            common_sampler_accept(smpl, sampled_next, true);
                            has_sampled_next = true;
                        }
                    }
                    if (rc != 0) {
                        if (rc == 2 && should_cancel()) {
                            llama_batch_free(batch);
                            return nullptr;
                        }
                        llama_batch_free(batch);
                        json err; err["error"] = "llama_decode failed (rc=" + std::to_string(rc) + ")";
                        return heap_strdup(err.dump());
                    }
                    if (should_cancel()) {
                        llama_batch_free(batch);
                        return nullptr;
                    }
                }
                llama_batch_free(batch);
            } else {
                if (should_cancel()) {
                    return nullptr;
                }
                std::lock_guard<std::mutex> lock(*session->ctx_mutex);
                sampled_next = common_sampler_sample(smpl, ctx, -1);
                common_sampler_accept(smpl, sampled_next, true);
                has_sampled_next = true;
            }

            session->cached_tokens = new_tokens;
            return nullptr;
        };

        auto decode_prompt_mtp = [&]() -> const char * {
            {
                std::lock_guard<std::mutex> lock(*session->ctx_mutex);
                auto * mem = llama_get_memory(ctx);
                if (mem) llama_memory_seq_rm(mem, sid, -1, -1);
                auto * mem_mtp = llama_get_memory(session->ctx_mtp);
                if (mem_mtp) llama_memory_seq_rm(mem_mtp, sid, -1, -1);
            }

            n_prompt_tokens_cache = 0;
            session->cached_tokens.assign(new_tokens.begin(), new_tokens.end() - 1);
            const int n_to_decode = (int)session->cached_tokens.size();

            if (n_to_decode > 0) {
                llama_batch batch = llama_batch_init(n_batch, 0, 1);
                for (int i = 0; i < n_to_decode; i += n_batch) {
                    if (should_cancel()) {
                        llama_batch_free(batch);
                        return nullptr;
                    }
                    int n_tokens = std::min(n_batch, n_to_decode - i);
                    batch.n_tokens = 0;
                    for (int j = 0; j < n_tokens; j++) {
                        int idx = batch.n_tokens;
                        batch.token   [idx] = session->cached_tokens[i + j];
                        batch.pos     [idx] = (llama_pos)(i + j);
                        batch.n_seq_id[idx] = 1;
                        batch.seq_id  [idx][0] = sid;
                        batch.logits  [idx] = true;
                        batch.n_tokens++;
                    }
                    int rc = 0;
                    bool spec_ok = true;
                    {
                        std::lock_guard<std::mutex> lock(*session->ctx_mutex);
                        rc = llama_decode(ctx, batch);
                        if (rc == 0) {
                            spec_ok = common_speculative_process(session->spec, batch);
                        }
                    }
                    if (rc != 0) {
                        if (rc == 2 && should_cancel()) {
                            llama_batch_free(batch);
                            return nullptr;
                        }
                        llama_batch_free(batch);
                        json err; err["error"] = "llama_decode failed (rc=" + std::to_string(rc) + ")";
                        return heap_strdup(err.dump());
                    }
                    if (should_cancel()) {
                        llama_batch_free(batch);
                        return nullptr;
                    }
                    if (!spec_ok) {
                        llama_batch_free(batch);
                        json err; err["error"] = "MTP speculative prompt processing failed";
                        return heap_strdup(err.dump());
                    }
                    if (should_cancel()) {
                        llama_batch_free(batch);
                        return nullptr;
                    }
                }
                llama_batch_free(batch);
            }

            if (should_cancel()) {
                return nullptr;
            }
            {
                std::lock_guard<std::mutex> lock(*session->ctx_mutex);
                common_speculative_begin(session->spec, sid, session->cached_tokens);
            }
            return nullptr;
        };

        const char * decode_error = use_mtp ? decode_prompt_mtp() : decode_prompt_normal();
        if (decode_error && use_mtp) {
            LOG_WRN("%s: %s; falling back to non-MTP decoding\n", __func__, decode_error);
            aci_str_free(decode_error);
            aci_session_clear(session);
            use_mtp = false;
            decode_error = decode_prompt_normal();
        }
        if (decode_error) {
            common_sampler_free(smpl);
            return decode_error;
        }

        if (use_mtp) {
            LOG_DBG("%s: using automatic MTP speculative decoding for request\n", __func__);
        }

        /* ---- 8. Set up parser for incremental streaming ---- */
        common_chat_parser_params parser_params;
        parser_params.format           = chat_params.format;
        parser_params.generation_prompt = chat_params.generation_prompt;
        parser_params.reasoning_format = inputs.reasoning_format;
        parser_params.parse_tool_calls = has_tools;
        if (!chat_params.parser.empty()) {
            parser_params.parser.load(chat_params.parser);
        }

        common_chat_msg prev_msg; // empty initial state for diff computation
        std::vector<std::string> generated_tool_call_ids;

        /* ---- 9. Generate ---- */
        struct token_logprob {
            llama_token tok;
            std::string text;
            float logprob;
            std::vector<std::tuple<llama_token, std::string, float>> top;
        };

        std::string generated_text;
        std::vector<token_logprob> token_logprobs;
        int n_generated = 0;
        bool hit_stop   = false;

        auto chat_logprobs_for_delta = [](const token_logprob & tlp, const json & delta) -> json {
            if (!delta.contains("content") || !delta.at("content").is_string()) {
                return nullptr;
            }

            const std::string content_delta = delta.at("content").get<std::string>();
            if (content_delta.empty()) {
                return nullptr;
            }

            json top_arr = json::array();
            for (const auto & [tid, ttext, tlp_val] : tlp.top) {
                top_arr.push_back({
                    {"token",   ttext},
                    {"bytes",   aci_string_bytes(ttext)},
                    {"logprob", tlp_val},
                });
            }

            return json {
                {"content", json::array({ json {
                    {"token",        content_delta},
                    {"bytes",        aci_string_bytes(content_delta)},
                    {"logprob",      tlp.logprob},
                    {"top_logprobs", top_arr},
                }})},
            };
        };

        auto emit_token = [&](llama_token new_token, bool update_cache) -> bool {
            if (llama_vocab_is_eog(vocab, new_token)) return false;
            std::string piece;
            {
                std::lock_guard<std::mutex> lock(*session->ctx_mutex);
                piece = common_token_to_piece(ctx, new_token, true);
            }
            generated_text += piece;
            n_generated++;

            // Collect logprobs if requested
            if (logprobs) {
                token_logprob tlp;
                tlp.tok  = new_token;
                tlp.text = piece;

                {
                    std::lock_guard<std::mutex> lock(*session->ctx_mutex);
                    const auto * cur_p = common_sampler_get_candidates(smpl, true);
                    // Find sampled token's probability
                    tlp.logprob = -100.0f;
                    for (size_t j = 0; j < cur_p->size; j++) {
                        if (cur_p->data[j].id == new_token) {
                            tlp.logprob = cur_p->data[j].p > 0 ? logf(cur_p->data[j].p) : -100.0f;
                            break;
                        }
                    }

                    // Top N candidates
                    int n_top = std::min((int)cur_p->size, std::max(1, top_logprobs));
                    for (int j = 0; j < n_top; j++) {
                        float lp = cur_p->data[j].p > 0 ? logf(cur_p->data[j].p) : -100.0f;
                        tlp.top.emplace_back(
                            cur_p->data[j].id,
                            common_token_to_piece(ctx, cur_p->data[j].id, true),
                            lp
                        );
                    }
                }

                token_logprobs.push_back(std::move(tlp));
            }

            if (update_cache) {
                session->cached_tokens.push_back(new_token);
            }

            // Check stop sequences BEFORE streaming so streaming and non-streaming
            // clients see the same (truncated) text. Only search the tail region
            // where a stop sequence could have been completed by this token — any
            // occurrence fully inside the previous text was already caught earlier.
            {
                const size_t prev_size = generated_text.size() - piece.size();
                for (const auto & stop : stop_sequences) {
                    if (!stop.empty() && generated_text.size() >= stop.size()) {
                        const size_t search_start = (prev_size >= stop.size()) ? (prev_size - stop.size() + 1) : 0;
                        const size_t pos = generated_text.find(stop, search_start);
                        if (pos != std::string::npos) {
                            generated_text.resize(pos);
                            hit_stop = true;
                            break;
                        }
                    }
                }
            }

            // Incremental parse + streaming diffs
            if (callback) {
                common_chat_msg msg_new = common_chat_parse(generated_text, true, parser_params);
                msg_new.set_tool_call_ids(generated_tool_call_ids, []() { return aci_random_suffix(12); });
                auto diffs = common_chat_msg_diff::compute_diffs(prev_msg, msg_new);

                if (raw_oaicompat_stream && response_format == "chat") {
                    if (!stream_state.chat_started && n_generated == 1) {
                        if (!aci_emit_json_event(callback, stream_user_data, common_oaicompat_build_chat_stream_chunk(
                                    stream_state.chat,
                                    json { {"role", "assistant"}, {"content", nullptr} },
                                    nullptr))) {
                            cancelled = true;
                            finish_reason = "cancelled";
                        }
                        stream_state.chat_started = true;
                    }
                    for (const auto & diff : diffs) {
                        json delta = common_chat_msg_diff_to_json_oaicompat(diff);
                        if (delta.empty()) {
                            continue;
                        }
                        json chunk_logprobs = nullptr;
                        if (logprobs && !token_logprobs.empty()) {
                            chunk_logprobs = chat_logprobs_for_delta(token_logprobs.back(), delta);
                        }
                        if (!aci_emit_json_event(callback, stream_user_data, common_oaicompat_build_chat_stream_chunk(
                                    stream_state.chat, delta, nullptr, nullptr, chunk_logprobs))) {
                            cancelled = true;
                            finish_reason = "cancelled";
                            break;
                        }
                    }
                } else if (raw_oaicompat_stream && response_format == "responses") {
                    for (const json & event : common_oaicompat_build_response_partial_events(
                                stream_state.response,
                                n_generated,
                                diffs)) {
                        if (!aci_emit_json_event(callback, stream_user_data, event)) {
                            cancelled = true;
                            finish_reason = "cancelled";
                            break;
                        }
                    }
                } else {
                    for (const auto & diff : diffs) {
                        if (!diff.reasoning_content_delta.empty()) {
                            if (!callback(ACI_DELTA_REASONING, diff.reasoning_content_delta.c_str(), -1, nullptr, stream_user_data)) {
                                cancelled = true;
                                finish_reason = "cancelled";
                                break;
                            }
                        }
                        if (!diff.content_delta.empty()) {
                            if (!callback(ACI_DELTA_TEXT, diff.content_delta.c_str(), -1, nullptr, stream_user_data)) {
                                cancelled = true;
                                finish_reason = "cancelled";
                                break;
                            }
                        }
                        if (!diff.tool_call_delta.name.empty()) {
                            std::string tc_id = diff.tool_call_delta.id.empty()
                                ? ("call_" + std::to_string(diff.tool_call_index))
                                : diff.tool_call_delta.id;
                            if (!callback(ACI_DELTA_TOOL_START, diff.tool_call_delta.name.c_str(),
                                        (int)diff.tool_call_index, tc_id.c_str(), stream_user_data)) {
                                cancelled = true;
                                finish_reason = "cancelled";
                                break;
                            }
                        }
                        if (!diff.tool_call_delta.arguments.empty()) {
                            if (!callback(ACI_DELTA_TOOL_ARGS, diff.tool_call_delta.arguments.c_str(),
                                        (int)diff.tool_call_index, nullptr, stream_user_data)) {
                                cancelled = true;
                                finish_reason = "cancelled";
                                break;
                            }
                        }
                    }
                }
                prev_msg = std::move(msg_new);
                if (cancelled) return false;
            }

            if (hit_stop) return false;

            return true;
        };

        if (!use_mtp) {
            for (int i = 0; i < max_tokens && !cancelled; i++) {
                if (should_cancel()) break;
                if (!has_sampled_next) {
                    common_sampler_free(smpl);
                    json err; err["error"] = "sampler did not produce a token";
                    return heap_strdup(err.dump());
                }
                llama_token new_token = sampled_next;
                has_sampled_next = false;
                if (should_cancel()) break;

                if (!emit_token(new_token, true)) break;
                if (should_cancel()) break;

                llama_batch gen_batch = llama_batch_init(1, 0, 1);
                gen_batch.n_tokens    = 1;
                gen_batch.token   [0] = new_token;
                gen_batch.pos     [0] = (llama_pos)(session->cached_tokens.size() - 1);
                gen_batch.n_seq_id[0] = 1;
                gen_batch.seq_id  [0][0] = sid;
                gen_batch.logits  [0] = true;
                int rc = 0;
                {
                    std::lock_guard<std::mutex> lock(*session->ctx_mutex);
                    rc = llama_decode(ctx, gen_batch);
                    if (rc == 0 && i + 1 < max_tokens) {
                        sampled_next = common_sampler_sample(smpl, ctx, -1);
                        common_sampler_accept(smpl, sampled_next, true);
                        has_sampled_next = true;
                    }
                }
                llama_batch_free(gen_batch);
                if (rc != 0) {
                    if (rc == 2 && should_cancel()) {
                        break;
                    }
                    common_sampler_free(smpl);
                    json err; err["error"] = "llama_decode failed during generation";
                    return heap_strdup(err.dump());
                }
                if (should_cancel()) break;
            }
        } else {
            llama_tokens mtp_prompt = session->cached_tokens;
            llama_token id_last = new_tokens.back();
            int n_past = (int)mtp_prompt.size();
            const int n_mtp_batch = std::max(1, std::min(n_batch, session->mtp_draft_tokens + 1));
            llama_batch batch = llama_batch_init(n_mtp_batch, 0, 1);
            bool mtp_done = false;

            auto trim_mtp_contexts = [&](llama_pos pos) -> bool {
                std::lock_guard<std::mutex> lock(*session->ctx_mutex);
                auto * mem_tgt = llama_get_memory(ctx);
                auto * mem_dft = llama_get_memory(session->ctx_mtp);
                const bool ok_tgt = !mem_tgt || llama_memory_seq_rm(mem_tgt, sid, pos, -1);
                const bool ok_dft = !mem_dft || llama_memory_seq_rm(mem_dft, sid, pos, -1);
                return ok_tgt && ok_dft;
            };

            auto trim_mtp_draft_context = [&](llama_pos pos) -> bool {
                std::lock_guard<std::mutex> lock(*session->ctx_mutex);
                auto * mem_dft = llama_get_memory(session->ctx_mtp);
                return !mem_dft || llama_memory_seq_rm(mem_dft, sid, pos, -1);
            };

            while (n_generated < max_tokens && !cancelled && !hit_stop && !mtp_done) {
                if (should_cancel()) break;
                const int remaining = max_tokens - n_generated;
                int n_draft_max = std::min(session->mtp_draft_tokens, n_mtp_batch - 1);
                n_draft_max = std::min(n_draft_max, remaining - 1);
                n_draft_max = std::min(n_draft_max, n_ctx - n_past - 1);
                n_draft_max = std::max(0, n_draft_max);

                if (n_ctx - n_past <= 0) {
                    finish_reason = "length";
                    break;
                }

                llama_tokens draft;
                if (n_draft_max > 0) {
                    common_speculative_get_draft_params(session->spec, sid) = {
                        /* .drafting = */ true,
                        /* .n_max    = */ n_draft_max,
                        /* .n_past   = */ n_past,
                        /* .id_last  = */ id_last,
                        /* .prompt   = */ &mtp_prompt,
                        /* .result   = */ &draft,
                    };
                    {
                        std::lock_guard<std::mutex> lock(*session->ctx_mutex);
                        common_speculative_draft(session->spec);
                    }
                    if (should_cancel()) {
                        break;
                    }
                    if ((int)draft.size() > n_draft_max) {
                        draft.resize(n_draft_max);
                    }
                    if (!trim_mtp_draft_context((llama_pos)n_past)) {
                        llama_batch_free(batch);
                        common_sampler_free(smpl);
                        aci_session_clear(session);
                        json err; err["error"] = "MTP speculative draft rollback failed";
                        return heap_strdup(err.dump());
                    }
                }

                common_batch_clear(batch);
                common_batch_add(batch, id_last, n_past, { sid }, true);
                for (size_t i = 0; i < draft.size(); ++i) {
                    common_batch_add(batch, draft[i], n_past + 1 + (llama_pos)i, { sid }, true);
                }

                int rc = 0;
                bool spec_ok = true;
                {
                    std::lock_guard<std::mutex> lock(*session->ctx_mutex);
                    rc = llama_decode(ctx, batch);
                    if (rc == 0) {
                        spec_ok = common_speculative_process(session->spec, batch);
                    }
                }
                if (rc != 0) {
                    if (rc == 2 && should_cancel()) {
                        break;
                    }
                    llama_batch_free(batch);
                    common_sampler_free(smpl);
                    aci_session_clear(session);
                    json err; err["error"] = "llama_decode failed during MTP generation";
                    return heap_strdup(err.dump());
                }
                if (should_cancel()) break;
                if (!spec_ok) {
                    llama_batch_free(batch);
                    common_sampler_free(smpl);
                    aci_session_clear(session);
                    json err; err["error"] = "MTP speculative generation processing failed";
                    return heap_strdup(err.dump());
                }
                if (should_cancel()) break;

                llama_tokens ids;
                {
                    std::lock_guard<std::mutex> lock(*session->ctx_mutex);
                    ids = common_sampler_sample_and_accept_n(smpl, ctx, draft);
                }
                if (should_cancel()) break;
                if (ids.empty()) {
                    llama_batch_free(batch);
                    common_sampler_free(smpl);
                    aci_session_clear(session);
                    json err; err["error"] = "MTP speculative sampling produced no tokens";
                    return heap_strdup(err.dump());
                }

                if (!draft.empty()) {
                    std::lock_guard<std::mutex> lock(*session->ctx_mutex);
                    common_speculative_accept(session->spec, sid, (uint16_t)(ids.size() - 1));
                }

                mtp_prompt.push_back(id_last);
                for (size_t i = 0; i + 1 < ids.size(); ++i) {
                    mtp_prompt.push_back(ids[i]);
                }
                id_last = ids.back();
                n_past = (int)mtp_prompt.size();

                if (!trim_mtp_contexts((llama_pos)n_past)) {
                    llama_batch_free(batch);
                    common_sampler_free(smpl);
                    aci_session_clear(session);
                    json err; err["error"] = "MTP speculative rollback failed";
                    return heap_strdup(err.dump());
                }

                for (llama_token id : ids) {
                    if (should_cancel()) {
                        mtp_done = true;
                        break;
                    }
                    if (!emit_token(id, false)) {
                        mtp_done = true;
                        break;
                    }
                    if (n_generated >= max_tokens) {
                        break;
                    }
                }
            }

            llama_batch_free(batch);
            aci_session_clear(session);
        }

        common_sampler_free(smpl);

        if (!hit_stop && !cancelled && n_generated >= max_tokens) {
            finish_reason = "length";
        }

        /* ---- 10. Parse output ---- */
        common_chat_msg parsed = common_chat_parse(generated_text, false, parser_params);
        parsed.set_tool_call_ids(generated_tool_call_ids, []() { return aci_random_suffix(12); });

        if (!cancelled && finish_reason != "length" && !parsed.tool_calls.empty()) {
            finish_reason = "tool_calls";
        }

        if (raw_oaicompat_stream && !cancelled) {
            if (response_format == "chat") {
                (void) aci_emit_json_event(callback, stream_user_data, common_oaicompat_build_chat_stream_chunk(
                            stream_state.chat,
                            json::object(),
                            finish_reason));
                if (stream_state.include_usage) {
                    (void) aci_emit_json_event(callback, stream_user_data, common_oaicompat_build_chat_stream_usage_chunk(
                                stream_state.chat,
                                common_oaicompat_usage_json_chat(aci_usage(n_new, n_generated, n_prompt_tokens_cache))));
                }
            } else if (response_format == "responses") {
                stream_state.response.limit_stop = (finish_reason == "length");
                for (const json & event : common_oaicompat_build_response_final_events(
                            stream_state.response,
                            parsed,
                            aci_usage(n_new, n_generated, n_prompt_tokens_cache))) {
                    (void) aci_emit_json_event(callback, stream_user_data, event);
                }
            }
        }

        /* ---- 10. Response JSON ---- */
        if (logprobs && !token_logprobs.empty()) {
            json lp_content = json::array();
            for (const auto & tlp : token_logprobs) {
                json entry;
                entry["token"]   = tlp.text;
                entry["bytes"]   = aci_string_bytes(tlp.text);
                entry["logprob"] = tlp.logprob;
                json top_arr = json::array();
                for (const auto & [tid, ttext, tlp_val] : tlp.top) {
                    top_arr.push_back({
                        {"token",   ttext},
                        {"bytes",   aci_string_bytes(ttext)},
                        {"logprob", tlp_val},
                    });
                }
                entry["top_logprobs"] = std::move(top_arr);
                lp_content.push_back(std::move(entry));
            }
            json logprobs_json = {{"content", std::move(lp_content)}};
            json response = response_format == "responses"
                ? aci_build_oaicompat_responses_response(body, parsed, n_new, n_generated, n_prompt_tokens_cache, finish_reason == "length")
                : aci_build_oaicompat_chat_response(body, parsed, finish_reason, logprobs_json, n_new, n_generated, n_prompt_tokens_cache);
            return heap_strdup(response.dump());
        } else {
            json logprobs_json = nullptr;
            json response = response_format == "responses"
                ? aci_build_oaicompat_responses_response(body, parsed, n_new, n_generated, n_prompt_tokens_cache, finish_reason == "length")
                : aci_build_oaicompat_chat_response(body, parsed, finish_reason, logprobs_json, n_new, n_generated, n_prompt_tokens_cache);
            return heap_strdup(response.dump());
        }

    } catch (const std::exception & e) {
        json err; err["error"] = std::string("aci_session_chat: ") + e.what();
        return heap_strdup(err.dump());
    } catch (...) {
        return nullptr;
    }
}
