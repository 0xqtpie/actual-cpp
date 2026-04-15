/**
 * ACI Chat FFI — session-based inference with KV cache reuse.
 *
 * One session per conversation. JSON in, JSON out.
 */

#include "aci-chat.h"
#include "chat.h"
#include "common.h"
#include "json-schema-to-grammar.h"
#include "sampling.h"
#include "llama.h"
#include "nlohmann/json.hpp"

#include <cstring>
#include <set>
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

/* ---------- session ---------- */

struct aci_session {
    llama_context *              ctx;    // NOT owned
    llama_model *                model;  // NOT owned
    aci_chat_templates_internal * tmpls; // OWNED
    std::vector<llama_token>     cached_tokens;
    llama_seq_id                 seq_id;
};

aci_session * aci_session_init(llama_model * model, llama_context * ctx, int32_t seq_id) {
    try {
        if (!model || !ctx) return nullptr;

        auto * tmpls = chat_templates_init(model);
        if (!tmpls) return nullptr;

        auto * session = new (std::nothrow) aci_session;
        if (!session) { delete tmpls; return nullptr; }

        session->ctx    = ctx;
        session->model  = model;
        session->tmpls  = tmpls;
        session->seq_id = seq_id;

        return session;
    } catch (...) {
        return nullptr;
    }
}

void aci_session_clear(aci_session * session) {
    if (!session) return;
    auto * mem = llama_get_memory(session->ctx);
    if (mem) llama_memory_seq_rm(mem, session->seq_id, -1, -1);
    session->cached_tokens.clear();
}

void aci_session_free(aci_session * session) {
    if (!session) return;
    delete session->tmpls;
    delete session;
}

const char * aci_session_chat(
        aci_session * session,
        const char * request_json,
        aci_stream_callback callback,
        void * user_data) {
    try {
        if (!session || !session->ctx || !session->model || !session->tmpls || !request_json) {
            return nullptr;
        }

        llama_context * ctx   = session->ctx;
        llama_model *   model = session->model;
        const llama_vocab * vocab = llama_model_get_vocab(model);

        /* ---- 1. Parse request ---- */
        json body = json::parse(request_json);

        int max_tokens    = -1; // no limit — generate until EOS or context full
        float temperature = 0.7f;
        float top_p       = 0.95f;
        uint32_t seed     = LLAMA_DEFAULT_SEED;

        if (body.contains("max_tokens") && body.at("max_tokens").is_number_integer()) {
            max_tokens = body.at("max_tokens").get<int>();
        }
        if (body.contains("temperature") && body.at("temperature").is_number()) {
            temperature = body.at("temperature").get<float>();
        }
        if (body.contains("top_p") && body.at("top_p").is_number()) {
            top_p = body.at("top_p").get<float>();
        }
        if (body.contains("seed") && body.at("seed").is_number_integer()) {
            seed = body.at("seed").get<uint32_t>();
        }

        bool logprobs       = false;
        int  top_logprobs   = 0;

        if (body.contains("logprobs") && body.at("logprobs").is_boolean()) {
            logprobs = body.at("logprobs").get<bool>();
        }
        if (body.contains("top_logprobs") && body.at("top_logprobs").is_number_integer()) {
            top_logprobs = std::min(body.at("top_logprobs").get<int>(), 20);
            if (top_logprobs > 0) logprobs = true;
        }

        std::string user_grammar;
        if (body.contains("grammar") && body.at("grammar").is_string()) {
            user_grammar = body.at("grammar").get<std::string>();
        }

        std::vector<std::string> stop_sequences;
        if (body.contains("stop")) {
            if (body.at("stop").is_string()) {
                stop_sequences.push_back(body.at("stop").get<std::string>());
            } else if (body.at("stop").is_array()) {
                for (const auto & s : body.at("stop")) {
                    if (s.is_string()) stop_sequences.push_back(s.get<std::string>());
                }
            }
        }

        /* ---- 2. Build template inputs ---- */
        common_chat_templates_inputs inputs;
        inputs.use_jinja = true;
        inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        inputs.enable_thinking  = common_chat_templates_support_enable_thinking(session->tmpls->ptr.get());

        if (body.contains("messages")) {
            inputs.messages = common_chat_msgs_parse_oaicompat(body.at("messages"));
        }
        if (body.contains("tools") && !body.at("tools").is_null() && body.at("tools").is_array()) {
            inputs.tools = common_chat_tools_parse_oaicompat(body.at("tools"));
        }
        if (body.contains("tool_choice") && body.at("tool_choice").is_string()) {
            inputs.tool_choice = common_chat_tool_choice_parse_oaicompat(
                body.at("tool_choice").get<std::string>());
        }
        if (body.contains("parallel_tool_calls")) {
            inputs.parallel_tool_calls = body.at("parallel_tool_calls").get<bool>();
        }
        // Pass json_schema through template inputs so the template system can
        // handle grammar + reasoning correctly (same as llama.cpp server).
        if (body.contains("json_schema") && body.at("json_schema").is_object()) {
            inputs.json_schema = body.at("json_schema").dump();
        }

        /* ---- 3. Apply template ---- */
        auto chat_params = common_chat_templates_apply(session->tmpls->ptr.get(), inputs);

        for (const auto & stop : chat_params.additional_stops) {
            stop_sequences.push_back(stop);
        }
        bool has_tools = !inputs.tools.empty() && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;

        /* ---- 4. Tokenize ---- */
        std::vector<llama_token> new_tokens = common_tokenize(ctx, chat_params.prompt, true, true);
        const int n_new = (int)new_tokens.size();

        // Per-session context limit: cap at the model's training context, not the
        // KV pool size (which may be much larger for multi-session capacity).
        const int n_ctx_train = (int)llama_model_n_ctx_train(session->model);
        const int n_ctx_pool  = (int)llama_n_ctx(ctx);
        const int n_ctx = std::min(n_ctx_train, n_ctx_pool);

        // -1 = no limit (generate until EOS or context full), matching llama.cpp
        if (max_tokens < 0 || n_new + max_tokens > n_ctx) {
            max_tokens = n_ctx - n_new;
        }
        if (max_tokens <= 0) {
            json err; err["error"] = "Prompt too long for context window";
            return heap_strdup(err.dump());
        }

        /* ---- 5. KV cache reuse ---- */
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
            if (!llama_memory_seq_rm(llama_get_memory(ctx), session->seq_id, (llama_pos)n_common, -1)) {
                llama_memory_seq_rm(llama_get_memory(ctx), session->seq_id, -1, -1);
                n_common = 0;
            }
            session->cached_tokens.resize(n_common);
        }

        /* ---- 6. Decode new tokens ---- */
        const int n_batch = (int)llama_n_batch(ctx);
        const int n_to_decode = n_new - (int)n_common;
        const llama_seq_id sid = session->seq_id;

        if (n_to_decode > 0) {
            llama_batch batch = llama_batch_init(n_batch, 0, 1);
            for (int i = 0; i < n_to_decode; i += n_batch) {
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
                int rc = llama_decode(ctx, batch);
                if (rc != 0) {
                    llama_batch_free(batch);
                    json err; err["error"] = "llama_decode failed (rc=" + std::to_string(rc) + ")";
                    return heap_strdup(err.dump());
                }
            }
            llama_batch_free(batch);
        }

        session->cached_tokens = new_tokens;

        /* ---- 7. Sampler ---- */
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
        bool cancelled  = false;
        bool hit_stop   = false;
        std::string finish_reason = "stop";

        for (int i = 0; i < max_tokens; i++) {
            llama_token new_token = common_sampler_sample(smpl, ctx, -1);
            common_sampler_accept(smpl, new_token, true);

            if (llama_vocab_is_eog(vocab, new_token)) break;

            std::string piece = common_token_to_piece(ctx, new_token, true);
            generated_text += piece;
            n_generated++;

            // Collect logprobs if requested
            if (logprobs) {
                token_logprob tlp;
                tlp.tok  = new_token;
                tlp.text = piece;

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

                token_logprobs.push_back(std::move(tlp));
            }

            session->cached_tokens.push_back(new_token);

            // Incremental parse + streaming diffs
            if (callback) {
                common_chat_msg msg_new = common_chat_parse(generated_text, false, parser_params);
                auto diffs = common_chat_msg_diff::compute_diffs(prev_msg, msg_new);
                for (const auto & diff : diffs) {
                    if (!diff.reasoning_content_delta.empty()) {
                        if (!callback(ACI_DELTA_REASONING, diff.reasoning_content_delta.c_str(), -1, nullptr, user_data)) {
                            cancelled = true;
                            break;
                        }
                    }
                    if (!diff.content_delta.empty()) {
                        if (!callback(ACI_DELTA_TEXT, diff.content_delta.c_str(), -1, nullptr, user_data)) {
                            cancelled = true;
                            break;
                        }
                    }
                    if (!diff.tool_call_delta.name.empty()) {
                        std::string tc_id = diff.tool_call_delta.id.empty()
                            ? ("call_" + std::to_string(diff.tool_call_index))
                            : diff.tool_call_delta.id;
                        if (!callback(ACI_DELTA_TOOL_START, diff.tool_call_delta.name.c_str(),
                                      (int)diff.tool_call_index, tc_id.c_str(), user_data)) {
                            cancelled = true;
                            break;
                        }
                    }
                    if (!diff.tool_call_delta.arguments.empty()) {
                        if (!callback(ACI_DELTA_TOOL_ARGS, diff.tool_call_delta.arguments.c_str(),
                                      (int)diff.tool_call_index, nullptr, user_data)) {
                            cancelled = true;
                            break;
                        }
                    }
                }
                prev_msg = std::move(msg_new);
                if (cancelled) break;
            }

            for (const auto & stop : stop_sequences) {
                if (!stop.empty() && generated_text.size() >= stop.size()) {
                    size_t pos = generated_text.rfind(stop);
                    if (pos != std::string::npos) {
                        generated_text = generated_text.substr(0, pos);
                        hit_stop = true;
                        break;
                    }
                }
            }
            if (hit_stop) break;

            llama_batch gen_batch = llama_batch_init(1, 0, 1);
            gen_batch.n_tokens    = 1;
            gen_batch.token   [0] = new_token;
            gen_batch.pos     [0] = (llama_pos)(session->cached_tokens.size() - 1);
            gen_batch.n_seq_id[0] = 1;
            gen_batch.seq_id  [0][0] = sid;
            gen_batch.logits  [0] = true;
            int rc = llama_decode(ctx, gen_batch);
            llama_batch_free(gen_batch);
            if (rc != 0) {
                common_sampler_free(smpl);
                json err; err["error"] = "llama_decode failed during generation";
                return heap_strdup(err.dump());
            }
        }

        common_sampler_free(smpl);

        if (!hit_stop && !cancelled && n_generated >= max_tokens) {
            finish_reason = "length";
        }

        /* ---- 10. Parse output ---- */
        common_chat_msg parsed = common_chat_parse(generated_text, false, parser_params);

        if (!parsed.tool_calls.empty()) finish_reason = "tool_calls";

        /* ---- 10. Response JSON ---- */
        json message;
        message["role"] = "assistant";

        if (!parsed.tool_calls.empty()) {
            message["content"] = parsed.content.empty() ? json(nullptr) : json(parsed.content);

            json tool_calls_arr = json::array();
            int tc_index = 0;
            for (const auto & tc : parsed.tool_calls) {
                json tc_obj;
                tc_obj["id"]   = tc.id.empty() ? ("call_" + std::to_string(tc_index)) : tc.id;
                tc_obj["type"] = "function";
                tc_obj["function"] = {{"name", tc.name}, {"arguments", tc.arguments}};
                tool_calls_arr.push_back(std::move(tc_obj));
                tc_index++;
            }
            message["tool_calls"] = std::move(tool_calls_arr);
        } else {
            message["content"] = parsed.content;
        }

        if (!parsed.reasoning_content.empty()) {
            message["reasoning_content"] = parsed.reasoning_content;
        }

        json response;
        response["id"]      = "chatcmpl-aci";
        response["object"]  = "chat.completion";
        json choice;
        choice["index"] = 0;
        choice["message"] = std::move(message);
        choice["finish_reason"] = finish_reason;

        if (logprobs && !token_logprobs.empty()) {
            json lp_content = json::array();
            for (const auto & tlp : token_logprobs) {
                json entry;
                entry["token"]   = tlp.text;
                entry["logprob"] = tlp.logprob;
                json top_arr = json::array();
                for (const auto & [tid, ttext, tlp_val] : tlp.top) {
                    top_arr.push_back({{"token", ttext}, {"logprob", tlp_val}});
                }
                entry["top_logprobs"] = std::move(top_arr);
                lp_content.push_back(std::move(entry));
            }
            choice["logprobs"] = {{"content", std::move(lp_content)}};
        } else {
            choice["logprobs"] = nullptr;
        }

        response["choices"] = json::array({std::move(choice)});
        response["usage"] = {
            {"prompt_tokens", n_new},
            {"completion_tokens", n_generated},
            {"total_tokens", n_new + n_generated}
        };

        return heap_strdup(response.dump());

    } catch (const std::exception & e) {
        json err; err["error"] = std::string("aci_session_chat: ") + e.what();
        return heap_strdup(err.dump());
    } catch (...) {
        return nullptr;
    }
}
