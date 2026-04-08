/**
 * ACI Chat Template FFI – implementation
 *
 * Wraps llama.cpp's C++ chat template infrastructure behind an extern "C" API
 * with JSON strings at the boundary.
 */

#include "aci-chat.h"
#include "chat.h"
#include "common.h"
#include "nlohmann/json.hpp"

#include <cstring>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

/* ---------- internal structs behind the opaque pointers ---------- */

struct aci_chat_templates {
    common_chat_templates_ptr ptr;  // unique_ptr<common_chat_templates, deleter>
};

struct aci_chat_result {
    // core fields from common_chat_params
    std::string prompt;
    std::string grammar;
    bool        grammar_lazy = false;
    int32_t     format       = 0;  // common_chat_format as int
    std::string generation_prompt;
    bool        supports_thinking = false;
    std::string parser;            // serialised PEG arena (may be empty)

    // pre-serialised JSON strings (built once at apply-time)
    std::string grammar_triggers_json;
    std::string additional_stops_json;
    std::string preserved_tokens_json;
};

/* ---------- helpers ---------- */

static char * heap_strdup(const std::string & s) {
    char * p = new (std::nothrow) char[s.size() + 1];
    if (p) {
        std::memcpy(p, s.c_str(), s.size() + 1);
    }
    return p;
}

/* ---------- lifetime ---------- */

extern "C" {

aci_chat_templates * aci_chat_templates_init(
        const llama_model * model,
        const char * chat_template_override) {
    try {
        std::string override_str = chat_template_override ? chat_template_override : "";
        auto ptr = common_chat_templates_init(model, override_str);
        if (!ptr) {
            return nullptr;
        }
        auto * out = new (std::nothrow) aci_chat_templates;
        if (!out) {
            return nullptr;
        }
        out->ptr = std::move(ptr);
        return out;
    } catch (...) {
        return nullptr;
    }
}

void aci_chat_templates_free(aci_chat_templates * tmpls) {
    delete tmpls;
}

/* ---------- capability queries ---------- */

int32_t aci_chat_templates_supports_tools(const aci_chat_templates * tmpls) {
    try {
        if (!tmpls || !tmpls->ptr) return 0;
        auto caps = common_chat_templates_get_caps(tmpls->ptr.get());
        auto it = caps.find("supports_tools");
        return (it != caps.end() && it->second) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

int32_t aci_chat_templates_supports_thinking(const aci_chat_templates * tmpls) {
    try {
        if (!tmpls || !tmpls->ptr) return 0;
        return common_chat_templates_support_enable_thinking(tmpls->ptr.get()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

/* ---------- apply ---------- */

aci_chat_result * aci_chat_templates_apply(
        const aci_chat_templates * tmpls,
        const char * inputs_json) {
    try {
        if (!tmpls || !tmpls->ptr || !inputs_json) return nullptr;

        json body = json::parse(inputs_json);

        /* Populate inputs ------------------------------------------------- */
        common_chat_templates_inputs inputs;
        inputs.use_jinja = true;  // always – this is the whole point

        // Match llama.cpp server defaults: reasoning_format=deepseek, enable_thinking
        // based on template capability.  Callers can override via JSON fields.
        inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        inputs.enable_thinking  = common_chat_templates_support_enable_thinking(tmpls->ptr.get());

        // messages (required)
        if (body.contains("messages")) {
            inputs.messages = common_chat_msgs_parse_oaicompat(body.at("messages"));
        }

        // tools
        if (body.contains("tools") && !body.at("tools").is_null()) {
            inputs.tools = common_chat_tools_parse_oaicompat(body.at("tools"));
        }

        // tool_choice
        if (body.contains("tool_choice") && body.at("tool_choice").is_string()) {
            inputs.tool_choice = common_chat_tool_choice_parse_oaicompat(
                body.at("tool_choice").get<std::string>());
        }

        // parallel_tool_calls
        if (body.contains("parallel_tool_calls")) {
            inputs.parallel_tool_calls = body.at("parallel_tool_calls").get<bool>();
        }

        // add_generation_prompt (default true)
        if (body.contains("add_generation_prompt")) {
            inputs.add_generation_prompt = body.at("add_generation_prompt").get<bool>();
        }

        // json_schema
        if (body.contains("json_schema") && !body.at("json_schema").is_null()) {
            inputs.json_schema = body.at("json_schema").dump();
        }

        // grammar
        if (body.contains("grammar") && body.at("grammar").is_string()) {
            inputs.grammar = body.at("grammar").get<std::string>();
        }

        // reasoning_format
        if (body.contains("reasoning_format") && body.at("reasoning_format").is_string()) {
            inputs.reasoning_format = common_reasoning_format_from_name(
                body.at("reasoning_format").get<std::string>());
        }

        // enable_thinking
        if (body.contains("enable_thinking")) {
            inputs.enable_thinking = body.at("enable_thinking").get<bool>();
        }

        /* Apply ----------------------------------------------------------- */
        auto chat_params = common_chat_templates_apply(tmpls->ptr.get(), inputs);

        /* Build result ---------------------------------------------------- */
        auto * r = new (std::nothrow) aci_chat_result;
        if (!r) return nullptr;

        r->prompt             = std::move(chat_params.prompt);
        r->grammar            = std::move(chat_params.grammar);
        r->grammar_lazy       = chat_params.grammar_lazy;
        r->format             = static_cast<int32_t>(chat_params.format);
        r->generation_prompt  = std::move(chat_params.generation_prompt);
        r->supports_thinking  = chat_params.supports_thinking;

        // Store serialized PEG parser directly (already a string in common_chat_params)
        r->parser = std::move(chat_params.parser);

        // Pre-serialize grammar_triggers
        {
            json arr = json::array();
            for (const auto & trigger : chat_params.grammar_triggers) {
                json obj;
                obj["type"]  = static_cast<int>(trigger.type);
                obj["value"] = trigger.value;
                if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN) {
                    obj["token"] = static_cast<int>(trigger.token);
                }
                arr.push_back(std::move(obj));
            }
            r->grammar_triggers_json = arr.dump();
        }

        // Pre-serialize additional_stops
        {
            json arr = json::array();
            for (const auto & stop : chat_params.additional_stops) {
                arr.push_back(stop);
            }
            r->additional_stops_json = arr.dump();
        }

        // Pre-serialize preserved_tokens
        {
            json arr = json::array();
            for (const auto & tok : chat_params.preserved_tokens) {
                arr.push_back(tok);
            }
            r->preserved_tokens_json = arr.dump();
        }

        return r;
    } catch (const std::exception & e) {
        fprintf(stderr, "aci_chat_templates_apply error: %s\n", e.what());
        return nullptr;
    } catch (...) {
        fprintf(stderr, "aci_chat_templates_apply: unknown error\n");
        return nullptr;
    }
}

/* ---------- result accessors ---------- */

const char * aci_chat_result_prompt(const aci_chat_result * r) {
    return r ? r->prompt.c_str() : "";
}

const char * aci_chat_result_grammar(const aci_chat_result * r) {
    return r ? r->grammar.c_str() : "";
}

int32_t aci_chat_result_grammar_lazy(const aci_chat_result * r) {
    return (r && r->grammar_lazy) ? 1 : 0;
}

int32_t aci_chat_result_format(const aci_chat_result * r) {
    return r ? r->format : 0;
}

const char * aci_chat_result_generation_prompt(const aci_chat_result * r) {
    return r ? r->generation_prompt.c_str() : "";
}

int32_t aci_chat_result_supports_thinking(const aci_chat_result * r) {
    return (r && r->supports_thinking) ? 1 : 0;
}

const char * aci_chat_result_grammar_triggers_json(const aci_chat_result * r) {
    return r ? r->grammar_triggers_json.c_str() : "[]";
}

const char * aci_chat_result_additional_stops_json(const aci_chat_result * r) {
    return r ? r->additional_stops_json.c_str() : "[]";
}

const char * aci_chat_result_preserved_tokens_json(const aci_chat_result * r) {
    return r ? r->preserved_tokens_json.c_str() : "[]";
}

const char * aci_chat_result_parser(const aci_chat_result * r) {
    return r ? r->parser.c_str() : "";
}

void aci_chat_result_free(aci_chat_result * r) {
    delete r;
}

/* ---------- parse model output ---------- */

const char * aci_chat_parse(
        const char * generated_text,
        int32_t      is_partial,
        int32_t      format,
        const char * generation_prompt,
        const char * parser_json) {
    try {
        if (!generated_text) return nullptr;

        common_chat_parser_params params;
        params.format           = static_cast<common_chat_format>(format);
        params.generation_prompt = generation_prompt ? generation_prompt : "";

        // Load PEG parser if provided
        if (parser_json && parser_json[0] != '\0') {
            params.parser.load(std::string(parser_json));
        }

        auto msg = common_chat_parse(
            std::string(generated_text),
            is_partial != 0,
            params);

        // Serialize to JSON via to_json_oaicompat
        json out = msg.to_json_oaicompat();

        // Ensure reasoning_content is included even if empty
        if (!msg.reasoning_content.empty()) {
            out["reasoning_content"] = msg.reasoning_content;
        }

        return heap_strdup(out.dump());
    } catch (const std::exception & e) {
        // Return error as JSON so the Rust side can report it
        json err;
        err["error"] = std::string("aci_chat_parse: ") + e.what();
        return heap_strdup(err.dump());
    } catch (...) {
        json err;
        err["error"] = "aci_chat_parse: unknown error";
        return heap_strdup(err.dump());
    }
}

void aci_str_free(const char * str) {
    delete[] str;
}

}  // extern "C"
