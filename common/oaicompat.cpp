#include "oaicompat.h"

#include "log.h"

#include <ctime>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

template <typename T>
T common_oaicompat_json_value(const json & body, const std::string & key, const T & default_value) {
    if (body.contains(key) && !body.at(key).is_null()) {
        try {
            return body.at(key);
        } catch (NLOHMANN_JSON_NAMESPACE::detail::type_error const & err) {
            LOG_WRN("Wrong type supplied for parameter '%s'. Expected '%s', using default value: %s\n",
                    key.c_str(), json(default_value).type_name(), err.what());
            return default_value;
        }
    }
    return default_value;
}

} // namespace

json common_oaicompat_responses_to_chat_completions(const json & response_body) {
    if (!response_body.contains("input")) {
        throw std::invalid_argument("'input' is required");
    }
    if (!common_oaicompat_json_value(response_body, "previous_response_id", std::string{}).empty()) {
        throw std::invalid_argument("llama.cpp does not support 'previous_response_id'.");
    }

    const json input_value = response_body.at("input");
    json chatcmpl_body = response_body;
    chatcmpl_body.erase("input");
    std::vector<json> chatcmpl_messages;

    if (response_body.contains("instructions")) {
        chatcmpl_messages.push_back({
            {"role",    "system"},
            {"content", common_oaicompat_json_value(response_body, "instructions", std::string())},
        });
        chatcmpl_body.erase("instructions");
    }

    if (input_value.is_string()) {
        // #responses_create-input-text_input
        chatcmpl_messages.push_back({
            {"role",    "user"},
            {"content", input_value},
        });
    } else if (input_value.is_array()) {
        // #responses_create-input-input_item_list

        static auto exists_and_is_array = [](const json & j, const char * key) -> bool {
            return j.contains(key) && j.at(key).is_array();
        };
        static auto exists_and_is_string = [](const json & j, const char * key) -> bool {
            return j.contains(key) && j.at(key).is_string();
        };

        for (json item : input_value) {
            bool merge_prev = !chatcmpl_messages.empty() && chatcmpl_messages.back().value("role", "") == "assistant";

            if (exists_and_is_string(item, "content")) {
                // #responses_create-input-input_item_list-input_message-content-text_input
                // Only "Input message" contains item["content"]::string
                // After converting item["content"]::string to item["content"]::array,
                // we can treat "Input message" as sum of "Item-Input message" and "Item-Output message"
                item["content"] = json::array({
                    json {
                        {"text", item.at("content")},
                        {"type", "input_text"}
                    }
                });
            }

            if (exists_and_is_array(item, "content") &&
                exists_and_is_string(item, "role") &&
                (item.at("role") == "user" ||
                    item.at("role") == "system" ||
                    item.at("role") == "developer")
            ) {
                // #responses_create-input-input_item_list-item-input_message
                std::vector<json> chatcmpl_content;

                for (const json & input_item : item.at("content")) {
                    const std::string type = common_oaicompat_json_value(input_item, "type", std::string());

                    if (type == "input_text") {
                        if (!input_item.contains("text")) {
                            throw std::invalid_argument("'Input text' requires 'text'");
                        }
                        chatcmpl_content.push_back({
                            {"text", input_item.at("text")},
                            {"type", "text"},
                        });
                    } else if (type == "input_image") {
                        // While `detail` is marked as required,
                        // it has default value("auto") and can be omitted.

                        if (!input_item.contains("image_url")) {
                            throw std::invalid_argument("'image_url' is required");
                        }
                        chatcmpl_content.push_back({
                            {"image_url", json {
                                {"url", input_item.at("image_url")}
                            }},
                            {"type", "image_url"},
                        });
                    } else if (type == "input_audio") {
                        if (!input_item.contains("input_audio")) {
                            throw std::invalid_argument("'input_audio' is required");
                        }
                        chatcmpl_content.push_back({
                            {"input_audio", input_item.at("input_audio")},
                            {"type", "input_audio"},
                        });
                    } else if (type == "input_video") {
                        if (!input_item.contains("input_video") || !input_item.at("input_video").is_object()) {
                            throw std::invalid_argument("'input_video' (object) is required");
                        }
                        const json & input_video = input_item.at("input_video");
                        const bool has_data = input_video.contains("data") && input_video.at("data").is_string();
                        const bool has_url  = input_video.contains("url")  && input_video.at("url").is_string();
                        if (!has_data && !has_url) {
                            throw std::invalid_argument("'input_video' requires a string 'data' (raw base64) or 'url'");
                        }
                        chatcmpl_content.push_back({
                            {"input_video", input_item.at("input_video")},
                            {"type", "input_video"},
                        });
                    } else if (type == "input_file") {
                        throw std::invalid_argument("'input_file' is not supported by llamacpp at this moment");
                    } else {
                        throw std::invalid_argument("'type' must be one of 'input_text', 'input_image', 'input_audio', 'input_video', or 'input_file'");
                    }
                }

                if (item.contains("type")) {
                    item.erase("type");
                }
                if (item.contains("status")) {
                    item.erase("status");
                }
                item["content"] = chatcmpl_content;

                chatcmpl_messages.push_back(item);
            } else if (exists_and_is_string(item, "role") &&
                item.at("role") == "assistant" &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "message"
            ) {
                // #responses_create-input-input_item_list-item-output_message
                auto chatcmpl_content = json::array();

                // Handle both string content and array content
                if (item.contains("content") && item.at("content").is_string()) {
                    // String content - convert to text content part
                    chatcmpl_content.push_back({
                        {"text", item.at("content")},
                        {"type", "text"},
                    });
                } else if (exists_and_is_array(item, "content")) {
                    // Array content - process each item
                    for (const auto & output_text : item.at("content")) {
                        const std::string type = common_oaicompat_json_value(output_text, "type", std::string());
                        if (type == "output_text" || type == "input_text") {
                            // Accept both output_text and input_text (string content gets converted to input_text)
                            if (!exists_and_is_string(output_text, "text")) {
                                throw std::invalid_argument("'Output text' requires 'text'");
                            }
                            chatcmpl_content.push_back({
                                {"text", output_text.at("text")},
                                {"type", "text"},
                            });
                        } else if (type == "refusal") {
                            if (!exists_and_is_string(output_text, "refusal")) {
                                throw std::invalid_argument("'Refusal' requires 'refusal'");
                            }
                            chatcmpl_content.push_back({
                                {"refusal", output_text.at("refusal")},
                                {"type", "refusal"},
                            });
                        } else {
                            throw std::invalid_argument("'type' must be one of 'output_text' or 'refusal'");
                        }
                    }
                }

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    if (!exists_and_is_array(prev_msg, "content")) {
                        prev_msg["content"] = json::array();
                    }
                    auto & prev_content = prev_msg["content"];
                    prev_content.insert(prev_content.end(), chatcmpl_content.begin(), chatcmpl_content.end());
                } else {
                    item.erase("status");
                    item.erase("type");
                    item["content"] = chatcmpl_content;
                    chatcmpl_messages.push_back(item);
                }
            } else if (exists_and_is_string(item, "arguments") &&
                exists_and_is_string(item, "call_id") &&
                exists_and_is_string(item, "name") &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "function_call"
            ) {
                // #responses_create-input-input_item_list-item-function_tool_call
                json tool_call = {
                    {"function", json {
                        {"arguments", item.at("arguments")},
                        {"name",      item.at("name")},
                    }},
                    {"id",   item.at("call_id")},
                    {"type", "function"},
                };

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    if (!exists_and_is_array(prev_msg, "tool_calls")) {
                        prev_msg["tool_calls"] = json::array();
                    }
                    prev_msg["tool_calls"].push_back(tool_call);
                } else {
                    chatcmpl_messages.push_back(json {
                        {"role",       "assistant"},
                        {"tool_calls", json::array({tool_call})}
                    });
                }
            } else if (exists_and_is_string(item, "call_id") &&
                (exists_and_is_string(item, "output") || exists_and_is_array(item, "output")) &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "function_call_output"
            ) {
                // #responses_create-input-input_item_list-item-function_tool_call_output
                if (item.at("output").is_string()) {
                    chatcmpl_messages.push_back(json {
                        {"content",      item.at("output")},
                        {"role",         "tool"},
                        {"tool_call_id", item.at("call_id")},
                    });
                } else {
                    json chatcmpl_outputs = item.at("output");
                    for (json & chatcmpl_output : chatcmpl_outputs) {
                        if (!chatcmpl_output.contains("type") || chatcmpl_output.at("type") != "input_text") {
                            throw std::invalid_argument("Output of tool call should be 'Input text'");
                        }
                        chatcmpl_output["type"] = "text";
                    }
                    chatcmpl_messages.push_back(json {
                        {"content",      chatcmpl_outputs},
                        {"role",         "tool"},
                        {"tool_call_id", item.at("call_id")},
                    });
                }
            } else if (exists_and_is_array(item, "summary") &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "reasoning") {
                // #responses_create-input-input_item_list-item-reasoning

                if (!exists_and_is_array(item, "content")) {
                    throw std::invalid_argument("item['content'] is not an array");
                }
                if (item.at("content").empty()) {
                    throw std::invalid_argument("item['content'] is empty");
                }
                if (!exists_and_is_string(item.at("content")[0], "text")) {
                    throw std::invalid_argument("item['content']['text'] is not a string");
                }

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    prev_msg["reasoning_content"] = item.at("content")[0].at("text");
                } else {
                    chatcmpl_messages.push_back(json {
                        {"role", "assistant"},
                        {"content", json::array()},
                        {"reasoning_content", item.at("content")[0].at("text")},
                    });
                }
            } else {
                throw std::invalid_argument("Cannot determine type of 'item'");
            }
        }
    } else {
        throw std::invalid_argument("'input' must be a string or array of objects");
    }

    chatcmpl_body["messages"] = chatcmpl_messages;

    if (response_body.contains("tools")) {
        if (!response_body.at("tools").is_array()) {
            throw std::invalid_argument("'tools' must be an array of objects");
        }
        std::vector<json> chatcmpl_tools;
        for (json resp_tool : response_body.at("tools")) {
            json chatcmpl_tool;

            const std::string type = common_oaicompat_json_value(resp_tool, "type", std::string());
            if (type != "function") {
                // Non-function Responses tools have no Chat Completions equivalent.
                LOG_WRN("unsupported Responses tool type '%s' skipped\n", type.c_str());
                continue;
            }
            resp_tool.erase("type");
            chatcmpl_tool["type"] = "function";

            if (!resp_tool.contains("strict")) {
                resp_tool["strict"] = true;
            }
            chatcmpl_tool["function"] = resp_tool;
            chatcmpl_tools.push_back(chatcmpl_tool);
        }
        chatcmpl_body.erase("tools");
        if (!chatcmpl_tools.empty()) {
            chatcmpl_body["tools"] = chatcmpl_tools;
        }
    }

    if (response_body.contains("max_output_tokens")) {
        chatcmpl_body.erase("max_output_tokens");
        chatcmpl_body["max_tokens"] = response_body["max_output_tokens"];
    }

    return chatcmpl_body;
}

json common_oaicompat_usage_json_chat(const common_oaicompat_usage & usage) {
    return json {
        {"completion_tokens", usage.n_decoded},
        {"prompt_tokens",     usage.n_prompt_tokens},
        {"total_tokens",      usage.n_prompt_tokens + usage.n_decoded},
        {"prompt_tokens_details", json { {"cached_tokens", usage.n_prompt_tokens_cache} }},
    };
}

json common_oaicompat_usage_json_responses(const common_oaicompat_usage & usage) {
    return json {
        {"input_tokens",  usage.n_prompt_tokens},
        {"output_tokens", usage.n_decoded},
        {"total_tokens",  usage.n_prompt_tokens + usage.n_decoded},
        {"input_tokens_details", json { {"cached_tokens", usage.n_prompt_tokens_cache} }},
    };
}

bool common_oaicompat_response_should_emit_text_output(const common_chat_msg & msg) {
    return msg.tool_calls.empty() && !msg.content.empty();
}

json common_chat_msg_diff_to_json_oaicompat(const common_chat_msg_diff & diff) {
    json delta = json::object();
    if (!diff.reasoning_content_delta.empty()) {
        delta["reasoning_content"] = diff.reasoning_content_delta;
    }
    if (!diff.content_delta.empty()) {
        delta["content"] = diff.content_delta;
    }
    if (diff.tool_call_index != std::string::npos) {
        json tool_call;
        tool_call["index"] = diff.tool_call_index;
        if (!diff.tool_call_delta.id.empty()) {
            tool_call["id"]   = diff.tool_call_delta.id;
            tool_call["type"] = "function";
        }
        if (!diff.tool_call_delta.name.empty() || !diff.tool_call_delta.arguments.empty()) {
            json function = json::object();
            if (!diff.tool_call_delta.name.empty()) {
                function["name"] = diff.tool_call_delta.name;
            }
            if (!diff.tool_call_delta.arguments.empty()) {
                function["arguments"] = diff.tool_call_delta.arguments;
            }
            tool_call["function"] = function;
        }
        delta["tool_calls"] = json::array({ tool_call });
    }
    return delta;
}

json common_oaicompat_build_chat_completion(
        const common_oaicompat_chat_completion_params & params,
        const common_chat_msg & msg) {
    common_chat_msg response_msg = msg;
    if (response_msg.role.empty()) {
        response_msg.role = "assistant";
    }

    json choice {
        {"finish_reason", params.finish_reason},
        {"index", params.index},
        {"message", response_msg.to_json_oaicompat()},
    };
    choice["logprobs"] = params.logprobs;

    const std::time_t created = params.created == 0 ? std::time(nullptr) : params.created;
    return json {
        {"choices",            json::array({choice})},
        {"created",            created},
        {"model",              params.model},
        {"system_fingerprint", params.system_fingerprint},
        {"object",             "chat.completion"},
        {"usage",              common_oaicompat_usage_json_chat(params.usage)},
        {"id",                 params.id},
    };
}

json common_oaicompat_build_responses_response(
        const common_oaicompat_responses_params & params,
        const common_chat_msg & msg,
        const std::function<std::string()> & make_id_suffix) {
    std::vector<json> output;

    if (!msg.reasoning_content.empty()) {
        output.push_back(json {
            {"id",      "rs_" + make_id_suffix()},
            {"summary", json::array()},
            {"type",    "reasoning"},
            {"content", json::array({ json {
                {"text", msg.reasoning_content},
                {"type", "reasoning_text"},
            }})},
            {"encrypted_content", ""},
            {"status",            "completed"},
        });
    }

    if (common_oaicompat_response_should_emit_text_output(msg)) {
        output.push_back(json {
            {"content", json::array({ json {
                {"type",        "output_text"},
                {"annotations", json::array()},
                {"logprobs",    json::array()},
                {"text",        msg.content},
            }})},
            {"id",     "msg_" + make_id_suffix()},
            {"role",   msg.role.empty() ? "assistant" : msg.role},
            {"status", "completed"},
            {"type",   "message"},
        });
    }

    for (const common_chat_tool_call & tool_call : msg.tool_calls) {
        const std::string id = tool_call.id.empty() ? make_id_suffix() : tool_call.id;
        output.push_back(json {
            {"type",      "function_call"},
            {"status",    "completed"},
            {"id",        "fc_" + id},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + id},
            {"name",      tool_call.name},
        });
    }

    const std::time_t created = params.created == 0 ? std::time(nullptr) : params.created;
    json response = json {
        {"completed_at", created},
        {"created_at",   created},
        {"id",           params.id},
        {"model",        params.model},
        {"object",       "response"},
        {"output",       output},
        {"status",       params.limit_stop ? "incomplete" : "completed"},
        {"usage",        common_oaicompat_usage_json_responses(params.usage)},
    };
    if (params.limit_stop) {
        response["incomplete_details"] = json { {"reason", "max_output_tokens"} };
    }
    return response;
}

json common_oaicompat_build_chat_stream_chunk(
        const common_oaicompat_chat_stream_state & state,
        const json & delta,
        const json & finish_reason,
        const json & usage,
        const json & logprobs) {
    json choice {
        {"finish_reason", finish_reason},
        {"index", state.index},
        {"delta", delta},
    };
    if (!logprobs.is_null()) {
        choice["logprobs"] = logprobs;
    }
    json chunk {
        {"choices", json::array({choice})},
        {"created",            state.created},
        {"id",                 state.id},
        {"model",              state.model},
        {"system_fingerprint", state.system_fingerprint},
        {"object",             "chat.completion.chunk"},
    };
    if (!usage.is_null()) {
        chunk["usage"] = usage;
    }
    return chunk;
}

json common_oaicompat_build_chat_stream_usage_chunk(
        const common_oaicompat_chat_stream_state & state,
        const json & usage) {
    return json {
        {"choices",            json::array()},
        {"created",            state.created},
        {"id",                 state.id},
        {"model",              state.model},
        {"system_fingerprint", state.system_fingerprint},
        {"object",             "chat.completion.chunk"},
        {"usage",              usage},
    };
}

static json common_oaicompat_response_sse(const char * event, json data) {
    data["type"] = event;
    return json {
        {"event", event},
        {"data",  std::move(data)},
    };
}

std::vector<json> common_oaicompat_build_response_partial_events(
        common_oaicompat_response_stream_state & state,
        int n_decoded,
        const std::vector<common_chat_msg_diff> & diffs) {
    std::vector<json> events;

    if (!state.oai_resp_created) {
        events.push_back(common_oaicompat_response_sse("response.created", json {
            {"response", json {
                {"id",     state.response_id},
                {"object", "response"},
                {"status", "in_progress"},
            }},
        }));
        events.push_back(common_oaicompat_response_sse("response.in_progress", json {
            {"response", json {
                {"id",     state.response_id},
                {"object", "response"},
                {"status", "in_progress"},
            }},
        }));
        state.oai_resp_created = true;
    } else if (state.is_progress) {
        events.push_back(common_oaicompat_response_sse("response.in_progress", json {
            {"response", json {
                {"id",     state.response_id},
                {"object", "response"},
                {"status", "in_progress"},
            }},
        }));
    }

    (void) n_decoded;

    for (const common_chat_msg_diff & diff : diffs) {
        if (!diff.reasoning_content_delta.empty()) {
            if (!state.reasoning_started) {
                events.push_back(common_oaicompat_response_sse("response.output_item.added", json {
                    {"item", json {
                        {"id",                state.reasoning_id},
                        {"summary",           json::array()},
                        {"type",              "reasoning"},
                        {"content",           json::array()},
                        {"encrypted_content", ""},
                        {"status",            "in_progress"},
                    }},
                }));
                state.reasoning_started = true;
            }
            events.push_back(common_oaicompat_response_sse("response.reasoning_text.delta", json {
                {"delta",   diff.reasoning_content_delta},
                {"item_id", state.reasoning_id},
            }));
        }

        if (!state.tool_calls_enabled && !diff.content_delta.empty()) {
            if (!state.text_started) {
                events.push_back(common_oaicompat_response_sse("response.output_item.added", json {
                    {"item", json {
                        {"content", json::array()},
                        {"id",      state.message_id},
                        {"role",    "assistant"},
                        {"status",  "in_progress"},
                        {"type",    "message"},
                    }},
                }));
                events.push_back(common_oaicompat_response_sse("response.content_part.added", json {
                    {"item_id", state.message_id},
                    {"part", json {
                        {"type", "output_text"},
                        {"text", ""},
                    }},
                }));
                state.text_started = true;
            }
            events.push_back(common_oaicompat_response_sse("response.output_text.delta", json {
                {"item_id", state.message_id},
                {"delta",   diff.content_delta},
            }));
        }

        if (!diff.tool_call_delta.name.empty()) {
            state.current_function_id = diff.tool_call_delta.id.empty()
                ? ("call_" + std::to_string(diff.tool_call_index))
                : diff.tool_call_delta.id;
            events.push_back(common_oaicompat_response_sse("response.output_item.added", json {
                {"item", json {
                    {"id",        "fc_" + state.current_function_id},
                    {"arguments", ""},
                    {"call_id",   "call_" + state.current_function_id},
                    {"name",      diff.tool_call_delta.name},
                    {"type",      "function_call"},
                    {"status",    "in_progress"},
                }},
            }));
        }

        if (!diff.tool_call_delta.arguments.empty()) {
            events.push_back(common_oaicompat_response_sse("response.function_call_arguments.delta", json {
                {"delta",   diff.tool_call_delta.arguments},
                {"item_id", "fc_" + state.current_function_id},
            }));
        }
    }

    return events;
}

std::vector<json> common_oaicompat_build_response_final_events(
        common_oaicompat_response_stream_state & state,
        const common_chat_msg & msg,
        const common_oaicompat_usage & usage) {
    std::vector<json> events;
    std::vector<json> output;
    const bool emit_text_output = common_oaicompat_response_should_emit_text_output(msg);
    bool malformed_tool_call = false;
    for (const common_chat_tool_call & tool_call : msg.tool_calls) {
        const json arguments = json::parse(tool_call.arguments, nullptr, false);
        if (tool_call.name.empty() || arguments.is_discarded() || !arguments.is_object()) {
            malformed_tool_call = true;
            break;
        }
    }
    const bool complete_tool_calls = !state.limit_stop && !malformed_tool_call;

    if (!msg.reasoning_content.empty()) {
        const json output_item = json {
            {"id",      state.reasoning_id},
            {"summary", json::array()},
            {"type",    "reasoning"},
            {"content", json::array({ json {
                {"text", msg.reasoning_content},
                {"type", "reasoning_text"},
            }})},
            {"encrypted_content", ""},
        };
        events.push_back(common_oaicompat_response_sse("response.output_item.done", json {
            {"item", output_item},
        }));
        output.push_back(output_item);
    }

    if (emit_text_output) {
        if (!state.text_started) {
            events.push_back(common_oaicompat_response_sse("response.output_item.added", json {
                {"item", json {
                    {"content", json::array()},
                    {"id",      state.message_id},
                    {"role",    "assistant"},
                    {"status",  "in_progress"},
                    {"type",    "message"},
                }},
            }));
            events.push_back(common_oaicompat_response_sse("response.content_part.added", json {
                {"item_id", state.message_id},
                {"part", json {
                    {"type", "output_text"},
                    {"text", ""},
                }},
            }));
        }

        events.push_back(common_oaicompat_response_sse("response.output_text.done", json {
            {"item_id", state.message_id},
            {"text",    msg.content},
        }));

        const json content_part = json {
            {"type",        "output_text"},
            {"annotations", json::array()},
            {"logprobs",    json::array()},
            {"text",        msg.content},
        };
        events.push_back(common_oaicompat_response_sse("response.content_part.done", json {
            {"item_id", state.message_id},
            {"part",    content_part},
        }));

        const json output_item = json {
            {"type",    "message"},
            {"status",  "completed"},
            {"id",      state.message_id},
            {"content", json::array({ content_part })},
            {"role",    msg.role.empty() ? "assistant" : msg.role},
        };
        events.push_back(common_oaicompat_response_sse("response.output_item.done", json {
            {"item", output_item},
        }));
        output.push_back(output_item);
    }

    for (const common_chat_tool_call & tool_call : msg.tool_calls) {
        const std::string id = tool_call.id.empty() ? state.current_function_id : tool_call.id;
        const json output_item = json {
            {"type",      "function_call"},
            {"status",    complete_tool_calls ? "completed" : "incomplete"},
            {"id",        "fc_" + id},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + id},
            {"name",      tool_call.name},
        };
        if (complete_tool_calls) {
            events.push_back(common_oaicompat_response_sse("response.function_call_arguments.done",
                                                           json{
                                                               { "item_id",   "fc_" + id          },
                                                               { "arguments", tool_call.arguments },
            }));
            events.push_back(common_oaicompat_response_sse("response.output_item.done", json {
                {"item", output_item},
            }));
        }
        output.push_back(output_item);
    }

    const char * response_status = malformed_tool_call ? "failed" : state.limit_stop ? "incomplete" : "completed";
    json response = json {
        {"id",         state.response_id},
        {"object",     "response"},
        {"created_at", state.created},
        {"status",     response_status},
        {"model",      state.model},
        {"output",     output},
        {"usage",      common_oaicompat_usage_json_responses(usage)},
    };
    if (malformed_tool_call) {
        response["error"] = json {
            {"type",    "server_error"},
            {"code",    "invalid_tool_call"},
            {"message", "Model emitted malformed function-call arguments."},
        };
    } else if (state.limit_stop) {
        response["incomplete_details"] = json { {"reason", "max_output_tokens"} };
    }
    events.push_back(common_oaicompat_response_sse(
        malformed_tool_call ? "response.failed" : state.limit_stop ? "response.incomplete" : "response.completed",
        json { {"response", response} }));

    return events;
}
