#pragma once

#include "chat.h"

#include "nlohmann/json.hpp"

#include <ctime>
#include <functional>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

struct common_oaicompat_usage {
    int n_prompt_tokens       = 0;
    int n_decoded             = 0;
    int n_prompt_tokens_cache = 0;
};

struct common_oaicompat_chat_completion_params {
    std::string id;
    std::string model;
    std::string system_fingerprint;
    std::string finish_reason = "stop";
    std::time_t created = 0;
    int index = 0;
    json logprobs = nullptr;
    common_oaicompat_usage usage;
};

struct common_oaicompat_responses_params {
    std::string id;
    std::string model;
    std::time_t created = 0;
    common_oaicompat_usage usage;
    // Generation stopped at the output-token limit rather than a natural
    // stop; the response reports status "incomplete" per the OpenResponses
    // spec instead of pretending it finished.
    bool limit_stop = false;
};

struct common_oaicompat_chat_stream_state {
    std::string id;
    std::string model;
    std::string system_fingerprint;
    std::time_t created = 0;
    int index = 0;
};

struct common_oaicompat_response_stream_state {
    std::string model;
    std::string response_id;
    std::string reasoning_id;
    std::string message_id;
    std::string current_function_id;
    std::time_t created = 0;
    bool reasoning_started = false;
    bool text_started = false;
    bool tool_calls_enabled = false;
    // See common_oaicompat_responses_params::limit_stop; the terminal event
    // becomes "response.incomplete" instead of "response.completed".
    bool limit_stop = false;
    bool oai_resp_created = false;
    bool is_progress      = false;
};

json common_oaicompat_usage_json_chat(const common_oaicompat_usage & usage);

json common_oaicompat_usage_json_responses(const common_oaicompat_usage & usage);

bool common_oaicompat_response_should_emit_text_output(const common_chat_msg & msg);

json common_oaicompat_responses_to_chat_completions(const json & response_body);

json common_chat_msg_diff_to_json_oaicompat(const common_chat_msg_diff & diff);

json common_oaicompat_build_chat_completion(
        const common_oaicompat_chat_completion_params & params,
        const common_chat_msg & msg);

json common_oaicompat_build_responses_response(
        const common_oaicompat_responses_params & params,
        const common_chat_msg & msg,
        const std::function<std::string()> & make_id_suffix);

json common_oaicompat_build_chat_stream_chunk(
        const common_oaicompat_chat_stream_state & state,
        const json & delta,
        const json & finish_reason,
        const json & usage = nullptr,
        const json & logprobs = nullptr);

json common_oaicompat_build_chat_stream_usage_chunk(
        const common_oaicompat_chat_stream_state & state,
        const json & usage);

std::vector<json> common_oaicompat_build_response_partial_events(
        common_oaicompat_response_stream_state & state,
        int n_decoded,
        const std::vector<common_chat_msg_diff> & diffs);

std::vector<json> common_oaicompat_build_response_final_events(
        common_oaicompat_response_stream_state & state,
        const common_chat_msg & msg,
        const common_oaicompat_usage & usage);
