#include "aci-laya.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "oaicompat.h"
#include "server-common.h"

bool aci_laya_model_file(const char * path) {
    gguf_init_params params {};
    params.no_alloc = true;
    gguf_context_ptr meta(gguf_init_from_file(path, params));
    if (!meta) return false;
    const auto key = gguf_find_key(meta.get(), "general.architecture");
    return key >= 0 && gguf_get_kv_type(meta.get(), key) == GGUF_TYPE_STRING &&
        std::string(gguf_get_val_str(meta.get(), key)) == "laya";
}

aci_laya::aci_laya(const aci_batcher_params & params)
    : model(nullptr, laya_model_free), context(nullptr, laya_free) {
    if ((params.rpc_servers && params.rpc_servers[0]) ||
            (params.mmproj_path && params.mmproj_path[0]) ||
            (params.mtp_draft_path && params.mtp_draft_path[0])) {
        throw std::invalid_argument("Laya does not support RPC, projectors, or speculative decoding");
    }
    model.reset(laya_model_load_from_file(params.model_path, params.n_gpu_layers != 0));
    context.reset(laya_init(model.get(), std::max(1, params.n_threads)));
}

static std::string laya_request_text(const common_json & body, bool responses) {
    for (const char * key : {"tools", "stop", "logprobs", "top_logprobs", "logit_bias", "previous_response_id"}) {
        if (body.contains(key) && !body[key].is_null() && body[key] != false && !body[key].empty()) {
            throw std::invalid_argument(std::string("Laya does not support ") + key);
        }
    }
    if (body.value("n", 1) != 1) throw std::invalid_argument("Laya supports n=1 only");
    if (body.contains("response_format") && body["response_format"].is_object() &&
            body["response_format"].value("type", "text") == "json_schema") {
        throw std::invalid_argument("Laya has a fixed decision result schema; arbitrary output schemas are unsupported");
    }
    if (body.contains("text") && body["text"].is_object() &&
            body["text"].contains("format") && body["text"]["format"].is_object() &&
            body["text"]["format"].value("type", "text") == "json_schema") {
        throw std::invalid_argument("Laya has a fixed decision result schema; arbitrary output schemas are unsupported");
    }
    if (body.contains("instructions") && !body["instructions"].is_null() && body["instructions"] != "") {
        throw std::invalid_argument("put Laya instructions in each decision question");
    }
    const auto & messages = body.at(responses ? "input" : "messages");
    if (responses && messages.is_string()) return messages.get<std::string>();
    if (!messages.is_array() || messages.size() != 1 || messages[0].value("role", "") != "user") {
        throw std::invalid_argument("Laya expects one user message containing a state/questions JSON object");
    }
    const auto & content = messages[0].at("content");
    if (content.is_string()) return content.get<std::string>();
    if (!content.is_array() || content.size() != 1 ||
            content[0].value("type", "") != (responses ? "input_text" : "text")) {
        throw std::invalid_argument("Laya accepts a single text content part");
    }
    return content[0].at("text").get<std::string>();
}

common_json aci_laya::chat(const common_json & body, aci_stream_callback callback, void * data,
                         const std::function<bool()> & should_stop) {
    const bool responses = body.value("__aci_response_format", "") == "responses";
    const auto text = laya_request_text(body, responses);
    if (text.size() > 65536) throw std::invalid_argument("Laya input exceeds 64 KiB");
    const auto request = common_json::parse(text);
    laya_validate_request(request);
    common_json result;
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (should_stop()) return {{"error", "aborted"}};
        result = laya_decide(model.get(), context.get(), request);
    }
    if (should_stop()) return {{"error", "aborted"}};
    common_chat_msg message;
    message.role = "assistant";
    message.content = common_json{{"answers", result["answers"]}}.dump();
    const common_oaicompat_usage usage {result["input_tokens"].get<int>(), 0, 0};
    const auto name = body.value("model", std::string("laya-multilingual"));
    const auto id = std::string(responses ? "resp_" : "chatcmpl-") + random_string();
    const auto created = std::time(nullptr);
    if (!callback) {
        if (responses) {
            common_oaicompat_responses_params params;
            params.id = id; params.model = name; params.created = created; params.usage = usage;
            return common_oaicompat_build_responses_response(params, message, random_string);
        }
        common_oaicompat_chat_completion_params params;
        params.id = id; params.model = name; params.created = created; params.usage = usage;
        return common_oaicompat_build_chat_completion(params, message);
    }
    const auto emit = [&](const common_json & event) {
        if (should_stop()) return false;
        const auto payload = event.dump();
        return callback(ACI_DELTA_JSON_EVENT, payload.c_str(), -1, nullptr, data);
    };
    if (responses) {
        common_oaicompat_response_stream_state state;
        state.model = name; state.response_id = id; state.created = created;
        state.message_id = "msg_" + random_string();
        state.reasoning_id = "rs_" + random_string();
        common_chat_msg_diff diff;
        diff.content_delta = message.content;
        for (const auto & event : common_oaicompat_build_response_partial_events(state, 1, {diff})) {
            if (!emit(event)) return {{"error", "aborted"}};
        }
        for (const auto & event : common_oaicompat_build_response_final_events(state, message, usage)) {
            if (!emit(event)) return {{"error", "aborted"}};
        }
    } else {
        common_oaicompat_chat_stream_state state;
        state.id = id; state.model = name; state.created = created;
        if (!emit(common_oaicompat_build_chat_stream_chunk(state, {{"role", "assistant"}, {"content", message.content}}, nullptr)) ||
                !emit(common_oaicompat_build_chat_stream_chunk(state, common_json::object(), "stop"))) return {{"error", "aborted"}};
        if (body.contains("stream_options") && body["stream_options"].is_object() &&
                body["stream_options"].value("include_usage", false) &&
                !emit(common_oaicompat_build_chat_stream_usage_chunk(state, common_oaicompat_usage_json_chat(usage)))) {
            return {{"error", "aborted"}};
        }
    }
    return {{"ok", true}};
}
