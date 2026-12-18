#include "actual-laya.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "server-common.h"
#include "server-task.h"

bool aci_laya_model_file(const char * path) {
    if (path == nullptr || path[0] == '\0') {
        return false; // -hf / docker: no local path yet
    }
    gguf_init_params params {};
    params.no_alloc = true;
    gguf_context_ptr meta(gguf_init_from_file(path, params));
    if (!meta) return false;
    const auto key = gguf_find_key(meta.get(), "general.architecture");
    return key >= 0 && gguf_get_kv_type(meta.get(), key) == GGUF_TYPE_STRING &&
        std::string(gguf_get_val_str(meta.get(), key)) == "laya";
}

aci_laya::aci_laya(const common_params & params, bool use_gpu)
    : model(nullptr, laya_model_free), context(nullptr, laya_free) {
    model.reset(laya_model_load_from_file(params.model.path.c_str(), use_gpu));
    context.reset(laya_init(model.get(), std::max(1, params.cpuparams.n_threads)));
}

std::string aci_laya_request_text(const common_json & body, bool responses) {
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

common_json aci_laya::chat(const common_json & body,
                           const std::function<bool(const std::string &)> & on_event,
                           const std::function<bool()> & should_stop) {
    const bool responses = body.value("__aci_response_format", "") == "responses";
    const auto text = aci_laya_request_text(body, responses);
    if (text.size() > 65536) throw std::invalid_argument("Laya input exceeds 64 KiB");
    const auto request = laya_json::parse(text);
    laya_validate_request(request);
    laya_json result;
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (should_stop()) return {{"error", "aborted"}};
        result = laya_decide(model.get(), context.get(), request);
    }
    if (should_stop()) return {{"error", "aborted"}};
    common_chat_msg message;
    message.role = "assistant";
    message.content = laya_json{{"answers", result["answers"]}}.dump();
    const auto name = body.value("model", std::string("laya-multilingual"));
    // the answer is one complete message: format it with the server's own result builders
    server_task_result_cmpl_final final;
    final.index                 = 0;
    final.stream                = on_event != nullptr;
    final.include_usage         = body.contains("stream_options") && body["stream_options"].is_object() &&
                                  body["stream_options"].value("include_usage", false);
    final.truncated             = false;
    final.n_decoded             = 0;
    final.n_prompt_tokens       = result["input_tokens"].get<int>();
    final.n_prompt_tokens_cache = 0;
    final.n_tokens_cached       = 0;
    final.has_new_line          = false;
    final.stop                  = STOP_TYPE_EOS;
    final.post_sampling_probs   = false;
    final.oaicompat_model       = name;
    final.oaicompat_cmpl_id     = "chatcmpl-" + random_string();
    final.oaicompat_msg         = message;
    final.oai_resp_id           = "resp_" + random_string();
    final.oai_resp_message_id   = "msg_" + random_string();
    if (!on_event) {
        return responses ? final.to_json_oaicompat_resp() : final.to_json_oaicompat_chat();
    }
    server_task_result_cmpl_partial partial;
    partial.index                 = 0;
    partial.n_decoded             = 1;
    partial.n_prompt_tokens       = final.n_prompt_tokens;
    partial.n_prompt_tokens_cache = 0;
    partial.post_sampling_probs   = false;
    partial.oaicompat_model       = name;
    partial.oaicompat_cmpl_id     = final.oaicompat_cmpl_id;
    partial.oai_resp_id           = final.oai_resp_id;
    partial.oai_resp_message_id   = final.oai_resp_message_id;
    partial.oaicompat_msg_diffs.emplace_back();
    partial.oaicompat_msg_diffs.back().content_delta = message.content;
    const common_json head = responses ? partial.to_json_oaicompat_resp() : partial.to_json_oaicompat_chat();
    const common_json tail = responses ? final.to_json_oaicompat_resp_stream() : final.to_json_oaicompat_chat_stream();
    for (const auto * events : {&head, &tail}) {
        for (const auto & event : *events) {
            if (should_stop() || !on_event(event.dump())) return {{"error", "aborted"}};
        }
    }
    return {{"ok", true}};
}
