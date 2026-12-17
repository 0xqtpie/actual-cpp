#pragma once

#include "common.h"
#include "json.h"
#include "laya-decision.h"

#include <functional>
#include <memory>
#include <mutex>
#include <string>

struct common_params;

// Laya decision-model adapter for actual-server. Loads the GGUF without a llama
// model load and answers chat / responses requests from laya_decide.
struct aci_laya {
    std::unique_ptr<laya_model, decltype(&laya_model_free)> model;
    std::unique_ptr<laya_context, decltype(&laya_free)> context;
    std::mutex mutex;

    explicit aci_laya(const common_params & params, bool use_gpu);

    // `body` is an OpenAI chat-completions or responses request (responses
    // selected with __aci_response_format == "responses"). When `on_event` is
    // set the request runs in streaming mode and every stream event (its
    // serialized JSON) is passed to it; returning false cancels. Returns the
    // final JSON response body, or {"error": ...}.
    common_json chat(const common_json & body,
                     const std::function<bool(const std::string &)> & on_event,
                     const std::function<bool()> & should_stop);
};

bool aci_laya_model_file(const char * path);

// The single text input of a laya chat / responses request (validates the
// request shape; throws std::invalid_argument on unsupported requests).
std::string aci_laya_request_text(const common_json & body, bool responses);
