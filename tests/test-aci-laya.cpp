#include "aci-chat.h"
#include "ggml-backend.h"
#include "laya-decision.h"
#include <fstream>
#include <future>
#include <iostream>
#include <stdexcept>

using json = nlohmann::ordered_json;

static void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

static json call(aci_batcher * batcher, const json & request, aci_stream_callback callback = nullptr, void * data = nullptr) {
    const auto text = request.dump();
    const char * raw = aci_batcher_chat(batcher, text.c_str(), callback, data);
    require(raw, "null FFI response");
    const std::string owned(raw);
    aci_str_free(raw);
    return json::parse(owned);
}

static bool capture(aci_delta_type kind, const char * text, int32_t, const char *, void * data) {
    require(kind == ACI_DELTA_JSON_EVENT, "unexpected event kind");
    static_cast<std::vector<json> *>(data)->push_back(json::parse(text));
    return true;
}

int main(int argc, char ** argv) {
    try {
        require(argc == 3 || (argc == 4 && std::string(argv[3]) == "--gpu"),
                "usage: test-aci-laya MODEL FIXTURE [--gpu]");
        const bool gpu = argc == 4;
        std::ifstream file(argv[2]);
        json fixture;
        file >> fixture;
        const json payload = {{"state", fixture.at("state")}, {"questions", fixture.at("questions")}};
        ggml_backend_load_all();
        require(!gpu || ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) ||
                ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU), "GPU backend unavailable");
        aci_batcher_params params {};
        params.model_path = argv[1];
        params.n_gpu_layers = gpu ? -1 : 0;
        params.n_threads = 4;
        params.n_threads_batch = 4;
        params.n_parallel = 1;
        params.n_batch = 1024;
        params.n_ubatch = 1024;
        std::unique_ptr<aci_batcher, decltype(&aci_batcher_free)> batcher(aci_batcher_init(&params), aci_batcher_free);
        require(batcher != nullptr, "load returned null");
        if (const char * error = aci_batcher_last_error(batcher.get())) throw std::runtime_error(error);
        require(aci_batcher_context_length(batcher.get()) == 1024, "wrong context limit");
        require(!aci_batcher_supports_vision(batcher.get()), "unexpected vision support");
        require(aci_batcher_is_decision_model(batcher.get()), "missing decision model capability");
        require(aci_batcher_count_text_tokens(batcher.get(), "hello   <mask>world") == 3, "mask whitespace consumed trailing text");
        require(aci_batcher_count_text_tokens(batcher.get(), "hello\t<mask>world") == 3, "mask tab handling differs from reference");
        require(aci_batcher_count_text_tokens(batcher.get(), "hello world") > 0, "token counting failed");
        json request = {{"model", "laya-multilingual"}, {"messages", json::array({{{"role", "user"}, {"content", payload.dump()}}})}};
        const auto response = call(batcher.get(), request);
        require(!response.contains("error"), response.dump().c_str());
        const auto answer = json::parse(response.at("choices")[0].at("message").at("content").get<std::string>());
        require(answer.contains("answers"), "missing decisions");
        require(response.at("usage").at("completion_tokens") == 0, "decision model must not report generated tokens");
        std::vector<json> events;
        request["stream_options"] = {{"include_usage", true}};
        require(call(batcher.get(), request, capture, &events).value("ok", false), "chat stream failed");
        require(events.size() == 3, "chat stream event count");
        require(events[0].at("choices")[0].at("delta").at("content") == response.at("choices")[0].at("message").at("content"), "stream content differs");
        require(events.back().at("usage").at("completion_tokens") == 0, "stream usage differs");
        const json responses_request = {{"model", "laya-multilingual"}, {"input", payload.dump()}, {"__aci_response_format", "responses"}};
        const auto responses = call(batcher.get(), responses_request);
        require(responses.value("object", "") == "response", "invalid Responses object");
        events.clear();
        require(call(batcher.get(), responses_request, capture, &events).value("ok", false), "Responses stream failed");
        require(events.front().at("event") == "response.created", "missing created event");
        require(events.back().at("event") == "response.completed", "missing terminal event");
        const auto reject = [&](json bad) {
            require(call(batcher.get(), bad).contains("error"), "unsupported request accepted");
        };
        auto bad = responses_request;
        bad["text"] = {{"format", {{"type", "json_schema"}}}};
        reject(bad);
        bad = responses_request;
        bad["previous_response_id"] = "resp_previous";
        reject(bad);
        bad = request;
        bad["tools"] = json::array({{{"type", "function"}}});
        reject(bad);
        auto bad_payload = payload;
        bad_payload["questions"].begin().value()["type"] = "unknown";
        bad["messages"][0]["content"] = bad_payload.dump();
        bad.erase("tools");
        reject(bad);
        bad_payload = payload;
        bad_payload["state"] = std::string(65537, 'x');
        bad["messages"][0]["content"] = bad_payload.dump();
        reject(bad);
        std::string long_state;
        for (int i = 0; i < 1500; ++i) long_state += "hello ";
        bad_payload["state"] = long_state;
        bad["messages"][0]["content"] = bad_payload.dump();
        reject(bad);
        require(call(batcher.get(), request, [](aci_delta_type, const char *, int32_t, const char *, void *) { return false; }).contains("error"), "stream cancellation ignored");
        auto first = std::async(std::launch::async, [&] { return call(batcher.get(), request); });
        auto second = std::async(std::launch::async, [&] { return call(batcher.get(), request); });
        require(first.get().at("choices") == second.get().at("choices"), "concurrent results differ");
        request["messages"][0]["content"] = "not JSON";
        require(call(batcher.get(), request).contains("error"), "invalid JSON accepted");
        request["messages"][0]["content"] = json{{"state", "x"}, {"questions", json::object()}}.dump();
        require(call(batcher.get(), request).contains("error"), "empty questions accepted");
        const auto text = responses_request.dump();
        const char * aborted = aci_batcher_chat_with_abort(batcher.get(), text.c_str(), nullptr, nullptr,
            [](void *) { return true; }, nullptr);
        require(aborted, "null abort result");
        const auto abort_result = json::parse(aborted);
        aci_str_free(aborted);
        require(abort_result.value("error", "") == "aborted", "abort ignored");
        std::cout << "Laya batcher: chat, Responses, streaming, concurrency, validation, and abort passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
