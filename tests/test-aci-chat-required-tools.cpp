#ifdef NDEBUG
#undef NDEBUG
#endif

#include "aci-chat.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>

using json = nlohmann::ordered_json;

struct callback_state {
    int keepalives = 0;
    int cancel_after_keepalives = 0;
};

static bool stream_callback(
        enum aci_delta_type type,
        const char * /* text */,
        int /* tool_index */,
        const char * /* tool_id */,
        void * user_data) {
    auto * state = static_cast<callback_state *>(user_data);
    if (type == ACI_DELTA_KEEPALIVE) {
        state->keepalives++;
        if (state->cancel_after_keepalives > 0 &&
                state->keepalives >= state->cancel_after_keepalives) {
            return false;
        }
    }
    return true;
}

static void usage(const char * argv0) {
    std::fprintf(stderr,
            "usage: %s -m MODEL [--ctx N] [--ngl N] [--threads N] "
            "[--max-tokens N] [--cancel-after-keepalives N]\n",
            argv0);
}

int main(int argc, char ** argv) {
    std::string model_path;
    int n_ctx = 512;
    int n_gpu_layers = 99;
    int n_threads = 4;
    int max_tokens = -1;
    int cancel_after_keepalives = 0;

    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (std::strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
            n_ctx = std::stoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--ngl") == 0 && i + 1 < argc) {
            n_gpu_layers = std::stoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            n_threads = std::stoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            max_tokens = std::stoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--cancel-after-keepalives") == 0 && i + 1 < argc) {
            cancel_after_keepalives = std::stoi(argv[++i]);
        } else {
            usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty()) {
        usage(argv[0]);
        return 1;
    }

    ggml_backend_load_all();
    llama_backend_init();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), model_params);
    if (!model) {
        std::fprintf(stderr, "failed to load model: %s\n", model_path.c_str());
        llama_backend_free();
        return 1;
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = (uint32_t)n_ctx;
    ctx_params.n_batch = 128;
    ctx_params.n_ubatch = 128;
    ctx_params.n_seq_max = 1;
    ctx_params.n_threads = n_threads;
    ctx_params.n_threads_batch = n_threads;
    llama_context * ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        std::fprintf(stderr, "failed to create context\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    aci_session * session = aci_session_init(model, ctx, 0);
    if (!session) {
        std::fprintf(stderr, "failed to create aci session\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    json req = {
        {"messages", json::array({{
            {"role", "user"},
            {"content", "Call get_weather for Boston using celsius. Do not explain."},
        }})},
        {"temperature", 0.0},
        {"tools", json::array({{
            {"type", "function"},
            {"function", {
                {"name", "get_weather"},
                {"description", "Get the current weather for a city."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"location", {{"type", "string"}}},
                        {"unit", {{"type", "string"}, {"enum", json::array({"celsius", "fahrenheit"})}}},
                    }},
                    {"required", json::array({"location", "unit"})},
                    {"additionalProperties", false},
                }},
            }},
        }})},
        {"tool_choice", "required"},
    };
    if (max_tokens >= 0) {
        req["max_tokens"] = max_tokens;
    }

    callback_state state;
    state.cancel_after_keepalives = cancel_after_keepalives;

    const std::string request_text = req.dump();
    const auto start = std::chrono::steady_clock::now();
    const char * response_ptr = aci_session_chat(session, request_text.c_str(), stream_callback, &state);
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start).count();

    if (!response_ptr) {
        std::fprintf(stderr, "aci_session_chat returned null\n");
        aci_session_free(session);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const std::string response_text(response_ptr);
    aci_str_free(response_ptr);

    json response = json::parse(response_text);
    if (response.contains("error")) {
        std::fprintf(stderr, "aci_session_chat error: %s\n", response.dump(2).c_str());
        aci_session_free(session);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const std::string finish_reason =
        response["choices"][0].value("finish_reason", std::string());

    if (cancel_after_keepalives > 0) {
        assert(state.keepalives >= cancel_after_keepalives);
        assert(finish_reason == "cancelled");
    } else {
        assert(finish_reason == "tool_calls" || finish_reason == "length" || finish_reason == "stop");
    }

    std::fprintf(stdout,
            "finish_reason=%s keepalives=%d elapsed_ms=%lld model=%s\n",
            finish_reason.c_str(),
            state.keepalives,
            (long long)elapsed_ms,
            model_path.c_str());

    aci_session_free(session);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
