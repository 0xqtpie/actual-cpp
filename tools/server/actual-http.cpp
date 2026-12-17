#include "actual-http.h"
#include "actual-engine.h"
#include "actual-laya.h"
#include "actual-policy.h"

#include "common.h"
#include "laya-decision.h"
#include "log.h"
#include "server-common.h"
#include "server-stream.h"

#include <algorithm>
#include <csignal>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

// ---------------------------------------------------------------------------
// POST /v1/responses/compact
// ---------------------------------------------------------------------------

server_http_context::handler_t aci_server_compact_handler(std::shared_ptr<aci_responses_store> store) {
    return [store = std::move(store)](const server_http_req & req) -> server_http_res_ptr {
        auto res = std::make_unique<server_http_res>();
        try {
            const json body = json::parse(req.body);
            auto lookup = [&store](const std::string & id, json & input, json & output) {
                return store && store->get(id, input, output);
            };
            json out;
            std::string error;
            if (!aci_responses_build_compaction(body, lookup, out, error)) {
                res->status = 400;
                res->data = json {
                    { "error", {
                        { "message", error },
                        { "type", "invalid_request_error" },
                        { "param", "model" },
                        { "code", nullptr },
                    } },
                }.dump();
                return res;
            }
            res->status = 200;
            res->data = out.dump();
        } catch (const std::exception & e) {
            res->status = 500;
            res->data = json {
                { "error", {
                    { "message", e.what() },
                    { "type", "server_error" },
                    { "code", 500 },
                } },
            }.dump();
        }
        return res;
    };
}

// ---------------------------------------------------------------------------
// laya decision-model serving mode
// ---------------------------------------------------------------------------

static server_http_context::handler_t aci_laya_ex_wrapper(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        try {
            return func(req);
        } catch (const std::exception & e) {
            auto res = std::make_unique<server_http_res>();
            res->status = 400;
            res->data = json {
                { "error", {
                    { "message", e.what() },
                    { "type", "invalid_request_error" },
                    { "code", 400 },
                } },
            }.dump();
            return res;
        }
    };
}

int aci_server_run_laya(common_params & params, server_http_context & ctx_http) {
    // Laya rejects rpc/mmproj/drafts as the embedded engine did
    const bool has_draft = params.speculative.has_dft() ||
        std::any_of(params.speculative.types.begin(), params.speculative.types.end(),
                    [](enum common_speculative_type t) { return t != COMMON_SPECULATIVE_TYPE_NONE; });
    if (!params.rpc_servers.empty() || !params.mmproj.path.empty() || has_draft ||
            !params.aci_dspark_draft.empty()) {
        SRV_ERR("%s", "Laya does not support RPC, projectors, or speculative decoding\n");
        return 1;
    }

    const std::string model_alias = params.model_alias.empty()
        ? std::filesystem::path(params.model.path).filename().string()
        : *params.model_alias.begin();

    auto make_props = [&]() {
        return json {
            { "total_slots", params.n_parallel },
            { "model_alias", model_alias },
            { "modalities", json {
                { "vision", false },
                { "video",  false },
                { "audio",  false },
            } },
            { "endpoint_slots",   false },
            { "endpoint_props",   false },
            { "endpoint_metrics", params.endpoint_metrics },
            { "ui",               false },
            { "aci", json {
                { "context_length", 0 },
                { "total_slots", params.n_parallel },
                { "supports_reasoning", false },
                { "reasoning_capabilities", json {
                    { "efforts", json::array() },
                    { "defaultEffort", nullptr },
                    { "canDisable", false },
                } },
                { "speculative_mode", "none" },
                { "dspark_status", "not_configured" },
                { "decision_model", true },
            } },
        };
    };

    // chat / responses handler; `responses` selects the OpenAI Responses shape.
    // The model loads after the route table is registered (the listener must
    // bind first), so handlers go through an indirection slot.
    auto laya_slot = std::make_shared<std::shared_ptr<aci_laya>>();
    auto context_length_slot = std::make_shared<uint32_t>(0);

    auto make_chat_handler = [laya_slot](bool responses) {
        return aci_laya_ex_wrapper([laya_slot, responses](const server_http_req & req) -> server_http_res_ptr {
            auto res = std::make_unique<server_http_res>();
            json body = json::parse(req.body);
            if (!body.is_object()) {
                res->status = 400;
                res->data = json { { "error", { { "message", "request body must be a JSON object" }, { "type", "invalid_request_error" }, { "code", 400 } } } }.dump();
                return res;
            }
            const bool stream = body.contains("stream") && body.at("stream").is_boolean() && body.at("stream").get<bool>();
            if (responses) {
                body["__aci_response_format"] = "responses";
            }

            std::vector<std::string> sse_events;
            auto on_event = stream
                ? std::function<bool(const std::string &)>([&sse_events, &req](const std::string & payload) {
                      if (req.should_stop()) {
                          return false;
                      }
                      sse_events.push_back(payload);
                      return true;
                  })
                : nullptr;
            const common_json result = (*laya_slot)->chat(body, on_event, req.should_stop);

            if (!stream) {
                const bool is_error = result.is_object() && result.contains("error");
                res->status = is_error ? 400 : 200;
                res->data = result.dump();
                return res;
            }

            res->status = 200;
            res->content_type = "text/event-stream";
            if (result.is_object() && result.contains("error")) {
                // match the main server: the first error of a stream is sent
                // as a non-stream response
                res->content_type = "application/json; charset=utf-8";
                res->status = 400;
                res->data = result.dump();
                return res;
            }
            // one output string per next() call; the final call carries [DONE]
            auto chunks = std::make_shared<std::vector<std::string>>();
            for (const auto & payload : sse_events) {
                const json event = json::parse(payload, nullptr, false);
                if (responses && !event.is_discarded() && event.is_object() &&
                        event.contains("event") && event.contains("data")) {
                    chunks->push_back(string_format("event: %s\ndata: %s\n\n",
                        event.at("event").get<std::string>().c_str(),
                        event.at("data").dump().c_str()));
                } else {
                    chunks->push_back("data: " + payload + "\n\n");
                }
            }
            res->next = [chunks, responses, i = size_t(0)](std::string & out) mutable -> bool {
                if (i < chunks->size()) {
                    out = (*chunks)[i++];
                    return true;
                }
                out = responses ? "" : "data: [DONE]\n\n";
                return false;
            };
            return res;
        });
    };

    // ---- route table -------------------------------------------------------

    // health stays public (no API key check); 503 while loading comes from the
    // is_ready middleware, so the listener is started before the model loads
    ctx_http.get("/health",    aci_laya_ex_wrapper([](const server_http_req &) -> server_http_res_ptr {
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = json { { "status", "ok" } }.dump();
        return res;
    }));
    ctx_http.get("/v1/health", aci_laya_ex_wrapper([](const server_http_req &) -> server_http_res_ptr {
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = json { { "status", "ok" } }.dump();
        return res;
    }));

    auto make_models_handler = [&model_alias]() -> server_http_res_ptr {
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = json { { "models", json::array({ json {
            { "name", model_alias },
            { "model", model_alias },
            { "modified_at", "" },
            { "size", "" },
            { "digest", "" },
            { "type", "model" },
            { "description", "" },
            { "tags", json::array({ "" }) },
        } }) } }.dump();
        return res;
    };
    ctx_http.get("/models",    aci_laya_ex_wrapper([make_models_handler](const server_http_req &) { return make_models_handler(); }));
    ctx_http.get("/v1/models", aci_laya_ex_wrapper([make_models_handler](const server_http_req &) { return make_models_handler(); }));

    ctx_http.get("/props", aci_laya_ex_wrapper([make_props, context_length_slot](const server_http_req &) -> server_http_res_ptr {
        auto res = std::make_unique<server_http_res>();
        auto props = make_props();
        props["aci"]["context_length"] = *context_length_slot;
        res->status = 200;
        res->data = props.dump();
        return res;
    }));

    ctx_http.post("/chat/completions",     make_chat_handler(false));
    ctx_http.post("/v1/chat/completions", make_chat_handler(false));
    ctx_http.post("/responses",            make_chat_handler(true));
    ctx_http.post("/v1/responses",         make_chat_handler(true));

    ctx_http.post("/tokenize", aci_laya_ex_wrapper([laya_slot](const server_http_req & req) -> server_http_res_ptr {
        auto res = std::make_unique<server_http_res>();
        const json body = json::parse(req.body);
        json tokens = json::array();
        if (body.contains("content") && body.at("content").is_string()) {
            for (const auto id : laya_tokenize((*laya_slot)->model.get(), body.at("content").get<std::string>())) {
                tokens.push_back(id);
            }
        }
        res->status = 200;
        res->data = json { { "tokens", tokens } }.dump();
        return res;
    }));

    auto make_input_tokens_handler = [laya_slot](bool responses) {
        return aci_laya_ex_wrapper([laya_slot, responses](const server_http_req & req) -> server_http_res_ptr {
            auto res = std::make_unique<server_http_res>();
            json body = json::parse(req.body);
            if (responses) {
                body["__aci_response_format"] = "responses";
            }
            const std::string text = aci_laya_request_text(body, responses);
            res->status = 200;
            res->data = json {
                { "input_tokens", laya_tokenize((*laya_slot)->model.get(), text).size() },
                { "object", "response.input_tokens" },
            }.dump();
            return res;
        });
    };
    ctx_http.post("/chat/completions/input_tokens",    make_input_tokens_handler(false));
    ctx_http.post("/v1/chat/completions/input_tokens", make_input_tokens_handler(false));
    ctx_http.post("/responses/input_tokens",           make_input_tokens_handler(true));
    ctx_http.post("/v1/responses/input_tokens",        make_input_tokens_handler(true));

    if (!ctx_http.start()) {
        SRV_ERR("%s", "exiting due to HTTP server error\n");
        server_stream_session_manager_stop();
        return 1;
    }

    // load the model with the listener already bound: /health answers 503
    // through the is_ready middleware until this finishes
    try {
        ggml_backend_load_all();
        *laya_slot = std::make_shared<aci_laya>(params, params.n_gpu_layers != 0);
    } catch (const std::exception & e) {
        SRV_ERR("failed to load laya model: %s\n", e.what());
        ctx_http.stop();
        if (ctx_http.thread.joinable()) {
            ctx_http.thread.join();
        }
        server_stream_session_manager_stop();
        return 1;
    }

    *context_length_slot = laya_model_hparams((*laya_slot)->model.get()).max_len;

    ctx_http.is_ready.store(true);
    SRV_INF("%s", "model loaded\n");
    SRV_INF("listening on %s\n", ctx_http.listening_address.c_str());

    // clean shutdown on SIGINT / SIGTERM (console Ctrl+C on Windows), the
    // same registration server.cpp uses for the llama serving mode
    static std::function<void(int)> s_laya_shutdown;
    s_laya_shutdown = [&ctx_http](int) {
        ctx_http.stop();
    };
#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
    struct sigaction sig_action;
    sig_action.sa_handler = [](int signal_value) {
        if (s_laya_shutdown) {
            s_laya_shutdown(signal_value);
        }
    };
    sigemptyset(&sig_action.sa_mask);
    sig_action.sa_flags = 0;
    sigaction(SIGINT, &sig_action, nullptr);
    sigaction(SIGTERM, &sig_action, nullptr);
#elif defined (_WIN32)
    auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
        if (ctrl_type != CTRL_C_EVENT || !s_laya_shutdown) {
            return FALSE;
        }
        s_laya_shutdown(SIGINT);
        return TRUE;
    };
    SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif

    if (ctx_http.thread.joinable()) {
        ctx_http.thread.join(); // keep the main thread alive until shutdown
    }

    server_stream_session_manager_stop();
    SRV_INF("%s: cleaning up before exit...\n", __func__);
    return 0;
}

