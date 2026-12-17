#include "server-context.h"
#include "server-http.h"
#include "server-models.h"
#include "server-cors-proxy.h"
#include "server-stream.h"
#include "server-tools.h"
#include "server-mem-guard.h"

#include "actual-engine.h"
#include "actual-parent.h"
#include "actual-http.h"
#include "actual-laya.h"
#include "actual-policy.h"

#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "log.h"
#include "ggml-rpc.h"
#include "../../src/llama-ext.h"

#include <atomic>
#include <clocale>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <signal.h>
#include <thread> // for std::thread::hardware_concurrency

#if defined(_WIN32)
#include <windows.h>
#endif

static std::function<void(int)> shutdown_handler;
static std::atomic_flag is_terminating = ATOMIC_FLAG_INIT;

static inline void signal_handler(int signal) {
    if (is_terminating.test_and_set()) {
        // in case it hangs, we can force terminate the server by hitting Ctrl+C twice
        // this is for better developer experience, we can remove when the server is stable enough
        fprintf(stderr, "Received second interrupt, terminating immediately.\n");
        exit(1);
    }

    shutdown_handler(signal);
}

// satisfies -Wmissing-declarations (used by llama command)
int llama_server(int argc, char ** argv);

// to be used via CLI (argc / argv are used by router mode only)
int llama_server(common_params & params, int argc, char ** argv);
void llama_server_terminate();
void llama_server_terminate() {
    if (shutdown_handler) {
        shutdown_handler(0);
    }
}


// wrapper function that handles exceptions and logs errors
// this is to make sure handler_t never throws exceptions; instead, it returns an error response
static server_http_context::handler_t ex_wrapper(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        std::string message;
        error_type error;
        try {
            return func(req);
        } catch (const std::invalid_argument & e) {
            // treat invalid_argument as invalid request (400)
            error = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const std::exception & e) {
            // treat other exceptions as server error (500)
            error = ERROR_TYPE_SERVER;
            message = e.what();
        } catch (...) {
            error = ERROR_TYPE_SERVER;
            message = "unknown error";
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 500;
        try {
            json error_data = format_error_response(message, error);
            res->status = json_value(error_data, "code", 500);
            res->data = safe_json_to_str({{ "error", error_data }});
            SRV_WRN("got exception: %s\n", res->data.c_str());
        } catch (const std::exception & e) {
            SRV_ERR("got another exception: %s | while handling exception: %s\n", e.what(), message.c_str());
            res->data = "Internal Server Error";
        }
        return res;
    };
}

int llama_server(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

#ifndef _WIN32
    // Ignore SIGPIPE so the server does not crash if an MCP child exits while we are writing to its stdin
    signal(SIGPIPE, SIG_IGN);
#endif

#if defined(__APPLE__)
    // --rpc-serve: the Metal tensor GEMM keeps activation scratch past MUL_MAT outputs, but an RPC client asks this
    // worker for MUL_MAT alloc sizes only when its own build and env say so, so a non-Apple client would
    // under-allocate. Keep the path off unless set explicitly, as rpc-server does. This runs before
    // argument parsing because parsing loads the backends.
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--rpc-serve") == 0 || strcmp(argv[i], "--rpc_serve") == 0) {
            for (const char * name : { "GGML_METAL_Q4K_TENSOR", "GGML_METAL_Q8_0_TENSOR" }) {
                const char * v = getenv(name);
                if (v == nullptr || v[0] == '\0') {
                    setenv(name, "0", 1);
                }
            }
            break;
        }
    }
#endif

    // own arguments required by this example
    common_params params;

    common_init();

    // start the stream session manager GC right after common init, before any HTTP route can
    // touch it. lifecycle is symmetric, stop_gc() runs in clean_up() before backend free
    server_stream_session_manager_start();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }

    // Actual fork: a managed engine exits with its manager (--parent-pid) in every
    // mode below, so a crashed manager never leaves it holding model memory
    aci_watch_parent(params.aci_parent_pid);

    // =========================================================================
    // RPC Serve Mode - Run as lightweight RPC worker instead of HTTP server
    // =========================================================================
    if (params.rpc_serve_port > 0) {
        LOG_INF("Starting in RPC serve mode on port %d\n", params.rpc_serve_port);

        ggml_backend_load_all();

        // Get available devices (prefer accelerators, fallback to CPU)
        std::vector<ggml_backend_dev_t> devices;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                devices.push_back(dev);
            }
        }
        if (devices.empty()) {
            ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (dev) {
                devices.push_back(dev);
            }
        }

        if (devices.empty()) {
            LOG_ERR("No devices found for RPC serve mode\n");
            return 1;
        }

        // Print device info
        LOG_INF("RPC serve devices:\n");
        for (auto dev : devices) {
            size_t free, total;
            ggml_backend_dev_memory(dev, &free, &total);
            LOG_INF("  %s: %s (%zu MiB, %zu MiB free)\n",
                    ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
                    total / 1024 / 1024, free / 1024 / 1024);
        }

        // Get RPC backend and start server function
        ggml_backend_reg_t rpc_reg = ggml_backend_reg_by_name("RPC");
        if (!rpc_reg) {
            LOG_ERR("RPC backend not available. Build with -DGGML_RPC=ON\n");
            return 1;
        }

        auto start_server_fn = (decltype(ggml_backend_rpc_start_server)*)
            ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_rpc_start_server");
        if (!start_server_fn) {
            LOG_ERR("Failed to get RPC start server function\n");
            return 1;
        }

        // Build endpoint string (use hostname if specified, default to 0.0.0.0)
        std::string host = params.hostname.empty() ? "0.0.0.0" : params.hostname;
        std::string endpoint = host + ":" + std::to_string(params.rpc_serve_port);

        // Get cache directory if enabled
        const char * cache_dir = nullptr;
        std::string cache_dir_str;
        if (params.rpc_serve_cache) {
            // Actual fork: --rpc-serve-cache-dir overrides the default cache
            // directory and implies the cache is on. Keep the trailing slash:
            // fs_create_directory_with_parents creates the path prefixes, and
            // the final component is only covered with a trailing separator
            // (the default fs_get_cache_directory() + "rpc/" relies on it too)
            cache_dir_str = !params.rpc_serve_cache_dir.empty()
                ? params.rpc_serve_cache_dir
                : fs_get_cache_directory() + "rpc/";
            if (!cache_dir_str.empty() && cache_dir_str.back() != '/') {
                cache_dir_str += '/';
            }
            if (!fs_create_directory_with_parents(cache_dir_str)) {
                LOG_ERR("failed to create RPC cache directory: %s\n", cache_dir_str.c_str());
                return 1;
            }
            cache_dir = cache_dir_str.c_str();
            LOG_INF("RPC cache directory: %s\n", cache_dir);
        }

        LOG_INF("\n");
        LOG_INF("RPC server listening on %s\n", endpoint.c_str());
        LOG_INF("\n");

        // Start RPC server (this blocks until shutdown)
        start_server_fn(endpoint.c_str(), cache_dir, params.cpuparams.n_threads,
                       devices.size(), devices.data());

        return 0;
    }

    // =========================================================================
    // Normal HTTP Server Mode
    // =========================================================================
    llama_backend_init();
    llama_numa_init(params.numa);

    return llama_server(params, argc, argv);
}

int llama_server(common_params & params, int argc, char ** argv) {
    bool is_run_by_cli = (argv == nullptr);

    common_models_handler models_handler;

    // note: router mode also accepts -hf remote-preset, so we need to check that first
    if (!is_run_by_cli && !params.model.hf_repo.empty()) {
        try {
            models_handler = common_models_handler_init(params, LLAMA_EXAMPLE_SERVER);
            if (common_models_handler_is_preset_repo(models_handler)) {
                // apply the preset and start the server in router mode
                common_models_handler_apply(models_handler, params);
            }
        } catch (const std::exception & e) {
            SRV_ERR("failed to fetch model metadata: %s\n", e.what());
            return 1;
        }
    }

    // router server never loads a model and must not touch the GPU
    const bool is_router_server = params.model.path.empty()
                               && params.model.hf_repo.empty();

    // skip device enumeration so the CUDA primary context stays uncreated
    common_params_print_info(params, !is_router_server);

    if (!is_router_server) {
        // validate batch size for embeddings
        // embeddings require all tokens to be processed in a single ubatch
        // see https://github.com/ggml-org/llama.cpp/issues/12836
        if (params.embedding && params.n_batch > params.n_ubatch) {
            SRV_WRN("embeddings enabled with n_batch (%d) > n_ubatch (%d)\n", params.n_batch, params.n_ubatch);
            SRV_WRN("setting n_batch = n_ubatch = %d to avoid assertion failure\n", params.n_ubatch);
            params.n_batch = params.n_ubatch;
        }

        if (params.n_parallel < 0) {
            SRV_TRC("%s", "n_parallel is set to auto, using n_parallel = 4 and kv_unified = true\n");

            params.n_parallel = 4;
            params.kv_unified = true;
        }
    }

    // for consistency between server router mode and single-model mode, we set the same model name as alias
    auto model_name = params.model.get_name();
    if (params.model_alias.empty() && !model_name.empty()) {
        params.model_alias.insert(model_name);
    }

    // note: this is guaranteed to out-live ctx_http and tools
    server_mcp mcp_mgr;

    // Actual fork: ctx_server may be recreated by the DSpark load-failure
    // fallback, so it lives behind a unique_ptr and server_routes is
    // constructed only after a successful load
    auto ctx_server = std::make_unique<server_context>();

    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    // Actual fork: laya decision models never load a llama context; they serve
    // from a dedicated route table (tools/server/actual-engine.cpp)
    if (!is_router_server && aci_laya_model_file(params.model.path.c_str())) {
        return aci_server_run_laya(params, ctx_http);
    }

    // Actual fork: bounded /v1/responses store backing previous_response_id;
    // shared by the /v1/responses route wiring and the compact endpoint
    std::shared_ptr<aci_responses_store> responses_store;
    if (params.aci_responses_store_mib > 0) {
        aci_responses_store_limits responses_limits;
        responses_limits.max_bytes = static_cast<size_t>(params.aci_responses_store_mib) * 1024 * 1024;
        responses_store = std::make_shared<aci_responses_store>(responses_limits);
    }

    //
    // Router
    //

    // register API routes
    server_child child; // only used in non-router mode
    std::optional<server_routes> routes;

    // Actual fork: in single-model mode `routes` is constructed only after the
    // model loads, so the registered handlers dispatch through the optional
    // lazily (they are never called before is_ready flips)
    auto lazy = [&routes](auto member) {
        return [&routes, member](const server_http_req & req) {
            return ((*routes).*member)(req);
        };
    };

    server_tools tools;

    std::optional<server_models_routes> models_routes{};
    if (is_router_server) {
        routes.emplace(params, *ctx_server);

        // setup server instances manager
        try {
            models_routes.emplace(params, argc, argv);
        } catch (const std::exception & e) {
            SRV_ERR("failed to initialize router models: %s\n", e.what());
            return 1;
        }

        // proxy handlers
        // note: routes.get_health stays the same
        routes->get_metrics                 = models_routes->proxy_get;
        routes->post_props                  = models_routes->proxy_post;
        routes->post_completions            = models_routes->proxy_post;
        routes->post_completions_oai        = models_routes->proxy_post;
        routes->post_chat_completions       = models_routes->proxy_post;
        routes->post_control                = models_routes->proxy_post;
        routes->post_responses_oai          = models_routes->proxy_post;
        routes->post_transcriptions_oai     = models_routes->proxy_post;
        routes->post_anthropic_messages     = models_routes->proxy_post;
        routes->post_anthropic_count_tokens = models_routes->proxy_post;
        routes->post_infill                 = models_routes->proxy_post;
        routes->post_embeddings             = models_routes->proxy_post;
        routes->post_embeddings_oai         = models_routes->proxy_post;
        routes->post_rerank                 = models_routes->proxy_post;
        routes->post_tokenize               = models_routes->proxy_post;
        routes->post_detokenize             = models_routes->proxy_post;
        routes->post_apply_template         = models_routes->proxy_post;
        routes->post_chat_completions_tok   = models_routes->proxy_post;
        routes->post_responses_tok_oai      = models_routes->proxy_post;
        routes->get_lora_adapters           = models_routes->proxy_get;
        routes->post_lora_adapters          = models_routes->proxy_post;
        routes->get_slots                   = models_routes->proxy_get;
        routes->post_slots                  = models_routes->proxy_post;

        // custom routes for router
        routes->get_props                   = models_routes->get_router_props;
        routes->get_models                  = models_routes->get_router_models;

        ctx_http.post("/models",               ex_wrapper(models_routes->post_router_models));
        ctx_http.post("/models/load",          ex_wrapper(models_routes->post_router_models_load));
        ctx_http.post("/models/unload",        ex_wrapper(models_routes->post_router_models_unload));
        ctx_http.get ("/models/sse",           ex_wrapper(models_routes->get_router_models_sse));
        ctx_http.del ("/models",               ex_wrapper(models_routes->del_router_models));
    }

    ctx_http.get ("/health",                   ex_wrapper(lazy(&server_routes::get_health))); // public endpoint (no API key check)
    ctx_http.get ("/v1/health",                ex_wrapper(lazy(&server_routes::get_health))); // public endpoint (no API key check)
    ctx_http.get ("/metrics",                  ex_wrapper(lazy(&server_routes::get_metrics)));
    ctx_http.get ("/props",                    ex_wrapper(lazy(&server_routes::get_props)));
    ctx_http.post("/props",                    ex_wrapper(lazy(&server_routes::post_props)));
    ctx_http.get ("/models",                   ex_wrapper(lazy(&server_routes::get_models))); // public endpoint (no API key check)
    ctx_http.get ("/v1/models",                ex_wrapper(lazy(&server_routes::get_models))); // public endpoint (no API key check)
    ctx_http.post("/completion",               ex_wrapper(lazy(&server_routes::post_completions))); // legacy
    ctx_http.post("/completions",              ex_wrapper(lazy(&server_routes::post_completions)));
    ctx_http.post("/v1/completions",           ex_wrapper(lazy(&server_routes::post_completions_oai)));
    ctx_http.post("/chat/completions",         ex_wrapper(lazy(&server_routes::post_chat_completions)));
    ctx_http.post("/v1/chat/completions",      ex_wrapper(lazy(&server_routes::post_chat_completions)));
    ctx_http.post("/v1/chat/completions/control", ex_wrapper(lazy(&server_routes::post_control)));
    ctx_http.post("/v1/responses",             ex_wrapper(lazy(&server_routes::post_responses_oai)));
    ctx_http.post("/responses",                ex_wrapper(lazy(&server_routes::post_responses_oai)));
    // Actual fork: Codex-style compaction endpoint (tools/server/actual-responses.cpp)
    ctx_http.post("/v1/responses/compact",     ex_wrapper(aci_server_compact_handler(responses_store)));
    ctx_http.post("/responses/compact",        ex_wrapper(aci_server_compact_handler(responses_store)));
    ctx_http.post("/v1/audio/transcriptions",  ex_wrapper(lazy(&server_routes::post_transcriptions_oai)));
    ctx_http.post("/audio/transcriptions",     ex_wrapper(lazy(&server_routes::post_transcriptions_oai)));
    ctx_http.post("/v1/messages",              ex_wrapper(lazy(&server_routes::post_anthropic_messages))); // anthropic messages API
    ctx_http.post("/infill",                   ex_wrapper(lazy(&server_routes::post_infill)));
    ctx_http.post("/embedding",                ex_wrapper(lazy(&server_routes::post_embeddings))); // legacy
    ctx_http.post("/embeddings",               ex_wrapper(lazy(&server_routes::post_embeddings)));
    ctx_http.post("/v1/embeddings",            ex_wrapper(lazy(&server_routes::post_embeddings_oai)));
    ctx_http.post("/rerank",                   ex_wrapper(lazy(&server_routes::post_rerank)));
    ctx_http.post("/reranking",                ex_wrapper(lazy(&server_routes::post_rerank)));
    ctx_http.post("/v1/rerank",                ex_wrapper(lazy(&server_routes::post_rerank)));
    ctx_http.post("/v1/reranking",            ex_wrapper(lazy(&server_routes::post_rerank)));
    ctx_http.post("/tokenize",                 ex_wrapper(lazy(&server_routes::post_tokenize)));
    ctx_http.post("/detokenize",               ex_wrapper(lazy(&server_routes::post_detokenize)));
    ctx_http.post("/apply-template",           ex_wrapper(lazy(&server_routes::post_apply_template)));
    // token counting
    ctx_http.post("/chat/completions/input_tokens",    ex_wrapper(lazy(&server_routes::post_chat_completions_tok)));
    ctx_http.post("/v1/chat/completions/input_tokens", ex_wrapper(lazy(&server_routes::post_chat_completions_tok)));
    ctx_http.post("/responses/input_tokens",           ex_wrapper(lazy(&server_routes::post_responses_tok_oai)));
    ctx_http.post("/v1/responses/input_tokens",        ex_wrapper(lazy(&server_routes::post_responses_tok_oai)));
    ctx_http.post("/v1/messages/count_tokens",         ex_wrapper(lazy(&server_routes::post_anthropic_count_tokens))); // anthropic token counting
    // LoRA adapters hotswap
    ctx_http.get ("/lora-adapters",            ex_wrapper(lazy(&server_routes::get_lora_adapters)));
    ctx_http.post("/lora-adapters",            ex_wrapper(lazy(&server_routes::post_lora_adapters)));
    // Save & load slots
    ctx_http.get ("/slots",                    ex_wrapper(lazy(&server_routes::get_slots)));
    ctx_http.post("/slots/:id_slot",           ex_wrapper(lazy(&server_routes::post_slots)));

    // resumable streaming: a child binds the local session factories, the router binds
    // proxies that resolve the owning child, see server-stream.h
    server_http_context::handler_t stream_get_h;
    server_http_context::handler_t streams_lookup_h;
    server_http_context::handler_t stream_delete_h;
    if (is_router_server) {
        stream_get_h     = models_routes->router_stream_get;
        streams_lookup_h = models_routes->router_streams_lookup;
        stream_delete_h  = models_routes->router_stream_delete;
    } else {
        stream_get_h     = server_stream_make_get_handler();
        streams_lookup_h = server_stream_make_lookup_handler();
        stream_delete_h  = server_stream_make_delete_handler();
    }
    ctx_http.get ("/v1/stream",                ex_wrapper(stream_get_h));
    ctx_http.post("/v1/streams/lookup",        ex_wrapper(streams_lookup_h));
    ctx_http.del ("/v1/stream",                ex_wrapper(stream_delete_h));

    // Google Cloud Platform (Vertex AI) compat
    ctx_http.register_gcp_compat();

    // return 403 for disabled features
    server_http_context::handler_t res_403 = [](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        res->status = 403;
        res->data = safe_json_to_str({
            {"error", {
                {"message", "this feature is disabled"},
                {"type", "feature_disabled"},
            }}
        });
        return res;
    };

    if (params.cors_origins == "*" && params.api_keys.empty()) {
        SRV_WRN("%s", "-----------------\n");
        SRV_WRN("%s", "CORS is set to allow all origins ('*') and no API key is set\n");
        SRV_WRN("%s", "this can be a security risk (cross-origin attacks)\n");
        SRV_WRN("%s", "more info: https://github.com/ggml-org/llama.cpp/pull/25655\n");
        SRV_WRN("%s", "-----------------\n");
    }

    // CORS proxy (EXPERIMENTAL, only used by the Web UI for MCP)
    std::vector<std::string> warn_names;
    if (is_router_server) {
        warn_names.push_back("router mode");
    }

    if (params.ui_mcp_proxy) {
        ctx_http.get ("/cors-proxy",      ex_wrapper(proxy_handler_get));
        ctx_http.post("/cors-proxy",      ex_wrapper(proxy_handler_post));
        warn_names.push_back("MCP proxy (experimental)");
    } else {
        ctx_http.get ("/cors-proxy",      ex_wrapper(res_403));
        ctx_http.post("/cors-proxy",      ex_wrapper(res_403));
    }

    try {
        mcp_mgr.start(params);
    } catch (const std::exception & e) {
        SRV_ERR("MCP starting failed: %s\n", e.what());
        return 1;
    }

    if (!params.server_tools.empty() || !mcp_mgr.empty()) {
        try {
            tools.setup(params.server_tools, mcp_mgr);
        } catch (const std::exception & e) {
            SRV_ERR("tools setup failed: %s\n", e.what());
            return 1;
        }
        ctx_http.get ("/tools",           ex_wrapper(tools.handle_get));
        ctx_http.post("/tools",           ex_wrapper(tools.handle_post));
        if (!params.server_tools.empty()) {
            warn_names.push_back("built-in tools (experimental)");
        }
        if (!mcp_mgr.empty()) {
            warn_names.push_back("MCP servers (experimental)");
        }
    } else {
        ctx_http.get ("/tools",           ex_wrapper(res_403));
        ctx_http.post("/tools",           ex_wrapper(res_403));
    }

    if (warn_names.size() > 0) {
        SRV_WRN("%s", "-----------------\n");
        SRV_WRN("%s", "the following feature(s) are enabled:\n");
        for (const auto & name : warn_names) {
            SRV_WRN("    %s\n", name.c_str());
        }
        SRV_WRN("%s", "do not expose the server to untrusted environments\n");
        SRV_WRN("%s", "-----------------\n");
    }

    //
    // Handle downloading model
    //

    if (child.is_child() && child.get_mode() == SERVER_CHILD_MODE_DOWNLOAD) {
        return child.run_download(params);
    } else if (!is_router_server && !is_run_by_cli) {
        // single-model mode (NOT spawned by router)
        // if this is invoked by CLI, model downloading should be already handled
        try {
            common_models_handler_apply(models_handler, params);
        } catch (const std::exception & e) {
            SRV_ERR("failed to download model: %s\n", e.what());
            return 1;
        }
    }

    //
    // Start the server
    //

    std::function<void()> clean_up;

    if (is_router_server) {
        SRV_INF("%s", "starting server in router mode. models will be automatically loaded on-demand\n");

        clean_up = [&models_routes, &mcp_mgr]() {
            SRV_INF("%s: cleaning up before exit...\n", __func__);
            // stop the session GC first, it finalizes live sessions and wakes pending readers
            server_stream_session_manager_stop();
            if (models_routes.has_value()) {
                models_routes->stopping.store(true); // maybe redundant, but just to be safe
                models_routes->models.unload_all();
            }
            mcp_mgr.shutdown();
            llama_backend_free();
        };

        if (!ctx_http.start()) {
            clean_up();
            SRV_ERR("%s", "exiting due to HTTP server error\n");
            return 1;
        }
        ctx_http.is_ready.store(true);

        shutdown_handler = [&](int) {
            if (models_routes.has_value()) {
                // important to disconnect any SSE clients
                models_routes->stopping.store(true);
            }
            mcp_mgr.shutdown();
            ctx_http.stop();
        };

    } else {
        // setup clean up function, to be called before exit
        clean_up = [&ctx_http, &ctx_server, &mcp_mgr]() {
            SRV_INF("%s: cleaning up before exit...\n", __func__);
            // stop the session GC first, it finalizes live sessions and wakes pending readers
            server_stream_session_manager_stop();
            ctx_http.stop();
            ctx_server->terminate();
            mcp_mgr.shutdown();
            llama_backend_free();
        };

        // start the HTTP server before loading the model to be able to serve /health requests
        if (!ctx_http.start()) {
            clean_up();
            SRV_ERR("%s", "exiting due to HTTP server error\n");
            return 1;
        }

        // setup communication child --> router if necessary
        auto set_child_callback = [&]() {
            if (child.is_child()) {
                ctx_server->set_state_callback([&](server_state state, json payload) {
                    child.notify_to_router(server_state_to_str(state), payload);
                });
            }
        };
        set_child_callback();

        // Actual fork: engine-side speculative policy (embedded MTP-head auto,
        // DSpark/DFlash qualification) and the RPC ring topology, applied
        // before the load (tools/server/actual-engine.cpp)
        std::string aci_dspark_status = "not_configured";
        // everything but the block drafter, for the load-failure retry
        common_params aci_fallback_params;
        const bool aci_dspark_configured =
            aci_server_configure_speculative(params, aci_dspark_status, aci_fallback_params);
        {
            std::string aci_error;
            if (!aci_server_register_rpc_ring(params, aci_error)) {
                clean_up();
                if (ctx_http.thread.joinable()) {
                    ctx_http.thread.join();
                }
                SRV_ERR("%s\n", aci_error.c_str());
                return 1;
            }
        }

        if (!ctx_server->load_model(params)) {
            if (!aci_dspark_configured) {
                clean_up();
                if (ctx_http.thread.joinable()) {
                    ctx_http.thread.join();
                }
                SRV_ERR("%s", "exiting due to model loading error\n");
                return 1;
            }

            SRV_WRN("%s", "DSpark load failed; retrying without DSpark\n");
            aci_dspark_status = "load_failed_fallback";
            params = aci_fallback_params;
            ctx_server = std::make_unique<server_context>();
            set_child_callback();
            if (!ctx_server->load_model(params)) {
                clean_up();
                if (ctx_http.thread.joinable()) {
                    ctx_http.thread.join();
                }
                SRV_ERR("%s", "exiting due to model loading error after DSpark fallback\n");
                return 1;
            }
        }

        routes.emplace(params, *ctx_server);

        // Actual fork: wire the engine capabilities and stats into the routes
        // (tools/server/actual-engine.cpp)
        {
            llama_context * ll_ctx = ctx_server->get_llama_context();
            const uint32_t aci_context_length = ll_ctx != nullptr ? llama_n_ctx(ll_ctx) : 0;
            const auto aci_meta = ctx_server->get_meta();
            const std::string aci_spec_mode = aci_speculative_mode(params, aci_dspark_configured, aci_dspark_status);
            llama_memory_breakdown_data aci_planned;
            if (ll_ctx != nullptr) {
                for (const auto & [_, mb] : llama_get_memory_breakdown(ll_ctx)) {
                    aci_planned.model   += mb.model;
                    aci_planned.context += mb.context;
                    aci_planned.compute += mb.compute;
                }
            }
            const server_phys_footprint aci_footprint = server_phys_footprint_read();
            const double mib = 1024.0*1024.0;
            SRV_INF("memory: planned %.1f MiB (model %.1f + context %.1f + compute %.1f), phys_footprint %.1f MiB (peak %.1f MiB)\n",
                    aci_planned.total()/mib, aci_planned.model/mib, aci_planned.context/mib, aci_planned.compute/mib,
                    aci_footprint.current/mib, aci_footprint.lifetime_max/mib);
            routes->aci_props = [&params, aci_meta, aci_context_length, aci_spec_mode, aci_dspark_status, aci_planned, aci_footprint]() {
                json props = aci_server_props_json(params, aci_meta, aci_context_length,
                    aci_spec_mode, aci_dspark_status, /* decision_model */ false);
                const server_phys_footprint now = server_phys_footprint_read();
                json devices = json::array();
                for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                    ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                        continue;
                    }
                    size_t free = 0;
                    size_t total = 0;
                    ggml_backend_dev_memory(dev, &free, &total);
                    devices.push_back({ { "name", ggml_backend_dev_name(dev) }, { "free", free }, { "total", total } });
                }
                props["memory"] = json {
                    { "planned", {
                        { "model",   aci_planned.model },
                        { "context", aci_planned.context },
                        { "compute", aci_planned.compute },
                        { "total",   aci_planned.total() },
                    } },
                    { "phys_footprint_after_load", aci_footprint.current },
                    { "phys_footprint",            now.current },
                    { "phys_footprint_peak",       now.lifetime_max },
                    { "host_available",            server_host_memory_available() },
                    { "devices",                   devices },
                };
                return props;
            };
            server_context * aci_ctx_server = ctx_server.get();
            routes->aci_metrics = [aci_ctx_server]() {
                return aci_server_metrics_lines(
                    aci_ctx_server->get_prompt_state_stats(),
                    aci_ctx_server->get_kv_occupancy_stats());
            };
            routes->aci_responses = responses_store;
        }

        routes->update_meta(*ctx_server);
        ctx_http.is_ready.store(true);

        SRV_INF("%s", "model loaded\n");

        shutdown_handler = [&](int) {
            mcp_mgr.shutdown();
            // this will unblock start_loop()
            ctx_server->terminate();
        };
    }

    // register signal handler if not running by CLI
    if (!is_run_by_cli) {
#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
        struct sigaction sigint_action;
        sigint_action.sa_handler = signal_handler;
        sigemptyset (&sigint_action.sa_mask);
        sigint_action.sa_flags = 0;
        sigaction(SIGINT, &sigint_action, NULL);
        sigaction(SIGTERM, &sigint_action, NULL);
#elif defined (_WIN32)
        auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
            return (ctrl_type == CTRL_C_EVENT) ? (signal_handler(SIGINT), true) : false;
        };
        SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif
    }

    SRV_INF("listening on %s\n", ctx_http.listening_address.c_str());

    // TODO: remove this in the future
    // check the string to also handle the .sock case
    if (string_ends_with(ctx_http.listening_address, ":8080")) {
        SRV_WRN("%s", "NOTICE: server default port will be changed to :9931 in a future release\n");
        SRV_WRN("%s", "        ref: https://github.com/ggml-org/llama.cpp/pull/26508\n");
    }

    if (is_router_server) {
        if (!params.models_preset_hf.empty()) {
            SRV_WRN(      "NOTE: using preset.ini from HF repo '%s'\n", params.models_preset_hf.c_str());
            SRV_WRN("%s", "      please only use presets that you can trust! Unknown presets may be unsafe\n");
        }

        if (ctx_http.thread.joinable()) {
            ctx_http.thread.join(); // keep the main thread alive
        }

        // when the HTTP server stops, clean up and exit
        clean_up();
    } else {
        // optionally, notify router server that this instance is ready
        std::thread monitor_thread;
        if (child.is_child()) {
            monitor_thread = child.setup(shutdown_handler);
            child.notify_to_router(server_state_to_str(SERVER_STATE_READY), routes->get_model_info());
        }

        // this call blocks the main thread until queue_tasks.terminate() is called
        ctx_server->start_loop();

        clean_up();
        if (ctx_http.thread.joinable()) {
            ctx_http.thread.join();
        }
        if (monitor_thread.joinable()) {
            monitor_thread.join();
        }

        auto * ll_ctx = ctx_server->get_llama_context();
        if (ll_ctx != nullptr) {
            common_memory_breakdown_print(ll_ctx);
        }
    }

    return 0;
}
