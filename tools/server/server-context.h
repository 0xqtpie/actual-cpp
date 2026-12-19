#pragma once

#include "actual-responses.h"
#include "server-http.h"
#include "server-queue.h"
#include "server-task.h"

#include "json.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

struct server_context_impl; // private implementation
struct mtmd_helper_video_decoder; // see mtmd-helper.h

struct server_prompt_state_stats {
    server_prompt_cache_stats prompt_cache;
    uint64_t live_checkpoint_bytes = 0;
    uint64_t kv_capacity_bytes = 0;
};

enum server_kv_occupancy_availability {
    SERVER_KV_OCCUPANCY_UNAVAILABLE = 0,
    SERVER_KV_OCCUPANCY_AVAILABLE   = 1,
    SERVER_KV_OCCUPANCY_UNSUPPORTED = 2,
};

struct server_kv_occupancy_stats {
    uint32_t availability   = SERVER_KV_OCCUPANCY_UNAVAILABLE;
    uint64_t occupied_cells = 0;
    uint64_t capacity_cells = 0;
};

class server_kv_occupancy_stats_store {
  public:
    void                      publish(server_kv_occupancy_stats value);
    server_kv_occupancy_stats read() const;

  private:
    // Publish the logical pair under one lock so readers never mix updates.
    mutable std::mutex        mutex;
    server_kv_occupancy_stats value;
};

struct llama_memory_kv_occupancy;

server_kv_occupancy_stats server_kv_occupancy_from_contexts(const llama_memory_kv_occupancy & target,
                                                            const llama_memory_kv_occupancy * draft);

struct server_fit_memory_reservation {
    ggml_backend_dev_t device;
    size_t bytes;
    bool host;
};

enum server_fit_host_memory_relation {
    SERVER_FIT_HOST_MEMORY_SEPARATE,
    SERVER_FIT_HOST_MEMORY_SHARED,
    SERVER_FIT_HOST_MEMORY_UNKNOWN,
};

server_fit_host_memory_relation server_fit_classify_host_memory(
        enum ggml_backend_dev_type device_type,
        bool                       is_metal_backend,
        bool                       is_rpc_backend);

bool server_prompt_cache_resolve_limit(
        const common_params & params,
        bool &                enabled,
        size_t &              limit_bytes,
        std::string &         error);

// Adds sidecar reservations to the margins consumed by common_fit_params.
// Target devices must be in the exact order reported by the target model.
// Host reservations are charged to shared_host_device when it identifies the
// same physical memory pool. Otherwise they accumulate in host_reservation for
// an independent host-memory proof. Ambiguous relationships fail closed.
bool server_fit_reserve_memory(
        const std::vector<ggml_backend_dev_t> &      target_devices,
        const std::vector<server_fit_memory_reservation> & reservations,
        ggml_backend_dev_t                           shared_host_device,
        bool                                         host_mapping_ambiguous,
        size_t &                                     host_reservation,
        std::vector<size_t> &                        target_margins,
        std::string &                                error);

// the pinned staging of the prompt-cache saves is held inside limit_bytes, see server_prompt_cache::entry_limit
bool server_fit_reserve_prompt_cache(
        const std::vector<ggml_backend_dev_t> & target_devices,
        size_t                                  limit_bytes,
        ggml_backend_dev_t                      shared_host_device,
        bool                                    host_mapping_ambiguous,
        size_t &                                host_reservation,
        std::vector<size_t> &                   target_margins,
        std::string &                           error);

bool server_fit_update_reservations(
        const std::vector<ggml_backend_dev_t> & fit_devices,
        const std::vector<ggml_backend_dev_t> & measured_devices,
        const std::vector<size_t> &             measured,
        size_t                                  measured_host,
        std::vector<size_t> &                   assumed,
        size_t &                                assumed_host,
        bool &                                  grew,
        std::string &                           error);

bool server_fit_verify_host_memory(
        int64_t       host_free,
        size_t        target_model,
        size_t        target_context,
        size_t        target_compute,
        size_t        sidecar_host,
        size_t        host_margin,
        std::string & error);

struct server_load_params_state {
    common_params requested;
    bool initialized = false;

    common_params prepare(const common_params & params, bool is_resume);
};

llama_context_params server_speculative_fit_context_params(
        const common_params & params,
        bool                  spec_mtp,
        llama_context *       ctx_tgt);

struct server_context_meta {
    std::string build_info;
    std::string model_name;
    std::set<std::string> model_aliases;
    std::set<std::string> model_tags;
    std::string model_path;
    std::vector<std::string> model_output_modalities; // output modalities for GET /models
    bool has_mtmd;
    bool has_inp_image;
    bool has_inp_audio;
    bool has_inp_video;
    bool has_cap_chat;
    bool has_cap_tts;
    bool has_audio_stream; // realtime transcription, see mtmd_support_audio_stream()
    std::vector<std::string> tts_voices; // predefined voices of the audio generation model
    json json_ui_settings;
    int slot_n_ctx;
    int n_ubatch;
    enum llama_pooling_type pooling_type;

    // chat params
    server_chat_params & chat_params;
    json chat_template_caps;

    // tokens
    std::string bos_token_str;
    std::string eos_token_str;
    llama_token fim_pre_token;
    llama_token fim_sub_token;
    llama_token fim_mid_token;
    llama_token fim_pad_token;
    llama_token fim_rep_token;
    llama_token fim_sep_token;

    // sampling
    std::vector<llama_logit_bias> logit_bias_eog;

    // model meta
    enum llama_vocab_type model_vocab_type;
    int32_t model_vocab_n_tokens;
    int32_t model_n_ctx_train;
    int32_t model_n_layer;
    // layers the fit placed on accelerators, -1 when every layer is
    int32_t model_n_gpu_layers;
    int32_t model_n_embd_inp;
    uint64_t model_n_params;
    uint64_t model_size;
    std::string model_ftype;
};

using server_state_callback_t = std::function<void(server_state, json /* payload */)>;

struct server_context {
    std::unique_ptr<server_context_impl> impl;

    server_context();
    ~server_context();

    // load the model and initialize llama_context
    // returns true on success
    bool load_model(common_params & params);

    // this function will block main thread until termination
    void start_loop();

    // terminate main loop (will unblock start_loop), readers waiting for a result get an error
    void terminate();

    // get the underlaying llama_context, can return nullptr if sleeping
    // not thread-safe, should only be used from the main thread
    llama_context * get_llama_context() const;

    // get a new response reader, used by CLI application
    server_response_reader get_response_reader();

    // get server metadata (read-only), can only be called after load_model()
    // not thread-safe, should only be used from the main thread
    server_context_meta get_meta() const;

    // Thread-safe while the context is alive. live_checkpoint_bytes is not maintained and stays 0, which is the
    // true value when context checkpoints are off (--ctx-checkpoints 0, as the Actual client runs the server).
    server_prompt_state_stats get_prompt_state_stats() const;

    server_kv_occupancy_stats get_kv_occupancy_stats() const;

    // note: must be set before load_model() is called
    void set_state_callback(server_state_callback_t callback);

    // decode video with a custom decoder instead of ffmpeg, the decoder must outlive the server
    // note: must be set before load_model() is called
    void set_video_decoder(const mtmd_helper_video_decoder * decoder);
};


// forward declarations
struct server_res_generator;

struct server_routes {
    server_routes(const common_params & params, server_context & ctx_server);

    void init_routes();

    // note: this is not thread-safe and can only when ctx_http.is_ready is false
    void update_meta(const server_context & ctx_server) {
        this->meta = std::make_unique<server_context_meta>(ctx_server.get_meta());
    }

    // handlers using lambda function, so that they can capture `this` without `std::bind`
    // they won't be called until ctx_http.is_ready is set to true
    server_http_context::handler_t get_health;
    server_http_context::handler_t get_metrics;
    server_http_context::handler_t get_slots;
    server_http_context::handler_t post_slots;
    server_http_context::handler_t get_props;
    server_http_context::handler_t post_props;
    server_http_context::handler_t post_infill;
    server_http_context::handler_t post_completions;
    server_http_context::handler_t post_completions_oai;
    server_http_context::handler_t post_chat_completions;
    server_http_context::handler_t post_chat_completions_tok;
    server_http_context::handler_t post_control;
    server_http_context::handler_t post_responses_oai;
    server_http_context::handler_t post_responses_tok_oai;
    server_http_context::handler_t post_transcriptions_oai;
    server_http_context::ws_handler_t ws_realtime;
    server_http_context::handler_t post_anthropic_messages;
    server_http_context::handler_t post_anthropic_count_tokens;
    server_http_context::handler_t post_apply_template;
    server_http_context::handler_t get_models;
    server_http_context::handler_t post_tokenize;
    server_http_context::handler_t post_detokenize;
    server_http_context::handler_t post_embeddings;
    server_http_context::handler_t post_embeddings_oai;
    server_http_context::handler_t post_rerank;
    server_http_context::handler_t post_tts;
    server_http_context::handler_t post_speech_oai;
    server_http_context::handler_t post_systemone;
    server_http_context::handler_t get_lora_adapters;
    server_http_context::handler_t post_lora_adapters;

    // to be used in router mode
    json get_model_info() const;

    // Actual fork: engine extensions wired by server.cpp (tools/server/actual-engine.cpp).
    // aci_props is merged into GET /props as the "aci" object and aci_metrics
    // appends llamacpp: lines to GET /metrics; both are set once, after the
    // model loads and before is_ready flips, so handlers never race them.
    std::function<json()> aci_props;
    std::function<std::string()> aci_metrics;

    // Actual fork: bounded /v1/responses store backing previous_response_id
    // (tools/server/actual-responses.h); null when storing is disabled
    std::shared_ptr<aci_responses_store> aci_responses;

private:
    std::unique_ptr<server_res_generator> handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session = {},
            const std::function<void(const json &)> & on_final = nullptr);
    std::unique_ptr<server_res_generator> handle_slots_save(const server_http_req & req, int id_slot);
    std::unique_ptr<server_res_generator> handle_slots_restore(const server_http_req & req, int id_slot);
    std::unique_ptr<server_res_generator> handle_slots_erase(const server_http_req &, int id_slot);
    std::unique_ptr<server_res_generator> handle_embeddings_impl(const server_http_req & req, task_response_type res_type);
    std::unique_ptr<server_res_generator> handle_rerank_impl(const server_http_req & req);
    std::unique_ptr<server_res_generator> handle_tts_impl(const server_http_req & req, json body);
    std::unique_ptr<server_res_generator> handle_count_tokens(const server_http_req & req, task_response_type res_type);

    // using unique_ptr to allow late initialization of const
    std::unique_ptr<const server_context_meta> meta;

    const common_params & params;
    server_context_impl & ctx_server;

    server_queue & queue_tasks;
    server_response & queue_results;
    std::unique_ptr<server_res_generator> create_response(bool bypass_sleep = false);

    // cached responses, to be used during sleep
    std::mutex     mutex_cache;
    json           cached_models  = nullptr;
    json           cached_props   = nullptr;
    server_metrics cached_metrics;
    // set when a scrape during sleep already reported the throughput buckets
    bool           should_reset_buckets = false;
    // call right before sleep to update the cached responses
    void update_cached_responses(bool is_sleeping);
};
