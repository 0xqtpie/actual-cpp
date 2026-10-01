/**
 * ACI Chat FFI — session-based inference with KV cache reuse.
 *
 * Multiple sessions share one context, each with its own seq_id
 * for discrete KV cache pools. JSON in, JSON out.
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct aci_session aci_session;
typedef struct aci_batcher aci_batcher;

// Embedded batcher symbols are provided by the static server-context archive.
#ifndef ACI_BATCHER_API
#    define ACI_BATCHER_API
#endif

enum aci_rpc_topology {
    ACI_RPC_TOPOLOGY_HUB  = 0,
    ACI_RPC_TOPOLOGY_RING = 1,
};

typedef struct aci_batcher_params {
    const char * model_path;
    /** Optional multimodal projector (mmproj) GGUF enabling image/audio input.
     *  NULL or empty disables multimodal support. */
    const char * mmproj_path;
    /** Optional MTP draft model GGUF enabling speculative decoding.
     *  NULL or empty disables sidecar MTP support. */
    const char * mtp_draft_path;
    const char * rpc_servers;
    int32_t n_gpu_layers;
    int32_t n_ctx;
    int32_t n_batch;
    int32_t n_ubatch;
    int32_t n_threads;
    int32_t n_threads_batch;
    int32_t n_parallel;
    int32_t n_rs_seq;
    int32_t cache_type_k;
    int32_t cache_type_v;
    size_t memory_margin_bytes;
    enum aci_rpc_topology rpc_topology;
    bool fit_params;
    bool use_mmap;
    bool use_mlock;
    bool check_tensors;
    bool flash_attn;
    bool kv_unified;
    bool swa_full;
    bool cont_batching;
    /** Run the multimodal projector on GPU (matches llama-server default). */
    bool mmproj_use_gpu;
} aci_batcher_params;

#define ACI_BATCHER_PROMPT_STATE_OPTIONS_VERSION_1 1u

/**
 * Optional prompt-state controls for aci_batcher_init_with_options_v1().
 *
 * Set struct_size to sizeof(aci_batcher_prompt_state_options_v1) and version to
 * ACI_BATCHER_PROMPT_STATE_OPTIONS_VERSION_1. A zero prompt-cache limit keeps
 * the cache disabled. Context checkpoints are not yet supported by the
 * embedded batcher and max_checkpoints_per_slot must remain zero.
 */
typedef struct aci_batcher_prompt_state_options_v1 {
    uint32_t struct_size;
    uint32_t version;
    uint64_t prompt_cache_limit_bytes;
    uint32_t cache_idle_slots;
    uint32_t max_checkpoints_per_slot;
} aci_batcher_prompt_state_options_v1;

#define ACI_BATCHER_SPECULATIVE_OPTIONS_VERSION_1 1u

/**
 * Optional speculative-decoding controls for aci_batcher_init_with_options_v2().
 *
 * A DSpark draft is considered only when this path is non-empty. The embedded
 * runtime additionally requires local NVIDIA CUDA offload and compatible target
 * and draft GGUF metadata. Unsupported configurations fall back to the existing
 * MTP or non-speculative path.
 */
typedef struct aci_batcher_speculative_options_v1 {
    uint32_t struct_size;
    uint32_t version;
    const char * dspark_draft_path;
} aci_batcher_speculative_options_v1;

#define ACI_BATCHER_PROMPT_STATE_STATS_VERSION_1 1u

/** Thread-safe prompt-state accounting snapshot. */
typedef struct aci_batcher_prompt_state_stats_v1 {
    uint32_t struct_size;
    uint32_t version;
    uint64_t prompt_cache_bytes; // conservative retained-capacity accounting
    uint64_t prompt_cache_limit_bytes;
    uint64_t live_checkpoint_bytes;
    uint64_t prompt_cache_entries;
    uint64_t prompt_cache_evictions;
    uint64_t prompt_cache_oversized_rejections;
    uint64_t prompt_cache_overflow_rejections;
    uint64_t prompt_cache_allocation_failures;
    uint64_t kv_capacity_bytes;
} aci_batcher_prompt_state_stats_v1;

#define ACI_BATCHER_KV_OCCUPANCY_STATS_VERSION_1 1u

/**
 * KV-cell occupancy snapshot availability.
 *
 * Counts are meaningful only when availability is AVAILABLE. UNAVAILABLE is
 * returned before initialization and after the scheduler releases its
 * contexts. UNSUPPORTED means an active context has no authoritative cell
 * accounting. Non-available snapshots return zero counts.
 */
enum aci_batcher_kv_occupancy_availability {
    ACI_BATCHER_KV_OCCUPANCY_UNAVAILABLE = 0,
    ACI_BATCHER_KV_OCCUPANCY_AVAILABLE   = 1,
    ACI_BATCHER_KV_OCCUPANCY_UNSUPPORTED = 2,
};

/**
 * Thread-safe logical KV-cell occupancy snapshot.
 *
 * Set struct_size to sizeof(aci_batcher_kv_occupancy_stats_v1) and version to
 * ACI_BATCHER_KV_OCCUPANCY_STATS_VERSION_1 before calling the getter. The
 * getter writes reserved as zero; callers must ignore it.
 */
typedef struct aci_batcher_kv_occupancy_stats_v1 {
    uint32_t struct_size;
    uint32_t version;
    uint32_t availability;
    uint32_t reserved;
    uint64_t occupied_cells;
    uint64_t capacity_cells;
} aci_batcher_kv_occupancy_stats_v1;

/** Streaming delta types. */
enum aci_delta_type {
    ACI_DELTA_TEXT       = 0,  // content text
    ACI_DELTA_REASONING  = 1,  // thinking/reasoning text
    ACI_DELTA_TOOL_START = 2,  // tool call started (text = tool name)
    ACI_DELTA_TOOL_ARGS  = 3,  // tool call arguments delta
    ACI_DELTA_JSON_EVENT = 4,  // raw OpenAI-compatible stream JSON
    ACI_DELTA_KEEPALIVE  = 5,  // cancellation poll; no user-visible delta
};

/**
 * Streaming callback.
 * @param type       Delta type (text, reasoning, tool_start, tool_args).
 * @param text       The delta text/name/arguments.
 * @param tool_index For tool deltas, the tool call index.
 * @param tool_id    For ACI_DELTA_TOOL_START, the tool call ID.
 * @param user_data  Opaque pointer.
 * @return false to cancel generation.
 */
typedef bool (*aci_stream_callback)(
    enum aci_delta_type type,
    const char * text,
    int tool_index,
    const char * tool_id,
    void * user_data
);

/**
 * Abort callback.
 * @return true to cancel generation.
 */
typedef bool (*aci_abort_callback)(void * user_data);

/**
 * Create a session with a dedicated KV cache pool (seq_id).
 */
LLAMA_API aci_session * aci_session_init(
    struct llama_model * model,
    struct llama_context * ctx,
    int32_t seq_id
);

/**
 * Run a chat completion with KV cache reuse and optional streaming.
 * Returns heap-allocated JSON response. Caller frees with aci_str_free().
 */
LLAMA_API const char * aci_session_chat(
    aci_session * session,
    const char * request_json,
    aci_stream_callback callback,
    void * user_data
);

/**
 * Run a chat completion with an explicit abort callback.
 * Returns heap-allocated JSON response. Caller frees with aci_str_free().
 */
LLAMA_API const char * aci_session_chat_with_abort(
    aci_session * session,
    const char * request_json,
    aci_stream_callback callback,
    void * stream_user_data,
    aci_abort_callback abort_callback,
    void * abort_user_data
);

/**
 * Default continuous-batching runtime parameters.
 */
ACI_BATCHER_API aci_batcher_params aci_batcher_default_params(void);

/** Default embedded prompt-state options. Prompt cache and checkpoints are off. */
ACI_BATCHER_API aci_batcher_prompt_state_options_v1 aci_batcher_default_prompt_state_options_v1(void);

/** Default speculative options. DSpark is disabled. */
ACI_BATCHER_API aci_batcher_speculative_options_v1 aci_batcher_default_speculative_options_v1(void);

/**
 * Create an embedded llama.cpp server scheduler with continuous batching.
 *
 * The batcher owns its model, context, slots, and scheduler thread.
 */
ACI_BATCHER_API aci_batcher * aci_batcher_init(const aci_batcher_params * params);

/**
 * Create an embedded batcher with versioned prompt-state controls.
 *
 * The legacy aci_batcher_init() delegates to this entrypoint with the default
 * fail-safe options.
 */
ACI_BATCHER_API aci_batcher * aci_batcher_init_with_options_v1(
    const aci_batcher_params * params,
    const aci_batcher_prompt_state_options_v1 * options
);

/**
 * Create an embedded batcher with versioned prompt-state and speculative
 * controls. Legacy initializers delegate here with DSpark disabled.
 */
ACI_BATCHER_API aci_batcher * aci_batcher_init_with_options_v2(
    const aci_batcher_params * params,
    const aci_batcher_prompt_state_options_v1 * prompt_state_options,
    const aci_batcher_speculative_options_v1 * speculative_options
);

/**
 * Run a chat/responses request through the embedded continuous batcher.
 *
 * `request_json` is OpenAI-compatible request JSON. If `callback` is not NULL,
 * the request is forced into streaming mode and callback receives raw
 * OpenAI-compatible stream JSON events via ACI_DELTA_JSON_EVENT.
 *
 * Thread-safety: safe to call concurrently from multiple threads on the same
 * `batcher`. Safe to call concurrently with `aci_batcher_free` for calls that
 * were initiated BEFORE `aci_batcher_free` started: such in-flight calls are
 * aborted (generation stops promptly via the batcher's stop flag) and
 * `aci_batcher_free` blocks until every in-flight call has returned before
 * destroying the batcher's routes/context. A chat call that begins AFTER
 * `aci_batcher_free` has started will be rejected and returns
 * `{"error":"aci_batcher is shutting down"}`. The caller MUST NOT start new
 * `aci_batcher_chat` calls after invoking `aci_batcher_free`.
 *
 * Returns heap-allocated JSON response. Caller frees with aci_str_free().
 */
ACI_BATCHER_API const char * aci_batcher_chat(
    aci_batcher * batcher,
    const char * request_json,
    aci_stream_callback callback,
    void * user_data
);

/**
 * Run a chat/responses request with an explicit abort callback.
 *
 * `callback` controls streaming independently from `abort_callback`. A NULL
 * streaming callback preserves the request's non-streaming response shape.
 * Callbacks may be invoked multiple times during this call and are not
 * retained after it returns.
 * Returns heap-allocated JSON response. Caller frees with aci_str_free().
 */
ACI_BATCHER_API const char * aci_batcher_chat_with_abort(
    aci_batcher * batcher,
    const char * request_json,
    aci_stream_callback callback,
    void * stream_user_data,
    aci_abort_callback abort_callback,
    void * abort_user_data
);

/** Actual shared context length of the embedded batcher. */
ACI_BATCHER_API uint32_t aci_batcher_context_length(const aci_batcher * batcher);

/** True for non-autoregressive models whose prompt state has no KV cache. */
ACI_BATCHER_API bool aci_batcher_is_decision_model(const aci_batcher * batcher);

/** Whether the loaded model/chat template supports reasoning. */
ACI_BATCHER_API bool aci_batcher_supports_reasoning(const aci_batcher * batcher);

/**
 * Return the batcher-owned JSON reasoning capability object.
 *
 * The returned pointer remains valid until aci_batcher_free() and must not be
 * freed by the caller. The object has the shape
 * {"efforts":string[],"defaultEffort":string|null,"canDisable":boolean}.
 */
ACI_BATCHER_API const char * aci_batcher_reasoning_capabilities_json(const aci_batcher * batcher);

/** Whether the loaded model+mmproj accepts image (vision) input. */
ACI_BATCHER_API bool aci_batcher_supports_vision(const aci_batcher * batcher);

/** Whether the loaded model+mmproj accepts audio input. */
ACI_BATCHER_API bool aci_batcher_supports_audio(const aci_batcher * batcher);

/** Whether the loaded model+mmproj accepts video input (frame sampling).
 *  Reflects the engine build and model only; decoding additionally requires
 *  ffmpeg/ffprobe on the host at request time. */
ACI_BATCHER_API bool aci_batcher_supports_video(const aci_batcher * batcher);

/** Active internal speculative mode: "dspark", "mtp", or "none". */
ACI_BATCHER_API const char * aci_batcher_speculative_mode(const aci_batcher * batcher);

/** Structured DSpark activation or fallback reason. */
ACI_BATCHER_API const char * aci_batcher_dspark_status(const aci_batcher * batcher);

/**
 * Read a thread-safe prompt-state accounting snapshot.
 *
 * The caller must initialize stats->struct_size and stats->version for v1.
 */
ACI_BATCHER_API bool aci_batcher_get_prompt_state_stats_v1(
    const aci_batcher * batcher,
    aci_batcher_prompt_state_stats_v1 * stats
);

/**
 * Read a thread-safe KV-cell occupancy snapshot.
 *
 * The caller must initialize stats->struct_size and stats->version for v1.
 * Returns false only when batcher or stats is null, or the supplied size or
 * version is invalid; false leaves stats untouched. A true return represents
 * AVAILABLE, UNAVAILABLE, or UNSUPPORTED explicitly through availability.
 */
ACI_BATCHER_API bool aci_batcher_get_kv_occupancy_stats_v1(const aci_batcher *                 batcher,
                                                           aci_batcher_kv_occupancy_stats_v1 * stats);

/** Count tokens for plain text with the loaded model vocabulary. */
ACI_BATCHER_API int32_t aci_batcher_count_text_tokens(aci_batcher * batcher, const char * text);

/** Last initialization/runtime error, or NULL. Do not free. */
ACI_BATCHER_API const char * aci_batcher_last_error(const aci_batcher * batcher);

/**
 * Free the embedded batcher, terminating the scheduler thread.
 *
 * Thread-safety: safe to call concurrently with `aci_batcher_chat` on the same
 * `batcher`. This function first signals in-flight chat calls to abort, then
 * blocks until every in-flight `aci_batcher_chat` call has returned before
 * destroying the batcher's routes/context. After `aci_batcher_free` returns,
 * the `batcher` pointer is invalid and must not be used by any thread.
 *
 * The caller MUST NOT call `aci_batcher_free` twice on the same `batcher`, and
 * MUST NOT call any other `aci_batcher_*` function on it after `aci_batcher_free`
 * returns. (The other read-only accessors — `aci_batcher_context_length`,
 * `aci_batcher_supports_*`, `aci_batcher_last_error`,
 * `aci_batcher_get_kv_occupancy_stats_v1`,
 * `aci_batcher_count_text_tokens`, `aci_batcher_get_prompt_state_stats_v1` — are
 * not drained by `aci_batcher_free`; the caller must ensure they are not called
 * concurrently with or after `aci_batcher_free`.)
 */
ACI_BATCHER_API void aci_batcher_free(aci_batcher * batcher);

/** Reset this session's KV cache pool. */
LLAMA_API void aci_session_clear(aci_session * session);

/** Free the session. Does NOT free model or context. */
LLAMA_API void aci_session_free(aci_session * session);

/** Free a heap-allocated string. */
LLAMA_API void aci_str_free(const char * str);

#ifdef __cplusplus
}
#endif
