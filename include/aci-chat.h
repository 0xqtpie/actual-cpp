/**
 * ACI Chat FFI — session-based inference with KV cache reuse.
 *
 * Multiple sessions share one context, each with its own seq_id
 * for discrete KV cache pools. JSON in, JSON out.
 */

#pragma once

#include <stdint.h>
#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct aci_session aci_session;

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

/** Reset this session's KV cache pool. */
LLAMA_API void aci_session_clear(aci_session * session);

/** Free the session. Does NOT free model or context. */
LLAMA_API void aci_session_free(aci_session * session);

/** Free a heap-allocated string. */
LLAMA_API void aci_str_free(const char * str);

#ifdef __cplusplus
}
#endif
