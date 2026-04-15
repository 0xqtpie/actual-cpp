/**
 * ACI Extension API
 *
 * Extensions to llama.cpp for the Actual Computer inference runtime.
 *
 * Includes:
 *   - Initialization with proper logging setup
 *   - Post-sampler logprobs capture for Open Responses spec compliance
 *   - Stop sequence detection
 */

#pragma once

#include <stdint.h>
#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Initialization API
 *
 * aci_init() must be called before any other llama.cpp or ACI functions.
 * It sets up logging to prevent stderr output (which would corrupt TUI displays)
 * and initializes the llama backend.
 */

/**
 * Log callback type for ACI logging.
 *
 * When provided, all llama.cpp and ggml log messages are forwarded to this
 * callback instead of being written to stderr. This is essential for TUI
 * applications where stderr output would corrupt the display.
 *
 * @param level     Log level (GGML_LOG_LEVEL_ERROR, WARN, INFO, DEBUG, etc.)
 * @param text      Log message text (null-terminated, may include newline)
 * @param user_data User-provided context pointer from aci_init()
 */
typedef void (*aci_log_callback)(enum ggml_log_level level, const char * text, void * user_data);

/**
 * Initialize the ACI runtime.
 *
 * This function MUST be called before any other llama.cpp or ACI operations.
 * It performs the following:
 *   1. Sets up log callbacks to redirect llama.cpp and ggml output
 *   2. Initializes the llama backend
 *
 * If log_callback is NULL, logs are silently discarded (no stderr output).
 * For CLI applications without TUI, you may want to provide a callback that
 * writes to stderr yourself.
 *
 * This function is idempotent - subsequent calls are no-ops.
 *
 * @param log_callback  Callback for log messages, or NULL to discard logs
 * @param user_data     User context passed to log_callback
 */
LLAMA_API void aci_init(aci_log_callback log_callback, void * user_data);

/*
 * Post-sampler Logprobs API
 *
 * This extension provides a sampling API that captures the post-sampler
 * probability distribution for Open Responses spec compliance. It wraps
 * llama.cpp's sampling to:
 *   - Expose logprobs matching the exact distribution sampled from
 *   - Prevent double-accept bugs (accepts exactly once internally)
 *   - Use caller-owned buffers for zero per-token heap allocations
 *
 * Usage:
 *   - If logprobs not needed: pass out=NULL for fast-path (identical to llama_sampler_sample)
 *   - If logprobs needed: provide aci_logprobs_result + optional bytes_buf
 *
 * Thread safety: Same as llama_sampler_sample - not thread-safe on same sampler.
 */

/** Maximum number of top logprobs that can be returned (Open Responses spec limit) */
#define ACI_LOGPROBS_MAX 20

/** Flags for aci_sampler_sample_with_logprobs behavior */
enum aci_logprobs_flags {
    ACI_LOGPROBS_F_NONE                    = 0,
    /** Include the selected token as top[0] (useful for unified iteration) */
    ACI_LOGPROBS_F_INCLUDE_SELECTED_IN_TOP = 1 << 0,
    /** Write token bytes to bytes_buf (requires bytes_buf to be provided) */
    ACI_LOGPROBS_F_INCLUDE_BYTES           = 1 << 1,
    /** Pass special=1 to llama_token_to_piece for special token text */
    ACI_LOGPROBS_F_SPECIAL_TOKENS          = 1 << 2,
};

/**
 * A single token's logprob data with optional byte representation.
 *
 * bytes_off/bytes_len reference into the caller-provided bytes_buf.
 * If ACI_LOGPROBS_F_INCLUDE_BYTES was not set, bytes_off=0 and bytes_len=0.
 */
typedef struct aci_logprob_item {
    llama_token token;       /**< The token ID */
    float       logprob;     /**< Natural log of probability; -INFINITY for zero prob */
    uint32_t    bytes_off;   /**< Offset into bytes_buf where token bytes start */
    uint32_t    bytes_len;   /**< Length of token bytes */
} aci_logprob_item;

/**
 * Result structure containing selected token and top-N alternatives.
 *
 * Caller allocates this on stack. No heap allocations needed.
 */
typedef struct aci_logprobs_result {
    /** The selected (sampled) token with its logprob */
    aci_logprob_item selected;

    /** Number of entries in top[] (0 to ACI_LOGPROBS_MAX) */
    uint32_t n_top;

    /** Top-N tokens by probability, sorted descending by logprob */
    aci_logprob_item top[ACI_LOGPROBS_MAX];
} aci_logprobs_result;

/**
 * Sample a token with optional logprobs capture.
 *
 * This function performs sampling AND accepts the token into the sampler's state.
 * Do NOT call llama_sampler_accept() on the returned token - it's already accepted.
 *
 * @param smpl          The sampler chain (must have been applied via decode)
 * @param ctx           The llama context
 * @param idx           Batch index for logits (-1 for last)
 * @param top_n         Number of top alternatives to return (0 to ACI_LOGPROBS_MAX)
 * @param flags         Combination of aci_logprobs_flags
 * @param out           Output for logprobs result, or NULL for fast-path (no logprobs)
 * @param bytes_buf     Buffer for token bytes (required if INCLUDE_BYTES flag set)
 * @param bytes_buf_cap Capacity of bytes_buf in bytes
 * @param bytes_buf_used Output: actual bytes written to bytes_buf (optional)
 *
 * @return The selected token ID (>=0) on success, negative error code on failure:
 *         -1: invalid smpl or ctx
 *         -2: model not available
 *         -3: invalid vocab size
 *         -4: logits not available
 *         -5: bytes_buf required but not provided
 *         -6: bytes_buf_cap too small
 *         -7: sampler returned invalid selection
 *         -8: failed to write selected token bytes
 *         -9: failed to write top-N token bytes
 */
LLAMA_API int32_t aci_sampler_sample_with_logprobs(
    struct llama_sampler * smpl,
    struct llama_context * ctx,
    int32_t idx,
    int32_t top_n,
    int32_t flags,
    aci_logprobs_result * out,
    uint8_t * bytes_buf,
    uint32_t bytes_buf_cap,
    uint32_t * bytes_buf_used
);

/**
 * Calculate upper bound for bytes_buf capacity.
 *
 * Uses llama_model_max_token_len(model) * (1 + top_n) to ensure sufficient space.
 * Call this once per model to determine buffer size for reuse across tokens.
 *
 * @param model  The llama model
 * @param top_n  Number of top alternatives (0 to ACI_LOGPROBS_MAX)
 *
 * @return Required bytes_buf capacity, or 0 if model is NULL
 */
LLAMA_API uint32_t aci_logprobs_bytes_upper_bound(
    const struct llama_model * model,
    int32_t top_n
);

/*
 * Stop Sequence Detection API
 *
 * This extension provides efficient stop sequence matching for generation loops.
 * It maintains a rolling buffer of recent text and checks for suffix matches
 * against user-provided stop sequences.
 *
 * Usage:
 *   1. Create context with aci_stop_seq_create(sequences, n_sequences)
 *   2. After each token, call aci_stop_seq_feed(ctx, token_text, len)
 *   3. Check aci_stop_seq_matched(ctx) - returns index of matched sequence or -1
 *   4. Call aci_stop_seq_free(ctx) when done
 *
 * Thread safety: Not thread-safe. Use one context per generation stream.
 */

/** Opaque stop sequence context */
typedef struct aci_stop_seq_ctx aci_stop_seq_ctx;

/**
 * Create a stop sequence detection context.
 *
 * @param sequences    Array of null-terminated stop sequence strings
 * @param n_sequences  Number of stop sequences
 * @return Opaque context pointer, or NULL on allocation failure
 */
LLAMA_API aci_stop_seq_ctx * aci_stop_seq_create(
    const char * const * sequences,
    int32_t n_sequences
);

/**
 * Feed generated text into the stop sequence detector.
 *
 * Call this after each token is generated, passing the token's text.
 * The detector maintains a rolling buffer and checks for matches.
 *
 * @param ctx       Stop sequence context
 * @param text      Token text (does not need to be null-terminated)
 * @param text_len  Length of text in bytes
 */
LLAMA_API void aci_stop_seq_feed(
    aci_stop_seq_ctx * ctx,
    const char * text,
    int32_t text_len
);

/**
 * Check if any stop sequence has been matched.
 *
 * @param ctx  Stop sequence context
 * @return Index of matched stop sequence (0-based), or -1 if no match
 */
LLAMA_API int32_t aci_stop_seq_matched(const aci_stop_seq_ctx * ctx);

/**
 * Get the length of the matched stop sequence.
 *
 * Use this to know how many bytes to strip from the output when a stop
 * sequence is detected.
 *
 * @param ctx  Stop sequence context
 * @return Length of matched stop sequence in bytes, or 0 if no match
 */
LLAMA_API int32_t aci_stop_seq_matched_len(const aci_stop_seq_ctx * ctx);

/**
 * Reset the stop sequence detector state.
 *
 * Call this to reuse the context for a new generation without reallocating.
 *
 * @param ctx  Stop sequence context
 */
LLAMA_API void aci_stop_seq_reset(aci_stop_seq_ctx * ctx);

/**
 * Free a stop sequence detection context.
 *
 * @param ctx  Stop sequence context (safe to pass NULL)
 */
LLAMA_API void aci_stop_seq_free(aci_stop_seq_ctx * ctx);

#ifdef __cplusplus
}
#endif

