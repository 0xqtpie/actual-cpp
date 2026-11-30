#pragma once

#include "ggml.h"
#include "llama.h"

#include <string>
#include <vector>

// All declarations in this header use only C types in their signatures and the
// C++ implementations in common/fit.cpp catch exceptions internally before
// returning, so they are safe to expose as a C ABI. Wrapping in `extern "C"`
// emits unmangled symbols, which lets downstream FFI consumers (e.g. the
// a Rust crate via bindgen) resolve them without resorting to
// platform-specific name-mangling. Without this, common_fit_params link
// errors as "undefined symbol: common_fit_params" because the actual mangled
// symbol in libllama-common.a is `_Z17common_fit_params...`.
#ifdef __cplusplus
extern "C" {
#endif

enum common_params_fit_status {
    COMMON_PARAMS_FIT_STATUS_SUCCESS = 0, // found allocations that are projected to fit
    COMMON_PARAMS_FIT_STATUS_FAILURE = 1, // could not find allocations that are projected to fit
    COMMON_PARAMS_FIT_STATUS_ERROR   = 2, // a hard error occurred, e.g. because no model could be found at the specified path
};

// fits mparams and cparams to free device memory (assumes system memory is unlimited)
//   - returns true if the parameters could be successfully modified to fit device memory
//   - this function is NOT thread safe because it modifies the global llama logger state
//   - only parameters that have the same value as in llama_default_model_params are modified
//     with the exception of the context size which is modified if and only if equal to 0
common_params_fit_status common_fit_params(
                         const char * path_model,
                 llama_model_params * mparams,
               llama_context_params * cparams,
                              float * tensor_split,          // writable buffer for tensor split, needs at least llama_max_devices elements
   llama_model_tensor_buft_override * tensor_buft_overrides, // writable buffer for overrides, needs at least llama_max_tensor_buft_overrides elements
                             size_t * margins,               // margins of memory to leave per device in bytes
                           uint32_t   n_ctx_min,             // minimum context size to set when trying to reduce memory use
                     ggml_log_level   log_level);            // minimum log level to print during fitting, lower levels go to debug log

// print estimated memory to stdout
void common_fit_print(
                         const char * path_model,
                 llama_model_params * mparams,
               llama_context_params * cparams);

void common_memory_breakdown_print(const llama_context * ctx);

struct common_device_memory_data {
    int64_t total;
    int64_t free;
    size_t  model;
    size_t  context;
    size_t  compute;
};

using common_device_memory_data_vec = std::vector<common_device_memory_data>;

#ifdef __cplusplus
}  // extern "C"

// Load a model + context with no_alloc and return the per-device memory breakdown.
common_device_memory_data_vec common_get_device_memory_data(
                         const char * path_model,
           const llama_model_params * mparams,
         const llama_context_params * cparams,
    std::vector<ggml_backend_dev_t> & devs,
                           uint32_t & hp_ngl,
                           uint32_t & hp_n_ctx_train,
                           uint32_t & hp_n_expert,
                     ggml_log_level   log_level);

bool common_fit_account_shared_host_memory(
    const std::vector<ggml_backend_dev_t> & devices,
    ggml_backend_dev_t                      shared_host_device,
    common_device_memory_data_vec &         memory,
    std::string &                           error);

// Moving layers to CPU frees nothing when every fitted device shares host memory.
struct common_fit_unified_check {
    bool        unified; // every fitted device is the shared-host device
    bool        fits;    // projected use leaves at least the margin free
    std::string message; // refusal reason with numbers when unified && !fits
};

common_fit_unified_check common_fit_check_unified(
    const std::vector<ggml_backend_dev_t> & devices,
    ggml_backend_dev_t                      shared_host_device,
    int64_t                                 projected_used,
    int64_t                                 free,
    int64_t                                 margin,
    uint32_t                                n_ctx,
    bool                                    n_ctx_user_set,
    uint32_t                                n_seq_max);

// C++ extension for callers that can identify a unique unified-memory device.
common_params_fit_status common_fit_params_with_shared_host(
                         const char * path_model,
                 llama_model_params * mparams,
               llama_context_params * cparams,
                              float * tensor_split,
   llama_model_tensor_buft_override * tensor_buft_overrides,
                             size_t * margins,
                           uint32_t   n_ctx_min,
                     ggml_log_level   log_level,
                 ggml_backend_dev_t   shared_host_device);
#endif
