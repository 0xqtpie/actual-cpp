// Actual fork: actual-server engine wiring. Owns the fork-specific startup policy
// (speculative decoding, RPC ring), the laya decision-model serving mode, the
// /props "aci" object, the /metrics extension and the /v1/responses/compact
// route. See tools/server/README-actual.md (managed-engines contract).

#pragma once

#include "server-context.h"

#include <nlohmann/json.hpp>
#include <string>

using json = nlohmann::ordered_json;

struct common_params;

// Apply the engine-side speculative policy before the model load:
// the embedded-MTP-head auto rule, then the DSpark/DFlash qualification.
// Returns true when the block drafter was configured (dspark_status
// "enabled" / "enabled_dflash"), false otherwise (dspark_status explains why).
// fallback_params receives the parameters without the block drafter, for the
// retry when the load with it fails.
bool aci_server_configure_speculative(
        common_params & params, std::string & dspark_status, common_params & fallback_params);

// Register the RPC ring topology when --rpc-topology ring is requested
// (hub peers are registered at --rpc parse time).
bool aci_server_register_rpc_ring(const common_params & params, std::string & error);

// Layers on accelerators after the fit, and how many a full offload places.
// llama.cpp counts the output layer, so a full offload is n_layer + 1; a
// negative n_gpu_layers means every layer.
struct aci_gpu_layers {
    int32_t offloaded;
    int32_t total;
};
aci_gpu_layers aci_server_gpu_layers(int32_t n_layer, int32_t n_gpu_layers);

// The "aci" object of GET /props. context_length is llama_n_ctx of the target
// context.
json aci_server_props_json(
        const common_params & params,
        const struct server_context_meta & meta,
        uint32_t context_length,
        const std::string & speculative_mode,
        const std::string & dspark_status,
        bool decision_model);

// The aci-specific GET /metrics lines (llamacpp:prompt_cache_* and
// llamacpp:kv_* gauges).
std::string aci_server_metrics_lines(
        const struct server_prompt_state_stats & prompt_state,
        const struct server_kv_occupancy_stats & kv_occupancy);

