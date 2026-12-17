#include "actual-engine.h"
#include "actual-policy.h"

#include "actual-laya.h"
#include "chat.h"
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

// ---------------------------------------------------------------------------
// speculative policy + RPC ring
// ---------------------------------------------------------------------------

bool aci_server_configure_speculative(
        common_params & params, std::string & dspark_status, common_params & fallback_params) {
    dspark_status = "not_configured";

    // the embedded-MTP-head auto rule
    aci_configure_mtp_auto(params);

    // the load-failure retry keeps everything but the block drafter
    fallback_params = params;

    if (params.aci_dspark_draft.empty()) {
        return false;
    }

    const bool configured = aci_configure_dspark(
        params, params.aci_dspark_draft, aci_has_local_cuda_device(), dspark_status);
    if (configured) {
        LOG_INF("%s: DSpark activation status: %s\n", __func__, dspark_status.c_str());
    } else {
        LOG_WRN("%s: DSpark disabled: %s\n", __func__, dspark_status.c_str());
    }
    return configured;
}

bool aci_server_register_rpc_ring(const common_params & params, std::string & error) {
    if (params.rpc_servers.empty() || params.rpc_topology != RPC_TOPOLOGY_RING) {
        return true;
    }

    uint32_t n_layers = 0;
    if (!aci_model_path_layer_count(params.model.path, n_layers)) {
        error = "failed to read model layer count for RPC ring topology";
        return false;
    }
    return aci_register_rpc_ring(params, n_layers, error);
}

// ---------------------------------------------------------------------------
// /props "aci" object and /metrics extension
// ---------------------------------------------------------------------------

aci_gpu_layers aci_server_gpu_layers(int32_t n_layer, int32_t n_gpu_layers) {
    const int32_t total = n_layer + 1;
    return { n_gpu_layers < 0 ? total : std::min(n_gpu_layers, total), total };
}

json aci_server_props_json(
        const common_params & params,
        const struct server_context_meta & meta,
        uint32_t context_length,
        const std::string & speculative_mode,
        const std::string & dspark_status,
        bool decision_model) {
    bool supports_reasoning = meta.chat_params.enable_thinking;
    json capabilities = json {
        { "efforts",       json::array() },
        { "defaultEffort", nullptr },
        { "canDisable",    false },
    };
    if (meta.chat_params.use_jinja) {
        const auto capabilities_meta = common_chat_templates_reasoning_capabilities(meta.chat_params.tmpls.get());
        supports_reasoning = supports_reasoning || !capabilities_meta.efforts.empty();
        capabilities = json {
            { "efforts",       capabilities_meta.efforts },
            { "defaultEffort", capabilities_meta.default_effort ? json(*capabilities_meta.default_effort) : json(nullptr) },
            { "canDisable",    capabilities_meta.can_disable },
        };
    }

    const aci_gpu_layers gpu_layers = aci_server_gpu_layers(meta.model_n_layer, meta.model_n_gpu_layers);

    return json {
        { "context_length",         context_length },
        { "n_ctx_train",            meta.model_n_ctx_train },
        { "gpu_layers",             gpu_layers.offloaded },
        { "gpu_layers_total",       gpu_layers.total },
        { "total_slots",            params.n_parallel },
        { "supports_reasoning",     supports_reasoning },
        { "reasoning_capabilities", capabilities },
        { "speculative_mode",       speculative_mode },
        { "dspark_status",          dspark_status },
        { "decision_model",         decision_model },
    };
}

std::string aci_server_metrics_lines(
        const struct server_prompt_state_stats & prompt_state,
        const struct server_kv_occupancy_stats & kv) {
    std::stringstream out;

    auto line = [&out](const char * type, const std::string & name, const std::string & help, const std::string & value) {
        out << "# HELP llamacpp:" << name << " " << help << "\n"
            << "# TYPE llamacpp:" << name << " " << type << "\n"
            << "llamacpp:" << name << " " << value << "\n";
    };

    line("gauge",   "prompt_cache_bytes", "Retained prompt-cache capacity in bytes.", std::to_string(prompt_state.prompt_cache.current_bytes));
    line("gauge",   "prompt_cache_limit_bytes", "Configured prompt-cache byte limit (0 when disabled).", std::to_string(prompt_state.prompt_cache.limit_bytes));
    line("gauge",   "prompt_cache_entries", "Number of prompt-cache entries.", std::to_string(prompt_state.prompt_cache.entries));
    line("counter", "prompt_cache_evictions_total", "Prompt-cache entries evicted to respect the limit.", std::to_string(prompt_state.prompt_cache.evictions));
    line("counter", "prompt_cache_oversized_rejections_total", "Prompts rejected for exceeding the prompt-cache byte limit.", std::to_string(prompt_state.prompt_cache.oversized_rejections));
    line("counter", "prompt_cache_overflow_rejections_total", "Prompt-cache inserts rejected because the limit was already reached.", std::to_string(prompt_state.prompt_cache.overflow_rejections));
    line("counter", "prompt_cache_allocation_failures_total", "Prompt-cache allocation failures.", std::to_string(prompt_state.prompt_cache.allocation_failures));
    line("gauge",   "live_checkpoint_bytes", "Bytes retained by live context checkpoints.", std::to_string(prompt_state.live_checkpoint_bytes));
    line("gauge",   "kv_capacity_bytes", "KV-cache capacity in bytes.", std::to_string(prompt_state.kv_capacity_bytes));

    // KV occupancy availability: 0 unavailable, 1 available, 2 unsupported
    int kv_state = 0;
    uint64_t kv_occupied = 0;
    uint64_t kv_capacity = 0;
    switch (kv.availability) {
        case SERVER_KV_OCCUPANCY_AVAILABLE:
            if (kv.capacity_cells == 0 || kv.occupied_cells > kv.capacity_cells) {
                kv_state = 2;
            } else {
                kv_state = 1;
                kv_occupied = kv.occupied_cells;
                kv_capacity = kv.capacity_cells;
            }
            break;
        case SERVER_KV_OCCUPANCY_UNSUPPORTED:
            kv_state = 2;
            break;
        case SERVER_KV_OCCUPANCY_UNAVAILABLE:
        default:
            kv_state = 0;
            break;
    }

    line("gauge", "kv_occupancy_state", "KV-cell occupancy availability (0 unavailable, 1 available, 2 unsupported).", std::to_string(kv_state));
    line("gauge", "kv_cells_occupied", "Occupied KV cells.", std::to_string(kv_occupied));
    line("gauge", "kv_cells_capacity", "Total KV cells.", std::to_string(kv_capacity));

    return out.str();
}
