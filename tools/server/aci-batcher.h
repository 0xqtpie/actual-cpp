#pragma once

#include "aci-chat.h"
#include "common.h"

#include <string>

common_params aci_batcher_common_params(const aci_batcher_params & input);
common_params aci_batcher_common_params(
        const aci_batcher_params & input,
        const aci_batcher_prompt_state_options_v1 & options);

bool aci_batcher_validate_prompt_state_options(
        const aci_batcher_prompt_state_options_v1 * options,
        std::string & error);

bool aci_batcher_validate_speculative_options(
        const aci_batcher_speculative_options_v1 * options,
        std::string & error);

bool aci_batcher_configure_dspark(
        common_params & params,
        const aci_batcher_speculative_options_v1 & options,
        bool has_local_cuda_device,
        std::string & status);

struct server_kv_occupancy_stats;

bool aci_batcher_write_kv_occupancy_stats_v1(const server_kv_occupancy_stats &   snapshot,
                                             aci_batcher_kv_occupancy_stats_v1 * stats);
