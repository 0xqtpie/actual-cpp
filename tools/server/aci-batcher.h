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
