// Actual fork: engine-side policy shared by actual-server startup, /props and
// /metrics: the MTP / DSpark / DFlash / RPC-ring rules.

#pragma once

#include "common.h"

#include <string>

// True when the GGUF carries an embedded MTP head (a *.nextn_predict_layers
// metadata key with a positive value).
bool aci_model_path_has_mtp_head(const std::string & path);

// True when a CUDA backend device is registered locally.
bool aci_has_local_cuda_device();

// MTP policy: an explicit sidecar draft wins, otherwise an embedded MTP head is used.
// n_max = 4, n_min = 0.
void aci_configure_mtp(common_params & params, const std::string & mtp_draft_path);

// Embedded-MTP-head auto rule: with no explicit
// speculative config and --spec-auto on, a model with an MTP head runs DRAFT_MTP.
void aci_configure_mtp_auto(common_params & params);

// DSpark/DFlash block-drafter qualification: plain DFlash first, then DSpark
// which needs a local CUDA device and a qwen3 F32/F16/BF16 target. Returns
// true when the drafter was configured into `params` (status "enabled" or
// "enabled_dflash");
// false leaves `params` untouched and reports why in `status`.
bool aci_configure_dspark(
        common_params & params,
        const std::string & draft_path,
        bool has_local_cuda_device,
        std::string & status);

// "dspark" | "dflash" | "mtp" | "none" for /props, from the final parameters
// and the DSpark activation status.
std::string aci_speculative_mode(const common_params & params, bool dspark_configured, const std::string & dspark_status);
