#pragma once

#include "laya.h"
#include "nlohmann/json.hpp"

using common_json = nlohmann::ordered_json;

void laya_validate_request(const common_json & input);
common_json laya_decide(const laya_model * model, laya_context * ctx, const common_json & input);
