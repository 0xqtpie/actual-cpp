#pragma once

#include "laya.h"
#include "nlohmann/json.hpp"

using laya_json = nlohmann::ordered_json;

void laya_validate_request(const laya_json & input);
laya_json laya_decide(const laya_model * model, laya_context * ctx, const laya_json & input);
