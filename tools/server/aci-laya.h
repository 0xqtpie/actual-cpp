#pragma once

#include "aci-chat.h"
#include "laya-decision.h"
#include <functional>
#include <memory>
#include <mutex>

struct aci_laya {
    std::unique_ptr<laya_model, decltype(&laya_model_free)> model;
    std::unique_ptr<laya_context, decltype(&laya_free)> context;
    std::mutex mutex;

    explicit aci_laya(const aci_batcher_params & params);
    common_json chat(const common_json & body, aci_stream_callback callback, void * data,
                     const std::function<bool()> & should_stop);
};

bool aci_laya_model_file(const char * path);
