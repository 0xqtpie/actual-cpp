#include "aci-chat.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::ordered_json;

static const char * request_json =
    "{\"messages\":[{\"role\":\"user\",\"content\":\"Name the four seasons in one sentence.\"}],"
    "\"max_tokens\":48,\"seed\":1234,\"temperature\":0.0,\"top_k\":1,\"stream\":false}";

static aci_batcher * create_batcher(const char * target_path, const char * draft_path) {
    aci_batcher_params params = aci_batcher_default_params();
    params.model_path = target_path;
    params.n_gpu_layers = -1;
    params.n_ctx = 4096;
    params.n_batch = 512;
    params.n_ubatch = 512;
    params.n_threads = 4;
    params.n_threads_batch = 4;
    params.n_parallel = 4;

    aci_batcher * batcher = nullptr;
    if (draft_path != nullptr) {
        aci_batcher_prompt_state_options_v1 prompt_options = aci_batcher_default_prompt_state_options_v1();
        aci_batcher_speculative_options_v1 speculative_options = aci_batcher_default_speculative_options_v1();
        speculative_options.dspark_draft_path = draft_path;
        batcher = aci_batcher_init_with_options_v2(&params, &prompt_options, &speculative_options);
    } else {
        batcher = aci_batcher_init(&params);
    }

    if (batcher == nullptr) {
        std::fprintf(stderr, "aci_batcher initialization returned null\n");
        return nullptr;
    }
    if (const char * error = aci_batcher_last_error(batcher)) {
        std::fprintf(stderr, "aci_batcher initialization failed: %s\n", error);
        aci_batcher_free(batcher);
        return nullptr;
    }

    const std::string mode = aci_batcher_speculative_mode(batcher);
    const std::string status = aci_batcher_dspark_status(batcher);
    std::fprintf(stderr, "speculative mode=%s dspark_status=%s\n", mode.c_str(), status.c_str());

    const bool activation_valid = draft_path == nullptr
        ? (mode == "none" || mode == "mtp")
        : (mode == "dspark" && status == "enabled") || (mode == "dflash" && status == "enabled_dflash");
    if (!activation_valid) {
        std::fprintf(stderr, "unexpected DSpark activation state\n");
        aci_batcher_free(batcher);
        return nullptr;
    }

    return batcher;
}

static bool run_generation(aci_batcher * batcher, json & choice) {
    const char * response_ptr = aci_batcher_chat(batcher, request_json, nullptr, nullptr);
    if (response_ptr == nullptr) {
        std::fprintf(stderr, "aci_batcher_chat returned null\n");
        return false;
    }

    const std::string response_text(response_ptr);
    aci_str_free(response_ptr);

    const json response = json::parse(response_text, nullptr, false);
    if (response.is_discarded() || response.contains("error") || !response.contains("choices") ||
            !response["choices"].is_array() || response["choices"].empty()) {
        std::fprintf(stderr, "invalid completion: %s\n", response_text.c_str());
        return false;
    }

    choice = response["choices"][0];
    return true;
}

struct stream_capture {
    size_t events = 0;
    bool valid = true;
};

static bool capture_stream(
        enum aci_delta_type type,
        const char * text,
        int,
        const char *,
        void * user_data) {
    auto * capture = static_cast<stream_capture *>(user_data);
    if (text == nullptr) {
        capture->valid = false;
        ++capture->events;
        return true;
    }
    const json event = json::parse(text, nullptr, false);
    capture->valid = capture->valid && type == ACI_DELTA_JSON_EVENT && !event.is_discarded();
    ++capture->events;
    return true;
}

static bool run_stream_generation(aci_batcher * batcher) {
    stream_capture capture;
    const char * response_ptr = aci_batcher_chat(batcher, request_json, capture_stream, &capture);
    if (response_ptr == nullptr) {
        std::fprintf(stderr, "streaming aci_batcher_chat returned null\n");
        return false;
    }

    const std::string response_text(response_ptr);
    aci_str_free(response_ptr);
    const json response = json::parse(response_text, nullptr, false);
    if (!capture.valid || capture.events == 0 || !response.is_object() || !response.value("ok", false)) {
        std::fprintf(stderr, "invalid streaming completion: events=%zu response=%s\n",
                capture.events, response_text.c_str());
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s TARGET_GGUF DSPARK_GGUF\n", argv[0]);
        return 2;
    }

    json baseline_choice;
    json dspark_choice;

    std::fprintf(stderr, "running baseline greedy generation\n");
    aci_batcher * baseline = create_batcher(argv[1], nullptr);
    if (baseline == nullptr || !run_generation(baseline, baseline_choice)) {
        aci_batcher_free(baseline);
        return 1;
    }
    // Parallel parity is only demanded of the drafter when the target alone is batch-invariant: on CUDA a hybrid
    // target's own greedy output already changes with batch composition, drafter or not.
    std::fprintf(stderr, "running four parallel baseline generations\n");
    bool baseline_batch_invariant = true;
    {
        std::array<json, 4> base_parallel;
        std::vector<std::thread> base_threads;
        for (size_t i = 0; i < base_parallel.size(); ++i) {
            base_threads.emplace_back([&, i]() { run_generation(baseline, base_parallel[i]); });
        }
        for (std::thread & thread : base_threads) {
            thread.join();
        }
        for (const json & choice : base_parallel) {
            baseline_batch_invariant = baseline_batch_invariant && choice == baseline_choice;
        }
    }
    std::fprintf(stderr, "baseline batch-invariant under four-way parallel: %s\n",
                 baseline_batch_invariant ? "yes" : "no");
    aci_batcher_free(baseline);

    std::fprintf(stderr, "running DSpark greedy generation\n");
    aci_batcher * dspark = create_batcher(argv[1], argv[2]);
    if (dspark == nullptr || !run_generation(dspark, dspark_choice)) {
        aci_batcher_free(dspark);
        return 1;
    }

    if (baseline_choice != dspark_choice) {
        std::fprintf(stderr, "greedy output mismatch\nbaseline: %s\nDSpark: %s\n",
                baseline_choice.dump().c_str(), dspark_choice.dump().c_str());
        aci_batcher_free(dspark);
        return 1;
    }

    std::fprintf(stderr, "running DSpark streaming generation\n");
    if (!run_stream_generation(dspark)) {
        aci_batcher_free(dspark);
        return 1;
    }

    std::fprintf(stderr, "running four parallel DSpark generations\n");
    std::array<json, 4> parallel_choices;
    std::array<bool, 4> parallel_ok {};
    std::vector<std::thread> threads;
    for (size_t i = 0; i < parallel_choices.size(); ++i) {
        threads.emplace_back([&, i]() {
            parallel_ok[i] = run_generation(dspark, parallel_choices[i]);
        });
    }
    for (std::thread & thread : threads) {
        thread.join();
    }
    for (size_t i = 0; i < parallel_choices.size(); ++i) {
        if (!parallel_ok[i] || (baseline_batch_invariant && parallel_choices[i] != baseline_choice)) {
            std::fprintf(stderr, "parallel greedy output %zu did not match baseline\n", i);
            aci_batcher_free(dspark);
            return 1;
        }
    }

    aci_batcher_free(dspark);
    std::fprintf(stderr, "DSpark active with greedy parity, streaming, and four-way parallel generation\n");
    return 0;
}
