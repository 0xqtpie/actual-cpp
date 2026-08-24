#include "aci-chat.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <string>

using json = nlohmann::ordered_json;

static bool never_abort(void *) {
    return false;
}

static bool always_abort(void *) {
    return true;
}

static void begin_phase(const char * phase) {
    std::fprintf(stderr, "test-aci-batcher-chat: %s\n", phase);
    std::fflush(stderr);
}

static bool check_chat_response(const char * response_ptr, const char * call) {
    if (response_ptr == nullptr) {
        std::fprintf(stderr, "%s returned null\n", call);
        return false;
    }

    const std::string response_text(response_ptr);
    aci_str_free(response_ptr);

    const json response = json::parse(response_text);
    if (response.contains("error") || !response.contains("choices") ||
            !response["choices"].is_array() || response["choices"].empty() ||
            !response["choices"][0].contains("message")) {
        std::fprintf(stderr, "%s returned an invalid completion: %s\n",
                call, response.dump().c_str());
        return false;
    }
    return true;
}

static bool check_responses_response(const char * response_ptr) {
    if (response_ptr == nullptr) {
        std::fprintf(stderr, "aci_batcher_chat_with_abort returned null for Responses\n");
        return false;
    }

    const std::string response_text(response_ptr);
    aci_str_free(response_ptr);

    const json response = json::parse(response_text);
    if (response.contains("error") || !response.contains("output") ||
            !response["output"].is_array()) {
        std::fprintf(stderr, "aci_batcher_chat_with_abort returned an invalid Responses object: %s\n",
                response.dump().c_str());
        return false;
    }
    return true;
}

static bool check_aborted_response(const char * response_ptr) {
    if (response_ptr == nullptr) {
        std::fprintf(stderr, "aci_batcher_chat_with_abort returned null while aborting\n");
        return false;
    }

    const std::string response_text(response_ptr);
    aci_str_free(response_ptr);

    const json response = json::parse(response_text);
    if (response.value("error", std::string()) != "aborted") {
        std::fprintf(stderr, "aci_batcher_chat_with_abort ignored abort: %s\n",
                response.dump().c_str());
        return false;
    }
    return true;
}

static bool check_kv_occupancy(aci_batcher * batcher, uint64_t expected_occupied_min, uint64_t expected_capacity) {
    aci_batcher_kv_occupancy_stats_v1 stats{};
    stats.struct_size = sizeof(stats);
    stats.version     = ACI_BATCHER_KV_OCCUPANCY_STATS_VERSION_1;
    if (!aci_batcher_get_kv_occupancy_stats_v1(batcher, &stats)) {
        std::fprintf(stderr, "aci_batcher_get_kv_occupancy_stats_v1 rejected a valid request\n");
        return false;
    }
    if (stats.availability != ACI_BATCHER_KV_OCCUPANCY_AVAILABLE || stats.capacity_cells == 0 ||
        stats.occupied_cells > stats.capacity_cells || stats.occupied_cells < expected_occupied_min ||
        (expected_capacity != 0 && stats.capacity_cells != expected_capacity)) {
        std::fprintf(stderr, "invalid KV occupancy snapshot: availability=%u occupied=%llu capacity=%llu\n",
                     stats.availability, (unsigned long long) stats.occupied_cells,
                     (unsigned long long) stats.capacity_cells);
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s MODEL\n", argv[0]);
        return 2;
    }

    aci_batcher_params params = aci_batcher_default_params();
    params.model_path = argv[1];
    params.n_gpu_layers = -1;
    params.n_ctx = 128;
    params.n_batch = 64;
    params.n_ubatch = 64;
    params.n_threads = 2;
    params.n_threads_batch = 2;
    params.n_parallel = 1;

    begin_phase("initialize");
    aci_batcher * batcher = aci_batcher_init(&params);
    if (batcher == nullptr) {
        std::fprintf(stderr, "aci_batcher_init returned null\n");
        return 1;
    }
    if (const char * error = aci_batcher_last_error(batcher)) {
        std::fprintf(stderr, "aci_batcher_init failed: %s\n", error);
        aci_batcher_free(batcher);
        return 1;
    }

    begin_phase("initial occupancy");
    aci_batcher_kv_occupancy_stats_v1 initial_occupancy{};
    initial_occupancy.struct_size   = sizeof(initial_occupancy);
    initial_occupancy.version       = ACI_BATCHER_KV_OCCUPANCY_STATS_VERSION_1;
    const bool initial_occupancy_ok = aci_batcher_get_kv_occupancy_stats_v1(batcher, &initial_occupancy) &&
                                      initial_occupancy.occupied_cells == 0 &&
                                      check_kv_occupancy(batcher, 0, initial_occupancy.capacity_cells);

    const char * chat_request =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Say hi.\"}],"
        "\"max_tokens\":1,\"temperature\":0.0,\"stream\":false,"
        "\"logprobs\":true,\"top_logprobs\":1}";
    begin_phase("legacy chat");
    const bool legacy_ok = check_chat_response(
        aci_batcher_chat(batcher, chat_request, nullptr, nullptr),
        "aci_batcher_chat");
    begin_phase("post-chat occupancy");
    aci_batcher_kv_occupancy_stats_v1 occupancy{};
    occupancy.struct_size             = sizeof(occupancy);
    occupancy.version                 = ACI_BATCHER_KV_OCCUPANCY_STATS_VERSION_1;
    const bool occupancy_read         = aci_batcher_get_kv_occupancy_stats_v1(batcher, &occupancy);
    const bool post_chat_occupancy_ok = occupancy_read && check_kv_occupancy(batcher, 1, occupancy.capacity_cells);
    begin_phase("abortable chat");
    const bool abortable_ok = check_chat_response(
        aci_batcher_chat_with_abort(
            batcher, chat_request, nullptr, nullptr, never_abort, nullptr),
        "aci_batcher_chat_with_abort");
    begin_phase("immediate abort");
    const bool abort_ok = check_aborted_response(
        aci_batcher_chat_with_abort(
            batcher, chat_request, nullptr, nullptr, always_abort, nullptr));

    const char * responses_request =
        "{\"__aci_response_format\":\"responses\",\"input\":\"Say hi.\","
        "\"max_output_tokens\":1,\"temperature\":0.0,\"stream\":false}";
    begin_phase("Responses");
    const bool responses_ok = check_responses_response(
        aci_batcher_chat_with_abort(
            batcher, responses_request, nullptr, nullptr, never_abort, nullptr));

    begin_phase("teardown");
    aci_batcher_free(batcher);
    begin_phase("complete");
    const bool all_ok =
        initial_occupancy_ok && legacy_ok && post_chat_occupancy_ok && abortable_ok && abort_ok && responses_ok;
    return all_ok ? 0 : 1;
}
