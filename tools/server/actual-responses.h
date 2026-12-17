// Actual fork: bounded in-memory /v1/responses store backing previous_response_id,
// item_reference resolution and compaction items. Pure JSON functions plus a
// thread-safe LRU store; unit-testable without a model.

#pragma once

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>

using json = nlohmann::ordered_json;

struct aci_responses_store_limits {
    size_t max_entries = 1024;
    size_t max_bytes   = 64ull << 20; // 64 MiB of serialized JSON across entries
    int64_t idle_ttl_s = 3600;        // 1 h without access
};

class aci_responses_store {
  public:
    explicit aci_responses_store(aci_responses_store_limits limits = {});

    bool enabled() const { return limits.max_bytes > 0; }

    // Store the expanded input items and output items of a finished response.
    // Evicts least-recently-used entries to respect the entry and byte limits.
    void store(const std::string & response_id, json input_items, json output_items);

    // Fetch a stored chain; refreshes its idle TTL. Returns false when the id
    // is unknown, expired, or storing is disabled.
    bool get(const std::string & response_id, json & input_items, json & output_items);

    size_t size();

  private:
    struct entry {
        json input;
        json output;
        size_t bytes;
        int64_t last_access_s;
    };

    void sweep_locked();

    aci_responses_store_limits limits;
    std::mutex mu;
    std::deque<std::string> lru; // back = most recently used
    std::unordered_map<std::string, entry> map;
};

// Look up a stored chain by id; used by the pure expansion functions so tests
// can supply a fake. Returns false when unknown.
using aci_responses_lookup = std::function<bool(const std::string &, json &, json &)>;

// Prepare a /v1/responses (or /v1/responses/input_tokens) request body:
//
// - previous_response_id expands to the stored chain's full input items plus
//   its output items, followed by the new input items
// - input items of type item_reference resolve against item ids in the chain
// - input items of type compaction are replaced by the decoded content's
//   input items (recursively); undecodable content is an error
//
// On success `out` is a request body with the expanded input array and
// previous_response_id removed, and `expanded_input` holds exactly the input
// items to store under the new response id. `store_response` is false when the
// request disables storing ("store": false); storing is the default.
bool aci_responses_expand_request(
        const json & body,
        const aci_responses_lookup & lookup,
        json & out,
        json & expanded_input,
        bool & store_response,
        std::string & error);

// Build the POST /v1/responses/compact response for a request body. Returns
// false when `model` is missing or empty. `input_items` is the input the
// compaction encrypts: the request's `input` (or [] when absent), with a
// previous_response_id chain expanded first when present.
bool aci_responses_build_compaction(
        const json & body,
        const aci_responses_lookup & lookup,
        json & out,
        std::string & error);

// Extract the response object of a finished /v1/responses result: the
// non-streaming response body itself, or the response carried by the
// response.completed / response.incomplete streaming event. Returns false for
// other shapes (including response.failed).
bool aci_responses_final_response(const json & final_json, json & response);

// 32 lowercase hex chars.
std::string aci_random_hex32();

// True when an aci_responses_expand_request error is the
// unknown/expired previous_response_id case.
bool aci_responses_is_previous_not_found(const std::string & error);
