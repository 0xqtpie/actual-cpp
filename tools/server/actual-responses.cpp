#include "actual-responses.h"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <random>

// ---------------------------------------------------------------------------
// store
// ---------------------------------------------------------------------------

static int64_t aci_responses_now_s() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static size_t aci_responses_entry_bytes(const json & input_items, const json & output_items) {
    return input_items.dump().size() + output_items.dump().size();
}

aci_responses_store::aci_responses_store(aci_responses_store_limits limits) : limits(limits) {}

void aci_responses_store::sweep_locked() {
    const int64_t now = aci_responses_now_s();
    while (!lru.empty()) {
        const auto & id = lru.front();
        const auto it = map.find(id);
        if (it != map.end() && now - it->second.last_access_s > limits.idle_ttl_s) {
            map.erase(it);
            lru.pop_front();
            continue;
        }
        break;
    }
}

void aci_responses_store::store(const std::string & response_id, json input_items, json output_items) {
    if (!enabled() || response_id.empty()) {
        return;
    }

    std::lock_guard<std::mutex> lock(mu);

    const size_t bytes = aci_responses_entry_bytes(input_items, output_items);
    if (bytes > limits.max_bytes) {
        // a single entry larger than the whole limit is never stored
        return;
    }

    sweep_locked();

    // drop a previous entry under the same id, then make room
    const auto old = map.find(response_id);
    if (old != map.end()) {
        map.erase(old);
        for (auto it = lru.begin(); it != lru.end(); ++it) {
            if (*it == response_id) {
                lru.erase(it);
                break;
            }
        }
    }

    size_t total = 0;
    for (const auto & [id, e] : map) {
        total += e.bytes;
    }
    while (!lru.empty() && (map.size() >= limits.max_entries || total + bytes > limits.max_bytes)) {
        const std::string victim = lru.front();
        const auto it = map.find(victim);
        if (it != map.end()) {
            total -= it->second.bytes;
            map.erase(it);
        }
        lru.pop_front();
    }

    const int64_t now = aci_responses_now_s();
    map[response_id] = { std::move(input_items), std::move(output_items), bytes, now };
    lru.push_back(response_id);
}

bool aci_responses_store::get(const std::string & response_id, json & input_items, json & output_items) {
    if (!enabled() || response_id.empty()) {
        return false;
    }

    std::lock_guard<std::mutex> lock(mu);

    sweep_locked();

    const auto it = map.find(response_id);
    if (it == map.end()) {
        return false;
    }

    it->second.last_access_s = aci_responses_now_s();
    for (auto l = lru.begin(); l != lru.end(); ++l) {
        if (*l == response_id) {
            lru.erase(l);
            break;
        }
    }
    lru.push_back(response_id);

    input_items = it->second.input;
    output_items = it->second.output;
    return true;
}

size_t aci_responses_store::size() {
    std::lock_guard<std::mutex> lock(mu);
    sweep_locked();
    return map.size();
}

// ---------------------------------------------------------------------------
// expansion
// ---------------------------------------------------------------------------

static bool aci_responses_item_is(const json & item, const char * type) {
    return item.is_object() && item.contains("type") && item.at("type").is_string() &&
           item.at("type").get<std::string>() == type;
}

static void aci_responses_collect_ids(const json & items, std::unordered_map<std::string, json> & ids) {
    for (const auto & item : items) {
        if (item.is_object() && item.contains("id") && item.at("id").is_string()) {
            ids.emplace(item.at("id").get<std::string>(), item);
        }
    }
}

static json aci_responses_string_input(const std::string & text) {
    return json::array({ json {
        { "role", "user" },
        { "content", json::array({ json {
            { "type", "input_text" },
            { "text", text },
        } }) },
    } });
}

static constexpr size_t ACI_RESPONSES_MAX_EXPANDED_BYTES    = 16ull << 20; // 16 MiB
static constexpr size_t ACI_RESPONSES_MAX_EXPANDED_ITEMS    = 4096;
static constexpr int    ACI_RESPONSES_MAX_COMPACTION_DEPTH  = 8;

struct aci_responses_expand_budget {
    size_t bytes_used = 0;
    size_t items_used = 0;
    size_t max_bytes  = ACI_RESPONSES_MAX_EXPANDED_BYTES;
    size_t max_items  = ACI_RESPONSES_MAX_EXPANDED_ITEMS;
};

// Estimate serialized JSON byte size without allocating a dumped string; stops early once over limit.
static size_t aci_responses_estimate_json_bytes(const json & value, size_t limit) {
    if (value.is_string()) {
        return value.get<std::string>().size() + 2;
    }
    if (value.is_array()) {
        size_t total = 2;
        for (const auto & elem : value) {
            total += aci_responses_estimate_json_bytes(elem, limit) + 1;
            if (total > limit) {
                return total;
            }
        }
        return total;
    }
    if (value.is_object()) {
        size_t total = 2;
        for (auto it = value.begin(); it != value.end(); ++it) {
            total += it.key().size() + 4 + aci_responses_estimate_json_bytes(it.value(), limit);
            if (total > limit) {
                return total;
            }
        }
        return total;
    }
    return 16;
}

static bool aci_responses_charge_item(
        const json & item,
        aci_responses_expand_budget & budget,
        std::string & error) {
    if (budget.items_used >= budget.max_items) {
        error = "Expanded input exceeds maximum item count";
        return false;
    }
    const size_t remaining = budget.max_bytes - budget.bytes_used;
    const size_t item_bytes = aci_responses_estimate_json_bytes(item, remaining);
    if (item_bytes > remaining) {
        error = "Expanded input exceeds maximum size limit";
        return false;
    }
    budget.items_used += 1;
    budget.bytes_used += item_bytes;
    return true;
}

// Resolve item_reference and compaction items against the chain's item ids.
static bool aci_responses_resolve_items(
        const json & items,
        const std::unordered_map<std::string, json> & ids,
        json & out,
        aci_responses_expand_budget & budget,
        int depth,
        std::string & error) {
    if (depth > ACI_RESPONSES_MAX_COMPACTION_DEPTH) {
        error = "Compaction nesting exceeds maximum depth";
        return false;
    }
    if (!items.is_array()) {
        error = "'input' must be a string or array of objects";
        return false;
    }

    out = json::array();
    for (const auto & item : items) {
        if (aci_responses_item_is(item, "compaction")) {
            if (!item.contains("encrypted_content") || !item.at("encrypted_content").is_string()) {
                error = "compaction item requires a string 'encrypted_content'";
                return false;
            }
            const std::string encrypted = item.at("encrypted_content").get<std::string>();
            if (encrypted.size() > budget.max_bytes - budget.bytes_used) {
                error = "Expanded input exceeds maximum size limit";
                return false;
            }
            const json decoded = json::parse_no_throw(encrypted);
            if (decoded.is_discarded() || !decoded.is_object() ||
                    !decoded.contains("input") || !decoded.at("input").is_array()) {
                error = "compaction item 'encrypted_content' is not decodable";
                return false;
            }
            json expanded;
            if (!aci_responses_resolve_items(decoded.at("input"), ids, expanded, budget, depth + 1, error)) {
                return false;
            }
            if (expanded.is_array()) {
                out.insert(expanded);
            }
            continue;
        }

        if (aci_responses_item_is(item, "item_reference")) {
            if (!item.contains("id") || !item.at("id").is_string()) {
                error = "item_reference item requires a string 'id'";
                return false;
            }
            const auto ref = ids.find(item.at("id").get<std::string>());
            if (ref == ids.end()) {
                error = "Unknown item reference: '" + item.at("id").get<std::string>() + "'";
                return false;
            }
            if (!aci_responses_charge_item(ref->second, budget, error)) {
                return false;
            }
            out.push_back(ref->second);
            continue;
        }

        if (!aci_responses_charge_item(item, budget, error)) {
            return false;
        }
        out.push_back(item);
    }
    return true;
}

bool aci_responses_expand_request(
        const json & body,
        const aci_responses_lookup & lookup,
        json & out,
        json & expanded_input,
        bool & store_response,
        std::string & error) {
    if (!body.is_object()) {
        error = "request body must be a JSON object";
        return false;
    }

    store_response = true;
    if (body.contains("store") && body.at("store").is_boolean()) {
        store_response = body.at("store").get<bool>();
    }

    aci_responses_expand_budget budget;

    // the previous response's chain provides the leading items and the ids
    // item_reference entries may resolve against
    std::unordered_map<std::string, json> ids;
    json chain = json::array();
    if (body.contains("previous_response_id") && body.at("previous_response_id").is_string()) {
        const std::string prev_id = body.at("previous_response_id").get<std::string>();
        if (!prev_id.empty()) {
            json prev_input;
            json prev_output;
            if (!lookup || !lookup(prev_id, prev_input, prev_output)) {
                error = "Previous response with id '" + prev_id + "' not found.";
                return false;
            }
            if (!prev_input.is_array() || !prev_output.is_array()) {
                error = "stored response '" + prev_id + "' is malformed";
                return false;
            }
            for (const auto & item : prev_input) {
                if (!aci_responses_charge_item(item, budget, error)) {
                    return false;
                }
            }
            for (const auto & item : prev_output) {
                if (!aci_responses_charge_item(item, budget, error)) {
                    return false;
                }
            }
            aci_responses_collect_ids(prev_input, ids);
            aci_responses_collect_ids(prev_output, ids);
            chain = prev_input;
            if (prev_output.is_array()) {
                chain.insert(prev_output);
            }
        }
    }

    json new_items;
    if (!body.contains("input") || body.at("input").is_null()) {
        new_items = json::array();
    } else if (body.at("input").is_string()) {
        new_items = aci_responses_string_input(body.at("input").get<std::string>());
        for (const auto & item : new_items) {
            if (!aci_responses_charge_item(item, budget, error)) {
                return false;
            }
        }
    } else {
        if (!aci_responses_resolve_items(body.at("input"), ids, new_items, budget, 0, error)) {
            return false;
        }
    }

    expanded_input = chain;
    if (new_items.is_array()) {
        expanded_input.insert(new_items);
    }

    out = body;
    out.erase("previous_response_id");
    out["input"] = expanded_input;
    return true;
}

bool aci_responses_build_compaction(
        const json & body,
        const aci_responses_lookup & lookup,
        json & out,
        std::string & error) {
    if (!body.is_object() || !body.contains("model") || !body.at("model").is_string() ||
            body.at("model").get<std::string>().empty()) {
        error = "Missing required parameter: 'model'";
        return false;
    }

    json input_items = json::array();
    if (body.contains("previous_response_id") && body.at("previous_response_id").is_string() &&
            !body.at("previous_response_id").get<std::string>().empty()) {
        // a compacted chain must carry its whole history: expand the chain the
        // same way /v1/responses does, then encrypt the full input
        json out_unused;
        json expanded;
        bool store_unused = false;
        std::string expand_error;
        if (!aci_responses_expand_request(body, lookup, out_unused, expanded, store_unused, expand_error)) {
            error = expand_error;
            return false;
        }
        input_items = expanded;
    } else if (body.contains("input")) {
        const json & input = body.at("input");
        if (input.is_string()) {
            input_items = aci_responses_string_input(input.get<std::string>());
        } else if (input.is_array()) {
            input_items = input;
        } else if (!input.is_null()) {
            error = "'input' must be a string or an array of items";
            return false;
        }
    }

    const json prompt_cache_key = body.contains("prompt_cache_key") && !body.at("prompt_cache_key").is_null()
        ? body.at("prompt_cache_key")
        : json(nullptr);

    const json encrypted = json {
        { "model", body.at("model") },
        { "input", input_items },
        { "prompt_cache_key", prompt_cache_key },
    };

    out = json {
        { "id", "cmpct_" + aci_random_hex32() },
        { "object", "response.compaction" },
        { "created_at", static_cast<int64_t>(std::time(nullptr)) },
        { "output", json::array({ json {
            { "type", "compaction" },
            { "id", "comp_" + aci_random_hex32() },
            { "encrypted_content", encrypted.dump() },
            { "created_by", "actual-server" },
        } }) },
        { "usage", json {
            { "input_tokens", 0 },
            { "input_tokens_details", json { { "cached_tokens", 0 } } },
            { "output_tokens", 0 },
            { "output_tokens_details", json { { "reasoning_tokens", 0 } } },
            { "total_tokens", 0 },
        } },
    };
    return true;
}

bool aci_responses_final_response(const json & final_json, json & response) {
    if (final_json.is_object()) {
        if (!final_json.contains("status") || !final_json.contains("output")) {
            return false;
        }
        const std::string status = final_json.at("status");
        if (status != "completed" && status != "incomplete") {
            return false;
        }
        response = final_json;
        return true;
    }

    if (final_json.is_array()) {
        for (const auto & event : final_json) {
            if (!event.is_object() || !event.contains("event") || !event.contains("data")) {
                continue;
            }
            const std::string name = event.at("event");
            if (name != "response.completed" && name != "response.incomplete") {
                continue;
            }
            const json & data = event.at("data");
            if (data.is_object() && data.contains("response")) {
                response = data.at("response");
                return true;
            }
        }
    }
    return false;
}

bool aci_responses_is_previous_not_found(const std::string & error) {
    return error.rfind("Previous response with id '", 0) == 0;
}

std::string aci_random_hex32() {
    static thread_local std::mt19937_64 rng(std::random_device{}());
    static const char * hex = "0123456789abcdef";
    std::string out(32, '0');
    for (int i = 0; i < 16; ++i) {
        const uint64_t v = rng();
        out[i * 2]     = hex[(v >> 4) & 0xf];
        out[i * 2 + 1] = hex[v & 0xf];
    }
    return out;
}
