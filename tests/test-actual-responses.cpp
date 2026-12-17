// Actual fork: unit tests for the bounded /v1/responses store, chain expansion
// and compaction (tools/server/actual-responses.cpp). Pure JSON, no model.

#include "actual-responses.h"

#include <cstdio>
#include <iostream>
#include <string>

using json = nlohmann::ordered_json;

static int failures = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

static json user_item(const std::string & text) {
    return json {
        { "role", "user" },
        { "content", json::array({ json { { "type", "input_text" }, { "text", text } } }) },
    };
}

static json assistant_output(const std::string & text, const std::string & id) {
    return json {
        { "type", "message" },
        { "id", id },
        { "role", "assistant" },
        { "status", "completed" },
        { "content", json::array({ json {
            { "type", "output_text" },
            { "annotations", json::array() },
            { "logprobs", json::array() },
            { "text", text },
        } }) },
    };
}

static json response_object(const std::string & id, const json & output, const char * status = "completed") {
    return json {
        { "id", id },
        { "object", "response" },
        { "status", status },
        { "output", output },
    };
}

static aci_responses_lookup lookup_of(aci_responses_store & store) {
    return [&store](const std::string & id, json & input, json & output) {
        return store.get(id, input, output);
    };
}

static bool expand(aci_responses_store & store, json & body, json & out, json & expanded, bool & do_store, std::string & error) {
    return aci_responses_expand_request(body, lookup_of(store), out, expanded, do_store, error);
}

static void test_store_roundtrip_and_bounds() {
    aci_responses_store_limits limits;
    limits.max_entries = 2;
    limits.max_bytes = 4096;
    limits.idle_ttl_s = 3600;
    aci_responses_store store(limits);

    json input = json::array({ user_item("hello") });
    json output = json::array({ assistant_output("hi", "msg_1") });
    store.store("resp_1", input, output);
    store.store("resp_2", input, output);
    store.store("resp_3", input, output);

    json in, out;
    check(store.get("resp_3", in, out), "newest entry is stored");
    check(!store.get("resp_1", in, out), "oldest entry is evicted at the entry limit");
    check(store.get("resp_2", in, out), "second entry survives");
    check(!store.get("resp_unknown", in, out), "unknown ids are rejected");
    check(in == input, "stored input round-trips");
    check(out == output, "stored output round-trips");

    // a disabled store never accepts or serves entries
    aci_responses_store_limits off_limits;
    off_limits.max_bytes = 0;
    aci_responses_store off(off_limits);
    check(!off.enabled(), "zero byte limit disables the store");
    off.store("resp_1", input, output);
    check(!off.get("resp_1", in, out), "a disabled store serves nothing");
}

static void test_store_evicts_by_bytes() {
    aci_responses_store_limits limits;
    limits.max_entries = 1024;
    // enough for two small entries but not three
    const size_t one = user_item("0123456789").dump().size() * 2 + 64;
    limits.max_bytes = one * 2 + 64;
    aci_responses_store store(limits);

    const json input = json::array({ user_item("0123456789") });
    const json output = json::array({ assistant_output("0123456789", "msg_x") });
    store.store("resp_a", input, output);
    store.store("resp_b", input, output);
    store.store("resp_c", input, output);

    json in, out;
    check(store.get("resp_c", in, out), "newest entry fits");
    check(store.get("resp_b", in, out), "one older entry survives the byte limit");
    check(!store.get("resp_a", in, out), "the oldest entry is evicted by the byte limit");
}

static void test_expand_previous_response_id() {
    aci_responses_store store;
    const json input1 = json::array({ user_item("first question") });
    const json output1 = json::array({ assistant_output("first answer", "msg_1") });
    store.store("resp_1", input1, output1);

    json body = json {
        { "model", "m" },
        { "previous_response_id", "resp_1" },
        { "input", json::array({ user_item("second question") }) },
    };
    json out, expanded;
    bool do_store = false;
    std::string error;
    check(expand(store, body, out, expanded, do_store, error), "expansion succeeds");
    check(do_store, "storing defaults to true");
    check(expanded.size() == 3, "chain expands to input + output + new input");
    check(expanded[0] == input1[0], "the stored input leads the chain");
    check(expanded[1] == output1[0], "the stored output follows");
    check(expanded[2] == user_item("second question"), "the new input closes the chain");
    check(!out.contains("previous_response_id"), "previous_response_id is consumed");
    check(out.at("input") == expanded, "the converted request carries the expanded input");

    // string input is normalized to the same single user item
    body["input"] = "plain text question";
    check(expand(store, body, out, expanded, do_store, error), "string input expands");
    check(expanded.size() == 3, "string input keeps the chain length");
    check(expanded[2] == user_item("plain text question"), "string input becomes a user item");

    // unknown ids fail with the contract message
    body["input"] = json::array({ user_item("x") });
    body["previous_response_id"] = "resp_missing";
    check(!expand(store, body, out, expanded, do_store, error), "unknown previous ids fail");
    check(error == "Previous response with id 'resp_missing' not found.", "the not-found message matches the contract");
    check(aci_responses_is_previous_not_found(error), "the not-found case is recognizable");

    // store: false disables storing but still expands
    body["previous_response_id"] = "resp_1";
    body["store"] = false;
    check(expand(store, body, out, expanded, do_store, error), "store:false still expands");
    check(!do_store, "store:false disables storing");
}

static void test_expand_item_reference() {
    aci_responses_store store;
    const json input1 = json::array({ user_item("first question") });
    const json output1 = json::array({ assistant_output("first answer", "msg_ref") });
    store.store("resp_1", input1, output1);

    json body = json {
        { "model", "m" },
        { "previous_response_id", "resp_1" },
        { "input", json::array({
            json { { "type", "item_reference" }, { "id", "msg_ref" } },
            user_item("next question"),
        }) },
    };
    json out, expanded;
    bool do_store = false;
    std::string error;
    check(expand(store, body, out, expanded, do_store, error), "item_reference resolves");
    check(expanded.size() == 4, "the referenced item replaces the reference");
    check(expanded[1] == output1[0], "the stored output leads the new input");
    check(expanded[2] == output1[0], "the referenced output item is inlined");
    check(expanded[3] == user_item("next question"), "the new input follows");

    body["input"] = json::array({
        json { { "type", "item_reference" }, { "id", "msg_unknown" } },
    });
    check(!expand(store, body, out, expanded, do_store, error), "unknown item references fail");
    check(error.find("Unknown item reference") == 0, "the item-reference error explains itself");
}

static void test_expand_compaction_items() {
    aci_responses_store store;

    const json encrypted_payload = json {
        { "model", "m" },
        { "input", json::array({ user_item("compacted question"), user_item("compacted follow-up") }) },
        { "prompt_cache_key", "cache-key-1" },
    };

    json body = json {
        { "model", "m" },
        { "input", json::array({
            json {
                { "type", "compaction" },
                { "encrypted_content", encrypted_payload.dump() },
            },
            user_item("new question"),
        }) },
    };
    json out, expanded;
    bool do_store = false;
    std::string error;
    check(expand(store, body, out, expanded, do_store, error), "compaction items expand");
    check(expanded.size() == 3, "the decoded input items replace the compaction item");
    check(expanded[0] == user_item("compacted question"), "decoded items keep their order");
    check(expanded[2] == user_item("new question"), "the new input follows the decoded items");

    // nested compaction: a compaction inside a decoded input
    const json inner = json {
        { "model", "m" },
        { "input", json::array({ user_item("inner question") }) },
        { "prompt_cache_key", nullptr },
    };
    const json outer = json {
        { "model", "m" },
        { "input", json::array({
            json { { "type", "compaction" }, { "encrypted_content", inner.dump() } },
            user_item("outer question"),
        }) },
        { "prompt_cache_key", nullptr },
    };
    body["input"] = json::array({
        json { { "type", "compaction" }, { "encrypted_content", outer.dump() } },
    });
    check(expand(store, body, out, expanded, do_store, error), "nested compaction expands recursively");
    check(expanded.size() == 2, "the nested decoded items are flattened");
    check(expanded[0] == user_item("inner question"), "the innermost items come first");

    // undecodable content fails
    body["input"] = json::array({
        json { { "type", "compaction" }, { "encrypted_content", "not json {" } },
    });
    check(!expand(store, body, out, expanded, do_store, error), "undecodable compaction fails");
    check(error.find("not decodable") != std::string::npos, "the compaction error explains itself");
}

static void test_compaction_endpoint_shape() {
    auto no_lookup = [](const std::string &, json &, json &) { return false; };

    json body = json {
        { "model", "gpt-5.2-codex" },
        { "input", json::array({ user_item("hello") }) },
        { "prompt_cache_key", "pc-1" },
    };
    json out;
    std::string error;
    check(aci_responses_build_compaction(body, no_lookup, out, error), "compaction builds");
    check(out.at("object") == "response.compaction", "the compaction object type matches");
    check(out.at("id").get<std::string>().rfind("cmpct_", 0) == 0, "the compaction id is prefixed");
    check(out.at("id").get<std::string>().size() == 6 + 32, "the compaction id is 32 hex chars");
    check(out.at("output").size() == 1, "exactly one output item");
    const json & item = out.at("output").at(0);
    check(item.at("type") == "compaction", "the output item type matches");
    check(item.at("id").get<std::string>().rfind("comp_", 0) == 0, "the item id is prefixed");
    check(item.at("id").get<std::string>().size() == 5 + 32, "the item id is 32 hex chars");
    check(item.at("created_by") == "actual-server", "the item records its creator");
    const json decoded = json::parse(item.at("encrypted_content").get<std::string>());
    check(decoded.at("model") == "gpt-5.2-codex", "the encrypted model round-trips");
    check(decoded.at("input") == body.at("input"), "the encrypted input round-trips");
    check(decoded.at("prompt_cache_key") == "pc-1", "the encrypted cache key round-trips");
    const json & usage = out.at("usage");
    check(usage.at("input_tokens") == 0 && usage.at("output_tokens") == 0 && usage.at("total_tokens") == 0,
          "usage is all zeroes");
    check(usage.at("input_tokens_details").at("cached_tokens") == 0 &&
          usage.at("output_tokens_details").at("reasoning_tokens") == 0,
          "usage details are all zeroes");
    check(out.contains("created_at") && out.at("created_at").is_number(), "created_at is a unix timestamp");

    // missing / empty model
    json no_model = json { { "input", json::array() } };
    check(!aci_responses_build_compaction(no_model, no_lookup, out, error), "a missing model fails");
    json empty_model = json { { "model", "" } };
    check(!aci_responses_build_compaction(empty_model, no_lookup, out, error), "an empty model fails");

    // absent input encrypts []
    json no_input = json { { "model", "m" } };
    check(aci_responses_build_compaction(no_input, no_lookup, out, error), "an absent input builds");
    const json decoded2 = json::parse(out.at("output").at(0).at("encrypted_content").get<std::string>());
    check(decoded2.at("input") == json::array(), "an absent input encrypts an empty array");
    check(decoded2.at("prompt_cache_key").is_null(), "an absent cache key encrypts null");
}

static void test_final_response_extraction() {
    const json output = json::array({ assistant_output("answer", "msg_1") });

    json response;
    check(aci_responses_final_response(response_object("resp_1", output), response), "non-stream bodies are extracted");
    check(response.at("id") == "resp_1", "the extracted response keeps its id");

    check(!aci_responses_final_response(response_object("resp_1", output, "failed"), response),
          "failed responses are not stored");

    json incomplete = response_object("resp_1", output, "incomplete");
    incomplete["incomplete_details"] = json { { "reason", "max_output_tokens" } };
    check(aci_responses_final_response(incomplete, response), "incomplete responses are extracted");

    const json events = json::array({
        json { { "event", "response.output_item.done" }, { "data", json { { "type", "response.output_item.done" } } } },
        json { { "event", "response.completed" }, { "data", json {
            { "type", "response.completed" },
            { "response", response_object("resp_2", output) },
        } } },
    });
    check(aci_responses_final_response(events, response), "the completed stream event is extracted");
    check(response.at("id") == "resp_2", "the stream response keeps its id");

    const json incomplete_events = json::array({
        json { { "event", "response.incomplete" }, { "data", json {
            { "type", "response.incomplete" },
            { "response", incomplete },
        } } },
    });
    check(aci_responses_final_response(incomplete_events, response), "the incomplete stream event is extracted");

    const json failed_events = json::array({
        json { { "event", "response.failed" }, { "data", json {
            { "type", "response.failed" },
            { "response", response_object("resp_3", output, "failed") },
        } } },
    });
    check(!aci_responses_final_response(failed_events, response), "the failed stream event is skipped");

    check(!aci_responses_final_response(json::array(), response), "event arrays without a terminal event are skipped");
}

int main() {
    test_store_roundtrip_and_bounds();
    test_store_evicts_by_bytes();
    test_expand_previous_response_id();
    test_expand_item_reference();
    test_expand_compaction_items();
    test_compaction_endpoint_shape();
    test_final_response_extraction();

    if (failures > 0) {
        std::fprintf(stderr, "test-actual-responses: %d failure(s)\n", failures);
        return 1;
    }
    std::cout << "test-actual-responses: all tests passed\n";
    return 0;
}
