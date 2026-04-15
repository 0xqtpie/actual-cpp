#include "testing.h"

#include "server-task.h"

#include <stdexcept>
#include <string>
#include <vector>

static std::vector<std::string> event_names(const json & events) {
    std::vector<std::string> names;
    for (const auto & event : events) {
        names.push_back(event.at("event").get<std::string>());
    }
    return names;
}

static bool contains_event(const json & events, const std::string & name) {
    for (const auto & event : events) {
        if (event.at("event") == name) {
            return true;
        }
    }
    return false;
}

static void test_responses_nonstream_omits_message_output_for_tool_calls(testing & t) {
    server_task_result_cmpl_final result;
    result.oai_resp_id = "resp_test";
    result.oaicompat_model = "test-model";
    result.oaicompat_msg.role = "assistant";
    result.oaicompat_msg.content = "let me call a tool";
    result.oaicompat_msg.tool_calls.push_back(common_chat_tool_call{
        "tool-1",
        "lookup_weather",
        R"({"location":"NYC"})",
    });

    const json response = result.to_json_oaicompat_resp();
    const json & output = response.at("output");

    t.assert_equal("mixed responses output should canonicalize to a single function call item", size_t(1), output.size());
    t.assert_equal("tool-call item should be preserved", std::string("function_call"), output.at(0).at("type").get<std::string>());
}

static void test_responses_stream_partial_suppresses_text_deltas_when_tools_enabled(testing & t) {
    server_task_result_cmpl_partial result;
    result.n_decoded = 1;
    result.oai_resp_id = "resp_test";
    result.oai_resp_message_id = "msg_test";
    result.oai_resp_tool_calls_enabled = true;

    common_chat_msg_diff text_diff;
    text_diff.content_delta = "hello";

    common_chat_msg_diff tool_diff;
    tool_diff.tool_call_index = 0;
    tool_diff.tool_call_delta.id = "tool-1";
    tool_diff.tool_call_delta.name = "lookup_weather";

    result.oaicompat_msg_diffs = { text_diff, tool_diff };

    const json events = result.to_json_oaicompat_resp();

    t.assert_true("responses stream should still begin with response.created", !events.empty() && events.at(0).at("event") == "response.created");
    t.assert_true("tool-capable responses stream must not emit text deltas before a tool call", !contains_event(events, "response.output_text.delta"));

    bool saw_function_call_add = false;
    for (const auto & event : events) {
        if (event.at("event") != "response.output_item.added") {
            continue;
        }
        const auto & item = event.at("data").at("item");
        if (item.at("type") == "function_call") {
            saw_function_call_add = true;
        }
        if (item.at("type") == "message") {
            throw std::runtime_error("unexpected message output item in tool-capable responses stream");
        }
    }
    t.assert_true("tool-capable responses stream should still emit the function call item", saw_function_call_add);
}

static void test_responses_stream_backfills_message_start_when_text_was_deferred(testing & t) {
    server_task_result_cmpl_final result;
    result.oai_resp_id = "resp_test";
    result.oai_resp_message_id = "msg_test";
    result.oaicompat_model = "test-model";
    result.oaicompat_msg.role = "assistant";
    result.oaicompat_msg.content = "hello";
    result.oai_resp_text_block_started = false;

    const json events = result.to_json_oaicompat_resp_stream();
    const auto names = event_names(events);

    t.assert_equal("deferred text responses should recreate the message item before completion", std::string("response.output_item.added"), names.at(0));
    t.assert_equal("deferred text responses should recreate the content part before completion", std::string("response.content_part.added"), names.at(1));
    t.assert_true("deferred text responses should still complete with text output", contains_event(events, "response.output_text.done"));
}

int main() {
    testing t;

    t.test("responses non-stream canonicalizes mixed tool turn", test_responses_nonstream_omits_message_output_for_tool_calls);
    t.test("responses stream suppresses text before tool calls", test_responses_stream_partial_suppresses_text_deltas_when_tools_enabled);
    t.test("responses stream backfills deferred message start", test_responses_stream_backfills_message_start_when_text_was_deferred);

    if (t.failures > 0) {
        return 1;
    }

    t.out << "\n[server-task] All tests passed!\n";
    return 0;
}
