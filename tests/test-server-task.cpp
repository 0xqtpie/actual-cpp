#include "testing.h"

#include "server-common.h"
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

static void test_responses_nonstream_preserves_reasoning_output(testing & t) {
    server_task_result_cmpl_final result;
    result.oai_resp_id = "resp_test";
    result.oaicompat_model = "test-model";
    result.oaicompat_msg.role = "assistant";
    result.oaicompat_msg.reasoning_content = "I should add the numbers.";
    result.oaicompat_msg.content = "4";

    const json response = result.to_json_oaicompat_resp();
    const json & output = response.at("output");

    t.assert_equal("reasoning plus final text should produce two output items", size_t(2), output.size());
    t.assert_equal("reasoning item should be first", std::string("reasoning"), output.at(0).at("type").get<std::string>());
    t.assert_equal("reasoning content should not be dropped",
            std::string("I should add the numbers."),
            output.at(0).at("content").at(0).at("text").get<std::string>());
    t.assert_equal("final text should remain a message", std::string("message"), output.at(1).at("type").get<std::string>());
}

static void test_responses_stream_preserves_reasoning_output(testing & t) {
    server_task_result_cmpl_final result;
    result.oai_resp_id = "resp_test";
    result.oai_resp_reasoning_id = "rs_test";
    result.oai_resp_message_id = "msg_test";
    result.oaicompat_model = "test-model";
    result.oaicompat_msg.role = "assistant";
    result.oaicompat_msg.reasoning_content = "I should add the numbers.";
    result.oaicompat_msg.content = "4";

    const json events = result.to_json_oaicompat_resp_stream();

    bool saw_reasoning_done = false;
    bool saw_reasoning_in_completed_response = false;
    for (const auto & event : events) {
        if (event.at("event") == "response.output_item.done") {
            const auto & item = event.at("data").at("item");
            if (item.at("type") == "reasoning") {
                saw_reasoning_done = true;
                t.assert_equal("stream reasoning content should not be dropped",
                        std::string("I should add the numbers."),
                        item.at("content").at(0).at("text").get<std::string>());
            }
        }
        if (event.at("event") == "response.completed") {
            for (const auto & item : event.at("data").at("response").at("output")) {
                if (item.at("type") == "reasoning") {
                    saw_reasoning_in_completed_response = true;
                }
            }
        }
    }

    t.assert_true("responses stream should emit a completed reasoning item", saw_reasoning_done);
    t.assert_true("completed response should include reasoning item", saw_reasoning_in_completed_response);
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

// Build chat parse options with image input enabled and remote media fetch
// DISABLED — the embedded ACI engine posture (data: URLs only).
static server_chat_params chat_params_remote_media_disabled() {
    server_chat_params opt;
    opt.use_jinja          = false;
    opt.prefill_assistant  = false;
    opt.reasoning_format   = COMMON_REASONING_FORMAT_NONE;
    opt.tmpls              = common_chat_templates_init(nullptr, "chatml");
    opt.allow_image        = true;
    opt.allow_audio        = false;
    opt.allow_remote_media = false;
    return opt;
}

static json image_chat_body(const std::string & url) {
    return json{
        {"model", "test-model"},
        {"messages", json::array({
            json{
                {"role", "user"},
                {"content", json::array({
                    json{{"type", "text"}, {"text", "what is in this image?"}},
                    json{{"type", "image_url"}, {"image_url", json{{"url", url}}}},
                })},
            },
        })},
    };
}

static void test_remote_media_urls_rejected_when_fetch_disabled(testing & t) {
    const server_chat_params opt = chat_params_remote_media_disabled();

    json body = image_chat_body("http://example.com/cat.png");
    std::vector<raw_buffer> out_files;
    try {
        oaicompat_chat_params_parse(body, opt, out_files);
        t.assert_true("http(s) media URL must be rejected when remote fetch is disabled", false);
    } catch (const std::invalid_argument & e) {
        t.assert_true(
            "rejection must point at the data: URL remedy",
            std::string(e.what()).find("data: URL") != std::string::npos);
    }
    t.assert_equal("no media buffered on rejection", size_t(0), out_files.size());
}

static void test_data_urls_still_accepted_when_remote_fetch_disabled(testing & t) {
    const server_chat_params opt = chat_params_remote_media_disabled();

    json body = image_chat_body("data:image/png;base64,aGVsbG8=");
    std::vector<raw_buffer> out_files;
    oaicompat_chat_params_parse(body, opt, out_files);

    t.assert_equal("inline data: URL decodes into one media buffer", size_t(1), out_files.size());
}

int main() {
    testing t;

    t.test("remote media URLs rejected when fetch disabled", test_remote_media_urls_rejected_when_fetch_disabled);
    t.test("data: URLs accepted when remote fetch disabled", test_data_urls_still_accepted_when_remote_fetch_disabled);
    t.test("responses non-stream canonicalizes mixed tool turn", test_responses_nonstream_omits_message_output_for_tool_calls);
    t.test("responses non-stream preserves reasoning output", test_responses_nonstream_preserves_reasoning_output);
    t.test("responses stream preserves reasoning output", test_responses_stream_preserves_reasoning_output);
    t.test("responses stream suppresses text before tool calls", test_responses_stream_partial_suppresses_text_deltas_when_tools_enabled);
    t.test("responses stream backfills deferred message start", test_responses_stream_backfills_message_start_when_text_was_deferred);

    if (t.failures > 0) {
        return 1;
    }

    t.out << "\n[server-task] All tests passed!\n";
    return 0;
}
