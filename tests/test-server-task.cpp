#include "testing.h"

#include "oaicompat.h"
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

struct expected_function_call_event {
    std::string item_id;
    std::string call_id;
    std::string name;
    std::string arguments;
};

static void assert_function_call_final_events(testing &                                         t,
                                              const std::vector<json> &                         events,
                                              const std::vector<expected_function_call_event> & expected) {
    size_t arguments_done_count   = 0;
    size_t output_item_done_count = 0;

    for (size_t i = 0; i < events.size(); ++i) {
        const json & event = events.at(i);
        if (event.at("event") == "response.output_item.done" &&
            event.at("data").at("item").at("type") == "function_call") {
            ++output_item_done_count;
        }
        if (event.at("event") != "response.function_call_arguments.done") {
            continue;
        }

        if (!t.assert_true("function-call argument completion must not exceed the expected tool-call count",
                           arguments_done_count < expected.size())) {
            continue;
        }

        const expected_function_call_event & expected_event = expected.at(arguments_done_count);
        const json &                         data           = event.at("data");
        t.assert_equal("argument completion must use the function-call item id", expected_event.item_id,
                       data.at("item_id").get<std::string>());
        t.assert_equal("argument completion must contain the canonical final arguments", expected_event.arguments,
                       data.at("arguments").get<std::string>());

        if (t.assert_true("argument completion must be followed by a matching output item completion",
                          i + 1 < events.size())) {
            const json & next_event = events.at(i + 1);
            if (!t.assert_equal("argument completion must immediately precede output item completion",
                                std::string("response.output_item.done"), next_event.at("event").get<std::string>())) {
                ++arguments_done_count;
                continue;
            }

            const json & item = next_event.at("data").at("item");
            t.assert_equal("output item completion must match the argument completion item id", expected_event.item_id,
                           item.at("id").get<std::string>());
            t.assert_equal("output item completion must preserve the function call id", expected_event.call_id,
                           item.at("call_id").get<std::string>());
            t.assert_equal("output item completion must preserve the function name", expected_event.name,
                           item.at("name").get<std::string>());
            t.assert_equal("output item completion must preserve the canonical final arguments",
                           expected_event.arguments, item.at("arguments").get<std::string>());
        }

        ++arguments_done_count;
    }

    t.assert_equal("each function call must emit exactly one argument completion event", expected.size(),
                   arguments_done_count);
    t.assert_equal("each function call must emit exactly one output item completion event", expected.size(),
                   output_item_done_count);
    t.assert_true("the response completion must follow all function-call events",
                  !events.empty() && events.back().at("event") == "response.completed");

    const json & output = events.back().at("data").at("response").at("output");
    t.assert_equal("completed response must contain every function call", expected.size(), output.size());
    for (size_t i = 0; i < expected.size() && i < output.size(); ++i) {
        const json & item = output.at(i);
        t.assert_equal("completed response must preserve the function-call item id", expected.at(i).item_id,
                       item.at("id").get<std::string>());
        t.assert_equal("completed response must preserve the function call id", expected.at(i).call_id,
                       item.at("call_id").get<std::string>());
        t.assert_equal("completed response must preserve the function name", expected.at(i).name,
                       item.at("name").get<std::string>());
        t.assert_equal("completed response must preserve canonical arguments", expected.at(i).arguments,
                       item.at("arguments").get<std::string>());
    }
}

static std::vector<json> build_function_call_final_events(const std::vector<common_chat_tool_call> & tool_calls) {
    common_oaicompat_response_stream_state state;
    state.model       = "test-model";
    state.response_id = "resp_test";

    common_chat_msg msg;
    msg.role       = "assistant";
    msg.tool_calls = tool_calls;

    return common_oaicompat_build_response_final_events(state, msg, {});
}

static common_chat_tool_call make_tool_call(const std::string & id,
                                            const std::string & name,
                                            const std::string & arguments) {
    common_chat_tool_call tool_call;
    tool_call.id        = id;
    tool_call.name      = name;
    tool_call.arguments = arguments;
    return tool_call;
}

static void test_responses_stream_completes_single_function_call_arguments(testing & t) {
    const std::string       arguments = R"({"location":"NYC","units":"celsius"})";
    const std::vector<json> events    = build_function_call_final_events({
        make_tool_call("weather-1", "lookup_weather", arguments),
    });

    assert_function_call_final_events(t, events,
                                      {
                                          { "fc_weather-1", "call_weather-1", "lookup_weather", arguments }
    });
}

static void test_responses_stream_completes_parallel_function_call_arguments(testing & t) {
    const std::string       weather_arguments = R"({"location":"NYC"})";
    const std::string       time_arguments    = R"({"timezone":"America/New_York"})";
    const std::vector<json> events            = build_function_call_final_events({
        make_tool_call("weather-1", "lookup_weather", weather_arguments),
        make_tool_call("time-2", "lookup_time", time_arguments),
    });

    assert_function_call_final_events(t, events,
                                      {
                                          { "fc_weather-1", "call_weather-1", "lookup_weather", weather_arguments },
                                          { "fc_time-2",    "call_time-2",    "lookup_time",    time_arguments    },
    });
}

static void test_responses_stream_done_arguments_match_fragmented_deltas(testing & t) {
    common_oaicompat_response_stream_state state;
    state.model              = "test-model";
    state.response_id        = "resp_test";
    state.tool_calls_enabled = true;

    std::vector<json> events;
    const std::vector<std::string> fragments = {
        R"({"location")",
        R"(:"NYC","units")",
        R"(:"celsius"})",
    };
    for (size_t i = 0; i < fragments.size(); ++i) {
        common_chat_msg_diff diff;
        diff.tool_call_index           = 0;
        diff.tool_call_delta.arguments = fragments.at(i);
        if (i == 0) {
            diff.tool_call_delta.id   = "weather-1";
            diff.tool_call_delta.name = "lookup_weather";
        }
        const std::vector<json> partial = common_oaicompat_build_response_partial_events(state, i + 1, { diff });
        events.insert(events.end(), partial.begin(), partial.end());
    }

    const std::string arguments = R"({"location":"NYC","units":"celsius"})";
    common_chat_msg msg;
    msg.role = "assistant";
    msg.tool_calls.push_back(make_tool_call("weather-1", "lookup_weather", arguments));
    const std::vector<json> final = common_oaicompat_build_response_final_events(state, msg, {});
    events.insert(events.end(), final.begin(), final.end());

    std::string reconstructed;
    std::string completed_arguments;
    size_t done_count = 0;
    for (const json & event : events) {
        if (event.at("event") == "response.function_call_arguments.delta") {
            t.assert_equal("every argument fragment must retain its function-call item id", std::string("fc_weather-1"),
                           event.at("data").at("item_id").get<std::string>());
            reconstructed += event.at("data").at("delta").get<std::string>();
        } else if (event.at("event") == "response.function_call_arguments.done") {
            ++done_count;
            completed_arguments = event.at("data").at("arguments").get<std::string>();
        }
    }

    t.assert_equal("fragmented arguments must reconstruct the parser's canonical arguments", arguments, reconstructed);
    t.assert_equal("exactly one argument completion must follow fragmented deltas", size_t(1), done_count);
    t.assert_equal("argument completion must match reconstructed fragments", reconstructed, completed_arguments);
}

static void test_responses_stream_incomplete_tool_call_emits_no_done_events(testing & t) {
    common_oaicompat_response_stream_state state;
    state.model       = "test-model";
    state.response_id = "resp_test";
    state.limit_stop  = true;

    common_chat_msg msg;
    msg.role = "assistant";
    msg.tool_calls.push_back(make_tool_call("weather-1", "lookup_weather", R"({"location":"NYC"})"));
    const std::vector<json> events = common_oaicompat_build_response_final_events(state, msg, {});

    t.assert_true("token-limited tool calls must not emit arguments done",
                  !contains_event(events, "response.function_call_arguments.done"));
    t.assert_true("token-limited tool calls must not emit output item done",
                  !contains_event(events, "response.output_item.done"));
    t.assert_equal("token-limited streams must terminate as incomplete", std::string("response.incomplete"),
                   events.back().at("event").get<std::string>());
    const json & response = events.back().at("data").at("response");
    t.assert_equal("token-limited response status must be incomplete", std::string("incomplete"),
                   response.at("status").get<std::string>());
    t.assert_equal("unfinished function-call output must remain incomplete", std::string("incomplete"),
                   response.at("output").at(0).at("status").get<std::string>());
}

static void test_responses_stream_malformed_tool_call_fails_without_done_events(testing & t) {
    common_oaicompat_response_stream_state state;
    state.model       = "test-model";
    state.response_id = "resp_test";

    common_chat_msg msg;
    msg.role = "assistant";
    msg.tool_calls.push_back(make_tool_call("weather-1", "lookup_weather", R"({"location":)"));
    const std::vector<json> events = common_oaicompat_build_response_final_events(state, msg, {});

    t.assert_true("malformed tool calls must not emit arguments done",
                  !contains_event(events, "response.function_call_arguments.done"));
    t.assert_true("malformed tool calls must not emit output item done",
                  !contains_event(events, "response.output_item.done"));
    t.assert_equal("malformed tool-call streams must terminate as failed", std::string("response.failed"),
                   events.back().at("event").get<std::string>());
    const json & response = events.back().at("data").at("response");
    t.assert_equal("malformed tool-call response status must be failed", std::string("failed"),
                   response.at("status").get<std::string>());
    t.assert_equal("malformed tool-call failure must be explicit", std::string("invalid_tool_call"),
                   response.at("error").at("code").get<std::string>());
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

// regression: chat_parser_params.parse_tool_calls defaults to true so the
// parser can always recognize tool syntax. update() must key the Responses
// text-delta deferral on the REQUEST having tools, never on the parser default —
// otherwise every tool-less /v1/responses stream ships with zero
// response.output_text.delta events and the visible answer only appears at done.
static void test_responses_stream_update_keys_deferral_on_request_tools(testing & t) {
    common_chat_parser_params parser_params; // parse_tool_calls defaults to true
    t.assert_true("precondition: parser default must be tool-parsing enabled", parser_params.parse_tool_calls);

    {
        task_result_state state(parser_params); // tools_in_request defaults to false
        server_task_result_cmpl_partial result;
        result.res_type = TASK_RESPONSE_TYPE_OAI_RESP;
        result.content  = "hi";
        result.update(state);
        t.assert_true("tool-less request must not defer text deltas despite parser default",
                !result.oai_resp_tool_calls_enabled);
    }

    {
        task_result_state state(parser_params);
        state.tools_in_request = true;
        server_task_result_cmpl_partial result;
        result.res_type = TASK_RESPONSE_TYPE_OAI_RESP;
        result.content  = "hi";
        result.update(state);
        t.assert_true("tools-in-request must keep the text-delta deferral",
                result.oai_resp_tool_calls_enabled);
    }
}

static void test_responses_stream_partial_emits_text_deltas_without_tools(testing & t) {
    server_task_result_cmpl_partial result;
    result.n_decoded = 1;
    result.oai_resp_id = "resp_test";
    result.oai_resp_reasoning_id = "rs_test";
    result.oai_resp_message_id = "msg_test";
    result.oai_resp_tool_calls_enabled = false; // what update() derives for tool-less requests

    common_chat_msg_diff reasoning_diff;
    reasoning_diff.reasoning_content_delta = "let me think";

    common_chat_msg_diff text_diff_a;
    text_diff_a.content_delta = "hel";
    common_chat_msg_diff text_diff_b;
    text_diff_b.content_delta = "lo";

    result.oaicompat_msg_diffs = { reasoning_diff, text_diff_a, text_diff_b };

    const json events = result.to_json_oaicompat_resp();

    t.assert_true("tool-less responses stream should emit reasoning deltas",
            contains_event(events, "response.reasoning_text.delta"));

    std::string gathered;
    bool saw_message_item_added = false;
    bool saw_content_part_added = false;
    for (const auto & event : events) {
        if (event.at("event") == "response.output_text.delta") {
            gathered += event.at("data").at("delta").get<std::string>();
        }
        if (event.at("event") == "response.output_item.added" &&
                event.at("data").at("item").at("type") == "message") {
            saw_message_item_added = true;
        }
        if (event.at("event") == "response.content_part.added") {
            saw_content_part_added = true;
        }
    }
    t.assert_true("tool-less responses stream must open the message output item", saw_message_item_added);
    t.assert_true("tool-less responses stream must open the text content part", saw_content_part_added);
    t.assert_equal("accumulated text deltas must equal the generated content", std::string("hello"), gathered);
}

static void test_responses_stream_partial_reasoning_only_emits_no_text_deltas(testing & t) {
    server_task_result_cmpl_partial result;
    result.n_decoded = 1;
    result.oai_resp_id = "resp_test";
    result.oai_resp_reasoning_id = "rs_test";
    result.oai_resp_message_id = "msg_test";
    result.oai_resp_tool_calls_enabled = false;

    common_chat_msg_diff reasoning_diff;
    reasoning_diff.reasoning_content_delta = "still thinking";
    result.oaicompat_msg_diffs = { reasoning_diff };

    const json events = result.to_json_oaicompat_resp();

    t.assert_true("reasoning-only chunk emits reasoning deltas",
            contains_event(events, "response.reasoning_text.delta"));
    t.assert_true("reasoning-only chunk emits no text deltas",
            !contains_event(events, "response.output_text.delta"));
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
    t.test("responses stream keys text deferral on request tools", test_responses_stream_update_keys_deferral_on_request_tools);
    t.test("responses stream emits text deltas without tools", test_responses_stream_partial_emits_text_deltas_without_tools);
    t.test("responses stream reasoning-only emits no text deltas", test_responses_stream_partial_reasoning_only_emits_no_text_deltas);
    t.test("responses stream backfills deferred message start", test_responses_stream_backfills_message_start_when_text_was_deferred);
    t.test("responses stream completes single function call arguments",
           test_responses_stream_completes_single_function_call_arguments);
    t.test("responses stream completes parallel function call arguments",
           test_responses_stream_completes_parallel_function_call_arguments);
    t.test("responses stream reconstructs fragmented function call arguments",
           test_responses_stream_done_arguments_match_fragmented_deltas);
    t.test("responses stream leaves token-limited function calls incomplete",
           test_responses_stream_incomplete_tool_call_emits_no_done_events);
    t.test("responses stream fails malformed function call arguments",
           test_responses_stream_malformed_tool_call_fails_without_done_events);

    if (t.failures > 0) {
        return 1;
    }

    t.out << "\n[server-task] All tests passed!\n";
    return 0;
}
