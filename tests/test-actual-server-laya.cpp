// Actual fork: model-backed test for the actual-server laya decision-model serving
// mode: the server is spawned as the Actual client spawns it, capabilities
// come from /props, and every route is exercised over HTTP.
//
// usage: test-actual-server-laya ACTUAL_SERVER LAYA_GGUF FIXTURE [--gpu]

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>

#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

using json = nlohmann::ordered_json;

static int free_port() {
    int sock = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    bind(sock, reinterpret_cast<sockaddr *>(&addr), sizeof(addr));
    socklen_t len = sizeof(addr);
    getsockname(sock, reinterpret_cast<sockaddr *>(&addr), &len);
    const int port = ntohs(addr.sin_port);
    close(sock);
    return port;
}

struct server_process {
    std::string url;
    pid_t pid = -1;

    ~server_process() {
        stop();
    }

    void stop() {
        if (pid > 0) {
            kill(pid, SIGTERM);
            int status = 0;
            waitpid(pid, &status, 0);
            pid = -1;
        }
    }
};

static bool wait_healthy(const std::string & url, int timeout_s) {
    const auto begin = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - begin < std::chrono::seconds(timeout_s)) {
        httplib::Client client(url);
        client.set_connection_timeout(2, 0);
        client.set_read_timeout(2, 0);
        const auto res = client.Get("/health");
        if (res && res->status == 200) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    return false;
}

int main(int argc, char ** argv) {
    try {
        if (argc != 4 && !(argc == 5 && std::string(argv[4]) == "--gpu")) {
            std::fprintf(stderr, "usage: %s ACTUAL_SERVER LAYA_GGUF FIXTURE [--gpu]\n", argv[0]);
            return 2;
        }
        const bool gpu = argc == 5;

        std::ifstream file(argv[3]);
        json fixture;
        file >> fixture;
        const json payload = { { "state", fixture.at("state") }, { "questions", fixture.at("questions") } };

        server_process server;
        const int port = free_port();
        server.url = "127.0.0.1:" + std::to_string(port);
        const std::string ngl = gpu ? "auto" : "0";

        const std::vector<std::string> args = {
            argv[1], "-m", argv[2], "--host", "127.0.0.1", "--port", std::to_string(port),
            "--alias", "laya-multilingual", "-ngl", ngl, "-t", "4", "-tb", "4", "-np", "1",
        };
        std::vector<char *> argv_child;
        for (const auto & arg : args) {
            argv_child.push_back(const_cast<char *>(arg.c_str()));
        }
        argv_child.push_back(nullptr);

        server.pid = fork();
        if (server.pid < 0) {
            throw std::runtime_error("fork failed");
        }
        if (server.pid == 0) {
            execv(argv_child[0], argv_child.data());
            std::fprintf(stderr, "execv failed: %s\n", strerror(errno));
            _exit(127);
        }
        if (!wait_healthy(server.url, 300)) {
            throw std::runtime_error("actual-server did not become healthy");
        }

        httplib::Client client(server.url);
        client.set_read_timeout(120, 0);

        const auto require = [](bool ok, const std::string & message) {
            if (!ok) {
                throw std::runtime_error(message);
            }
        };

        // /props: decision model block
        {
            const auto res = client.Get("/props");
            require(res && res->status == 200, "props request failed");
            const json props = json::parse(res->body);
            require(props.at("aci").at("decision_model") == true, "missing decision model capability");
            require(props.at("aci").at("context_length") == 1024, "wrong context limit");
            require(props.at("aci").at("speculative_mode") == "none", "unexpected speculative mode");
            require(props.at("modalities").at("vision") == false, "unexpected vision support");
        }

        // /v1/models
        {
            const auto res = client.Get("/v1/models");
            require(res && res->status == 200, "models request failed");
            const json models = json::parse(res->body);
            require(models.at("models").at(0).at("model") == "laya-multilingual", "wrong served model");
        }

        // chat non-streaming
        json request = { { "model", "laya-multilingual" },
            { "messages", json::array({ { { "role", "user" }, { "content", payload.dump() } } }) } };
        json answer;
        {
            const auto res = client.Post("/v1/chat/completions", request.dump(), "application/json");
            require(res && res->status == 200, std::string("chat failed: ") + (res ? res->body : "<no response>"));
            const json response = json::parse(res->body);
            answer = json::parse(response.at("choices").at(0).at("message").at("content").get<std::string>());
            require(answer.contains("answers"), "missing decisions");
            require(response.at("usage").at("completion_tokens") == 0, "decision model must not report generated tokens");
        }

        // chat streaming: role chunk, content chunk, stop chunk, optional usage, [DONE]
        {
            request["stream"] = true;
            request["stream_options"] = { { "include_usage", true } };
            std::vector<std::string> events;
            const std::string request_body = request.dump();
            const auto res = client.Post("/v1/chat/completions", request_body.size(),
                [&](size_t /*offset*/, size_t /*length*/, httplib::DataSink & sink) {
                    sink.write(request_body.data(), request_body.size());
                    return true;
                },
                "application/json",
                [&](const char * data, size_t len) {
                    const std::string chunk(data, len);
                    size_t cursor = 0;
                    while (cursor < chunk.size()) {
                        const auto end = chunk.find("\n\n", cursor);
                        const std::string block = chunk.substr(cursor, end == std::string::npos ? std::string::npos : end - cursor);
                        cursor = end == std::string::npos ? chunk.size() : end + 2;
                        if (block.rfind("data: ", 0) == 0) {
                            events.push_back(block.substr(6));
                        }
                    }
                    return true;
                });
            require(res && res->status == 200, "chat stream failed");
            require(events.back() == "[DONE]", "chat stream must end with [DONE]");
            events.pop_back();
            require(events.size() == 4, "chat stream event count");
            require(json::parse(events[0]).at("choices").at(0).at("delta").at("role") == "assistant", "stream role chunk missing");
            const json content = json::parse(events[1]);
            require(content.at("choices").at(0).at("delta").at("content") == answer.dump(), "stream content differs");
            const json last = json::parse(events.back());
            require(last.at("usage").at("completion_tokens") == 0, "stream usage differs");
            request.erase("stream");
            request.erase("stream_options");
        }

        // responses non-streaming
        const json responses_request = { { "model", "laya-multilingual" }, { "input", payload.dump() } };
        {
            const auto res = client.Post("/v1/responses", responses_request.dump(), "application/json");
            require(res && res->status == 200, std::string("responses failed: ") + (res ? res->body : "<no response>"));
            const json response = json::parse(res->body);
            require(response.value("object", "") == "response", "invalid Responses object");
        }

        // responses streaming
        {
            json streamed = responses_request;
            streamed["stream"] = true;
            std::vector<std::pair<std::string, json>> events;
            std::string current_event;
            const std::string streamed_body = streamed.dump();
            const auto res = client.Post("/v1/responses", streamed_body.size(),
                [&](size_t /*offset*/, size_t /*length*/, httplib::DataSink & sink) {
                    sink.write(streamed_body.data(), streamed_body.size());
                    return true;
                },
                "application/json",
                [&](const char * data, size_t len) {
                    const std::string chunk(data, len);
                    size_t cursor = 0;
                    while (cursor < chunk.size()) {
                        const auto end = chunk.find("\n\n", cursor);
                        const std::string block = chunk.substr(cursor, end == std::string::npos ? std::string::npos : end - cursor);
                        cursor = end == std::string::npos ? chunk.size() : end + 2;
                        if (block.rfind("event: ", 0) == 0) {
                            current_event = block.substr(7, block.find('\n') - 7);
                        } else if (block.rfind("data: ", 0) == 0) {
                            events.emplace_back(current_event, json::parse(block.substr(6)));
                        }
                    }
                    return true;
                });
            require(res && res->status == 200, "Responses stream failed");
            require(!events.empty() && events.front().first == "response.created", "missing created event");
            require(events.back().first == "response.completed", "missing terminal event");
        }

        // tokenize with the laya tokenizer
        {
            const auto res = client.Post("/tokenize",
                json { { "content", "hello   <mask>world" } }.dump(), "application/json");
            require(res && res->status == 200, "tokenize failed");
            require(json::parse(res->body).at("tokens").size() == 3, "mask whitespace consumed trailing text");
        }
        {
            const auto res = client.Post("/tokenize",
                json { { "content", "hello\t<mask>world" } }.dump(), "application/json");
            require(res && res->status == 200, "tokenize failed");
            require(json::parse(res->body).at("tokens").size() == 3, "mask tab handling differs from reference");
        }

        // input token counting
        {
            const auto res = client.Post("/v1/chat/completions/input_tokens", request.dump(), "application/json");
            require(res && res->status == 200, "input token counting failed");
            require(json::parse(res->body).at("input_tokens").get<int>() > 0, "token counting failed");
        }

        // rejected requests
        const auto reject = [&](const json & bad, const char * what) {
            const auto res = client.Post("/v1/chat/completions", bad.dump(), "application/json");
            require(res && res->status == 400, what);
        };
        json bad = responses_request;
        bad["__aci_response_format"] = "responses";
        bad["text"] = { { "format", { { "type", "json_schema" } } } };
        {
            const auto res = client.Post("/v1/responses", bad.dump(), "application/json");
            require(res && res->status == 400, "arbitrary output schemas must be rejected");
        }
        bad = responses_request;
        bad["previous_response_id"] = "resp_previous";
        {
            const auto res = client.Post("/v1/responses", bad.dump(), "application/json");
            require(res && res->status == 400, "previous_response_id must be rejected");
        }
        bad = request;
        bad["tools"] = json::array({ { { "type", "function" } } });
        reject(bad, "tools must be rejected");
        json bad_payload = payload;
        bad_payload["questions"].begin().value()["type"] = "unknown";
        bad = request;
        bad["messages"][0]["content"] = bad_payload.dump();
        reject(bad, "unknown question types must be rejected");
        bad_payload = payload;
        bad_payload["state"] = std::string(65537, 'x');
        bad["messages"][0]["content"] = bad_payload.dump();
        reject(bad, "oversized state must be rejected");
        std::string long_state;
        for (int i = 0; i < 1500; ++i) {
            long_state += "hello ";
        }
        bad_payload["state"] = long_state;
        bad["messages"][0]["content"] = bad_payload.dump();
        reject(bad, "overlong state must be rejected");
        bad = request;
        bad["messages"][0]["content"] = "not JSON";
        reject(bad, "invalid JSON must be rejected");
        bad["messages"][0]["content"] = json { { "state", "x" }, { "questions", json::object() } }.dump();
        reject(bad, "empty questions must be rejected");

        // concurrency: two parallel decisions agree
        {
            json first, second;
            std::thread a([&] {
                const auto res = client.Post("/v1/chat/completions", request.dump(), "application/json");
                require(res && res->status == 200, "concurrent chat failed");
                first = json::parse(res->body).at("choices");
            });
            std::thread b([&] {
                const auto res = client.Post("/v1/chat/completions", request.dump(), "application/json");
                require(res && res->status == 200, "concurrent chat failed");
                second = json::parse(res->body).at("choices");
            });
            a.join();
            b.join();
            require(first == second, "concurrent results differ");
        }

        // clean SIGTERM shutdown
        server.stop();

        std::cout << "Laya actual-server: chat, Responses, streaming, tokenizing, concurrency, validation, and shutdown passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
