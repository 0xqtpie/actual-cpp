#include "laya-decision.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>

int main(int argc, char ** argv) {
    try {
        std::string path, input;
        int threads = 4, runs = 1;
        bool gpu = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                std::puts("llama-laya-cli -m model.gguf -f request.json [-t threads] [-b runs] [--device cpu|gpu]");
                return 0;
            }
            if (i + 1 >= argc) throw std::invalid_argument("missing argument value");
            if (arg == "-m" || arg == "--model") path = argv[++i];
            else if (arg == "-f" || arg == "--file") input = argv[++i];
            else if (arg == "-t" || arg == "--threads") threads = std::stoi(argv[++i]);
            else if (arg == "-b" || arg == "--bench") runs = std::stoi(argv[++i]);
            else if (arg == "--device") {
                const std::string device = argv[++i];
                if (device != "cpu" && device != "gpu") throw std::invalid_argument("device must be cpu or gpu");
                gpu = device == "gpu";
            }
            else throw std::invalid_argument("unknown argument: " + arg);
        }
        if (path.empty() || input.empty() || threads < 1 || runs < 1) throw std::invalid_argument("invalid arguments");
        std::ifstream file(input);
        if (!file) throw std::invalid_argument("cannot open request file");
        common_json request;
        file >> request;
        laya_validate_request(request);
        ggml_backend_load_all();
        std::unique_ptr<laya_model, decltype(&laya_model_free)> model(laya_model_load_from_file(path.c_str(), gpu), laya_model_free);
        std::unique_ptr<laya_context, decltype(&laya_free)> ctx(laya_init(model.get(), threads), laya_free);
        common_json result;
        double total_ms = 0;
        for (int i = 0; i < runs; ++i) {
            const auto start = std::chrono::steady_clock::now();
            result = laya_decide(model.get(), ctx.get(), request);
            total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        }
        std::fprintf(stderr, "Laya: %.2f ms/request (%d runs)\n", total_ms / runs, runs);
        std::puts(result.dump(2).c_str());
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Laya: %s\n", e.what());
        return 1;
    }
}
