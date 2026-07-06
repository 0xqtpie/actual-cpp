// Stress harness for aci_batcher_free vs in-flight aci_batcher_chat (UAF drain).
//
// Spawns N threads each calling aci_batcher_chat, then calls aci_batcher_free
// while those threads are mid-flight. Without the shared_mutex drain this is a
// use-after-free (free joins the loop thread and deletes the batcher while a
// chat thread is still touching routes/ctx_server). With the drain, free
// blocks until every chat call has returned.
//
// Build (from the aci-cpp build dir):
//   cmake --build build --target aci-batcher-teardown-stress -j
// Run:
//   ./build/bin/aci-batcher-teardown-stress <model.gguf> [n_threads] [n_rounds]
//
// For a sanitizer build, reconfigure with:
//   cmake -B build -DLLAMA_BUILD_SERVER=ON -DGGML_METAL=ON \
//         -DCMAKE_CXX_FLAGS="-fsanitize=address -fno-omit-frame-pointer" \
//         -DCMAKE_C_FLAGS="-fsanitize=address -fno-omit-frame-pointer" \
//         -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address"
//   cmake --build build --target aci-batcher-teardown-stress -j
// (Metal + ASan can conflict on some macOS SDKs; if it fails to link/run,
//  fall back to CPU-only -DGGML_METAL=OFF for the sanitizer run.)

#include "aci-chat.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

int main(int argc, char ** argv) {
    const char * model_path = argc > 1 ? argv[1] : nullptr;
    int n_threads  = argc > 2 ? std::atoi(argv[2]) : 8;
    int n_rounds   = argc > 3 ? std::atoi(argv[3]) : 3;

    if (!model_path || model_path[0] == '\0') {
        std::fprintf(stderr, "usage: %s <model.gguf> [n_threads=8] [n_rounds=3]\n", argv[0]);
        return 2;
    }

    aci_batcher_params params = aci_batcher_default_params();
    params.model_path   = model_path;
    params.n_gpu_layers = 0; // CPU to keep it light and avoid Metal/sanitizer friction
    params.n_parallel   = std::max(4, n_threads);
    params.n_ctx        = 2048;

    std::fprintf(stderr, "[stress] init batcher (model=%s, threads=%d, rounds=%d)\n",
                 model_path, n_threads, n_rounds);

    aci_batcher * batcher = aci_batcher_init(&params);
    if (!batcher) {
        std::fprintf(stderr, "[stress] aci_batcher_init returned null\n");
        return 1;
    }
    const char * err = aci_batcher_last_error(batcher);
    if (err) {
        std::fprintf(stderr, "[stress] init error: %s\n", err);
        // a batcher with an error may still have routes == null; chat would just
        // return early, so abort the stress test as it can't exercise the path.
        aci_batcher_free(batcher);
        return 1;
    }

    auto chat_once = [](aci_batcher * b) {
        const char * req =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
        "\"max_tokens\":8,\"stream\":false}";
        const char * resp = aci_batcher_chat(b, req, nullptr, nullptr);
        if (resp) {
            aci_str_free(resp);
        }
    };

    for (int round = 0; round < n_rounds; ++round) {
        std::fprintf(stderr, "[stress] round %d: spawn %d chat threads\n", round, n_threads);

        std::atomic<int> ready { 0 };
        std::atomic<bool> go   { false };
        std::vector<std::thread> workers;
        workers.reserve(n_threads);

        for (int i = 0; i < n_threads; ++i) {
            workers.emplace_back([&]() {
                ready.fetch_add(1, std::memory_order_seq_cst);
                // wait for the green light so all threads race chat together
                while (!go.load(std::memory_order_seq_cst)) {
                    std::this_thread::yield();
                }
                chat_once(batcher);
            });
        }

        // wait until every worker is parked at the start gate
        while (ready.load(std::memory_order_seq_cst) < n_threads) {
            std::this_thread::yield();
        }

        std::fprintf(stderr, "[stress] round %d: calling aci_batcher_free mid-flight\n", round);
        go.store(true, std::memory_order_seq_cst);

        // free the batcher while the chat threads are in flight. with the drain
        // this blocks until all of them have returned; without it this is the UAF.
        aci_batcher_free(batcher);
        batcher = nullptr;

        for (auto & t : workers) {
            t.join();
        }

        std::fprintf(stderr, "[stress] round %d: free returned, all chat threads joined\n", round);

        // re-init for the next round so we can repeat the race
        if (round + 1 < n_rounds) {
            batcher = aci_batcher_init(&params);
            if (!batcher) {
                std::fprintf(stderr, "[stress] re-init failed at round %d\n", round + 1);
                return 1;
            }
            err = aci_batcher_last_error(batcher);
            if (err) {
                std::fprintf(stderr, "[stress] re-init error: %s\n", err);
                aci_batcher_free(batcher);
                return 1;
            }
        }
    }

    std::fprintf(stderr, "[stress] OK: all rounds completed without crash\n");
    return 0;
}
