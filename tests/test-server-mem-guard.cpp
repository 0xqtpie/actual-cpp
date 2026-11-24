#include "server-mem-guard.h"

#include <cstdio>
#include <initializer_list>

static int failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
} while (0)

int main() {
    const uint64_t gib = 1024ull*1024*1024;
    const uint64_t ckpt = 157ull*1024*1024;

    // GB10, 64 slots with the rollback window: 10.6 GiB are left after load. with the default margin the server
    //   starts and stores checkpoints while more than 1 GiB stays available; with a 12 GiB margin it does not start
    CHECK(server_memory_fits((uint64_t) (10.6*gib), 0, gib));
    CHECK(server_memory_fits((uint64_t) (10.6*gib), ckpt, gib));
    CHECK(!server_memory_fits((uint64_t) (1.1*gib), ckpt, gib));
    CHECK(!server_memory_fits((uint64_t) (10.6*gib), 0, 12*gib));

    // the margin itself is never handed out, and less than the margin does not wrap around
    CHECK(server_memory_fits(gib + ckpt, ckpt, gib));
    CHECK(!server_memory_fits(gib + ckpt - 1, ckpt, gib));
    CHECK(!server_memory_fits(gib/2, 0, gib));
    CHECK(server_memory_fits(gib, 0, gib));

    // no reading on this platform: never refuse
    CHECK(server_memory_fits(0, 64*ckpt, gib));
    CHECK(server_memory_fits(0, 0, gib));

    // what must be freed first: nothing when it fits or the reading is unknown, else the shortfall
    CHECK(server_memory_missing(gib + ckpt, ckpt, gib) == 0);
    CHECK(server_memory_missing(gib + ckpt - 1, ckpt, gib) == 1);
    CHECK(server_memory_missing(gib/2, ckpt, gib) == gib/2 + ckpt);
    CHECK(server_memory_missing(0, ckpt, gib) == 0);
    for (uint64_t avail : { gib/2, gib, gib + ckpt - 1, gib + ckpt, 4*gib }) {
        CHECK((server_memory_missing(avail, ckpt, gib) == 0) == server_memory_fits(avail, ckpt, gib));
    }

    // the reading is either unknown or plausible (more than 16 MiB, less than 64 TiB)
    const uint64_t avail = server_host_memory_available();
    CHECK(avail == 0 || (avail > (16ull << 20) && avail < (64ull << 40)));
#if defined(__linux__) || defined(__APPLE__)
    CHECK(avail > 0);
#endif

    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("test-server-mem-guard: OK (%.1f GiB available)\n", avail / (double) gib);
    return 0;
}
