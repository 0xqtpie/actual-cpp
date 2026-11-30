#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#if defined(__APPLE__)
#include "ggml/src/ggml-apple-memory.h"

#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

// Host memory that can still be allocated without swapping, 0 if this platform gives no reading.
inline uint64_t server_host_memory_available() {
#if defined(__linux__)
    uint64_t res = 0;
    if (FILE * f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                res = (uint64_t) kb*1024;
                break;
            }
        }
        std::fclose(f);
    }
    return res;
#elif defined(__APPLE__)
    return ggml_apple_memory_available();
#elif defined(_WIN32)
    // the CPU device reports the available physical memory on Windows
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            size_t free = 0;
            size_t total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            return free;
        }
    }
    return 0;
#else
    return 0;
#endif
}

// `bytes` more can be allocated while `margin` stays available. An unknown reading (0) never refuses.
inline bool server_memory_fits(uint64_t available, uint64_t bytes, uint64_t margin) {
    return available == 0 || (available >= margin && available - margin >= bytes);
}

// Bytes that must be freed before `bytes` more fit above `margin`; 0 when they fit or the reading is unknown.
inline uint64_t server_memory_missing(uint64_t available, uint64_t bytes, uint64_t margin) {
    if (available == 0) {
        return 0;
    }
    const uint64_t needed = margin + bytes;
    return needed > available ? needed - available : 0;
}

struct server_phys_footprint {
    uint64_t current      = 0;
    uint64_t lifetime_max = 0;
};

// The kernel's per-process memory charge (what Activity Monitor shows as Memory). Zeros where unavailable.
inline server_phys_footprint server_phys_footprint_read() {
    server_phys_footprint res;
#if defined(__APPLE__)
    rusage_info_v6 ri;
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V6, (rusage_info_t *) &ri) == 0) {
        res.current      = ri.ri_phys_footprint;
        res.lifetime_max = ri.ri_lifetime_max_phys_footprint;
    }
#endif
    return res;
}
