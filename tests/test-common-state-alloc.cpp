// Checkpoint buffers from common_state_alloc must be resident before the device copy writes them.
#include "common.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

// residency is only promised on Linux, where large buffers are populated; elsewhere the buffer comes from malloc
static bool check_resident(void * p, size_t size) {
#if defined(__linux__)
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    std::vector<unsigned char> vec((size + page - 1) / page);
    if (mincore(p, size, vec.data()) != 0) {
        perror("mincore");
        return false;
    }
    size_t missing = 0;
    for (unsigned char v : vec) {
        missing += (v & 1) == 0;
    }
    if (missing != 0) {
        fprintf(stderr, "%zu MiB buffer: %zu of %zu pages not resident after alloc\n", size >> 20, missing, vec.size());
        return false;
    }
#else
    (void) p;
    (void) size;
#endif
    return true;
}

int main() {
    for (size_t mib : { 2, 3, 150 }) {
        const size_t size = mib << 20;
        void * p = common_state_alloc(size);
        if (p == nullptr) {
            fprintf(stderr, "alloc %zu MiB failed\n", mib);
            return 1;
        }
        const bool ok = check_resident(p, size);
        common_state_free(p);
        if (!ok) {
            return 1;
        }
    }

    common_state_data d;
    d.resize(160u << 20);
    if (!check_resident(d.data(), d.size())) {
        return 1;
    }
    d.front() = 1;
    d.back()  = 2;

    printf("ok\n");
    return 0;
}
