#pragma once

// System-wide available memory on Apple platforms, as Activity Monitor computes it:
//   total - app memory (internal - purgeable) - wired - compressed
// Shared by the Metal device memory report and the server host memory guard so both see the same number.

#include <stdint.h>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

static inline uint64_t ggml_apple_memory_available_pages(
        uint64_t total_pages, uint64_t internal, uint64_t purgeable, uint64_t wired, uint64_t compressor) {
    const uint64_t app  = internal > purgeable ? internal - purgeable : 0;
    const uint64_t used = app + wired + compressor;
    return total_pages > used ? total_pages - used : 0;
}

// 0 when the reading is unavailable.
static inline uint64_t ggml_apple_memory_available(void) {
#if defined(__APPLE__)
    uint64_t memsize = 0;
    size_t   len     = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, NULL, 0) != 0 || memsize == 0) {
        return 0;
    }
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count     = HOST_VM_INFO64_COUNT;
    vm_size_t              page_size = 0;
    mach_port_t            host      = mach_host_self();
    const kern_return_t    kr_page   = host_page_size(host, &page_size);
    const kern_return_t    kr_vm     = host_statistics64(host, HOST_VM_INFO64, (host_info64_t) &vm, &count);
    mach_port_deallocate(mach_task_self(), host);
    if (kr_page != KERN_SUCCESS || kr_vm != KERN_SUCCESS || page_size == 0) {
        return 0;
    }
    return ggml_apple_memory_available_pages(memsize/page_size, vm.internal_page_count, vm.purgeable_count,
                                             vm.wire_count, vm.compressor_page_count)*page_size;
#else
    return 0;
#endif
}
