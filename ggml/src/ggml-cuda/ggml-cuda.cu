#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diagmask.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmq-few.cuh"
#include "ggml-cuda/mmq-soa-gemm.cuh"
#include "ggml-cuda/kqf16-mm.cuh"
#include "ggml-cuda/mmq-q4k-gemm.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/soa.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/gated-delta-net-mma.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <string>
#include <vector>

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(char devName[]) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    int archMajor = 0x0;
    int archMinor = 0x0;
    int archNum = GGML_CUDA_CC_OFFSET_AMD;
    int archLen = strlen(devName);
    char archName[archLen + 1];

    // strip leading 'gfx' while copying into our buffer
    if (archLen > 3) {
        strcpy(archName, &devName[3]);
        archLen -= 3;
    }

    // trim trailing :xnack- or :sramecc- statuses
    archLen = strcspn(archName, ":");
    archName[archLen] = '\0';

    // tease out the version information
    if (archLen > 8) {
        // versions labeled generic use '-' as delimiter
        // strip the trailing "-generic" then iterate through what remains
        if ((strstr(archName, "-generic"))) {
            archName[archLen - 8] = '\0';
            char * pch;
            if ((pch = strtok(archName, "-"))) {
                archMajor = (int)strtoul(pch, 0, 16);
                if ((pch = strtok(NULL, "-"))) {
                    archMinor = 0x10 * (int)strtoul(pch, 0, 16);
                }
            }
        }
    } else if (archLen >= 3) {
        // last two digits should be the minor * 0x10 + stepping
        archMinor = (int)strtoul(&archName[archLen - 2], 0, 16);
        archName[archLen - 2] = '\0';

        // only the major version remains
        archMajor = (int)strtoul(archName, 0, 16);
    }
    archNum += archMajor * 0x100;
    archNum += archMinor;
    return archNum;
}
#endif // defined(GGML_USE_HIP)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
#if defined(GGML_USE_HIP)
        info.devices[id].integrated = prop.integrated;
#else
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
#endif
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

#ifndef GGML_USE_MUSA
        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;
#else
        info.devices[id].supports_cooperative_launch = false;
#endif // !(GGML_USE_MUSA)

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        // FIXME: Ensure compatibility with varying warp sizes across different MUSA archs.
        info.devices[id].warp_size = 32;
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
        GGML_LOG_INFO(
            "Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual and DGGML_CUDA_FORCE_MMQ to force the use of the Pascal code for Turing.\n");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (getenv("GGML_CUDA_P2P") != nullptr) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    explicit ggml_cuda_pool_leg(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, CUDA_POOL_VMM_MAX_SIZE));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            GGML_ASSERT(pool_size + reserve_size <= CUDA_POOL_VMM_MAX_SIZE);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CU_CHECK(cuMemAddressReserve(&pool_addr, CUDA_POOL_VMM_MAX_SIZE, 0, 0, 0));
            }

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = getenv("GGML_CUDA_P2P") != nullptr;
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(int                  device,
                                                                               [[maybe_unused]] int stream_no) {
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(device));
}

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    // Free the shared MMQ activation-quantization dedicated buffer(s) (mmq.cu)
    // and the shared f16 activation-conversion buffer (cublas path).
    // These are plain cudaMalloc allocations, never pool chunks, so freeing them
    // here cannot violate the VMM pool's LIFO order.
    if (mmq_shared_quant.buffer != nullptr) {
        CUDA_CHECK(cudaFree(mmq_shared_quant.buffer));
        mmq_shared_quant.buffer = nullptr;
    }
    for (auto & b : mmq_shared_quant.retired) {
        CUDA_CHECK(cudaFree(b.first));
    }
    mmq_shared_quant.retired.clear();

    if (mmvq_shared_quant.buffer != nullptr) {
        CUDA_CHECK(cudaFree(mmvq_shared_quant.buffer));
        mmvq_shared_quant.buffer = nullptr;
    }
    for (auto & b : mmvq_shared_quant.retired) {
        CUDA_CHECK(cudaFree(b.first));
    }
    mmvq_shared_quant.retired.clear();

    if (mmq_few_shared_quant.buffer != nullptr) {
        CUDA_CHECK(cudaFree(mmq_few_shared_quant.buffer));
        mmq_few_shared_quant.buffer = nullptr;
    }
    for (auto & b : mmq_few_shared_quant.retired) {
        CUDA_CHECK(cudaFree(b.first));
    }
    mmq_few_shared_quant.retired.clear();

    if (shared_f16_convert.buffer != nullptr) {
        CUDA_CHECK(cudaFree(shared_f16_convert.buffer));
        shared_f16_convert.buffer = nullptr;
    }
    for (auto & b : shared_f16_convert.retired) {
        CUDA_CHECK(cudaFree(b.first));
    }
    shared_f16_convert.retired.clear();

    if (fattn_act.buffer != nullptr) {
        CUDA_CHECK(cudaFree(fattn_act.buffer));
        fattn_act.buffer = nullptr;
    }
    for (auto & b : fattn_act.retired) {
        CUDA_CHECK(cudaFree(b.first));
    }
    fattn_act.retired.clear();

    if (soa_x_quant.buffer != nullptr) {
        CUDA_CHECK(cudaFree(soa_x_quant.buffer));
        soa_x_quant.buffer = nullptr;
    }
    for (auto & b : soa_x_quant.retired) {
        CUDA_CHECK(cudaFree(b.first));
    }
    soa_x_quant.retired.clear();

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
    }
}


// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        CUDA_CHECK(cudaFree(dev_ptr));
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

// ---------------------------------------------------------------------------
// Q8_0 SoA weight repack (sm_120 and GB10), see soa.cuh.

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer);

static const char * const ggml_cuda_soa_counter_names[GGML_CUDA_SOA_COUNTER_COUNT] = {
    "repack", "mmvq", "mmvq_gate", "mmq", "mmq_gate", "gemm", "gemm_pair", "gemm_swiglu", "get_rows", "refuse",
    "gemm_ffn", "mmq_few",
};

// Process-wide totals of the per-context counters, printed at exit with GGML_CUDA_SOA_DEBUG=1.
static struct ggml_cuda_soa_debug_totals_t {
    std::atomic<int64_t> n[GGML_CUDA_SOA_COUNTER_COUNT];
    ~ggml_cuda_soa_debug_totals_t() {
        const char * env = getenv("GGML_CUDA_SOA_DEBUG");
        if (env == nullptr || std::atoi(env) == 0) {
            return;
        }
        fprintf(stderr, "[soa-debug]");
        for (int i = 0; i < GGML_CUDA_SOA_COUNTER_COUNT; ++i) {
            fprintf(stderr, " %s=%lld", ggml_cuda_soa_counter_names[i], (long long) n[i].load());
        }
        fprintf(stderr, "\n");
    }
} ggml_cuda_soa_debug_totals;

static std::atomic<uint64_t> ggml_cuda_soa_epoch{0};

void ggml_cuda_soa_count(ggml_backend_cuda_context & ctx, ggml_cuda_soa_counter c, int64_t n) {
    ctx.soa_counters[c] += n;
    ggml_cuda_soa_debug_totals.n[c] += n;
}

uint64_t ggml_cuda_soa_layout_epoch() {
    return ggml_cuda_soa_epoch.load(std::memory_order_relaxed);
}

bool ggml_cuda_q8_0_soa_enabled() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_CUDA_FORCE_CUBLAS)
    return false;
#else
    static const bool cached = []() {
        // unset, empty or any other value: on (sm_120 and GB10); "0", "off" or "false" (any case): off
        bool off = false;
        if (const char * env = getenv("GGML_CUDA_Q8_0_SOA"); env != nullptr && env[0] != '\0') {
            std::string v = env;
            for (char & c : v) {
                c = (char) std::tolower((unsigned char) c);
            }
            off = v == "0" || v == "off" || v == "false";
        }
        if (off || ggml_backend_cuda_get_device_count() != 1) {
            return false;
        }
        const int cc = ggml_cuda_info().devices[0].cc;
        // cp_async_available: the build has an image with the SoA kernel bodies (sm_80+ SASS or PTX) for this device
        if (!cp_async_available(cc)) {
            return false;
        }
        return cc == GGML_CUDA_CC_DGX_SPARK || cc == GGML_CUDA_CC_BLACKWELL;
    }();
    return cached;
#endif
}

static bool ggml_cuda_soa_stream_capturing(cudaStream_t stream) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(stream);
    return false; // SoA is never enabled on MUSA
#else
    cudaStreamCaptureStatus status;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    return status != cudaStreamCaptureStatusNone;
#endif
}

#define GGML_CUDA_SOA_MARK   ((void *) 1)
// A graph op other than MUL_MAT/GET_ROWS wrote or read the tensor: it keeps GGUF bytes for good.
#define GGML_CUDA_SOA_PINNED ((void *) 2)

static bool ggml_cuda_soa_eligible(const ggml_tensor * t) {
    if (!ggml_cuda_q8_0_soa_enabled()) {
        return false;
    }
    if (t->type != GGML_TYPE_Q8_0 || t->view_src != nullptr || !ggml_is_contiguous(t) || t->extra == GGML_CUDA_SOA_PINNED) {
        return false;
    }
    if (t->buffer == nullptr || !ggml_backend_buffer_is_cuda(t->buffer) ||
            ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    // 2-D matmul weight; K % 256 == 0 keeps every row base 16-byte aligned, KB <= 1024 keeps
    // the per-row staging smem of the (un)pack kernels <= 34 KiB.
    const int64_t k = t->ne[0];
    if (t->ne[1] < 1 || t->ne[2] > 1 || t->ne[3] > 1 || k % 256 != 0 || k / 32 > 1024) {
        return false;
    }
    return true;
}

bool ggml_cuda_soa_base_marked(const ggml_tensor * t) {
    const ggml_tensor * base = t->view_src ? t->view_src : t;
    return base->extra == GGML_CUDA_SOA_MARK;
}

bool ggml_cuda_tensor_is_soa(const ggml_tensor * t) {
    if (!ggml_cuda_soa_base_marked(t)) {
        return false;
    }
    const ggml_tensor * base = t->view_src;
    if (base == nullptr) {
        return true;
    }
    // The SoA readers address a row as its base pointer plus offsets within the row, so a
    // view is readable only when it starts on a row boundary and keeps the row length and stride.
    const size_t offs = (const char *) t->data - (const char *) base->data;
    if (t->type != base->type || t->ne[0] != base->ne[0] || t->nb[1] != base->nb[1] || offs % base->nb[1] != 0) {
        GGML_ABORT("%s: '%s' is a view of the Q8_0 SoA-repacked tensor '%s' that is not a whole-row view; "
                   "no CUDA kernel can read it", __func__, t->name, base->name);
    }
    return true;
}

// One block per row: stage the row in shared memory, then write qs contiguous followed by
// d contiguous. 34*kb bytes staged; kb <= 1024 -> <= 34816 B.
static __global__ void repack_q8_0_soa_kernel(char * __restrict__ w, const int kb) {
    const size_t span = (size_t)kb * 34;
    char * row = w + (size_t)blockIdx.x * span;

    extern __shared__ char smem[];
    const int nthreads = blockDim.x;
    for (int i = threadIdx.x; i < kb*34; i += nthreads) {
        smem[i] = row[i];
    }
    __syncthreads();

    // GGUF block i: d at 34*i, qs at 34*i + 2. SoA: qs at 32*b, d at 32*kb + 2*b.
    const half * sm_h = (const half *) smem;
    for (int b = threadIdx.x; b < kb; b += nthreads) {
        const half d = sm_h[17*b];
        char * qs_dst = row + 32*(size_t)b;
        for (int j = 0; j < 32; ++j) {
            qs_dst[j] = smem[34*b + 2 + j];
        }
        ((half *)(row + 32*(size_t)kb))[b] = d;
    }
}

// Inverse of repack_q8_0_soa_kernel.
static __global__ void unpack_q8_0_soa_kernel(char * __restrict__ w, const int kb) {
    const size_t span = (size_t)kb * 34;
    char * row = w + (size_t)blockIdx.x * span;

    extern __shared__ char smem[];
    const int nthreads = blockDim.x;
    for (int i = threadIdx.x; i < kb*34; i += nthreads) {
        smem[i] = row[i];
    }
    __syncthreads();

    const half * sm_d = (const half *) (smem + 32*kb);
    for (int b = threadIdx.x; b < kb; b += nthreads) {
        char * blk = row + 34*(size_t)b;
        *(half *) blk = sm_d[b];
        for (int j = 0; j < 32; ++j) {
            blk[2 + j] = smem[32*b + j];
        }
    }
}

bool ggml_cuda_soa_ensure(ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
    // Views are never repacked: repacking through a view would leave sibling rows of the
    // base in the old layout.
    if (t->view_src != nullptr) {
        return ggml_cuda_tensor_is_soa(t);
    }
    if (t->extra == GGML_CUDA_SOA_MARK) {
        return true;
    }
    if (!ggml_cuda_soa_eligible(t)) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    // A repack recorded into a CUDA graph would run again on every replay.
    if (ggml_cuda_soa_stream_capturing(stream)) {
        ggml_cuda_soa_count(ctx, GGML_CUDA_SOA_REFUSE);
        return false;
    }
    const int kb = (int)(t->ne[0] / 32);
    repack_q8_0_soa_kernel<<<(unsigned) t->ne[1], 256, (size_t) kb * 34, stream>>>((char *) t->data, kb);
    CUDA_CHECK(cudaGetLastError());
    // Once per weight: other streams and contexts that share the weight read it only after
    // the in-place permutation has finished.
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const_cast<ggml_tensor *>(t)->extra = GGML_CUDA_SOA_MARK;
    ggml_cuda_soa_epoch.fetch_add(1, std::memory_order_relaxed);
    ggml_cuda_soa_count(ctx, GGML_CUDA_SOA_REPACK);
    return true;
}

bool ggml_cuda_soa_ensure_same(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b) {
    const bool ra = ggml_cuda_tensor_is_soa(a) || ggml_cuda_soa_eligible(a);
    const bool rb = ggml_cuda_tensor_is_soa(b) || ggml_cuda_soa_eligible(b);
    if (ra && rb) {
        ggml_cuda_soa_ensure(ctx, a);
        ggml_cuda_soa_ensure(ctx, b);
    }
    return ggml_cuda_soa_base_marked(a) == ggml_cuda_soa_base_marked(b);
}

int ggml_cuda_soa_prepare_reader(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
        const ggml_tensor * gate, const ggml_tensor * ids) {
    if (ids != nullptr) {
        if (ggml_cuda_soa_base_marked(src0) || (gate && ggml_cuda_soa_base_marked(gate))) {
            GGML_ABORT("%s: MUL_MAT_ID weight '%s' holds Q8_0 SoA-repacked bytes; MUL_MAT_ID reads only GGUF Q8_0",
                       __func__, src0->name);
        }
        return 0;
    }
    if (gate) {
        ggml_cuda_soa_ensure_same(ctx, src0, gate);
    } else {
        ggml_cuda_soa_ensure(ctx, src0);
    }
    const bool soa = ggml_cuda_tensor_is_soa(src0);
    if (gate && ggml_cuda_tensor_is_soa(gate) != soa) {
        GGML_ABORT("%s: fused weights '%s' and '%s' differ in Q8_0 SoA layout", __func__, src0->name, gate->name);
    }
    return soa ? (int) (src0->ne[0] / 32) : 0;
}

static void ggml_cuda_soa_restore_gguf(ggml_backend_cuda_context & ctx, const ggml_tensor * node, const ggml_tensor * t) {
    ggml_tensor * base = t->view_src ? t->view_src : const_cast<ggml_tensor *>(t);
    if (base->extra != GGML_CUDA_SOA_MARK) {
        return;
    }
    cudaStream_t stream = ctx.stream();
    // Not expected: a layout change bumps the epoch, so the graph that meets a repacked
    // tensor runs eagerly before it is captured again.
    if (ggml_cuda_soa_stream_capturing(stream)) {
        GGML_ABORT("%s: %s node '%s' accesses '%s', which holds Q8_0 SoA-repacked bytes, during CUDA graph capture",
                   __func__, ggml_op_desc(node), node->name, base->name);
    }
    const int kb = (int) (base->ne[0] / 32);
    unpack_q8_0_soa_kernel<<<(unsigned) base->ne[1], 256, (size_t) kb * 34, stream>>>((char *) base->data, kb);
    CUDA_CHECK(cudaGetLastError());
    // As in ggml_cuda_soa_ensure: other streams and contexts read the weight only after the
    // in-place permutation has finished.
    CUDA_CHECK(cudaStreamSynchronize(stream));
    base->extra = GGML_CUDA_SOA_PINNED;
    ggml_cuda_soa_epoch.fetch_add(1, std::memory_order_relaxed);
}

void ggml_cuda_soa_restore_operands(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    ggml_cuda_soa_restore_gguf(ctx, node, node);
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (node->src[i]) {
            ggml_cuda_soa_restore_gguf(ctx, node, node->src[i]);
        }
    }
}

static void ggml_cuda_soa_to_gguf_host(const char * soa, char * gguf, int64_t rows, int64_t kb) {
    const size_t span = (size_t)kb * 34;
    for (int64_t r = 0; r < rows; ++r) {
        const char * row_s = soa + (size_t)r * span;
        char * row_g = gguf + (size_t)r * span;
        for (int b = 0; b < kb; ++b) {
            memcpy(row_g + 34*b, row_s + 32*kb + 2*b, 2);
            memcpy(row_g + 34*b + 2, row_s + 32*b, 32);
        }
    }
}

void ggml_cuda_soa_get_tensor(cudaStream_t stream, const ggml_tensor * t, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    const ggml_tensor * base = t->view_src ? t->view_src : t;
    GGML_ASSERT(base->extra == GGML_CUDA_SOA_MARK);
    if (size == 0 || n_copies == 0) {
        return;
    }
    const size_t row_bytes = base->nb[1];
    const size_t begin = (size_t) ((const char *) t->data - (const char *) base->data) + offset;
    const size_t end   = begin + (n_copies - 1)*stride_tensor + size;
    GGML_ASSERT(end <= ggml_nbytes(base));
    const size_t r0 = begin / row_bytes;
    const size_t r1 = (end + row_bytes - 1) / row_bytes;
    const size_t nbytes = (r1 - r0) * row_bytes;

    std::vector<char> host_soa(nbytes), host_gguf(nbytes);
    CUDA_CHECK(cudaMemcpyAsync(host_soa.data(), (const char *) base->data + r0*row_bytes, nbytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    ggml_cuda_soa_to_gguf_host(host_soa.data(), host_gguf.data(), (int64_t) (r1 - r0), base->ne[0] / 32);
    const char * src = host_gguf.data() + (begin - r0*row_bytes);
    for (size_t i = 0; i < n_copies; ++i) {
        memcpy((char *) data + i*stride_data, src + i*stride_tensor, size);
    }
}

void ggml_cuda_soa_prepare_write(cudaStream_t stream, const ggml_tensor * t, size_t offset, size_t size) {
    ggml_tensor * base = t->view_src ? t->view_src : const_cast<ggml_tensor *>(t);
    if (base->extra != GGML_CUDA_SOA_MARK) {
        return;
    }
    const size_t begin = (size_t) ((const char *) t->data - (const char *) base->data) + offset;
    if (!(begin == 0 && size >= ggml_nbytes(base))) {
        if (ggml_cuda_soa_stream_capturing(stream)) {
            GGML_ABORT("%s: partial write to the Q8_0 SoA-repacked tensor '%s' during CUDA graph capture",
                       __func__, base->name);
        }
        const int kb = (int) (base->ne[0] / 32);
        unpack_q8_0_soa_kernel<<<(unsigned) base->ne[1], 256, (size_t) kb * 34, stream>>>((char *) base->data, kb);
        CUDA_CHECK(cudaGetLastError());
    }
    base->extra = nullptr;
    ggml_cuda_soa_epoch.fetch_add(1, std::memory_order_relaxed);
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemset((char *)tensor->data + original_size, 0, padded_size - original_size));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_soa_prepare_write(cudaStreamPerThread, tensor, offset, size);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_soa_prepare_write(cudaStreamPerThread, tensor, offset, size);
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ggml_cuda_soa_base_marked(tensor)) {
        ggml_cuda_soa_get_tensor(cudaStreamPerThread, tensor, data, offset, size, 1, 0, 0);
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_soa_prepare_write(cudaStreamPerThread, tensor, offset, size);
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ggml_cuda_soa_base_marked(tensor)) {
        ggml_cuda_soa_get_tensor(cudaStreamPerThread, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
        return;
    }
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        // Repacked tensors go through get_tensor/set_tensor, which convert the layout.
        if (ggml_cuda_soa_base_marked(src) || ggml_cuda_soa_base_marked(dst)) {
            return false;
        }
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size   = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .is_host          = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_backends <= 2 && ne < 32768) || (n_backends == 3 && ne < 131072) || (n_backends >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name         = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer     = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .is_host          = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

// The fused Q4_K/Q6_K GEMM takes this MUL_MAT inside ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>: weight and shape
// (ggml_cuda_kqf16_supported), f32 dst aligned for the paired stores, unbatched, and either the f16 activations of
// the swiglu fusion or a contiguous f32 src1 (supports_op rejects f16 src1 for a quantized src0).
static bool ggml_cuda_kqf16_layout_ok(const ggml_tensor * src0, const ggml_tensor * src1, const half * src1_f16,
        const ggml_tensor * dst, int cc) {
    return ggml_cuda_kqf16_enabled(cc) && dst->type == GGML_TYPE_F32 && (uintptr_t) dst->data % 8 == 0 &&
        src1->ne[2] == 1 && src1->ne[3] == 1 && ggml_cuda_kqf16_supported(src0, src1->ne[1], cc) &&
        (src1_f16 != nullptr || (ggml_is_contiguous(src1) && src1->type == GGML_TYPE_F32));
}

// Shared f16 activation conversion: when several mul_mats in one graph evaluation read the same f32 tensor as src1
// (gate/up, fused qkv + gate, ...), convert it once into a dedicated buffer and let every consumer read the same
// bytes. The conversion is a pure elementwise function of input bytes written once before any consumer runs, so this
// is bitwise identical to per-op conversion. Returns the f16 image (converted now on a miss), or nullptr when src1 is
// not a candidate and the caller converts per op. See common.cuh shared_f16_convert_cache for the CUDA-graph and
// pool-lifetime constraints. emit: the caller writes the image (it is published without a conversion, and a cached
// entry for src1 is not reused).
static half * ggml_cuda_shared_f16_src1(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, bool emit = false) {
    // only verified on NVIDIA: no CI lane exercises HIP or MUSA on a device
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(ctx); GGML_UNUSED(src1); GGML_UNUSED(emit);
    return nullptr;
#else
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const size_t ts = sizeof(float);
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1];
    auto & sc = ctx.shared_f16_convert;
    const int64_t nelems = ggml_nelements(src1);
    const bool shared_candidate =
        src1->type == GGML_TYPE_F32 &&
        !ctx.mul_mat_id_fallback_active &&
        ctx.curr_stream_no == 0 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        ggml_is_contiguously_allocated(src1) && src1->nb[0] == ts &&
        src1->nb[1] == ts*ne10 && src1->nb[2] == ts*ne10*ne11 &&
        src1->nb[3] == ts*ne10*ne11 && ne11 >= 128 &&
        (cc == GGML_CUDA_CC_BLACKWELL || cc == GGML_CUDA_CC_DGX_SPARK) &&
        std::find(ctx.shared_f16_multi_src1.begin(), ctx.shared_f16_multi_src1.end(), src1) !=
            ctx.shared_f16_multi_src1.end();
    if (!shared_candidate) {
        return nullptr;
    }
    if (!emit && sc.src1 == src1 && sc.src1_data == src1->data &&
            sc.generation == ctx.shared_f16_convert_generation &&
            sc.ne10 == ne10 && sc.ne11 == ne11 &&
            sc.buffer && sc.buffer_size >= (size_t) nelems) {
        ctx.pf_fusion_counters[GGML_CUDA_PF_F16_SHARED_HIT]++;
        return (half *) sc.buffer;
    }
    if (sc.buffer_size < (size_t) nelems) {
        if (ctx.cuda_graph_capture_active) {
            // would need growth during capture: use the per-op pool conversion this time (identical results, one
            // extra launch for later consumers)
            return nullptr;
        }
        // grow at least 2x so the retired buffers together stay smaller than the live one
        const size_t new_size = std::max((size_t) nelems, 2*sc.buffer_size);
        void * new_buffer = nullptr;
        CUDA_CHECK(cudaMalloc(&new_buffer, new_size*sizeof(half)));
        if (sc.buffer != nullptr) {
            sc.retired.push_back({sc.buffer, sc.buffer_size});
        }
        sc.buffer      = new_buffer;
        sc.buffer_size = new_size;
    }
    ctx.pf_fusion_counters[GGML_CUDA_PF_F16_SHARED_PUBLISH]++;
    if (emit) {
        sc.invalidate();
        sc.generation   = ctx.shared_f16_convert_generation;
        sc.pending_src1 = src1;
        return (half *) sc.buffer;
    }
    const to_fp16_cuda_t convert_func = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
    GGML_ASSERT(convert_func != nullptr);
    convert_func(src1->data, (half *) sc.buffer, nelems, ctx.stream());
    sc.src1       = src1;
    sc.src1_data  = src1->data;
    sc.generation = ctx.shared_f16_convert_generation;
    sc.ne10       = ne10;
    sc.ne11       = ne11;
    return (half *) sc.buffer;
#endif
}

// The shared f16 image buffer of `out` for a producer that writes the image itself (ADD + RMS_NORM + MUL), already
// published as the cache entry, or nullptr when `out` is not in shared_f16_emit or the cache cannot take it.
static half * ggml_cuda_shared_f16_emit_target(ggml_backend_cuda_context & ctx, const ggml_tensor * out) {
    const auto it = std::find_if(ctx.shared_f16_emit.begin(), ctx.shared_f16_emit.end(),
                                 [out](const auto & e) { return e.first == out; });
    if (it == ctx.shared_f16_emit.end() || ggml_nelements(it->second) != ggml_nelements(out) ||
            it->second->data != out->data) {
        return nullptr;
    }
    half * image = ggml_cuda_shared_f16_src1(ctx, it->second, /*emit =*/ true);
    if (image != nullptr) {
        ctx.pf_fusion_counters[GGML_CUDA_PF_F16_NORM_EMIT]++;
    }
    return image;
}

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const half * src1_f16 = nullptr) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    GGML_ASSERT(ggml_is_contiguous(dst));

    // Byte offsets and tensor dimensions are currently used in an inconsistent way for dst.
    // As long as dst is contiguous this does not matter though.

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    // Fused Q4_K/Q6_K GEMM (kqf16-mm.cuh: default on sm_120 and GB10, off with GGML_CUDA_Q4K_F16_FUSED=0): the weights are
    // decoded inside the GEMM (kqf16.cuh) instead of being dequantized into an f16 scratch for cuBLAS; same f16 B
    // values, f32 accumulation and f32 output.
    bool kqf16_fused = false;
    if constexpr (compute_type == GGML_TYPE_F16) {
        kqf16_fused = ggml_cuda_kqf16_layout_ok(src0, src1, src1_f16, dst, ggml_cuda_info().devices[ctx.device].cc);
    }

    if (src0->type == compute_type || kqf16_fused) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        if (ggml_is_quantized(src0->type)) {
            ctx.kq_route_counters[GGML_CUDA_KQ_ROUTE_DEQUANT]++;
        }
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    if constexpr (compute_type == GGML_TYPE_F16) {
        if (src1_f16 != nullptr) {
            GGML_ASSERT(src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1));
            src1_ptr = src1_f16;
        }
    } else {
        GGML_ASSERT(src1_f16 == nullptr);
    }
    if (src1_ptr != nullptr) {
        // src1 already provided in f16 by a fused producer
    } else if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        if constexpr (compute_type == GGML_TYPE_F16) {
            src1_ptr = ggml_cuda_shared_f16_src1(ctx, src1);
        }
        if (src1_ptr == nullptr) {
            src1_alloc.alloc(ggml_nelements(src1));

            if (ggml_is_contiguously_allocated(src1)) {
                const auto convert_func = traits::convert(src1->type);
                GGML_ASSERT(convert_func != nullptr);
                convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
                const size_t src1_bs = ggml_blck_size(src1->type);
                s11 *= src1_bs;
                s12 *= src1_bs;
                s13 *= src1_bs;
            } else {
                const auto convert_func = traits::convert_nc(src1->type);
                GGML_ASSERT(convert_func != nullptr);
                convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
                s11 = ne10;
                s12 = ne11*s11;
                s13 = ne12*s12;
                is_src1_cont_2 = true;
            }
            src1_ptr = src1_alloc.get();
        }
    }

    if constexpr (compute_type == GGML_TYPE_F16) {
        if (kqf16_fused) {
            ctx.kq_route_counters[GGML_CUDA_KQ_ROUTE_KQF16]++;
            ggml_cuda_kqf16_mul_mat(ctx, src0, (const half *) src1_ptr, s11, dst_ddf, ne0, ne11);
            return;
        }
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
        // Dequantize-to-f16 + cuBLAS for quantized weights on sm_120, ne11 >= 2048 (the population
        // ggml_cuda_should_use_mmq routes here): use CUBLAS_COMPUTE_32F with f32 alpha/beta and write C
        // in f32. The f16 default (CUBLAS_COMPUTE_16F, half alpha/beta, f16 C) rounds the accumulation
        // and the output to f16; f32 compute and output remove both roundings and the f16->f32
        // conversion kernel (Qwen3.8-27B Q4_K_M, 2048-token chunks: mean KL vs fp32 0.000289 -> 0.000003)
        // and measure 3-4% faster on the RTX PRO 6000.
        if (ggml_is_quantized(src0->type) && ne11 >= 2048 &&
                (cc == GGML_CUDA_CC_BLACKWELL || (cc == GGML_CUDA_CC_DGX_SPARK && ggml_cuda_kqf16_enabled(cc)))) {
            prefer_f32_output = true;
        }
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ne0));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ne0,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ne0, ne1*ne0, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ne0,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static ggml_type ggml_cuda_mul_mat_cublas_compute_type(const ggml_tensor * src0, const ggml_tensor * dst, int cc) {
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    }
    if (dst->op_params[0] == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }
    return compute_type;
}

// True when ggml_cuda_mul_mat_cublas(src0, src1, dst) would run the fused Q4_K/Q6_K GEMM.
static bool ggml_cuda_kqf16_takes(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
    return ggml_cuda_kqf16_layout_ok(src0, src1, nullptr, dst, cc) &&
        ggml_cuda_mul_mat_cublas_compute_type(src0, dst, cc) == GGML_TYPE_F16;
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const ggml_type compute_type = ggml_cuda_mul_mat_cublas_compute_type(src0, dst, ggml_cuda_info().devices[ctx.device].cc);

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_bias ? ffn_up_bias     : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_bias ? ffn_gate_bias   : ffn_gate_bias_src;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 3> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc      = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    bool use_mul_mat_vec_q = ggml_is_quantized(src0->type) && !bad_padding_clear && src1->type == GGML_TYPE_F32 &&
                             dst->type == GGML_TYPE_F32 && src1->ne[1] <= MMVQ_MAX_BATCH_SIZE;

    // fusion is not universally faster on Pascal
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (cc <= GGML_CUDA_CC_PASCAL) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) || y->type != GGML_TYPE_F32) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;
    if (up->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = up->src[2];
        if (!ids || ids->type != GGML_TYPE_I32 || ids->nb[0] != ggml_element_size(ids) ||
                y->ne[3] != 1 || y->nb[2] % y->nb[1] != 0 || glu->nb[2] % glu->nb[1] != 0) {
            return false;
        }
        const int64_t n_tokens = ids->ne[1];
        if (n_tokens <= get_mmvq_mmid_max_batch(x_up->type, cc) ||
                !ggml_cuda_should_use_mmq(x_up->type, cc, n_tokens, x_up->ne[2]) ||
                ggml_cuda_should_use_mmq_few_id(x_up, y, ids, up, cc)) {
            return false;
        }
        const int64_t n_experts     = x_up->ne[2];
        const int64_t n_expert_used = ids->ne[0];
        const int64_t ncols_opt     = (n_tokens * n_expert_used + n_experts - 1) / n_experts;
        return ggml_cuda_mmq_fusion_is_efficient(x_up->type, x_up->ne[1], ncols_opt, n_experts, device);
    }
    const bool kqf16_takes = cc == GGML_CUDA_CC_DGX_SPARK && ggml_cuda_kqf16_takes(up->src[0], up->src[1], up, cc) &&
        ggml_cuda_kqf16_takes(gate->src[0], gate->src[1], gate, cc);
    if (ggml_cuda_should_use_mmvq(x_up->type, cc, y->ne[1]) || !ggml_cuda_should_use_mmq(x_up->type, cc, y->ne[1], 0, kqf16_takes)) {
        return false;
    }
    // the mat-muls that the few-row kernel takes in ggml_cuda_mul_mat are not fused
    if (ggml_cuda_should_use_mmq_few(x_up, y, up, cc)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, x_up->ne[1], y->ne[1], y->ne[2]*y->ne[3], device);
}

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return;
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        if (ggml_cuda_soa_base_marked(src0)) {
            GGML_ABORT("%s: '%s' holds Q8_0 SoA-repacked bytes, but %s/%s inputs need the cuBLAS path, which reads GGUF",
                       __func__, src0->name, ggml_type_name(src1->type), ggml_type_name(dst->type));
        }
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    // Lazy Q8_0 SoA repack, only when an arm below that reads the SoA layout will run
    // (MMVQ, MMQ, the SoA GEMM). The repack refuses everything but single-GPU sm_120/GB10
    // contiguous 2-D Q8_0 weight tensors with K % 256 == 0.
    const bool use_mmvq = ggml_cuda_should_use_mmvq(src0->type, cc, ne11);
    const bool use_mmq  = ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0,
        cc == GGML_CUDA_CC_DGX_SPARK && ggml_cuda_kqf16_takes(src0, src1, dst, cc));
    // few-row MMQ takes the batches it is routed for (mmq-few.cu) ahead of MMVQ and MMQ, and only when it supports the op
    const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, dst, cc);
    if (use_mmvq || use_mmq || use_mmq_few) {
        ggml_cuda_soa_ensure(ctx, src0);
    }

    // int8 Q4_K GEMM (GB10 and sm_120 default; sm_120 whole 2048-token slices only, gemm-ring-gate.h; GGML_CUDA_Q4K_SOA=0 disables it):
    // reads the GGUF Q4_K bytes in place, q8 activations. Weights of fewer
    // than 2048 rows (K/V projections) keep kqf16, which is faster there.
    if (src0->ne[1] >= 2048 && ggml_cuda_should_use_q4k_gemm(src0, src1, dst)) {
        ggml_cuda_mul_mat_q4k_gemm(ctx, src0, src1, dst);
        return;
    }

    // SoA GEMM (sm_120 and GB10 prefill): Q8_0 SoA-repacked weight at prefill-size ubatches.
    // Not bitwise (same int8 dots as MMQ, different fp32 rounding points); every
    // other case keeps MMQ. Capture-safe exactly like the MMQ arm it replaces: the quantize,
    // GEMM and reduce launches are pure functions of the input pointers, and the repack
    // above is refused while the stream captures.
    if (ggml_cuda_should_use_mmq_soa_gemm(src0, src1, dst, ne11)) {
        ggml_cuda_mul_mat_soa_gemm(ctx, src0, src1, dst);
        return;
    }

    if (ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, ne11)) {
        // The custom F16 vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    // A transposed vector can still use MMVQ (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1->type, cc, src1->ne, src1->nb, /*ne11 =*/ 1)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return;
    }
    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (use_mmq_few) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (use_mmvq) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (use_mmq) {
        ctx.kq_route_counters[GGML_CUDA_KQ_ROUTE_MMQ]++;
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_soa_base_marked(src0)) {
        GGML_ABORT("%s: '%s' holds Q8_0 SoA-repacked bytes, but this shape needs the cuBLAS path, which reads GGUF",
                   __func__, src0->name);
    }
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return true;
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (GGML_CUDA_CC_IS_AMD(cc)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq_few_id(src0, src1, dst->src[2], dst, cc)) {
        return false;
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ
        const bool use_mmq_few = ggml_cuda_should_use_mmq_few_id(src0, src1, ids, dst, cc);

        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
                    return;
                }
            } else {
                if (GGML_CUDA_CC_IS_AMD(cc)) {
                    ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                    return;
                }
            }
        }

        if (use_mmq_few) {
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), ne2 *n_expert_used* ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= 0 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    break;
                }
            }
        }
    }
    GGML_ASSERT(ids_to_sorted_host.size() == size_t(ne_get_rows));

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    // ids_to_sorted indexes rows across every token (i12*ne11 + row), so the row bound is ne11*ne12, not ne11
    get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
        ne10, ne11*ne12, nb11, nb12, nb13,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
    CUDA_CHECK(cudaGetLastError());

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    // per-expert src1 slices are stack tensors, not graph nodes: exclude them
    // from the shared f16 conversion and MMVQ q8_1 caches (see common.cuh)
    ctx.mul_mat_id_fallback_active = true;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }
    ctx.mul_mat_id_fallback_active = false;

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne_get_rows, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    if (ggml_cuda_soa_layout_epoch() != 0) {
        switch (dst->op) {
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_MUL_MAT:
            case GGML_OP_GET_ROWS:
                break;
            default:
                ggml_cuda_soa_restore_operands(ctx, dst);
                break;
        }
    }

    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
        case GGML_OP_ADD1: // TODO: more efficient implementation
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_DIAG_MASK_INF:
            ggml_cuda_op_diag_mask_inf(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_soa_prepare_write(cuda_ctx->stream(), tensor, offset, size);
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    if (ggml_cuda_soa_base_marked(tensor)) {
        // synchronous host conversion: data is valid on return
        ggml_cuda_soa_get_tensor(cuda_ctx->stream(), tensor, data, offset, size, 1, 0, 0);
        return;
    }

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_soa_prepare_write(cuda_ctx->stream(), tensor, offset, size);
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    if (ggml_cuda_soa_base_marked(tensor)) {
        // synchronous host conversion: data is valid on return
        ggml_cuda_soa_get_tensor(cuda_ctx->stream(), tensor, data, offset, size, n_copies, stride_tensor, stride_data);
        return;
    }
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // a raw copy would move SoA bytes as GGUF; the synchronous fallback converts
    if (ggml_cuda_soa_base_marked(src) || ggml_cuda_soa_base_marked(dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
#endif
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    return cgraph->nodes[0];
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    // a Q8_0 SoA repack or un-repack changes which kernels read a weight
    const uint64_t soa_epoch = ggml_cuda_soa_layout_epoch();
    bool res = graph->soa_epoch != soa_epoch;
    graph->soa_epoch = soa_epoch;

    if (!res && cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                const ggml_tensor * src = cgraph->nodes[i]->src[j];
                prop.node_src_data_ptrs[j] = src->data;
                prop.node_src_base_extra[j] = (src->view_src ? src->view_src : src)->extra;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

static void ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
#endif

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
        graph->instance = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    // the fused kernel handles the norm/neox rope modes only
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// GET_ROWS that copies one recurrent-state row per sequence for a later gated_delta_net (through
// reshapes only): the gdn kernel can read the cache rows itself, so the copy is skipped. Each warp reads
// its state shard before writing any state over it, which makes a sequence's own write-back safe; the
// write-back of other sequences is handled by ggml_cuda_gdn_state_gather_plan.
static int32_t ggml_cuda_tensor_use_count(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    const size_t hash_pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (!ggml_bitset_get(cgraph->visited_hash_set.used, hash_pos)) {
        return 0;
    }
    return cgraph->use_counts[hash_pos];
}

static const ggml_tensor * ggml_cuda_root_of(const ggml_tensor * t) {
    while (t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

// returns the GET_ROWS feeding gdn's state (or nullptr), validating the whole chain
static const ggml_tensor * ggml_cuda_gdn_state_getrows(const ggml_cgraph * cgraph, const ggml_tensor * gdn) {
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return nullptr;
    }
    // row s of the GET_ROWS is the state of sequence s
    const int64_t n_seqs = gdn->src[2]->ne[3];
    const ggml_tensor * t = gdn->src[5];
    while (t != nullptr && t->op == GGML_OP_RESHAPE) {
        if (ggml_cuda_tensor_use_count(cgraph, t) != 1 || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return nullptr;
        }
        t = t->src[0];
    }
    if (t == nullptr || t->op != GGML_OP_GET_ROWS || t->type != GGML_TYPE_F32 || t->view_src != nullptr ||
        (t->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_tensor_use_count(cgraph, t) != 1) {
        return nullptr;
    }
    const ggml_tensor * src  = t->src[0];
    const ggml_tensor * rows = t->src[1];
    if (src->type != GGML_TYPE_F32 || rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(t) ||
        src->nb[0] != sizeof(float) || t->ne[1] != n_seqs || t->ne[2] != 1 || t->ne[3] != 1 ||
        src->ne[0] != t->ne[0] || src->ne[2] != 1 || src->ne[3] != 1 ||
        !ggml_is_contiguous(rows) || rows->ne[0] != n_seqs || src->data == nullptr || rows->data == nullptr ||
        ggml_nelements(gdn->src[5]) != t->ne[0] * n_seqs) {
        return nullptr;
    }
    return t;
}

// true when node n writes into the memory of t (same root tensor, or overlapping bytes after allocator reuse)
static bool ggml_cuda_node_writes_into(const ggml_tensor * n, const ggml_tensor * t) {
    const ggml_tensor * root = ggml_cuda_root_of(t);
    if (ggml_cuda_root_of(n) == root) {
        return true;
    }
    const char * lo = (const char *) root->data;
    const char * hi = lo + ggml_nbytes(root);
    const char * d  = (const char *) n->data;
    return d != nullptr && d < hi && d + ggml_nbytes(n) > lo;
}

// nothing between the GET_ROWS (node gr_idx) and the gdn (node gdn_idx) may write the cache or row ids it reads
static bool ggml_cuda_gdn_state_gather_ok(const ggml_cgraph * cgraph, int gr_idx, int gdn_idx) {
    const ggml_tensor * gr       = cgraph->nodes[gr_idx];
    const int64_t       n_tokens = cgraph->nodes[gdn_idx]->src[2]->ne[2];
    if (n_tokens >= GGML_CUDA_GDN_CHUNKED_MIN_TOKENS) {
        return false;
    }
    // a multi-sequence prompt batch this long takes the tensor-core GDN on the copied state where that path is
    // enabled (GB10 default); a gathered state would move it to the recurrent kernel and change its rounding.
    // Elsewhere the copy also feeds the recurrent kernel, so gathering stays exact.
    if (cgraph->nodes[gdn_idx]->src[2]->ne[3] > 1 && n_tokens >= GGML_CUDA_GDN_MMA_MIN_TOKENS &&
        ggml_cuda_gdn_mma_enabled(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
        return false;
    }
    for (int j = gr_idx + 1; j < gdn_idx; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (ggml_cuda_node_writes_into(n, gr->src[0]) || ggml_cuda_node_writes_into(n, gr->src[1])) {
            return false;
        }
    }
    return true;
}

// Fills the gather for the gdn at gdn_idx whose state the GET_ROWS gr copies. With several sequences and
// the state write-back fused into the gdn (it writes the cache rows directly), a sequence's write-back row
// can be the row another sequence gathers: the recurrent cache moves and shares cells between ubatches
// (find_slot swaps cells, seq_cp shares one), so the row ids are a permutation or carry duplicates, and
// the kernel's blocks for different sequences run in no fixed order. The plan then names the written
// rows and the GET_ROWS output, so the GET_ROWS saves the rows at risk and the gdn reads those from the
// saved copy (see ggml_cuda_gated_delta_net_state_gather). Returns false (copy as before) when the written
// rows overlap the gathered cache in a way this row arithmetic does not describe.
static bool ggml_cuda_gdn_state_gather_plan(const ggml_cgraph * cgraph, int gdn_idx, const ggml_tensor * gr,
                                            ggml_cuda_gated_delta_net_state_gather & gather) {
    const ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    gather            = {};
    gather.src        = (const float *) gr->src[0]->data;
    gather.rows       = (const int32_t *) gr->src[1]->data;
    gather.row_stride = (int64_t) (gr->src[0]->nb[1] / sizeof(float));

    const int64_t n_seqs = gdn->src[2]->ne[3];
    ggml_cuda_gated_delta_net_fused_cache cache;
    if (n_seqs == 1 || ggml_cuda_try_gdn_cache_fusion(cgraph, gdn_idx, cache) == 0) {
        return true; // no other sequence, or the state goes to the gdn's own output
    }
    const int64_t n_tokens  = gdn->src[2]->ne[2];
    const int64_t K         = ggml_get_op_params_i32(gdn, 0);
    const int64_t n_written = K > 1 ? std::min<int64_t>(n_tokens, K) : 1;
    const int64_t D         = gr->ne[0];

    const intptr_t w_lo = (intptr_t) cache.data;
    const intptr_t w_hi = w_lo + (intptr_t) (sizeof(float) * ((n_written - 1) * cache.slot_stride + n_seqs * D));
    const intptr_t r_lo = (intptr_t) gather.src;
    const intptr_t r_hi = r_lo + (intptr_t) ggml_nbytes(gr->src[0]);
    if (w_hi <= r_lo || r_hi <= w_lo) {
        return true;
    }
    const intptr_t off = w_lo - r_lo;
    if (gather.row_stride != D || D % 4 != 0 || off % (intptr_t) (sizeof(float) * D) != 0 || cache.slot_stride % D != 0 ||
        r_lo % 16 != 0 || (intptr_t) gr->data % 16 != 0) {
        return false;
    }
    gather.saved           = (float *) gr->data;
    gather.write_row0      = (int64_t) (off / (intptr_t) (sizeof(float) * D));
    gather.write_slot_rows = cache.slot_stride / D;
    gather.n_written       = (int) n_written;
    return true;
}

static constexpr int GGML_CUDA_GDN_GATHER_WINDOW = 64;

static bool ggml_cuda_try_gdn_state_gather(const ggml_cgraph * cgraph, int gdn_idx,
                                           ggml_cuda_gated_delta_net_state_gather & gather) {
    const ggml_tensor * gr = ggml_cuda_gdn_state_getrows(cgraph, cgraph->nodes[gdn_idx]);
    if (gr == nullptr) {
        return false;
    }
    int gr_idx = -1;
    for (int j = gdn_idx - 1; j >= 0 && j >= gdn_idx - GGML_CUDA_GDN_GATHER_WINDOW; --j) {
        if (cgraph->nodes[j] == gr) {
            gr_idx = j;
            break;
        }
    }
    return gr_idx >= 0 && ggml_cuda_gdn_state_gather_ok(cgraph, gr_idx, gdn_idx) &&
           ggml_cuda_gdn_state_gather_plan(cgraph, gdn_idx, gr, gather);
}

// true when node gr_idx is a GET_ROWS whose copy a later gdn will gather instead (gather is that gdn's plan)
static bool ggml_cuda_gdn_state_getrows_gathered(const ggml_cgraph * cgraph, int gr_idx,
                                                 ggml_cuda_gated_delta_net_state_gather & gather) {
    const ggml_tensor * gr = cgraph->nodes[gr_idx];
    if (gr->op != GGML_OP_GET_ROWS) {
        return false;
    }
    const int end = std::min(cgraph->n_nodes, gr_idx + GGML_CUDA_GDN_GATHER_WINDOW + 1);
    for (int j = gr_idx + 1; j < end; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_GATED_DELTA_NET && ggml_cuda_gdn_state_getrows(cgraph, n) == gr) {
            return ggml_cuda_gdn_state_gather_ok(cgraph, gr_idx, j) && ggml_cuda_gdn_state_gather_plan(cgraph, j, gr, gather);
        }
    }
    return false;
}

static bool ggml_cuda_gdn_state_getrows_skippable(const ggml_cgraph * cgraph, int gr_idx) {
    ggml_cuda_gated_delta_net_state_gather gather;
    return ggml_cuda_gdn_state_getrows_gathered(cgraph, gr_idx, gather);
}

// SSM_CONV whose input is CONCAT(reshape(GET_ROWS(conv cache, rows)), transpose(x)) and whose CONCAT also
// feeds the conv-cache snapshot CPYs: one kernel at the SSM_CONV reads the cache row and x directly and
// writes the snapshots, so the GET_ROWS, CONCAT and CPY launches are skipped. Single sequence only, decode
// and prefill (a prefill CONCAT is a full copy of x).
struct ggml_cuda_ssm_conv_state_match {
    int gr_idx;
    int concat_idx;
    int n_cpy;
    int cpy_idx[GGML_CUDA_SSM_CONV_STATE_MAX_SNAP];
    int n_fused;  // trailing nodes the kernel also computes: 2 for ADD(bias) + SILU, 1 for SILU, 0 for none
    ggml_cuda_ssm_conv_state_fusion fusion;
};

static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops);

// the node-local conditions of ggml_cuda_match_ssm_conv_state: an SSM_CONV with a 4-wide f32 kernel over
// CONCAT(state, transpose(x)) of one sequence, at least one new token and a whole number of 128-channel blocks
static bool ggml_cuda_ssm_conv_state_shape_ok(const ggml_tensor * conv) {
    if (conv->op != GGML_OP_SSM_CONV || conv->src[1]->ne[0] != 4 || conv->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * cat = conv->src[0];
    return cat->op == GGML_OP_CONCAT && ggml_get_op_params_i32(cat, 0) == 0 && cat->type == GGML_TYPE_F32 &&
           cat->ne[2] == 1 && cat->ne[3] == 1 && cat->ne[0] > 3 && cat->ne[1] % 128 == 0 &&
           cat->src[1] != nullptr && cat->src[1]->op == GGML_OP_TRANSPOSE;
}

static bool ggml_cuda_match_ssm_conv_state(const ggml_cgraph * cgraph, int conv_idx, ggml_cuda_ssm_conv_state_match & m) {
    const ggml_tensor * conv = cgraph->nodes[conv_idx];
    if (!ggml_cuda_ssm_conv_state_shape_ok(conv)) {
        return false;
    }
    const ggml_tensor * cat = conv->src[0];
    if (cat->view_src != nullptr || (cat->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_is_contiguous(cat)) {
        return false;
    }
    const int64_t d_state = 3;
    const int64_t nr      = cat->ne[1];
    const int64_t n_t     = cat->ne[0] - d_state;
    // src0: reshape(s) of the GET_ROWS
    const ggml_tensor * t = cat->src[0];
    if (t->ne[0] != d_state || t->ne[1] != nr) {
        return false;
    }
    while (t->op == GGML_OP_RESHAPE) {
        if (ggml_cuda_tensor_use_count(cgraph, t) != 1 || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
        t = t->src[0];
    }
    const ggml_tensor * gr = t;
    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 || gr->view_src != nullptr ||
        (gr->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_tensor_use_count(cgraph, gr) != 1 ||
        !ggml_is_contiguous(gr) || gr->ne[0] != d_state * nr || gr->ne[1] != 1 ||
        gr->src[0]->type != GGML_TYPE_F32 || gr->src[0]->nb[0] != sizeof(float) || gr->src[0]->ne[0] != gr->ne[0] ||
        gr->src[1]->type != GGML_TYPE_I32 || gr->src[1]->ne[0] != 1 || gr->src[0]->data == nullptr ||
        gr->src[1]->data == nullptr) {
        return false;
    }
    // src1: transpose of the new tokens
    const ggml_tensor * xt = cat->src[1];
    if (xt->op != GGML_OP_TRANSPOSE || xt->type != GGML_TYPE_F32 || xt->ne[0] != n_t || xt->ne[1] != nr ||
        xt->ne[2] != 1 || xt->data == nullptr || xt->nb[0] < sizeof(float) || xt->nb[1] < sizeof(float) ||
        (xt->nb[0] % sizeof(float)) != 0 || (xt->nb[1] % sizeof(float)) != 0) {
        return false;
    }
    // locate nodes, nearest first
    m.gr_idx = m.concat_idx = -1;
    for (int j = conv_idx - 1; j >= 0 && j >= conv_idx - GGML_CUDA_GDN_GATHER_WINDOW; --j) {
        if (cgraph->nodes[j] == cat) {
            m.concat_idx = j;
        } else if (cgraph->nodes[j] == gr) {
            m.gr_idx = j;
            break;
        }
    }
    if (m.gr_idx < 0 || m.concat_idx < 0 || m.gr_idx > m.concat_idx) {
        return false;
    }
    // every use of the CONCAT besides the conv is a view consumed only by a snapshot CPY between them
    const ggml_tensor * cache_root = ggml_cuda_root_of(gr->src[0]);
    m.n_cpy = 0;
    int n_views = 0;
    for (int j = m.concat_idx + 1; j < conv_idx; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_VIEW && n->view_src == cat) {
            ++n_views;
            continue;
        }
        if (n->op != GGML_OP_CPY || n->src[0]->op != GGML_OP_VIEW || n->src[0]->view_src != cat) {
            continue;
        }
        const ggml_tensor * v = n->src[0];
        const ggml_tensor * u = n->src[1];
        if (m.n_cpy == GGML_CUDA_SSM_CONV_STATE_MAX_SNAP || (n->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_cuda_tensor_use_count(cgraph, v) != 1 || v->ne[0] != d_state || v->ne[1] != nr || v->ne[2] != 1 ||
            v->nb[0] != sizeof(float) || v->nb[1] != cat->nb[1] || v->view_offs % sizeof(float) != 0 ||
            u->type != GGML_TYPE_F32 || !ggml_is_contiguous(u) || ggml_nelements(u) != d_state * nr ||
            ggml_cuda_root_of(u) != cache_root || u->data == nullptr) {
            return false;
        }
        const int64_t start = (int64_t) (v->view_offs / sizeof(float));
        if (start < 0 || start > n_t) {
            return false;
        }
        m.cpy_idx[m.n_cpy]             = j;
        m.fusion.snap_dst[m.n_cpy]     = (float *) u->data;
        m.fusion.snap_start[m.n_cpy]   = (int) start;
        ++m.n_cpy;
    }
    if (n_views != m.n_cpy || ggml_cuda_tensor_use_count(cgraph, cat) != 1 + m.n_cpy) {
        return false;
    }
    // the snapshot rows are written in kernel order, not CPY order, so they must be disjoint
    for (int a = 0; a < m.n_cpy; ++a) {
        for (int b = a + 1; b < m.n_cpy; ++b) {
            const float * pa = m.fusion.snap_dst[a];
            const float * pb = m.fusion.snap_dst[b];
            if (pa < pb + d_state * nr && pb < pa + d_state * nr) {
                return false;
            }
        }
    }
    // the GET_ROWS read the cache and the CONCAT read x; the conv now reads both, so nothing in between
    // may write the conv cache or the row ids (after the GET_ROWS), or x (after the CONCAT)
    for (int j = m.gr_idx + 1; j < conv_idx; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n) || j == m.concat_idx) {
            continue;
        }
        bool is_cpy = false;
        for (int k = 0; k < m.n_cpy; ++k) {
            is_cpy |= m.cpy_idx[k] == j;
        }
        if (is_cpy || (n->op == GGML_OP_GET_ROWS && ggml_cuda_gdn_state_getrows_skippable(cgraph, j))) {
            continue;
        }
        if (ggml_cuda_node_writes_into(n, gr->src[0]) || ggml_cuda_node_writes_into(n, gr->src[1]) ||
            (j > m.concat_idx && ggml_cuda_node_writes_into(n, xt))) {
            return false;
        }
        // the snapshot writes move to the conv, so nothing in between may read the conv cache either
        for (int k = 0; k < GGML_MAX_SRC && n->src[k] != nullptr; ++k) {
            if (ggml_cuda_root_of(n->src[k]) == cache_root) {
                return false;
            }
        }
    }
    // the kernel reads x and the cache while it writes its output (token tiles in parallel, the snapshots last), so
    // the tensor it writes must not overlap either
    m.n_fused = ggml_cuda_can_fuse(cgraph, conv_idx, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU }) ? 2 :
                ggml_cuda_can_fuse(cgraph, conv_idx, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })              ? 1 : 0;
    const ggml_tensor * out = cgraph->nodes[conv_idx + m.n_fused];
    if (ggml_cuda_node_writes_into(out, xt) || ggml_cuda_node_writes_into(out, gr->src[0]) ||
            ggml_cuda_node_writes_into(out, gr->src[1])) {
        return false;
    }
    m.fusion.state_src        = (const float *) gr->src[0]->data;
    m.fusion.state_rows       = (const int32_t *) gr->src[1]->data;
    m.fusion.state_row_stride = (int64_t) (gr->src[0]->nb[1] / sizeof(float));
    m.fusion.x                = (const float *) xt->data;
    m.fusion.x_stride_t       = (int64_t) (xt->nb[0] / sizeof(float));
    m.fusion.x_stride_c       = (int64_t) (xt->nb[1] / sizeof(float));
    m.fusion.n_snap           = m.n_cpy;
    return true;
}

// true when node i is a GET_ROWS, CONCAT or snapshot CPY that a later fused SSM_CONV takes over
static bool ggml_cuda_ssm_conv_state_elides(const ggml_cgraph * cgraph, int i) {
    const ggml_op op = cgraph->nodes[i]->op;
    if (op != GGML_OP_GET_ROWS && op != GGML_OP_CONCAT && op != GGML_OP_CPY) {
        return false;
    }
    const int end = std::min(cgraph->n_nodes, i + GGML_CUDA_GDN_GATHER_WINDOW + 1);
    for (int j = i + 1; j < end; ++j) {
        if (cgraph->nodes[j]->op != GGML_OP_SSM_CONV) {
            continue;
        }
        ggml_cuda_ssm_conv_state_match m;
        if (!ggml_cuda_match_ssm_conv_state(cgraph, j, m)) {
            continue;
        }
        if (i == m.gr_idx || i == m.concat_idx) {
            return true;
        }
        for (int k = 0; k < m.n_cpy; ++k) {
            if (m.cpy_idx[k] == i) {
                return true;
            }
        }
    }
    return false;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // exception for topk-moe, as each row is read entirely before writing
    if (ggml_nrows(cgraph->nodes[node_idx]) == 1 && is_topk_moe) {
        return true;
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS || n_tokens <= 0) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rms_norm_sigmoid_gate_ops = {
        GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL
    };
    std::initializer_list<enum ggml_op> rms_norm_sigmoid_gate_view_ops = {
        GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_VIEW, GGML_OP_MUL
    };

    const bool rms_norm_sigmoid_gate = is_equal(rms_norm_sigmoid_gate_ops, ops);
    const bool rms_norm_sigmoid_gate_view = is_equal(rms_norm_sigmoid_gate_view_ops, ops);
    if ((rms_norm_sigmoid_gate || rms_norm_sigmoid_gate_view) &&
            ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + (int) ops.size() - 1 })) {
        const ggml_tensor * norm = cgraph->nodes[node_idx];
        const ggml_tensor * weighted = cgraph->nodes[node_idx + 1];
        const ggml_tensor * sigmoid = cgraph->nodes[node_idx + 2];
        const ggml_tensor * gate = rms_norm_sigmoid_gate_view ? cgraph->nodes[node_idx + 3] : sigmoid;
        const ggml_tensor * gate_input = sigmoid->src[0];
        const ggml_tensor * out = cgraph->nodes[node_idx + ops.size() - 1];
        const ggml_tensor * weight = weighted->src[0] == norm ? weighted->src[1] :
                                     weighted->src[1] == norm ? weighted->src[0] : nullptr;
        const bool out_edges = (out->src[0] == gate && out->src[1] == weighted) ||
                               (out->src[1] == gate && out->src[0] == weighted);
        if (weight && out_edges && ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
                (!rms_norm_sigmoid_gate_view || gate->src[0] == sigmoid) &&
                norm->src[0]->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32 &&
                gate_input->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 && out->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(weighted, out) && ggml_are_same_shape(gate_input, out) && ggml_are_same_shape(gate, out) &&
                ggml_is_contiguous_rows(norm->src[0]) && ggml_is_contiguous_rows(weight) &&
                ggml_is_contiguous(gate_input) && ggml_is_contiguous(gate) && ggml_is_contiguous(out) &&
                !(weighted->src[1] == norm && !ggml_are_same_shape(weight, norm->src[0]))) {
            int out_nodes[] = { node_idx + (int) ops.size() - 1 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        //rms norm only supports F32
        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        if (add && (add->src[0]->type != GGML_TYPE_F32 ||
            add->src[1]->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32) ) {
            return false;
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        GGML_ASSERT(scale->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(scale->type == GGML_TYPE_F32);

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// sm_120 and GB10: the fused kernel reproduces the unfused RMS_NORM*w and SILU*MUL bit for bit
static bool ggml_cuda_rms_silu_projection_enabled(const int cc) {
    return cc == GGML_CUDA_CC_BLACKWELL || cc == GGML_CUDA_CC_DGX_SPARK;
}

static bool ggml_cuda_has_rms_silu_projection(const ggml_cgraph * graph, int i) {
    if (i + 5 >= graph->n_nodes) {
        return false;
    }
    const ggml_tensor * norm = graph->nodes[i];
    const ggml_tensor * weighted = graph->nodes[i + 1];
    const ggml_tensor * projection = graph->nodes[i + 2];
    const ggml_tensor * gate = graph->nodes[i + 3];
    const ggml_tensor * silu = graph->nodes[i + 4];
    const ggml_tensor * out = graph->nodes[i + 5];
    if (norm->op != GGML_OP_RMS_NORM || weighted->op != GGML_OP_MUL || projection->op != GGML_OP_MUL_MAT ||
            gate->op != GGML_OP_RESHAPE || silu->op != GGML_OP_UNARY || out->op != GGML_OP_MUL) {
        return false;
    }
    const ggml_tensor * weight = weighted->src[0] == norm ? weighted->src[1] :
                                weighted->src[1] == norm ? weighted->src[0] : nullptr;
    const float eps = ggml_get_op_params_f32(norm, 0);
    return norm->src[0] && weight && weight->type == GGML_TYPE_F32 && ggml_is_contiguous(weight) &&
        ggml_nelements(weight) == 128 && weight->ne[0] == 128 && norm->ne[0] == 128 &&
        ggml_nelements(norm)/128 >= 128 && ggml_nelements(norm)/128 <= INT_MAX && std::isfinite(eps) && eps >= 0 &&
        gate->src[0] == projection && silu->src[0] == gate && ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU &&
        ((out->src[0] == weighted && out->src[1] == silu) || (out->src[1] == weighted && out->src[0] == silu)) &&
        ggml_are_same_shape(norm, weighted) && ggml_are_same_shape(norm, out) && ggml_are_same_shape(norm, gate) &&
        projection->src[0] && projection->src[1] &&
        (projection->src[0]->type == GGML_TYPE_Q8_0 || projection->src[0]->type == GGML_TYPE_Q4_K ||
         projection->src[0]->type == GGML_TYPE_Q6_K) &&
        projection->src[0] != norm && projection->src[0] != weighted &&
        projection->src[1] != norm && projection->src[1] != weighted &&
        ggml_can_fuse_subgraph(graph, i,
            {GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_MUL},
            {i + 2, i + 3, i + 5});
}

// try and fuse nodes and return the number of nodes to skip
// ADD(x, bias) -> SOFTPLUS -> MUL(w) where bias and w are dim-0 vectors (the gated-delta-net decay gate)
static bool ggml_cuda_can_fuse_add_softplus_mul(const ggml_cgraph * cgraph, int i) {
    if (!ggml_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL })) {
        return false;
    }
    const ggml_tensor * add      = cgraph->nodes[i];
    const ggml_tensor * softplus = cgraph->nodes[i + 1];
    const ggml_tensor * mul      = cgraph->nodes[i + 2];
    if (ggml_get_unary_op(softplus) != GGML_UNARY_OP_SOFTPLUS || softplus->src[0] != add ||
        (mul->src[0] != softplus && mul->src[1] != softplus) || mul->src[0] == mul->src[1]) {
        return false;
    }
    const ggml_tensor * x    = add->src[0];
    const ggml_tensor * bias = add->src[1];
    const ggml_tensor * w    = mul->src[0] == softplus ? mul->src[1] : mul->src[0];
    for (const ggml_tensor * t : { add, softplus, mul, x, bias, w }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->data == nullptr) {
            return false;
        }
    }
    const int64_t ne0 = add->ne[0];
    if (!ggml_are_same_shape(add, x) || !ggml_are_same_shape(add, softplus) || !ggml_are_same_shape(add, mul) ||
        bias->ne[0] != ne0 || ggml_nelements(bias) != ne0 || w->ne[0] != ne0 || ggml_nelements(w) != ne0 ||
        ggml_nelements(mul) > INT_MAX) {
        return false;
    }
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * as = (const char *) a->data;
        const char * bs = (const char *) b->data;
        return as < bs + ggml_nbytes(b) && bs < as + ggml_nbytes(a);
    };
    return (mul->data == x->data || !overlaps(mul, x)) && !overlaps(mul, bias) && !overlaps(mul, w);
}

// ADD whose result feeds RMS_NORM -> MUL(weight) as well as later nodes (a residual stream): one launch
// computes the sum, stores it for the later consumers and produces the normalized product
static bool ggml_cuda_can_fuse_add_rms_norm(const ggml_cgraph * cgraph, int i) {
    if (i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * add  = cgraph->nodes[i];
    const ggml_tensor * norm = cgraph->nodes[i + 1];
    const ggml_tensor * mul  = cgraph->nodes[i + 2];
    if (add->op != GGML_OP_ADD || norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || norm->src[0] != add ||
        (mul->src[0] != norm && mul->src[1] != norm)) {
        return false;
    }
    if (!ggml_cuda_can_fuse(cgraph, i + 1, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        return false;
    }
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    const ggml_tensor * w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    for (const ggml_tensor * t : { add, a, b, mul, w }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->data == nullptr) {
            return false;
        }
    }
    if (!ggml_are_same_shape(add, a) || !ggml_are_same_shape(add, b) || !ggml_are_same_shape(add, mul) ||
        add->ne[2] != 1 || add->ne[3] != 1 || w->ne[0] != add->ne[0] || w->ne[2] != 1 || w->ne[3] != 1 ||
        add->ne[1] % w->ne[1] != 0 || add->ne[0] > INT_MAX || add->ne[1] > INT_MAX) {
        return false;
    }
    // each block reads its row of a and b before the reduction barrier and writes that row afterwards, so the
    // outputs may alias an input exactly (the allocator's in-place reuse) but not partially
    const auto unsafe = [](const ggml_tensor * x, const ggml_tensor * y) {
        const char * xs = (const char *) x->data;
        const char * ys = (const char *) y->data;
        return xs != ys && xs < ys + ggml_nbytes(y) && ys < xs + ggml_nbytes(x);
    };
    const auto overlaps = [](const ggml_tensor * x, const ggml_tensor * y) {
        const char * xs = (const char *) x->data;
        const char * ys = (const char *) y->data;
        return xs < ys + ggml_nbytes(y) && ys < xs + ggml_nbytes(x);
    };
    return !unsafe(mul, a) && !unsafe(mul, b) && !unsafe(add, a) && !unsafe(add, b) && !overlaps(mul, add) &&
           !overlaps(mul, w) && !overlaps(add, w);
}

// try_fuse result: node i fully handled (by a launch or by elision) and no further nodes consumed
static constexpr int GGML_CUDA_FUSE_NODE_ELIDED = -1;

// Fused gate/up readers (MMVQ, MMQ) read both weights through one layout, and MUL_MAT_ID
// never reads the Q8_0 SoA layout: fuse only when the two weights end up in the same layout.
static bool ggml_cuda_soa_fusable(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * gate,
        const ggml_tensor * ids) {
    if (ids != nullptr) {
        return !ggml_cuda_soa_base_marked(src0) && !ggml_cuda_soa_base_marked(gate);
    }
    return ggml_cuda_soa_ensure_same(ctx, src0, gate);
}

// Devices that take the MUL_MAT pair and swiglu -> ffn_down fusion arms. sm_120 takes them all; GB10 takes
// only their Q8_0 SoA GEMM arms (the MMQ pair and MMQ swiglu fusions stay sm_120-only).
static bool ggml_cuda_soa_fusion_cc(int cc) {
    return cc == GGML_CUDA_CC_BLACKWELL || (cc == GGML_CUDA_CC_DGX_SPARK && ggml_cuda_q8_0_soa_enabled());
}

// GLU(swiglu) at node i followed by its ffn_down MUL_MAT at i + 1 that the swiglu arms of
// ggml_cuda_try_fuse (SoA GEMM or MMQ swiglu fusion) can serve.
static bool ggml_cuda_swiglu_down_fusable(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (!(node->op == GGML_OP_GLU && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU &&
            node->type == GGML_TYPE_F32 && node->src[1] && ggml_is_contiguous(node) &&
            node->ne[0] % 4 == 0 && node->ne[1] >= 128 && node->ne[2] == 1 && node->ne[3] == 1 &&
            ggml_cuda_soa_fusion_cc(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
            ggml_can_fuse_subgraph(cgraph, i, {GGML_OP_GLU, GGML_OP_MUL_MAT}, {i + 1}))) {
        return false;
    }
    const ggml_tensor * mm = cgraph->nodes[i + 1];
    const ggml_tensor * weight = mm->src[0];
    const ggml_tensor * gate = node->src[0];
    const ggml_tensor * up = node->src[1];
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const int out_nodes[] = {i + 1};
    auto on_device = [&](const ggml_tensor * tensor) {
        if (!tensor->buffer) {
            return false;
        }
        const auto buft = ggml_backend_buffer_get_type(tensor->buffer);
        return ggml_backend_buft_is_cuda(buft) &&
            ((const ggml_backend_cuda_buffer_type_context *) buft->context)->device == cuda_ctx->device;
    };
    return mm->src[1] == node && !mm->src[2] && mm->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(mm) && weight->type == GGML_TYPE_Q8_0 && !weight->view_src &&
        ggml_is_contiguous(weight) && weight->ne[2] == 1 && weight->ne[3] == 1 &&
        gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(gate) && ggml_is_contiguous(up) &&
        ggml_are_same_shape(gate, node) && ggml_are_same_shape(up, node) &&
        (uintptr_t) gate->data % 16 == 0 && (uintptr_t) up->data % 16 == 0 &&
        on_device(weight) && on_device(gate) && on_device(up) && on_device(mm) &&
        ggml_get_op_params_i32(mm, 1) != GGML_HINT_SRC0_IS_HADAMARD &&
        !ggml_cuda_should_use_mmvq(weight->type, cc, node->ne[1]) &&
        ggml_cuda_should_use_mmq(weight->type, cc, node->ne[1], 0) &&
        ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out_nodes, 1);
}

// GLU(swiglu) -> MUL_MAT with an int8-Q4_K (q4k_down) or kqf16 ffn_down that the int8 Q4_K FFN / swiglu arms can
// feed: same node, layout and memory-range rules as ggml_cuda_swiglu_down_fusable, without the Q8_0 / MMQ routing.
static bool ggml_cuda_q4k_swiglu_down_fusable(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i,
                                              bool & q4k_down) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (!ggml_cuda_q4k_gemm_enabled() || i + 1 >= cgraph->n_nodes ||
            !(node->op == GGML_OP_GLU && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU && node->type == GGML_TYPE_F32 &&
              node->src[1] && ggml_is_contiguous(node) && node->ne[0] % 4 == 0 && node->ne[2] == 1 && node->ne[3] == 1 &&
              ggml_can_fuse_subgraph(cgraph, i, {GGML_OP_GLU, GGML_OP_MUL_MAT}, {i + 1}))) {
        return false;
    }
    const ggml_tensor * mm = cgraph->nodes[i + 1];
    const ggml_tensor * weight = mm->src[0];
    const ggml_tensor * gate = node->src[0];
    const ggml_tensor * up = node->src[1];
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const int out_nodes[] = {i + 1};
    if (!(mm->src[1] == node && !mm->src[2] && mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm) &&
          gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && ggml_is_contiguous(gate) && ggml_is_contiguous(up) &&
          ggml_are_same_shape(gate, node) && ggml_are_same_shape(up, node) &&
          ggml_get_op_params_i32(mm, 1) == GGML_HINT_NONE &&
          ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out_nodes, 1))) {
        return false;
    }
    q4k_down = ggml_cuda_q4k_gemm_shape_ok(weight, node->ne[1]) && weight->ne[1] >= 2048;
    return q4k_down || (weight->type == GGML_TYPE_Q6_K && ggml_cuda_kqf16_takes(weight, node, mm, cc));
}

static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {

    static bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (disable_fusion) {
        return 0;
    }

    ggml_tensor * node = cgraph->nodes[i];

    if (ggml_cuda_has_rms_silu_projection(cgraph, i) &&
            ggml_cuda_rms_silu_projection_enabled(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
            cuda_ctx->stream_context().concurrent_events.empty() && cuda_ctx->curr_stream_no == 0) {
        ggml_tensor * weighted = cgraph->nodes[i + 1];
        ggml_tensor * projection = cgraph->nodes[i + 2];
        ggml_tensor * gate = cgraph->nodes[i + 3];
        ggml_tensor * silu = cgraph->nodes[i + 4];
        ggml_tensor * out = cgraph->nodes[i + 5];
        const ggml_tensor * weight = weighted->src[0] == node ? weighted->src[1] :
                                    weighted->src[1] == node ? weighted->src[0] : nullptr;
        auto dense_f32 = [&](const ggml_tensor * t) {
            if (!t || !t->buffer || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
                return false;
            }
            const auto buft = ggml_backend_buffer_get_type(t->buffer);
            return ggml_backend_buft_is_cuda(buft) &&
                ((const ggml_backend_cuda_buffer_type_context *) buft->context)->device == cuda_ctx->device;
        };
        auto disjoint = [](const ggml_tensor * a, const ggml_tensor * b) {
            const uintptr_t x = reinterpret_cast<uintptr_t>(a->data);
            const uintptr_t y = reinterpret_cast<uintptr_t>(b->data);
            return x < y ? ggml_nbytes(a) <= y - x : ggml_nbytes(b) <= x - y;
        };
        if (dense_f32(node) && dense_f32(node->src[0]) && dense_f32(weighted) && dense_f32(weight) &&
                dense_f32(projection) && dense_f32(gate) && dense_f32(silu) && dense_f32(out) &&
                dense_f32(projection->src[1]) &&
                disjoint(projection, node->src[0]) && disjoint(projection, weight) &&
                disjoint(out, node->src[0]) && disjoint(out, weight) && disjoint(out, gate)) {
            // The projection runs first, so its output must not reuse inputs whose normalization is deferred.
            const bool ok = ggml_cuda_compute_forward(*cuda_ctx, projection);
            GGML_ASSERT(ok);
            cuda_ctx->pf_fusion_counters[GGML_CUDA_PF_RMS_SILU_PROJECTION]++;
            ggml_cuda_norm_emit emit;
            if ((emit.f16 = ggml_cuda_shared_f16_emit_target(*cuda_ctx, out)) != nullptr) {
                emit.kind = NORM_EMIT_F16;
            } else if (ggml_cuda_soa_x_emit_target(*cuda_ctx, out, 0, &emit.xq, &emit.xd, &emit.xs, &emit.mp, &emit.k)) {
                emit.kind = NORM_EMIT_SOA_Q8;
            }
            ggml_cuda_op_rms_norm_silu_gate(*cuda_ctx, node, weight, gate, out, emit);
            return 5;
        }
    }

    if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_RMS_NORM && cgraph->nodes[i + 2]->op == GGML_OP_MUL &&
            ggml_cuda_info().devices[cuda_ctx->device].cc == GGML_CUDA_CC_BLACKWELL) {
        ggml_tensor * norm = cgraph->nodes[i + 1];
        ggml_tensor * out = cgraph->nodes[i + 2];
        const ggml_tensor * weight = out->src[0] == norm ? out->src[1] :
                                    out->src[1] == norm ? out->src[0] : nullptr;
        auto eligible = [&](const ggml_tensor * t) {
            if (!t || !t->buffer || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
                    t->ne[2] != 1 || t->ne[3] != 1) {
                return false;
            }
            const auto buft = ggml_backend_buffer_get_type(t->buffer);
            return ggml_backend_buft_is_cuda(buft) &&
                ((const ggml_backend_cuda_buffer_type_context *) buft->context)->device == cuda_ctx->device;
        };
        auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
            const uintptr_t x = (uintptr_t) a->data;
            const uintptr_t y = (uintptr_t) b->data;
            return x < y + ggml_nbytes(b) && y < x + ggml_nbytes(a);
        };
        auto safe_input_alias = [&](const ggml_tensor * dst, const ggml_tensor * src) {
            return !overlaps(dst, src) || dst->data == src->data;
        };
        if (norm->src[0] == node && eligible(node) && eligible(norm) && eligible(out) && eligible(weight) &&
                eligible(node->src[0]) && eligible(node->src[1]) && node->ne[1] >= 128 &&
                node->ne[0] <= INT_MAX && node->ne[1] <= INT_MAX &&
                ggml_are_same_shape(node, node->src[0]) && ggml_are_same_shape(node, node->src[1]) &&
                ggml_are_same_shape(node, out) && weight->ne[0] == node->ne[0] && weight->ne[1] == 1 &&
                !overlaps(node, out) && !overlaps(node, weight) && !overlaps(out, weight) &&
                safe_input_alias(node, node->src[0]) && safe_input_alias(node, node->src[1]) &&
                safe_input_alias(out, node->src[0]) && safe_input_alias(out, node->src[1]) &&
                ggml_can_fuse_subgraph(cgraph, i, {GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL}, {i, i + 2})) {
            ggml_cuda_op_add_rms_norm_mul(*cuda_ctx, node, norm, out, weight);
            return 2;
        }
    }

    // int8 Q4_K FFN arm (GB10 and sm_120 default, GGML_CUDA_Q4K_SOA=0 disables it): gate/up Q4_K MUL_MAT pair -> GLU(swiglu) -> ffn_down. One dual-tile
    // int8 GEMM computes gate and up for the same columns and emits ffn_down's input: the int8 X image for a Q4_K
    // ffn_down (int8 Q4_K GEMM) or f16 rows for a Q6_K ffn_down (kqf16). gate, up and the GLU output are never
    // materialized, so ggml_can_fuse_subgraph must show no reader outside these four nodes. gate/up have no 2048-row
    // floor: the dual tile is as fast as or faster than master's route at 1024 and 1536 rows (perf q4k_ffn n_ff=1024/1536).
    if (node->op == GGML_OP_MUL_MAT && i + 3 < cgraph->n_nodes && ggml_cuda_q4k_gemm_enabled() &&
            cgraph->nodes[i + 2]->op == GGML_OP_GLU && cgraph->nodes[i + 3]->op == GGML_OP_MUL_MAT) {
        const ggml_tensor * glu  = cgraph->nodes[i + 2];
        const ggml_tensor * gate = glu->src[0];
        const ggml_tensor * up   = glu->src[1];
        ggml_tensor * down = cgraph->nodes[i + 3];
        const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                        (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
        bool q4k_down = false;
        if (ok && gate->op == GGML_OP_MUL_MAT && up->op == GGML_OP_MUL_MAT && !gate->src[2] && !up->src[2] &&
                gate->src[1] == up->src[1] && down->src[1] == glu &&
                ggml_get_op_params_i32(gate, 1) == GGML_HINT_NONE && ggml_get_op_params_i32(up, 1) == GGML_HINT_NONE &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT }, { i + 3 })) {
            const ggml_tensor * input = up->src[1];
            const bool input_ok = input->type == GGML_TYPE_F32 && ggml_is_contiguous(input) &&
                input->ne[2] == 1 && input->ne[3] == 1 && input->ne[0] % 32 == 0 &&
                gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32;
            if (input_ok && ggml_cuda_q4k_gemm_shape_ok(gate->src[0], input->ne[1]) &&
                    ggml_cuda_q4k_gemm_shape_ok(up->src[0], input->ne[1]) &&
                    ggml_cuda_q4k_gemm_ffn_ok(gate->src[0], up->src[0], input->ne[1]) &&
                    ggml_cuda_q4k_swiglu_down_fusable(cuda_ctx, cgraph, i + 2, q4k_down)) {
                ggml_cuda_mul_mat_q4k_gemm_ffn(*cuda_ctx, gate->src[0], up->src[0], input, down->src[0], down);
                return 3;
            }
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // int8 Q4_K GLU arm: Q4_K gate/up MUL_MAT pair -> GLU(swiglu) whose consumer the FFN arm above cannot feed (e.g. a
    // Q6_K ffn_down below kqf16's minimum batch, ggml_cuda_kqf16_min_ne11, which stays on MMQ). The dual tile writes the f32 GLU output itself;
    // gate and up are never materialized.
    if (node->op == GGML_OP_MUL_MAT && i + 2 < cgraph->n_nodes && ggml_cuda_q4k_gemm_enabled() &&
            cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
        ggml_tensor * glu  = cgraph->nodes[i + 2];
        const ggml_tensor * gate = glu->src[0];
        const ggml_tensor * up   = glu->src[1];
        const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                        (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
        int glu_out[] = { i + 2 };
        if (ok && gate && up && gate->op == GGML_OP_MUL_MAT && up->op == GGML_OP_MUL_MAT && !gate->src[2] && !up->src[2] &&
                gate->src[1] == up->src[1] && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU && glu->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(glu) && glu->ne[2] == 1 && glu->ne[3] == 1 &&
                gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(gate, glu) && ggml_are_same_shape(up, glu) &&
                ggml_get_op_params_i32(gate, 1) == GGML_HINT_NONE && ggml_get_op_params_i32(up, 1) == GGML_HINT_NONE &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, { i + 2 }) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, glu_out, 1)) {
            const ggml_tensor * input = up->src[1];
            if (input->type == GGML_TYPE_F32 && ggml_is_contiguous(input) && input->ne[2] == 1 && input->ne[3] == 1 &&
                    input->ne[0] % 32 == 0 && ggml_cuda_q4k_gemm_shape_ok(gate->src[0], input->ne[1]) &&
                    ggml_cuda_q4k_gemm_shape_ok(up->src[0], input->ne[1]) &&
                    ggml_cuda_q4k_gemm_ffn_ok(gate->src[0], up->src[0], input->ne[1])) {
                ggml_cuda_mul_mat_q4k_gemm_glu(*cuda_ctx, gate->src[0], up->src[0], input, glu);
                return 2;
            }
        }
    }

    // Q8_0 SoA FFN arm (sm_120 and GB10 prefill): gate/up MUL_MAT pair -> GLU(swiglu) -> ffn_down, where
    // the pair is SoA-eligible and the SoA swiglu arm would serve ffn_down. One dual-tile GEMM
    // computes gate and up for the same columns and emits ffn_down's X image, then ffn_down
    // runs on it; gate, up and the GLU output are never materialized, so they must have no
    // reader outside these four nodes. Bitwise to the pair + swiglu arms it replaces
    // (ggml_cuda_soa_gemm_ffn_ok: those GEMMs run unsplit). Checked ahead of the fused MMQ
    // path because the MMQ efficiency gate does not decide this route (the SoA pair arms
    // below serve the shape either way).
    if (node->op == GGML_OP_MUL_MAT && i + 3 < cgraph->n_nodes &&
            cgraph->nodes[i + 2]->op == GGML_OP_GLU && cgraph->nodes[i + 3]->op == GGML_OP_MUL_MAT) {
        const ggml_tensor * glu  = cgraph->nodes[i + 2];
        const ggml_tensor * gate = glu->src[0];
        const ggml_tensor * up   = glu->src[1];
        ggml_tensor * down = cgraph->nodes[i + 3];
        const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                        (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
        if (ok && gate->op == GGML_OP_MUL_MAT && up->op == GGML_OP_MUL_MAT && !gate->src[2] && !up->src[2] &&
                gate->src[1] == up->src[1] && down->src[1] == glu &&
                ggml_get_op_params_i32(gate, 1) == GGML_HINT_NONE && ggml_get_op_params_i32(up, 1) == GGML_HINT_NONE &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT }, { i + 3 })) {
            const ggml_tensor * input = up->src[1];
            const bool input_ok = input->type == GGML_TYPE_F32 && ggml_is_contiguous(input) &&
                input->ne[2] == 1 && input->ne[3] == 1 && input->ne[0] % 32 == 0 &&
                gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32;
            if (input_ok && ggml_cuda_soa_gemm_shape_ok(gate->src[0], input->ne[1]) &&
                    ggml_cuda_soa_gemm_shape_ok(up->src[0], input->ne[1]) &&
                    ggml_cuda_soa_gemm_ffn_ok(gate->src[0], up->src[0], input->ne[1]) &&
                    ggml_cuda_swiglu_down_fusable(cuda_ctx, cgraph, i + 2) &&
                    ggml_cuda_soa_gemm_shape_ok(down->src[0], glu->ne[1]) &&
                    ggml_cuda_soa_ensure_same(*cuda_ctx, gate->src[0], up->src[0]) &&
                    ggml_cuda_tensor_is_soa(up->src[0]) &&
                    ggml_cuda_soa_ensure(*cuda_ctx, down->src[0])) {
                ggml_cuda_mul_mat_soa_gemm_ffn(*cuda_ctx, gate->src[0], up->src[0], input, down->src[0], down);
                return 3;
            }
        }
    }

    // Fused Q4_K gate/up + swiglu on GB10: gate/up MUL_MAT pair -> GLU(swiglu) -> ffn_down, all three on the fused
    // Q4_K/Q6_K f16 GEMM. One GEMM decodes gate and up rows into the same tile and writes ffn_down's f16 input
    // (f16(silu(gate) * up), the value the swiglu -> f16 arm below writes), then ffn_down runs on it; gate, up and the
    // GLU output are never materialized, so they must have no reader outside these four nodes. Bitwise to the unfused
    // nodes: same per-output MMA sequence (ggml_cuda_kqf16_glu_supported refuses stream-K shapes), same epilogue math.
    // ffn_down must not end the graph: ggml_backend_sched with an eval callback (llama-imatrix) computes graph views
    // that end at the node the callback reads, together with that node's sources, which this fusion never writes.
    if (node->op == GGML_OP_MUL_MAT && i + 4 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT && cgraph->nodes[i + 2]->op == GGML_OP_GLU &&
            cgraph->nodes[i + 3]->op == GGML_OP_MUL_MAT &&
            ggml_cuda_info().devices[cuda_ctx->device].cc == GGML_CUDA_CC_DGX_SPARK) {
        ggml_tensor * glu  = cgraph->nodes[i + 2];
        ggml_tensor * gate = glu->src[0];
        ggml_tensor * up   = glu->src[1];
        ggml_tensor * down = cgraph->nodes[i + 3];
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const bool pair = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                          (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
        auto on_device = [&](const ggml_tensor * tensor) {
            if (!tensor->buffer) {
                return false;
            }
            const auto buft = ggml_backend_buffer_get_type(tensor->buffer);
            return ggml_backend_buft_is_cuda(buft) &&
                ((const ggml_backend_cuda_buffer_type_context *) buft->context)->device == cuda_ctx->device;
        };
        // mirrors ggml_cuda_mul_mat's routing to ggml_cuda_mul_mat_cublas -> the fused Q4_K/Q6_K GEMM
        auto takes_kqf16 = [&](const ggml_tensor * mm, const ggml_tensor * src1) {
            const ggml_tensor * w = mm->src[0];
            const int64_t ne11 = src1->ne[1];
            return !mm->src[2] && mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm) &&
                ggml_get_op_params_i32(mm, 1) == GGML_HINT_NONE && on_device(w) && on_device(mm) &&
                !ggml_cuda_should_use_mmvq(w->type, cc, ne11) &&
                !ggml_cuda_should_use_mmq(w->type, cc, ne11, /*n_experts =*/ 0, ggml_cuda_kqf16_takes(w, src1, mm, cc)) &&
                ggml_cuda_kqf16_takes(w, src1, mm, cc);
        };
        if (pair && glu->src[1] != nullptr && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                ggml_get_op_params_i32(glu, 1) == 0 && glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu) &&
                ggml_are_same_shape(glu, gate) && gate->op == GGML_OP_MUL_MAT && up->op == GGML_OP_MUL_MAT &&
                gate->src[1] == up->src[1] && down->src[1] == glu &&
                getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE") == nullptr &&
                ggml_cuda_kqf16_glu_supported(gate->src[0], up->src[0], gate->src[1]->ne[1], cc) &&
                takes_kqf16(gate, gate->src[1]) && takes_kqf16(up, up->src[1]) && takes_kqf16(down, glu) &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT }, { i + 3 })) {
            const ggml_tensor * x = gate->src[1];
            cuda_ctx->pf_fusion_counters[GGML_CUDA_PF_KQF16_GLU]++;
            ggml_cuda_pool_alloc<half> x_f16(cuda_ctx->pool());
            const half * x16 = ggml_cuda_shared_f16_src1(*cuda_ctx, x);
            if (x16 == nullptr) {
                x_f16.alloc(ggml_nelements(x));
                const to_fp16_cuda_t convert_func = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
                convert_func(x->data, x_f16.get(), ggml_nelements(x), cuda_ctx->stream());
                x16 = x_f16.get();
            }
            ggml_cuda_pool_alloc<half> h(cuda_ctx->pool(), ggml_nelements(glu));
            ggml_cuda_kqf16_glu(*cuda_ctx, gate->src[0], up->src[0], x16, x->ne[0], h.get(), glu->ne[0], x->ne[1]);
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(*cuda_ctx, down->src[0], glu, down, h.get());
            return 3;
        }
    }

    // Upstream fused gate/up + GLU MMQ kernel (#29948): one launch for both matmuls with the
    // GLU applied in the write-back. Checked before the Q8_0 pair fusion below: it covers more
    // types and also removes the GLU kernel. Stays behind ggml_cuda_should_use_mmq so Q4_K at
    // ub>=2048 on sm_120 keeps the f16 cuBLAS route (cf95e3eb4/3aa691571/703be1917).
    if (node->op == GGML_OP_MUL_MAT && i + 2 < cgraph->n_nodes &&
            cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
        ggml_tensor * glu  = cgraph->nodes[i + 2];
        ggml_tensor * gate = glu->src[0];
        ggml_tensor * up   = glu->src[1];
        const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                        (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
        // same subgraph and memory-range guards as ggml_cuda_can_fuse, without its gate-first node order
        int glu_out[] = { i + 2 };
        if (ok && ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, { i + 2 }) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, glu_out, 1) &&
                ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
            // Routing precedence (SoA line): Q8_0 weights that pass the SoA GEMM
            // gate run the SoA pair + GLU arms instead of the fused MMQ kernel, so the
            // SoA line owns every qualifying Q8_0 prefill shape; the fused MMQ path (and
            // everything else) is untouched when the SoA gate does not apply.
            // same input-overlap guard as the MUL_MAT+MUL_MAT pair fusion below:
            // the pair arm writes both MUL_MAT outputs, not just the GLU output
            auto overlaps_input = [&](const ggml_tensor * output) {
                const uintptr_t src_begin = (uintptr_t) up->src[1]->data;
                const uintptr_t dst_begin = (uintptr_t) output->data;
                return src_begin < dst_begin + ggml_nbytes(output) && dst_begin < src_begin + ggml_nbytes(up->src[1]);
            };
            // SoA pair arm constraints from the MUL_MAT+MUL_MAT fusion below: plain 2-D
            // contiguous f32 input (the fixture-B X quantizer reads it row-major).
            const ggml_tensor * soa_input = up->src[1];
            const bool soa_input_ok = soa_input->type == GGML_TYPE_F32 && ggml_is_contiguous(soa_input) &&
                soa_input->ne[2] == 1 && soa_input->ne[3] == 1 && soa_input->ne[0] % 32 == 0;
            if (soa_input_ok && ggml_cuda_soa_gemm_shape_ok(gate->src[0], up->src[1]->ne[1]) &&
                    ggml_cuda_soa_gemm_shape_ok(up->src[0], up->src[1]->ne[1]) &&
                    !overlaps_input(up) && !overlaps_input(gate) &&
                    ggml_cuda_soa_ensure_same(*cuda_ctx, gate->src[0], up->src[0]) &&
                    ggml_cuda_tensor_is_soa(up->src[0])) {
                // The SoA pair arm consumes the two MUL_MAT nodes; the GLU node at
                // i + 2 still runs through the normal op path on the pair outputs.
                ggml_cuda_mul_mat_soa_gemm_pair(*cuda_ctx, up->src[0], gate->src[0], up->src[1], up, gate);
                return 1;
            }
            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];
            // the fused kernel reads both weights through one layout
            if (ggml_cuda_soa_ensure_same(*cuda_ctx, src0, gate->src[0])) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                return 2;
            }
        }
    }

    if (node->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT &&
            ggml_cuda_soa_fusion_cc(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_tensor * second = cgraph->nodes[i + 1];
        const ggml_tensor * input = node->src[1];
        auto on_device = [&](const ggml_tensor * tensor) {
            if (!tensor->buffer) {
                return false;
            }
            const auto buft = ggml_backend_buffer_get_type(tensor->buffer);
            return ggml_backend_buft_is_cuda(buft) &&
                ((const ggml_backend_cuda_buffer_type_context *) buft->context)->device == cuda_ctx->device;
        };
        auto eligible = [&](const ggml_tensor * mm) {
            const ggml_tensor * weight = mm->src[0];
            const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
            return mm->type == GGML_TYPE_F32 && !mm->src[2] && ggml_is_contiguous(mm) &&
                weight->type == GGML_TYPE_Q8_0 && !weight->view_src && ggml_is_contiguous(weight) &&
                weight->ne[2] == 1 && weight->ne[3] == 1 && on_device(weight) && on_device(mm) &&
                ggml_get_op_params_i32(mm, 1) != GGML_HINT_SRC0_IS_HADAMARD &&
                !ggml_cuda_should_use_mmvq(weight->type, cc, input->ne[1]) &&
                ggml_cuda_should_use_mmq(weight->type, cc, input->ne[1], 0);
        };
        auto overlaps_input = [&](const ggml_tensor * output) {
            const uintptr_t src_begin = (uintptr_t) input->data;
            const uintptr_t dst_begin = (uintptr_t) output->data;
            return src_begin < dst_begin + ggml_nbytes(output) && dst_begin < src_begin + ggml_nbytes(input);
        };
        const int out_nodes[] = {i, i + 1};
        if (input == second->src[1] && input->type == GGML_TYPE_F32 && input->ne[1] >= 128 &&
                input->ne[2] == 1 && input->ne[3] == 1 && ggml_is_contiguous(input) && on_device(input) &&
                eligible(node) && eligible(second) && !overlaps_input(node) && !overlaps_input(second) &&
                ggml_can_fuse_subgraph(cgraph, i, {GGML_OP_MUL_MAT, GGML_OP_MUL_MAT}, {i, i + 1}) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out_nodes, 2)) {
            // SoA-GEMM pair arm (sm_120 and GB10 prefill): both weights shape-eligible for the
            // fixture-B GEMM -> repack now (lazy repack has not run yet on the fusion
            // path) and serve the pair from the SoA GEMM, X quantized once for the shared
            // input. Otherwise the MMQ pair fusion keeps the pair (runnable twin).
            if (ggml_cuda_soa_gemm_shape_ok(node->src[0], input->ne[1]) &&
                    ggml_cuda_soa_gemm_shape_ok(second->src[0], input->ne[1]) &&
                    ggml_cuda_soa_ensure_same(*cuda_ctx, node->src[0], second->src[0]) &&
                    ggml_cuda_tensor_is_soa(node->src[0])) {
                ggml_cuda_mul_mat_soa_gemm_pair(*cuda_ctx, node->src[0], second->src[0], input, node, second);
                return 1;
            }
            if (ggml_cuda_info().devices[cuda_ctx->device].cc == GGML_CUDA_CC_BLACKWELL) {
                ggml_cuda_mul_mat_q_pair(*cuda_ctx, node, second);
                return 1;
            }
        }
    }

    {
        bool q4k_down = false;
        if (ggml_cuda_q4k_swiglu_down_fusable(cuda_ctx, cgraph, i, q4k_down) && q4k_down) {
            ggml_cuda_mul_mat_q4k_gemm_swiglu(*cuda_ctx, cgraph->nodes[i + 1]->src[0], node, cgraph->nodes[i + 1]);
            return 1;
        }
    }

    if (ggml_cuda_swiglu_down_fusable(cuda_ctx, cgraph, i)) {
        ggml_tensor * mm = cgraph->nodes[i + 1];
        const ggml_tensor * weight = mm->src[0];
        // SoA-GEMM swiglu arm (sm_120 and GB10 prefill): ffn_down shape-eligible for the
        // fixture-B GEMM -> repack now and serve GLU(swiglu) -> down from the SoA GEMM,
        // silu(gate)*up folded into the X quantizer with the fused MMQ path's math.
        // Otherwise the MMQ swiglu fusion keeps the pair (runnable twin).
        if (ggml_cuda_soa_gemm_shape_ok(weight, node->ne[1]) &&
                ggml_cuda_soa_ensure(*cuda_ctx, weight)) {
            ggml_cuda_mul_mat_soa_gemm_swiglu(*cuda_ctx, weight, node, mm);
            return 1;
        }
        if (ggml_cuda_info().devices[cuda_ctx->device].cc == GGML_CUDA_CC_BLACKWELL) {
            ggml_cuda_mul_mat_q_swiglu(*cuda_ctx, weight, node, mm);
            return 1;
        }
    }

    // swiglu -> f16 cuBLAS ffn_down on sm_120 and GB10: write the GLU output in f16 straight into the
    // cuBLAS src1 buffer instead of f32 + a separate f32->f16 conversion. Mirrors the
    // ggml_cuda_mul_mat / ggml_cuda_mul_mat_cublas routing so it only fires where master
    // would run ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16> on a contiguous src1. The MUL_MAT must not end the
    // graph: an eval callback (llama-imatrix) reads the f32 GLU output after a graph view that ends there.
    if (node->op == GGML_OP_GLU && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU && i + 2 < cgraph->n_nodes &&
            node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) &&
            node->ne[2] == 1 && node->ne[3] == 1 &&
            (ggml_cuda_info().devices[cuda_ctx->device].cc == GGML_CUDA_CC_BLACKWELL ||
             ggml_cuda_info().devices[cuda_ctx->device].cc == GGML_CUDA_CC_DGX_SPARK) &&
            getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE") == nullptr &&
            ggml_can_fuse_subgraph(cgraph, i, {GGML_OP_GLU, GGML_OP_MUL_MAT}, {i + 1})) {
        ggml_tensor * mm = cgraph->nodes[i + 1];
        const ggml_tensor * weight = mm->src[0];
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const int warp_size = ggml_cuda_info().devices[cuda_ctx->device].warp_size;
        const int64_t ne11 = node->ne[1];
        const int out_nodes[] = {i + 1};
        auto on_device = [&](const ggml_tensor * tensor) {
            if (!tensor->buffer) {
                return false;
            }
            const auto buft = ggml_backend_buffer_get_type(tensor->buffer);
            return ggml_backend_buft_is_cuda(buft) &&
                ((const ggml_backend_cuda_buffer_type_context *) buft->context)->device == cuda_ctx->device;
        };
        if (mm->src[1] == node && !mm->src[2] && mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm) &&
                (weight->type == GGML_TYPE_Q4_K || weight->type == GGML_TYPE_Q5_K || weight->type == GGML_TYPE_Q6_K) &&
                !weight->view_src && ne11 >= 2048 && weight->ne[2] == 1 && weight->ne[3] == 1 &&
                fast_fp16_hardware_available(cc) && mm->op_params[0] != GGML_PREC_F32 &&
                ggml_get_op_params_i32(mm, 1) != GGML_HINT_SRC0_IS_HADAMARD &&
                on_device(weight) && on_device(mm) &&
                !ggml_cuda_should_use_mmvf(weight->type, cc, weight->ne, weight->nb, ne11) &&
                !ggml_cuda_should_use_mmf(weight->type, cc, warp_size, weight->ne, weight->nb, ne11, /*mul_mat_id =*/ false) &&
                !ggml_cuda_should_use_mmvq(weight->type, cc, ne11) &&
                !ggml_cuda_should_use_mmq(weight->type, cc, ne11, /*n_experts =*/ 0,
                    cc == GGML_CUDA_CC_DGX_SPARK && ggml_cuda_kqf16_takes(weight, node, mm, cc)) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out_nodes, 1)) {
            cuda_ctx->pf_fusion_counters[GGML_CUDA_PF_SWIGLU_F16]++;
            ggml_cuda_pool_alloc<half> src1_f16(cuda_ctx->pool(), ggml_nelements(node));
            ggml_cuda_op_swiglu_f16_out(*cuda_ctx, node, src1_f16.get());
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(*cuda_ctx, weight, node, mm, src1_f16.get());
            return 1;
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache

    // recurrent-state GET_ROWS read directly by the gated_delta_net below: nothing to launch, except saving
    // the gathered rows that another sequence's state write-back overwrites
    if (node->op == GGML_OP_GET_ROWS) {
        ggml_cuda_gated_delta_net_state_gather gather;
        if (ggml_cuda_gdn_state_getrows_gathered(cgraph, i, gather)) {
            if (gather.saved != nullptr) {
                ggml_cuda_gdn_state_save(*cuda_ctx, gather, node->ne[1], node->ne[0]);
            }
            return GGML_CUDA_FUSE_NODE_ELIDED;
        }
    }

    // conv-state GET_ROWS / CONCAT / snapshot CPY taken over by the fused SSM_CONV below
    if (ggml_cuda_ssm_conv_state_elides(cgraph, i)) {
        return GGML_CUDA_FUSE_NODE_ELIDED;
    }

    if (node->op == GGML_OP_SSM_CONV) {
        ggml_cuda_ssm_conv_state_match m;
        if (ggml_cuda_match_ssm_conv_state(cgraph, i, m)) {
            cuda_ctx->ssm_conv_state_fusions++;
            if (m.n_fused == 2) {
                ggml_cuda_op_ssm_conv_state(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], m.fusion);
                return 2;
            }
            if (m.n_fused == 1) {
                ggml_cuda_op_ssm_conv_state(*cuda_ctx, node, nullptr, cgraph->nodes[i + 1], m.fusion);
                return 1;
            }
            ggml_cuda_op_ssm_conv_state(*cuda_ctx, node, nullptr, nullptr, m.fusion);
            return GGML_CUDA_FUSE_NODE_ELIDED;
        }
    }

    // gated_delta_net (+ state gather) -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache  fused_state_cpy;
        ggml_cuda_gated_delta_net_state_gather gather;
        const int  nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        const bool gathered      = ggml_cuda_try_gdn_state_gather(cgraph, i, gather);
        if (nodes_to_skip > 0 || gathered) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net for %s (skipped %d nodes, state gather %d)\n",
                          __func__, node->name, nodes_to_skip, gathered);
#endif
            ggml_cuda_op_gated_delta_net_fused(*cuda_ctx, node, nodes_to_skip > 0 ? &fused_state_cpy : nullptr,
                                               gathered ? &gather : nullptr);
            return nodes_to_skip > 0 ? nodes_to_skip : GGML_CUDA_FUSE_NODE_ELIDED;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * clamp   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                if (args.prob_bias) {
                    bias = cgraph->nodes[i_probs + 2]->src[1];
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                            GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 4;
                } else {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 3;
                }
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(),
                               { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                    clamp = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_mul_mat_scale = [](const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        const bool scale_lhs_mm = scale_node->src[0] == mm_node;
        const bool scale_rhs_mm = scale_node->src[1] == mm_node;
        if (!scale_lhs_mm && !scale_rhs_mm) {
            return nullptr;
        }

        const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_mul_mat_id_scale = [](const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
            const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
            return nullptr;
        }
        if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
                (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
            return nullptr;
        }

        const ggml_tensor * scale = reshape->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional scale/bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n) && ggml_cuda_soa_fusable(*cuda_ctx, src0, gate_n->src[0], ids)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n) && ggml_cuda_soa_fusable(*cuda_ctx, src0, gate_n->src[0], ids)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n) && ggml_cuda_soa_fusable(*cuda_ctx, src0, gate_n->src[0], ids)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate   = gate->src[0];
                fusion_data.glu_op = ggml_get_glu_op(glu);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up) && ggml_cuda_soa_fusable(*cuda_ctx, src0, gate->src[0], ids)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate   = gate->src[0];
                fusion_data.glu_op = ggml_get_glu_op(glu);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (op == GGML_OP_MUL_MAT_ID &&
                    ggml_get_op_params_i32(up, 1) == GGML_HINT_NONE && ggml_get_op_params_i32(gate, 1) == GGML_HINT_NONE &&
                    ggml_cuda_should_fuse_mul_mat(up, gate, glu) &&
                    (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU_OAI ||
                        (ggml_get_op_params_f32(glu, 2) == 1.702f && ggml_get_op_params_f32(glu, 3) == 7.0f)) &&
                    glu->type == GGML_TYPE_F32 && glu->nb[0] == sizeof(float) && glu->ne[1] == ids->ne[0] && glu->ne[3] == 1) {
                const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                if (ggml_cuda_should_use_mmq_few_id(src0, src1, ids, up, cc) &&
                        ggml_cuda_should_use_mmq_few_id(gate->src[0], src1, ids, gate, cc)) {
                    ggml_cuda_mm_fusion_args_host fusion_data{};
                    fusion_data.gate      = gate->src[0];
                    fusion_data.glu_op    = ggml_get_glu_op(glu);
                    fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                    ggml_cuda_mul_mat_q_few(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = 3;
                    break;
                }
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu) && ggml_cuda_soa_fusable(*cuda_ctx, src0, gate->src[0], ids)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (i + 1 < cgraph->n_nodes && cuda_ctx->stream_context().concurrent_events.empty() &&
        ggml_cuda_try_mul_mat_vec_q_pair(*cuda_ctx, node, cgraph->nodes[i + 1])) {
        return 1;
    }

    if (ggml_cuda_can_fuse_add_softplus_mul(cgraph, i)) {
        ggml_cuda_op_add_softplus_mul(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (cuda_ctx->stream_context().concurrent_events.empty() && ggml_cuda_can_fuse_add_rms_norm(cgraph, i)) {
        ggml_cuda_norm_emit emit;
        emit.f16 = ggml_cuda_shared_f16_emit_target(*cuda_ctx, cgraph->nodes[i + 2]);
        const bool emit_x = ggml_cuda_soa_x_emit_target(*cuda_ctx, cgraph->nodes[i + 2], cgraph->nodes[i + 2]->ne[0],
                                                        &emit.xq, &emit.xd, &emit.xs, &emit.mp, &emit.k);
        emit.kind = emit.f16 != nullptr ? (emit_x ? NORM_EMIT_F16_SOA_Q8 : NORM_EMIT_F16) : emit_x ? NORM_EMIT_SOA_Q8 : NORM_EMIT_NONE;
        ggml_cuda_op_add_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], emit);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID })) {
        cuda_ctx->pf_fusion_counters[GGML_CUDA_PF_RMS_SIGMOID_GATE]++;
        ggml_cuda_op_rms_norm_sigmoid_gate(*cuda_ctx, node, cgraph->nodes[i + 1],
            cgraph->nodes[i + 2]->src[0], cgraph->nodes[i + 3]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_VIEW, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID })) {
        cuda_ctx->pf_fusion_counters[GGML_CUDA_PF_RMS_SIGMOID_GATE]++;
        ggml_cuda_op_rms_norm_sigmoid_gate(*cuda_ctx, node, cgraph->nodes[i + 1],
            cgraph->nodes[i + 2]->src[0], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    return 0;
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key) {
    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            // New graph evaluation: retire the shared MMQ activation-quantization entry
            // (mmq.cu) and the shared f16 activation-conversion entry (cublas path)
            // so results from a previous evaluation are never reused. The dedicated
            // buffers themselves are kept allocated (their addresses may be baked
            // into a captured CUDA graph); only the cache keys are invalidated. Pure
            // CPU bookkeeping: safe under capture.
            {
                auto & sq = cuda_ctx->mmq_shared_quant;
                sq.src1 = nullptr;
                sq.src1_data = nullptr;
                sq.type_x = GGML_TYPE_COUNT;
                sq.ne11 = 0;
                sq.ne10_padded = 0;
                cuda_ctx->mmq_shared_quant_generation++;

                auto & sv = cuda_ctx->mmvq_shared_quant;
                sv.src1 = nullptr;
                sv.src1_data = nullptr;
                sv.type_x = GGML_TYPE_COUNT;
                sv.ne11 = 0;
                sv.ne10_padded = 0;
                cuda_ctx->mmvq_shared_quant_generation++;

                cuda_ctx->mmq_few_shared_quant.invalidate();
                cuda_ctx->mmq_few_shared_quant_generation++;

                auto & sf = cuda_ctx->shared_f16_convert;
                sf.src1 = nullptr;
                sf.src1_data = nullptr;
                sf.ne10 = 0;
                sf.ne11 = 0;
                sf.pending_src1 = nullptr;
                cuda_ctx->shared_f16_convert_generation++;

                cuda_ctx->fattn_act.invalidate();
                cuda_ctx->fattn_act_generation++;

                auto & sx = cuda_ctx->soa_x_quant;
                sx.pending_src1 = nullptr;
                sx.src1 = nullptr;
                sx.src1_data = nullptr;
                sx.ne10 = 0;
                sx.ne11 = 0;
                cuda_ctx->soa_x_quant_generation++;

                // Record which src1 tensors feed two or more MUL_MATs (gate/up, q/k/v, ...);
                // single-consumer inputs such as the ffn_down activation are converted per op
                // and never occupy the cache. Only prefill-sized graphs are scanned: the first
                // MUL_MAT's row count decides, so decode graphs skip the walk.
                auto & multi = cuda_ctx->shared_f16_multi_src1;
                multi.clear();
                int first_mm = -1;
                for (int j = 0; j < cgraph->n_nodes; ++j) {
                    if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT) {
                        first_mm = j;
                        break;
                    }
                }
                auto & emit = cuda_ctx->shared_f16_emit;
                emit.clear();
                auto & soa_emit = cuda_ctx->soa_x_emit;
                soa_emit.clear();
                if (first_mm >= 0 && cgraph->nodes[first_mm]->src[1]->ne[1] >= 128) {
                    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                    std::unordered_map<const ggml_tensor *, const ggml_tensor *> first_reader;
                    // 1: the reader runs the fused Q4_K/Q6_K f16 GEMM, 2: the Q8_0 SoA GEMM, 3: the int8 Q4_K GEMM (as a
                    // plain MUL_MAT or in its FFN arm, both gated like ggml_cuda_mul_mat's route), 0: none of them
                    const auto emit_route = [cc](const ggml_tensor * mm) {
                        const int64_t ne11 = mm->src[1]->ne[1];
                        if (cc == GGML_CUDA_CC_DGX_SPARK && mm->src[0]->ne[1] >= 2048 &&
                                ggml_cuda_should_use_q4k_gemm(mm->src[0], mm->src[1], mm)) {
                            return 3;
                        }
                        const bool kqf16 = cc == GGML_CUDA_CC_DGX_SPARK &&
                            ggml_cuda_kqf16_takes(mm->src[0], mm->src[1], mm, cc);
                        if (kqf16 && !ggml_cuda_should_use_mmvq(mm->src[0]->type, cc, ne11) &&
                                !ggml_cuda_should_use_mmq(mm->src[0]->type, cc, ne11, 0, kqf16)) {
                            return 1;
                        }
                        if (cc == GGML_CUDA_CC_DGX_SPARK && mm->src[1]->type == GGML_TYPE_F32 &&
                                mm->type == GGML_TYPE_F32 && ggml_cuda_soa_gemm_shape_ok(mm->src[0], ne11)) {
                            return 2;
                        }
                        return 0;
                    };
                    for (int j = first_mm; j < cgraph->n_nodes; ++j) {
                        const ggml_tensor * n = cgraph->nodes[j];
                        if (n->op != GGML_OP_MUL_MAT) {
                            continue;
                        }
                        auto it = first_reader.find(n->src[1]);
                        if (it == first_reader.end()) {
                            first_reader.emplace(n->src[1], n);
                        } else if (it->second != nullptr) {
                            multi.push_back(n->src[1]);
                            // the image is only worth writing early when the first reader takes the GEMM it feeds
                            const int route = emit_route(it->second);
                            if (route == 1) {
                                emit.push_back({n->src[1], n->src[1]});
                            } else if (route == 2 || route == 3) {
                                soa_emit.push_back({n->src[1], n->src[1], route == 3});
                            }
                            it->second = nullptr;
                        }
                    }
                    // A multi-reader input whose first reader takes the f16 GEMM while a later one takes the int8 Q4_K GEMM
                    // (Q6_K attn_qkv, then the Q4_K gate projection): the fused norm writes the X image as well, so that
                    // reader and the MMQ readers of the input (ggml_cuda_mmq_ximage) skip their own quantization.
                    for (int j = first_mm; cc == GGML_CUDA_CC_DGX_SPARK && j < cgraph->n_nodes; ++j) {
                        const ggml_tensor * n = cgraph->nodes[j];
                        if (n->op != GGML_OP_MUL_MAT) {
                            continue;
                        }
                        const ggml_tensor * src1 = n->src[1];
                        if (std::none_of(emit.begin(), emit.end(), [src1](const auto & e) { return e.first == src1 && e.second == src1; }) ||
                                std::any_of(soa_emit.begin(), soa_emit.end(), [src1](const auto & e) { return e.src1 == src1; }) ||
                                emit_route(n) != 3) {
                            continue;
                        }
                        soa_emit.push_back({src1, src1, true});
                    }
                    // single-reader inputs that are a RESHAPE of a MUL (the gated-norm output feeding ssm_out): the
                    // fused norm computing the MUL writes the image, so the reader skips its conversion
                    for (const auto & [src1, mm] : first_reader) {
                        if (mm == nullptr || src1->op != GGML_OP_RESHAPE || src1->src[0] == nullptr ||
                                src1->src[0]->op != GGML_OP_MUL || src1->data != src1->src[0]->data) {
                            continue;
                        }
                        const int route = emit_route(mm);
                        if (route == 1) {
                            multi.push_back(src1);
                            emit.push_back({src1->src[0], src1});
                        } else if (route == 2 || route == 3) {
                            soa_emit.push_back({src1->src[0], src1, route == 3});
                        }
                    }
                }
            }

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                // Shared MMQ activation-quantization (mmq.cu) and shared f16
                // activation conversion (cublas path): if this node's
                // destination overlaps the byte range of a cached input
                // tensor, the cached bytes would be stale for any later
                // consumer -> drop the entry BEFORE dispatching this node.
                // Covers in-place ops, CPY/SET into a VIEW of the input, and
                // any writer whose dst range overlaps [src1->data, +nbytes).
                // Views/no-ops and non-compute nodes never write, so the check
                // sits after those filters. O(1) per node, host-only.
                if (cuda_ctx->mmq_shared_quant.invalidates(node)) {
                    cuda_ctx->mmq_shared_quant.invalidate();
                }
                if (cuda_ctx->mmvq_shared_quant.invalidates(node)) {
                    cuda_ctx->mmvq_shared_quant.invalidate();
                }
                if (cuda_ctx->mmq_few_shared_quant.invalidates(node)) {
                    cuda_ctx->mmq_few_shared_quant.invalidate();
                }
                if (cuda_ctx->fattn_act.invalidates(node)) {
                    cuda_ctx->fattn_act.invalidate();
                }
                cuda_ctx->shared_f16_convert.commit_pending();
                if (cuda_ctx->shared_f16_convert.invalidates(node)) {
                    cuda_ctx->shared_f16_convert.invalidate();
                }
                cuda_ctx->soa_x_quant.commit_pending();
                if (cuda_ctx->soa_x_quant.invalidates(node)) {
                    cuda_ctx->soa_x_quant.invalidate();
                }

                int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);

                if (nodes_to_skip == GGML_CUDA_FUSE_NODE_ELIDED) {
                    continue;
                }

                if (nodes_to_skip != 0) {
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    // Fused multi-node dispatch: the fused kernel executes the
                    // skipped nodes' kernels for them, so the walk never
                    // dispatches them individually. Check every consumed
                    // node's dst for overlap too (the first node, `node`, was
                    // already checked above; the fused consumers here run in
                    // the same stream-0 order, so any stale-bytes hazard of an
                    // individually-dispatched node applies identically).
                    for (int j = i + 1; j <= i + nodes_to_skip && j < cgraph->n_nodes; ++j) {
                        if (ggml_cuda_is_view_or_noop(cgraph->nodes[j]) ||
                                (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                            continue;
                        }
                        if (cuda_ctx->mmq_shared_quant.invalidates(cgraph->nodes[j])) {
                            cuda_ctx->mmq_shared_quant.invalidate();
                        }
                        if (cuda_ctx->mmvq_shared_quant.invalidates(cgraph->nodes[j])) {
                            cuda_ctx->mmvq_shared_quant.invalidate();
                        }
                        if (cuda_ctx->mmq_few_shared_quant.invalidates(cgraph->nodes[j])) {
                            cuda_ctx->mmq_few_shared_quant.invalidate();
                        }
                        if (cuda_ctx->shared_f16_convert.invalidates(cgraph->nodes[j])) {
                            cuda_ctx->shared_f16_convert.invalidate();
                        }
                        if (cuda_ctx->soa_x_quant.invalidates(cgraph->nodes[j])) {
                            cuda_ctx->soa_x_quant.invalidate();
                        }
                    }
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
        }

#ifdef USE_CUDA_GRAPH
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            if (graph->graph != nullptr) {
                CUDA_CHECK(cudaGraphDestroy(graph->graph));
                graph->graph = nullptr;
            }

            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
            cuda_ctx->cuda_graph_capture_active = false;
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph) {
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (graph->instance == nullptr) { // Create executable graph from captured graph.
            CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
        }
        if (cuda_graph_update_required) { // Update graph executable
            ggml_cuda_graph_update_executable(cuda_ctx, graph_key);
        }
        // Launch graph
        CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->graph == nullptr) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_set_device(cuda_ctx->device);

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled()) {
        const bool graph_compatible = ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instance == nullptr;
                }
            }
        }
    }
#endif // USE_CUDA_GRAPH

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
        cuda_ctx->cuda_graph_capture_active = true;
    }

    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (!disable_fusion && params && params->add_alloc_dep) {
        const bool rms_silu_projection = ggml_cuda_rms_silu_projection_enabled(ggml_cuda_info().devices[cuda_ctx->device].cc);
        for (int i = 0; rms_silu_projection && i + 5 < cgraph->n_nodes; ++i) {
            if (!ggml_cuda_has_rms_silu_projection(cgraph, i)) {
                continue;
            }
            ggml_tensor * norm = cgraph->nodes[i];
            ggml_tensor * weighted = cgraph->nodes[i + 1];
            ggml_tensor * weight = weighted->src[0] == norm ? weighted->src[1] : weighted->src[0];
            ggml_tensor * out = cgraph->nodes[i + 5];
            // Runtime fusion defers these reads until after the intervening projection.
            params->add_alloc_dep(params->user_data, norm->src[0], out);
            params->add_alloc_dep(params->user_data, weight, out);
        }
        for (int i = 0; i + 3 < cgraph->n_nodes; ++i) {
            const bool direct = ggml_cuda_can_fuse(cgraph, i,
                    { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID });
            const bool with_view = !direct && ggml_cuda_can_fuse(cgraph, i,
                    { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_VIEW, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID });
            if (!direct && !with_view) {
                continue;
            }
            const ggml_tensor * norm = cgraph->nodes[i];
            const ggml_tensor * weighted = cgraph->nodes[i + 1];
            const ggml_tensor * weight = weighted->src[0] == norm ? weighted->src[1] : weighted->src[0];
            ggml_tensor * out = cgraph->nodes[i + (with_view ? 4 : 3)];
            params->add_alloc_dep(params->user_data, norm->src[0], out);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(weight), out);
            params->add_alloc_dep(params->user_data, cgraph->nodes[i + 2]->src[0], out);
            if (with_view) {
                i += 4;
            }
        }
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            // The fused conv-state SSM_CONV reads x where the CONCAT read it: keep x alive until the conv so the
            // allocator cannot place the nodes between them (snapshot CPYs, the state GET_ROWS) on it. Only where
            // the fusion can match, since the longer lifetime can raise the compute buffer.
            const ggml_tensor * conv = cgraph->nodes[i];
            if (ggml_cuda_ssm_conv_state_shape_ok(conv)) {
                params->add_alloc_dep(params->user_data, conv->src[0]->src[1], cgraph->nodes[i]);
            }
        }
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they
            // cannot alias its output (under op offload the weights are buffer copies).
            if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
                ggml_tensor * glu  = cgraph->nodes[i + 2];
                ggml_tensor * gate = glu->src[0];
                ggml_tensor * up   = glu->src[1];
                const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                    (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
                if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {
                    // add_alloc_deps(i, i + 2), inlined: keep nodes i..i+1 and their srcs alive until the GLU.
                    for (int n = i; n <= i + 1; ++n) {
                        params->add_alloc_dep(params->user_data, cgraph->nodes[n], glu);
                        for (int j = 0; j < GGML_MAX_SRC; ++j) {
                            if (cgraph->nodes[n]->src[j]) {
                                params->add_alloc_dep(params->user_data, cgraph->nodes[n]->src[j], glu);
                            }
                        }
                    }
                    i += 2;
                    continue;
                }
            }
        }
    }

    if (!disable_fusion && params && params->add_alloc_dep) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL) {
                continue;
            }

            ggml_cuda_moe_weighted_reduction_match match;
            if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
                continue;
            }

            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            }
            i += match.node_count - 1;
        }
    }

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph || ggml_backend_cuda_get_device_count() != 1) {
        return;
    }

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (physical device " + std::to_string(info.devices[device].physical_device) +
                       ", virtual device " + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool uma_env = getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr;
    bool is_uma = prop.integrated > 0 || uma_env;

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    return prop.integrated
        ? GGML_BACKEND_DEVICE_TYPE_IGPU
        : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    bool host_buffer = getenv("GGML_CUDA_NO_PINNED") == nullptr;
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    // TODO: should become:
                    //return ggml_is_contiguous_rows(op->src[0]);
                    return ggml_is_contiguous(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
            } break;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               op->src[0]->type == GGML_TYPE_F32
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            } break;
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            } break;
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_DUP:
            {
                ggml_type src0_type = op->src[0]->type;
                return src0_type != GGML_TYPE_I32 && src0_type != GGML_TYPE_I16;
            } break;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            {
                return true;
            } break;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            } break;
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            } break;
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
            break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_SCALE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_CLAMP:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 128 || d_state == 256) && d_head % 16 == 0)
                return (op->src[0]->ne[0] == 128 || op->src[0]->ne[0] == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_DIAG_MASK_INF:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0])) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]));
        case GGML_OP_CONV_2D_DW:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_TOP_K:
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            return op->src[0]->ne[0] <= 1024;
#else
            return true;
#endif
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            //TODO: enable once MUSA compiler is solved https://github.com/ggml-org/llama.cpp/pull/19504#issuecomment-4018634327
#ifdef GGML_USE_MUSA
            return false;
#else
            return true;
#endif // GGML_USE_MUSA
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && (op->src[3] == nullptr || op->src[3]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_DIAG:
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_ALL_QUANTS
        features.push_back({ "FA_ALL_QUANTS", "1" });
    #endif

    {
        const auto & info = ggml_cuda_info();
        for (int id = 0; id < info.device_count; ++id) {
            if (blackwell_mma_available(info.devices[id].cc)) {
                features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
                break;
            }
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

// Test hook (test-backend-ops): how often the Q8_0 SoA path `name` (see
// ggml_cuda_soa_counter_names) ran on this backend; -1 when the SoA path is disabled,
// the backend is not CUDA or the name is unknown.
// Test hook (test-backend-ops): runs of the int8 Q4_K GEMM path `name` (mmq-q4k-gemm.cuh), -1 when it is disabled.
static int64_t ggml_backend_cuda_q4k_counter(ggml_backend_t backend, const char * name) {
    return ggml_backend_is_cuda(backend) ? ggml_cuda_q4k_gemm_counter(name) : -1;
}

static int64_t ggml_backend_cuda_soa_counter(ggml_backend_t backend, const char * name) {
    if (!ggml_cuda_q8_0_soa_enabled() || !ggml_backend_is_cuda(backend)) {
        return -1;
    }
    const ggml_backend_cuda_context * ctx = (const ggml_backend_cuda_context *) backend->context;
    for (int i = 0; i < GGML_CUDA_SOA_COUNTER_COUNT; ++i) {
        if (strcmp(name, ggml_cuda_soa_counter_names[i]) == 0) {
            return ctx->soa_counters[i];
        }
    }
    return -1;
}

// Test hook (test-backend-ops): 1 when a t-token batch on a Q8_0 weight of n rows by k columns takes the SoA
// GEMM on this backend's device (ggml_cuda_soa_gemm_shape_ok), 0 when it does not, -1 when the SoA path is
// disabled or the backend is not CUDA.
static int64_t ggml_backend_cuda_soa_gemm_takes(ggml_backend_t backend, int64_t n, int64_t k, int64_t t) {
    if (!ggml_cuda_q8_0_soa_enabled() || !ggml_backend_is_cuda(backend)) {
        return -1;
    }
    const ggml_backend_cuda_context * ctx = (const ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    ggml_tensor w = {};
    w.type = GGML_TYPE_Q8_0;
    w.ne[0] = k;
    w.ne[1] = n;
    w.ne[2] = 1;
    w.ne[3] = 1;
    return ggml_cuda_soa_gemm_shape_ok(&w, t) ? 1 : 0;
}

// Test hook (test-backend-ops): tiles of the fused gate/up MMQ (ggml_cuda_mmq_fusion_ntiles) for a t-token batch on
// a weight of type `type` with n rows, 0 when no tile width fits, -1 when the backend is not CUDA.
static int64_t ggml_backend_cuda_mmq_fusion_tiles(ggml_backend_t backend, int type, int64_t n, int64_t t) {
    if (!ggml_backend_is_cuda(backend)) {
        return -1;
    }
    const ggml_backend_cuda_context * ctx = (const ggml_backend_cuda_context *) backend->context;
    return ggml_cuda_mmq_fusion_ntiles((ggml_type) type, n, t, 1, ctx->device);
}

// Test hook (test-backend-ops): how often ggml_cuda_mul_mat took MMQ ("mmq"), the fused Q4_K/Q6_K GEMM ran
// ("kqf16") and cuBLAS dequantized a quantized weight ("dequant") on this backend. "gb10" is 1 on GB10, "sm120" on sm_120 and
// "kqf16_on" is 1 when the fused GEMM is enabled for the device, "nsm" is its SM count. "q8soa_build" and "kqf16_build" are 1
// when this build can run the Q8_0 SoA path and route ops to the fused GEMM on the device (no FORCE_CUBLAS, no FORCE_MMQ for the
// fused GEMM, an sm_80+ image); -1 when the backend is not CUDA or the name is unknown.
static int64_t ggml_backend_cuda_kq_route_counter(ggml_backend_t backend, const char * name) {
    if (!ggml_backend_is_cuda(backend)) {
        return -1;
    }
    const ggml_backend_cuda_context * ctx = (const ggml_backend_cuda_context *) backend->context;
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    if (strcmp(name, "gb10") == 0) {
        return cc == GGML_CUDA_CC_DGX_SPARK;
    }
    if (strcmp(name, "sm120") == 0) {
        return cc == GGML_CUDA_CC_BLACKWELL;
    }
    if (strcmp(name, "nsm") == 0) {
        return ggml_cuda_info().devices[ctx->device].nsm;
    }
    if (strcmp(name, "q8soa_build") == 0 || strcmp(name, "kqf16_build") == 0) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_CUDA_FORCE_CUBLAS)
        return 0;
#else
#ifdef GGML_CUDA_FORCE_MMQ
        if (strcmp(name, "kqf16_build") == 0) {
            return 0;
        }
#endif // GGML_CUDA_FORCE_MMQ
        return cp_async_available(cc);
#endif
    }
    if (strcmp(name, "kqf16_on") == 0) {
        return ggml_cuda_kqf16_enabled(cc);
    }
    static const char * const names[GGML_CUDA_KQ_ROUTE_COUNT] = { "mmq", "kqf16", "dequant" };
    for (int i = 0; i < GGML_CUDA_KQ_ROUTE_COUNT; ++i) {
        if (strcmp(name, names[i]) == 0) {
            return ctx->kq_route_counters[i];
        }
    }
    return -1;
}

// Test hook (test-backend-ops): how often a CUDA graph fusion `name` ran on this backend ("ssm_conv_state": the
// conv-state SSM_CONV kernel), or 1/0 for whether the tensor-core GDN kernels are enabled ("gdn_mma_enabled"); -1 when
// the backend is not CUDA or the name is unknown.
static int64_t ggml_backend_cuda_fusion_counter(ggml_backend_t backend, const char * name) {
    if (!ggml_backend_is_cuda(backend)) {
        return -1;
    }
    const ggml_backend_cuda_context * ctx = (const ggml_backend_cuda_context *) backend->context;
    if (strcmp(name, "ssm_conv_state") == 0) {
        return ctx->ssm_conv_state_fusions;
    }
    if (strcmp(name, "gdn_mma_enabled") == 0) {
        return ggml_cuda_gdn_mma_enabled(ggml_cuda_info().devices[ctx->device].cc);
    }
    if (strcmp(name, "mmq_few") == 0) {
        return ctx->mmq_few_launches;
    }
    if (strcmp(name, "mmq_few_quant_hit") == 0) {
        return ctx->mmq_few_quant_hits;
    }
    if (strcmp(name, "fattn_skip_build") == 0) {
        // 1 when FLASH_ATTN_EXT runs on the mma kernel that reads the chunk map on this device
        return turing_mma_available(ggml_cuda_info().devices[ctx->device].cc);
    }
    if (strcmp(name, "fattn_align_build") == 0) {
        // 1 when Stream-K FLASH_ATTN_EXT launches give every output tile the same number of blocks on this device
        const int cc = ggml_cuda_info().devices[ctx->device].cc;
        return GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_DGX_SPARK;
    }
    static const char * const pf_names[GGML_CUDA_PF_COUNT] = { "f16_shared_hit", "f16_shared_publish", "swiglu_f16", "kqf16_glu", "rms_silu_projection", "f16_norm_emit", "soa_norm_emit", "soa_ffn_x_hit", "soa_x_hit", "q4k_x_hit", "soa_ring", "q4k_ring", "fattn_act_scan", "fattn_act_hit", "fattn_align", "mmq_x_hit", "fattn_gqa_nopad", "rms_sigmoid_gate" };
    for (int i = 0; i < GGML_CUDA_PF_COUNT; ++i) {
        if (strcmp(name, pf_names[i]) == 0) {
            return ctx->pf_fusion_counters[i];
        }
    }
    return -1;
}

// Test hook (test-backend-ops): 1 when a MUL_MAT with this weight type, row length, number of weight rows and number of
// src1 columns is routed to the few-row MMQ kernel on this backend's device (GGML_CUDA_MMQ_FEW and the routes in
// mmq-few.cu), 0 when not, -1 when the backend is not CUDA. The kernel can still decline the op
// (ggml_cuda_mmq_few_supported).
static int64_t ggml_backend_cuda_mmq_few_routed(ggml_backend_t backend, int type, int64_t ne00, int64_t ne01, int64_t ncols) {
    if (!ggml_backend_is_cuda(backend)) {
        return -1;
    }
    const ggml_backend_cuda_context * ctx = (const ggml_backend_cuda_context *) backend->context;
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    return ggml_cuda_mmq_few_device_supported(cc) && ggml_cuda_mmq_few_routed((ggml_type) type, cc, ne00, ne01, ncols);
}

// Test hook (test-backend-ops): the route table for an explicit mode and compute capability, without the environment
// and the device of any backend (ggml_cuda_mmq_few_route_table); -1 in builds without the kernel (HIP, MUSA).
static int64_t ggml_backend_cuda_mmq_few_route_table(int mode, int cc, int type, int64_t ne00, int64_t ne01, int64_t ncols) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(mode, cc, type, ne00, ne01, ncols);
    return -1;
#else
    return ggml_cuda_mmq_few_route_table(mode, cc, (ggml_type) type, ne00, ne01, ncols);
#endif
}

// Test hook (test-backend-ops): 1 when the few-row MMQ kernel supports this MUL_MAT node on the backend's device
// (ggml_cuda_mmq_few_supported), 0 when it declines it, -1 when the backend is not CUDA.
static int64_t ggml_backend_cuda_mmq_few_supported(ggml_backend_t backend, const ggml_tensor * mul_mat) {
    if (!ggml_backend_is_cuda(backend)) {
        return -1;
    }
    const ggml_backend_cuda_context * ctx = (const ggml_backend_cuda_context *) backend->context;
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    return ggml_cuda_mmq_few_supported(mul_mat->src[0], mul_mat->src[1], mul_mat, cc);
}

// Test hook (test-backend-ops): overrides the GGML_CUDA_MMQ_FEW mode (0 off, 1 measured routes, 2 all, 3 upstream; -1 ends the
// override) and returns the previous override, so one process can compare a mat-mul with the kernel on and off.
static int ggml_backend_cuda_fa_gqa_nopad_set(int mode) {
    return ggml_cuda_fattn_gqa_nopad_set_override(mode);
}

static int ggml_backend_cuda_mmq_few_set_mode(int mode) {
    return ggml_cuda_mmq_few_set_mode_override(mode);
}

// Cells per chunk that FLASH_ATTN_EXT skips on this device when a chunk is masked for every row of a query tile
// (the mma kernel, see fattn-common.cuh), 0 if the device runs a kernel without the skip. KV caches shared by several
// sequences place each sequence in blocks of this size.
static uint32_t ggml_backend_cuda_dev_fattn_chunk_cells(ggml_backend_dev_t dev) {
    const ggml_backend_cuda_device_context * ctx = (const ggml_backend_cuda_device_context *) dev->context;
    return ggml_cuda_fattn_chunk_cells(ctx->device);
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_cuda_mmq_few_routed") == 0) {
        return (void *)ggml_backend_cuda_mmq_few_routed;
    }
    if (strcmp(name, "ggml_backend_cuda_mmq_few_parse_mode") == 0) {
        return (void *)ggml_cuda_mmq_few_parse_mode;
    }
    if (strcmp(name, "ggml_backend_cuda_mmq_few_route_table") == 0) {
        return (void *)ggml_backend_cuda_mmq_few_route_table;
    }
    if (strcmp(name, "ggml_backend_cuda_mmq_few_supported") == 0) {
        return (void *)ggml_backend_cuda_mmq_few_supported;
    }
    if (strcmp(name, "ggml_backend_cuda_fa_gqa_nopad_set") == 0) {
        return (void *)ggml_backend_cuda_fa_gqa_nopad_set;
    }
    if (strcmp(name, "ggml_backend_cuda_mmq_few_set_mode") == 0) {
        return (void *)ggml_backend_cuda_mmq_few_set_mode;
    }
    if (strcmp(name, "ggml_backend_dev_fattn_chunk_cells") == 0) {
        return (void *)ggml_backend_cuda_dev_fattn_chunk_cells;
    }
    if (strcmp(name, "ggml_backend_cuda_fusion_counter") == 0) {
        return (void *)ggml_backend_cuda_fusion_counter;
    }
    if (strcmp(name, "ggml_backend_cuda_q4k_counter") == 0) {
        return (void *)ggml_backend_cuda_q4k_counter;
    }
    if (strcmp(name, "ggml_backend_cuda_soa_counter") == 0) {
        return (void *)ggml_backend_cuda_soa_counter;
    }
    if (strcmp(name, "ggml_backend_cuda_soa_gemm_takes") == 0) {
        return (void *)ggml_backend_cuda_soa_gemm_takes;
    }
    if (strcmp(name, "ggml_backend_cuda_kq_route_counter") == 0) {
        return (void *)ggml_backend_cuda_kq_route_counter;
    }
    if (strcmp(name, "ggml_backend_cuda_mmq_fusion_tiles") == 0) {
        return (void *)ggml_backend_cuda_mmq_fusion_tiles;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
