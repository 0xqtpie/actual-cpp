#pragma once

#include "common.cuh"

#include <array>
#include <cctype>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        enum ggml_backend_dev_type type;        // GPU or IGPU, from cudaDeviceProp::integrated
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        bool    prefer_fp32_acc;                // prefer BF16 inputs with FP32 accumulation for quantized cuBLAS
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

bool ggml_cuda_pool_debug_enabled();

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;
};

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};


// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

// defined in graph.cuh
struct ggml_cuda_graph;
struct ggml_cuda_stream_context;

// defined in internal-ops.cuh
struct ggml_cuda_internal_async;

// [TAG_CONVERT_SCRATCH]
// A producer node can also write its output converted to another type, for the matmuls that read it (now: q8_1 rows of a fused RMS_NORM -> MUL for MMVQ).
// graph_optimize reserves the scratch with add_scratch. producer->extra points to the scratch, scratch->extra points back to the producer.
// The producer sets the op_params of the scratch when it writes converted rows. They are cleared at the end of the graph_compute call that wrote them: graph_optimize only sees the producer's split, so the scratch is freed after the last reader in that split and must not be read from a later split or evaluation.
enum ggml_cuda_convert_param {
    GGML_CUDA_CONVERT_PARAM_NROWS = 0, // rows written in the current graph_compute call, 0: none
    GGML_CUDA_CONVERT_PARAM_TYPE  = 1, // ggml_type of the rows
};

// the convert scratch of a producer, or nullptr; only the MUL of a fused RMS_NORM -> MUL has one
static inline ggml_tensor * ggml_cuda_convert_scratch(const ggml_tensor * producer) {
    if (producer->op != GGML_OP_MUL || producer->extra == nullptr) {
        return nullptr;
    }
    ggml_tensor * scratch = (ggml_tensor *) producer->extra;
    GGML_ASSERT(scratch->op == GGML_OP_NONE && scratch->type == GGML_TYPE_I8 && scratch->extra == producer && "extra of a MUL must be its convert scratch");
    return scratch;
}

// An on/off environment switch: unset or empty gives def, and 0, off and false (any case) turn it off.
static bool ggml_cuda_env_switch(const char * name, const bool def) {
    const char * env = getenv(name);
    if (env == nullptr || env[0] == '\0') {
        return def;
    }
    std::string v = env;
    for (char & c : v) {
        c = (char) std::tolower((unsigned char) c);
    }
    return !(v == "0" || v == "off" || v == "false");
}

// prefill activation-format fusion counters; names in ggml_backend_cuda_fusion_counter
enum ggml_cuda_pf_counter {
    GGML_CUDA_PF_F16_SHARED_HIT,      // f16 MUL_MAT input served from the shared conversion
    GGML_CUDA_PF_F16_SHARED_PUBLISH,  // shared conversion written for an input with 2+ MUL_MAT readers
    GGML_CUDA_PF_SWIGLU_F16,          // swiglu written in f16 as the next MUL_MAT's input
    GGML_CUDA_PF_KQF16_GLU,           // fused Q4_K gate/up + swiglu GEMM feeding ffn_down
    GGML_CUDA_PF_RMS_SILU_PROJECTION, // RMS_NORM * w * silu(projection) as one kernel after the projection
    GGML_CUDA_PF_F16_NORM_EMIT,       // ADD + RMS_NORM + MUL also wrote the shared f16 image of its output
    GGML_CUDA_PF_SOA_NORM_EMIT,       // ADD + RMS_NORM + MUL also wrote the SoA GEMM X image of its output
    GGML_CUDA_PF_SOA_FFN_X_HIT,       // the SoA FFN arm read a cached X image instead of quantizing
    GGML_CUDA_PF_SOA_X_HIT,           // a plain SoA GEMM read a cached X image instead of quantizing
    GGML_CUDA_PF_Q4K_X_HIT,           // an int8 Q4_K GEMM (plain or FFN arm) read a cached X image instead of quantizing
    GGML_CUDA_PF_SOA_RING,            // a Q8_0 SoA GEMM launch ran the mbarrier-ring main loop
    GGML_CUDA_PF_Q4K_RING,            // an int8 Q4_K GEMM launch ran the mbarrier-ring main loop
    GGML_CUDA_PF_FATTN_ACT_SCAN,      // a FLASH_ATTN_EXT launch scanned its mask for the masked-chunk skip
    GGML_CUDA_PF_FATTN_ACT_HIT,       // a FLASH_ATTN_EXT launch reused the chunk map of an earlier node of the walk
    GGML_CUDA_PF_FATTN_ALIGN,         // a Stream-K FLASH_ATTN_EXT launch gave every output tile the same number of blocks (DGX Spark)
    GGML_CUDA_PF_MMQ_X_HIT,           // an MMQ MUL_MAT read the int8 GEMM X image instead of quantizing its input
    GGML_CUDA_PF_FATTN_GQA_NOPAD,     // a FLASH_ATTN_EXT launch took the unpadded GQA tiles (DGX Spark)
    GGML_CUDA_PF_RMS_SIGMOID_GATE,
    GGML_CUDA_PF_COUNT,
};

// Q8_0 SoA path counters (soa.cuh); names in ggml_cuda_soa_counter_name
enum ggml_cuda_soa_counter {
    GGML_CUDA_SOA_REPACK,
    GGML_CUDA_SOA_MMVQ,
    GGML_CUDA_SOA_MMVQ_GATE,
    GGML_CUDA_SOA_MMQ,
    GGML_CUDA_SOA_MMQ_GATE,
    GGML_CUDA_SOA_GEMM,
    GGML_CUDA_SOA_GEMM_PAIR,
    GGML_CUDA_SOA_GEMM_SWIGLU,
    GGML_CUDA_SOA_GET_ROWS,
    GGML_CUDA_SOA_REFUSE,
    GGML_CUDA_SOA_GEMM_FFN,
    GGML_CUDA_SOA_MMQ_FEW,
    GGML_CUDA_SOA_COUNTER_COUNT,
};

// K-quant MUL_MAT route counters, read by test-backend-ops through ggml_backend_cuda_kq_route_counter
enum ggml_cuda_kq_route {
    GGML_CUDA_KQ_ROUTE_MMQ,
    GGML_CUDA_KQ_ROUTE_KQF16,
    GGML_CUDA_KQ_ROUTE_DEQUANT,
    GGML_CUDA_KQ_ROUTE_COUNT,
};

struct ggml_backend_cuda_context {
    int device;
    std::string name;
    cudaEvent_t copy_event = nullptr;

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif

    int curr_stream_no = 0;

    // [TAG_CONVERT_SCRATCH] convert scratches written in the current graph_compute call
    std::vector<ggml_tensor *> convert_written;

    // at the producer: nrows rows of type were written to the scratch
    void convert_scratch_set(ggml_tensor * scratch, const int64_t nrows, const ggml_type type) {
        GGML_ASSERT(nrows > 0 && nrows <= INT32_MAX);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS, (int32_t) nrows);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE,  (int32_t) type);
        convert_written.push_back(scratch);
    }

    // at the end of graph_compute: the rows are not valid outside the call that wrote them
    void convert_scratch_clear() {
        for (ggml_tensor * scratch : convert_written) {
            memset(scratch->op_params, 0, sizeof(scratch->op_params));
        }
        convert_written.clear();
    }

#ifdef USE_CUDA_GRAPH
    // Map from first_node_ptr to cuda_graph - allows multiple graphs per context
    // when the computation is split across CPU/GPU (e.g., with --n-cpu-moe)
    std::unordered_map<const void *, std::unique_ptr<ggml_cuda_graph>> cuda_graphs;

    int64_t next_graph_eviction_time = 0;
    int64_t last_graph_use_time = 0;

    // defined in ggml-cuda.cu, which includes graph.cuh
    ggml_cuda_graph * cuda_graph(const void * first_node_ptr, int64_t time_now = ggml_time_us());

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const;

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const;
#endif // USE_CUDA_GRAPH

    explicit ggml_backend_cuda_context(int device);

    std::unique_ptr<ggml_cuda_stream_context> concurrent_stream_context;
    std::unique_ptr<ggml_cuda_internal_async> internal_async;

    ~ggml_backend_cuda_context();

    cudaStream_t stream(int device, int stream) {
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context & stream_context() { return *concurrent_stream_context; }

    cublasHandle_t cublas_handle() {
        if (cublas_handles[device][curr_stream_no] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasCreate(&cublas_handles[device][curr_stream_no]));
            CUBLAS_CHECK(cublasSetMathMode(cublas_handles[device][curr_stream_no], CUBLAS_TF32_TENSOR_OP_MATH));
            CUBLAS_CHECK(cublasSetStream(cublas_handles[device][curr_stream_no], stream()));
#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
            if (cublas_workspace_sizes[device] == 0) {
#if defined(GGML_USE_HIP)
                cublas_workspace_sizes[device] = 32 * 1024 * 1024;
#else
                const int cc = ggml_cuda_info().devices[device].cc;
                cublas_workspace_sizes[device] = (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
            }
            CUDA_CHECK(cudaMalloc(&cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
            CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[device][curr_stream_no], cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
#endif
        }
        return cublas_handles[device][curr_stream_no];
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handle() {
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        return cublaslt_handles[device];
    }
#endif

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(ggml_backend_cuda_context & ctx, int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(*this, device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }

    // Shared MMQ activation-quantization cache (populated in mmq.cu): within one
    // graph evaluation, every mul_mat consuming the same contiguous f32 input
    // tensor and the same weight type reuses a single q8_1 quantization. Keyed
    // by the input tensor object, whose data its producing node writes exactly
    // once before any consumer executes (ggml allocator keeps the buffer live
    // until the last use), so every consumer reads identical bytes ->
    // bitwise-exact sharing.
    //
    // The q8_1 bytes live in a DEDICATED cudaMalloc allocation owned by this
    // context and grown on demand -- NEVER in the ggml_cuda pool: the VMM pool
    // is a LIFO stack (allocations and frees must nest strictly, see
    // ggml_cuda_pool_vmm::free in ggml-cuda.cu), so a chunk that outlives the
    // op that allocated it makes later pool frees happen out of order. The
    // dedicated allocation also keeps the address stable across CUDA graph
    // capture/replay: the address is baked into captured kernels, so a buffer
    // replaced by growth is retired (kept allocated) until the context is
    // destroyed, never freed while a captured graph may reference it.
    struct mmq_shared_quant_cache {
        const ggml_tensor * src1        = nullptr;
        const void       * src1_data   = nullptr;
        ggml_type          type_x      = GGML_TYPE_COUNT;
        uint64_t           generation  = 0;
        int64_t            ne11        = 0;
        int64_t            ne10_padded = 0;
        void             * buffer      = nullptr;  // dedicated device buffer (cudaMalloc)
        size_t            buffer_size = 0;         // capacity in bytes
        // buffers replaced by growth; kept allocated so their addresses stay
        // valid for CUDA graphs captured against them (freed in ~ggml_backend_cuda_context)
        std::vector<std::pair<void *, size_t>> retired;

        // Host-side invalidation for in-graph writes (ggml-cuda.cu node walk):
        // if any node dispatched AFTER the publishing mul_mat writes into the
        // byte range of the cached input tensor (in-place op, CPY/SET into a
        // VIEW of it, any dst overlapping src1's bytes), the cached q8_1 bytes
        // are stale and the entry must be dropped. Same-buffer byte-range
        // overlap test, equivalent to `overlaps`/`overlaps_input` in
        // ggml-cuda.cu; ggml_nbytes is only meaningful for the src1 tensor the
        // entry was keyed on, so the check is src1-range vs dst-range.
        // O(1) per node (two compares); pure CPU bookkeeping, no GPU cost, and
        // a no-op when the entry is invalid (the common case after each bump).
        bool invalidates(const ggml_tensor * dst) const {
            if (src1 == nullptr || dst == nullptr) {
                return false;
            }
            const uintptr_t c_begin = (uintptr_t) src1->data;
            const uintptr_t d_begin  = (uintptr_t) dst->data;
            return d_begin < c_begin + (uintptr_t) ggml_nbytes(src1) &&
                   c_begin < d_begin + (uintptr_t) ggml_nbytes(dst);
        }
        void invalidate() {
            src1        = nullptr;
            src1_data   = nullptr;
            type_x      = GGML_TYPE_COUNT;
            ne11        = 0;
            ne10_padded = 0;
        }
    } mmq_shared_quant;
    // bumped at every graph evaluation walk (ggml-cuda.cu); entries created in
    // an older walk are never matched, so recycled tensor addresses cannot alias
    uint64_t mmq_shared_quant_generation = 0;

    // Shared MMVQ activation-quantization cache (populated in mmvq.cu): the
    // decode twin of mmq_shared_quant above. Within one graph evaluation, every
    // MMVQ consuming the same contiguous f32 input tensor reuses a single q8_1
    // quantization -- decode graphs quantize the layer's attn_norm output three
    // times (wqkv, beta-alpha and z projections) and the FFN post-attention norm
    // output twice (gate/up). The MMVQ q8_1 layout is a pure function of the
    // input bytes alone (quantize_row_q8_1_cuda ignores the weight type), so one
    // quantization serves consumers of any weight type and every consumer reads
    // byte-identical bytes (bitwise-exact). The publish buffer follows
    // the same dedicated-cudaMalloc rules as mmq_shared_quant (never the LIFO
    // VMM pool, retire on growth, no growth during CUDA graph capture); the
    // host-side invalidation hazard is identical (in-graph writes into the
    // cached input's byte range).
    mmq_shared_quant_cache mmvq_shared_quant;
    // bumped together with mmq_shared_quant_generation at every graph walk
    uint64_t mmvq_shared_quant_generation = 0;
    // The same for few-row MMQ (mmq-few.cu): its src1 image depends on the input bytes and on whether the weight type
    // needs the block sums (type_x holds a weight type of the entry's layout), so the mat-muls of one input that share
    // a layout (FFN gate / up, the attention projections) quantize it once. Same buffer and invalidation rules.
    mmq_shared_quant_cache mmq_few_shared_quant;
    uint64_t mmq_few_shared_quant_generation = 0;

    // Shared f16 activation conversion (ggml-cuda.cu cublas path): within one
    // graph evaluation, mul_mats whose f32 src1 is the same tensor share one
    // f32->f16 conversion (e.g. gate/up projections, fused qkv + gate + SSM
    // projections on the same normed activations). The conversion is a pure
    // elementwise function of bytes that are written exactly once before any
    // consumer executes, so every consumer that would have converted for
    // itself reads byte-identical results (bitwise-exact).
    //
    // The f16 copy lives in a dedicated cudaMalloc allocation owned by this
    // context, never in the ggml_cuda pool: the VMM pool is a LIFO stack, so a
    // chunk kept alive across ops breaks later pool frees (same reasoning as
    // mmq_shared_quant above). The dedicated buffer also keeps the address
    // stable across CUDA graph capture/replay; growth during capture is
    // forbidden (cudaMalloc is illegal there) and the candidate falls back to
    // the per-op pool conversion. A buffer replaced by growth is retired (kept
    // allocated until the context dies) so captured graphs stay valid.
    struct shared_f16_convert_cache {
        const ggml_tensor * src1       = nullptr;
        const void       * src1_data   = nullptr;
        uint64_t           generation = 0;
        int64_t            ne10       = 0;  // row length in elements
        int64_t            ne11       = 0;  // number of rows
        void             * buffer      = nullptr;  // dedicated device buffer (cudaMalloc)
        size_t            buffer_size = 0;         // capacity in elements (half)
        std::vector<std::pair<void *, size_t>> retired;

        // Same stale-bytes hazard and O(1) host-side test as
        // mmq_shared_quant_cache::invalidates.
        bool invalidates(const ggml_tensor * dst) const {
            if (src1 == nullptr || dst == nullptr) {
                return false;
            }
            const uintptr_t c_begin = (uintptr_t) src1->data;
            const uintptr_t d_begin  = (uintptr_t) dst->data;
            return d_begin < c_begin + (uintptr_t) ggml_nbytes(src1) &&
                   c_begin < d_begin + (uintptr_t) ggml_nbytes(dst);
        }
        void invalidate() {
            src1      = nullptr;
            src1_data = nullptr;
            ne10      = 0;
            ne11      = 0;
        }
        // Entry written by a fused producer of src1 (shared_f16_emit). It becomes the entry when the walk reaches the
        // next node, so the invalidation checks of the nodes that producer consumed (whose memory may overlap its
        // output, e.g. an in-place MUL on the RMS_NORM result) run against the old entry, as for any other node.
        const ggml_tensor * pending_src1 = nullptr;
        void commit_pending() {
            if (pending_src1 != nullptr) {
                src1         = pending_src1;
                src1_data    = pending_src1->data;
                ne10         = pending_src1->ne[0];
                ne11         = pending_src1->ne[1];
                pending_src1 = nullptr;
            }
        }
    } shared_f16_convert;
    // bumped at every graph evaluation walk (ggml-cuda.cu); entries created in
    // an older walk are never matched, so recycled tensor addresses cannot alias
    uint64_t shared_f16_convert_generation = 0;
    // src1 tensors read by two or more MUL_MATs in the current graph evaluation (filled per
    // evaluation for prefill-sized graphs); only these are worth a cached conversion
    std::vector<const ggml_tensor *> shared_f16_multi_src1;

    // Shared fixture-B X quantization for the SoA GEMM (mmq-soa-gemm.cu): within
    // one graph evaluation, SoA-GEMM mul_mats whose f32 src1 is the same tensor
    // (pair-fused gate/up, and any plain shapes sharing an input) quantize the
    // activations once into the fixture-B layout (int8 Xq[M][K] + fp32 Xd[K/32][M])
    // and reuse the bytes. The quantizer is a pure function of the input bytes
    // (written exactly once, before the first consumer runs), so reused bytes are
    // bitwise identical to a fresh quantization. Same dedicated-cudaMalloc /
    // LIFO-pool / capture / retire reasoning as mmq_shared_quant above.
    struct soa_x_quant_cache {
        const ggml_tensor * src1       = nullptr;
        const void       * src1_data   = nullptr;
        uint64_t           generation = 0;
        int64_t            ne10       = 0;  // row length in elements (K)
        int64_t            ne11       = 0;  // number of rows (M)
        void             * buffer      = nullptr;  // dedicated device buffer (cudaMalloc)
        size_t            buffer_size = 0;         // capacity in bytes
        // the image also holds the int8 Q4_K GEMM's block-sum plane (xs, mmq-q4k-gemm.cuh) after xq / xd
        bool               has_xs      = false;
        std::vector<std::pair<void *, size_t>> retired;

        // Same stale-bytes hazard and O(1) host-side test as
        // mmq_shared_quant_cache::invalidates.
        bool invalidates(const ggml_tensor * dst) const {
            if (src1 == nullptr || dst == nullptr) {
                return false;
            }
            const uintptr_t c_begin = (uintptr_t) src1->data;
            const uintptr_t d_begin  = (uintptr_t) dst->data;
            return d_begin < c_begin + (uintptr_t) ggml_nbytes(src1) &&
                   c_begin < d_begin + (uintptr_t) ggml_nbytes(dst);
        }
        void invalidate() {
            src1      = nullptr;
            src1_data = nullptr;
            ne10      = 0;
            ne11      = 0;
        }
        // Entry written by a fused producer of src1 (soa_x_emit), committed when the walk reaches the next node; same
        // reasoning as shared_f16_convert_cache::pending_src1.
        const ggml_tensor * pending_src1 = nullptr;
        void commit_pending() {
            if (pending_src1 != nullptr) {
                src1         = pending_src1;
                src1_data    = pending_src1->data;
                ne10         = pending_src1->ne[0];
                ne11         = pending_src1->ne[1];
                pending_src1 = nullptr;
            }
        }
    } soa_x_quant;
    // bumped together with the other shared-activation generations
    uint64_t soa_x_quant_generation = 0;
    // Q8_0 SoA path counters for this context (see soa.cuh), read by test-backend-ops
    // through ggml_backend_cuda_soa_counter
    int64_t soa_counters[GGML_CUDA_SOA_COUNTER_COUNT] = {};
    int64_t kq_route_counters[GGML_CUDA_KQ_ROUTE_COUNT] = {};
    // conv-state SSM_CONV fusions run (ggml_backend_cuda_fusion_counter "ssm_conv_state")
    int64_t ssm_conv_state_fusions = 0;
    // true while ggml_cuda_mul_mat_id dispatches per-expert slices through
    // ggml_cuda_mul_mat: those src1 tensors are stack frames, not graph nodes,
    // so they must not publish (a later fallback's stack frame could land at
    // the same address with different pool-backed data)
    bool mul_mat_id_fallback_active = false;
    // true between cudaStreamBeginCapture and cudaStreamEndCapture of this
    // backend's own CUDA graph capture (ggml-cuda.cu); device memory managed
    // outside the stream (cudaMalloc) must not be allocated or grown then
    bool cuda_graph_capture_active = false;
    // prefill activation-format fusions run (ggml_backend_cuda_fusion_counter, names in ggml-cuda.cu)
    int64_t pf_fusion_counters[GGML_CUDA_PF_COUNT] = {};
    // few-row MMQ launches (ggml_backend_cuda_fusion_counter "mmq_few")
    int64_t mmq_few_launches = 0;
    // few-row MMQ launches that reused the src1 image of an earlier one ("mmq_few_quant_hit")
    int64_t mmq_few_quant_hits = 0;
    // {producer, MUL_MAT src1} for inputs whose first MUL_MAT reader runs the fused Q4_K/Q6_K f16 GEMM: the
    // multi-reader inputs (producer == src1) and single-reader inputs read through a RESHAPE of a MUL (producer = the
    // MUL). A fused norm computing the producer (ADD + RMS_NORM + MUL, RMS_NORM * w * silu) also writes the src1 f16
    // image into shared_f16_convert.
    std::vector<std::pair<const ggml_tensor *, const ggml_tensor *>> shared_f16_emit;
    // the same for inputs whose first MUL_MAT reader runs the Q8_0 SoA GEMM: the fused norm writes the SoA X image into
    // soa_x_quant (GB10)
    struct x_emit_entry {
        const ggml_tensor * producer;
        const ggml_tensor * src1;
        bool                q4k;  // the first reader runs the int8 Q4_K GEMM: the image also needs its xs plane
    };
    std::vector<x_emit_entry> soa_x_emit;
    // Shared flash attention chunk-activity map (fattn-common.cuh): within one graph evaluation every FLASH_ATTN_EXT
    // node that reads the same KQ mask with the same tile geometry reuses one flash_attn_mask_to_KV_act scan. The map
    // is a pure function of the mask bytes, which are written before the first consumer, so sharing is bitwise exact.
    // Same dedicated-cudaMalloc, retire-on-growth and no-growth-under-capture rules as mmq_shared_quant.
    struct fattn_act_cache {
        const ggml_tensor * mask       = nullptr;
        const void        * mask_data  = nullptr;
        uint64_t            generation = 0;
        int                 ncols1     = 0;
        int64_t             ne01       = 0;
        int64_t             ne03       = 0;
        int64_t             ne11       = 0;
        uint32_t          * buffer     = nullptr;
        size_t              buffer_size = 0; // capacity in bytes
        std::vector<std::pair<void *, size_t>> retired;

        bool invalidates(const ggml_tensor * dst) const {
            if (mask == nullptr || dst == nullptr) {
                return false;
            }
            const uintptr_t c_begin = (uintptr_t) mask->data;
            const uintptr_t d_begin = (uintptr_t) dst->data;
            return d_begin < c_begin + (uintptr_t) ggml_nbytes(mask) &&
                   c_begin < d_begin + (uintptr_t) ggml_nbytes(dst);
        }
        void invalidate() {
            mask      = nullptr;
            mask_data = nullptr;
        }
    } fattn_act;
    // bumped at every graph evaluation walk (ggml-cuda.cu)
    uint64_t fattn_act_generation = 0;
};
