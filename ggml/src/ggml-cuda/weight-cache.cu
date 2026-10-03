#include "weight-cache.cuh"
#include "mmq.cuh"

#include <climits>
#include <unordered_set>

void ggml_cuda_launch_q8_packed(ggml_backend_cuda_context &, const void *, size_t, cudaStream_t);
void ggml_cuda_launch_q8_bulk(ggml_backend_cuda_context &, const void *, size_t, cudaStream_t);

namespace {
struct entry {
    void * packed;
    ggml_backend_buffer_t owner;
    int64_t rows, cols;
    size_t bytes;
};
struct weight_cache {
    std::mutex mutex;
    std::unordered_map<const void *, entry> entries;
    size_t bytes = 0;
    uint64_t generation = 1;
};
weight_cache cache;

static bool supported(int device) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_CUDA_FORCE_CUBLAS)
    return ggml_backend_cuda_get_device_count() == 1 &&
           ggml_cuda_info().devices[device].cc == 1200 && ggml_cuda_highest_compiled_arch(1200) == 1200;
#else
    GGML_UNUSED(device);
    return false;
#endif
}

__global__ void repack_q8(const block_q8_0 * src, int * dst, int rows, int cols) {
    const int row = blockIdx.x*8 + threadIdx.x/32;
    const int lane = threadIdx.x%32;
    if (row >= rows) {
        return;
    }
    int * p = dst + ((size_t(row/128)*(cols/256) + blockIdx.y)*128 + row%128)*68;
    const block_q8_0 * b = src + size_t(row)*(cols/32) + blockIdx.y*8;
    for (int word = lane; word < 64; word += 32) {
        const unsigned char * q = reinterpret_cast<const unsigned char *>(b[word/8].qs) + (word%8)*4;
        uint16_t lo, hi;
        memcpy(&lo, q, 2);
        memcpy(&hi, q + 2, 2);
        p[word] = uint32_t(lo) | (uint32_t(hi) << 16);
    }
    if (lane < 4) {
        uint16_t lo, hi;
        memcpy(&lo, &b[2*lane].d, 2);
        memcpy(&hi, &b[2*lane + 1].d, 2);
        p[64 + lane] = uint32_t(lo) | (uint32_t(hi) << 16);
    }
}

static void erase_entries(ggml_backend_buffer_t owner) {
    for (auto it = cache.entries.begin(); it != cache.entries.end();) {
        if (owner && it->second.owner != owner) {
            ++it;
            continue;
        }
        // cudaFree waits for submitted readers. The generation prevents later graph replay.
        CUDA_CHECK(cudaFree(it->second.packed));
        cache.bytes -= it->second.bytes;
        it = cache.entries.erase(it);
        ++cache.generation;
    }
}

static ggml_backend_buffer_t tensor_buffer(const ggml_tensor * tensor) {
    while (tensor->view_src) {
        tensor = tensor->view_src;
    }
    return tensor->buffer;
}
}

void ggml_cuda_weight_cache_invalidate(ggml_backend_buffer_t buffer) {
    if (!supported(0)) {
        return;
    }
    std::lock_guard<std::mutex> lock(cache.mutex);
    ggml_cuda_set_device(0);
    erase_entries(buffer);
}

void ggml_cuda_weight_cache_make_room(int device, size_t bytes) {
    if (!supported(device)) {
        return;
    }
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.entries.empty()) {
        return;
    }
    size_t free_bytes, total_bytes;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (bytes > free_bytes || free_bytes - bytes < std::max(size_t(4) << 30, total_bytes/4)) {
        erase_entries(nullptr);
    }
}

std::unique_lock<std::mutex> ggml_cuda_weight_cache_prepare(ggml_backend_cuda_context & ctx, ggml_cgraph * graph) {
    if (!supported(ctx.device)) {
        return {};
    }
    // Keep admission, invalidation, capture and replay ordered across backend contexts.
    std::unique_lock<std::mutex> lock(cache.mutex);
    std::unordered_set<ggml_backend_buffer_t> written;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * node = graph->nodes[i];
        if (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
            node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE || ggml_is_empty(node)) {
            continue;
        }
        const auto buffer = tensor_buffer(node);
        if (buffer) {
            written.insert(buffer);
        }
    }
    for (auto buffer : written) {
        erase_entries(buffer);
    }
    bool added = false;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * node = graph->nodes[i];
        if (node->op != GGML_OP_MUL_MAT || node->src[1]->ne[1] != 512) {
            continue;
        }
        const ggml_tensor * t = node->src[0];
        if (t->type != GGML_TYPE_Q8_0 || t->view_src || !t->buffer || !ggml_is_contiguous(t) ||
            t->ne[2] != 1 || t->ne[3] != 1 || t->ne[0]%256 || t->ne[1]%128 ||
            t->ne[0]/256 > 65535 || t->ne[1] > INT_MAX || written.count(t->buffer) ||
            ggml_backend_buffer_get_type(t->buffer) != ggml_backend_cuda_buffer_type(ctx.device) ||
            ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            continue;
        }
        auto old = cache.entries.find(t->data);
        if (old != cache.entries.end()) {
            if (old->second.rows == t->ne[1] && old->second.cols == t->ne[0] && old->second.owner == t->buffer) {
                continue;
            }
            erase_entries(old->second.owner);
        }
        const size_t bytes = ggml_nbytes(t);
        size_t free_bytes, total_bytes;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const size_t reserve = std::max(size_t(4) << 30, total_bytes/4);
        const size_t capacity = std::min(size_t(32) << 30, total_bytes/3);
        if (cache.bytes > capacity || bytes > capacity - cache.bytes || free_bytes < reserve || bytes > free_bytes - reserve) {
            continue;
        }
        void * packed = nullptr;
        const cudaError_t result = cudaMalloc(&packed, bytes);
        if (result == cudaErrorMemoryAllocation) {
            (void) cudaGetLastError();
            continue;
        }
        CUDA_CHECK(result);
        repack_q8<<<dim3((t->ne[1] + 7)/8, t->ne[0]/256), 256, 0, ctx.stream()>>>(
            static_cast<const block_q8_0 *>(t->data), static_cast<int *>(packed), t->ne[1], t->ne[0]);
        CUDA_CHECK(cudaGetLastError());
        cache.entries.emplace(t->data, entry{packed, t->buffer, t->ne[1], t->ne[0], bytes});
        cache.bytes += bytes;
        ++cache.generation;
        added = true;
    }
    if (added) {
        // Other backend contexts can consume this buffer on different streams.
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    }
    if (ctx.weight_cache_generation != cache.generation) {
#ifdef USE_CUDA_GRAPH
        ctx.cuda_graphs.clear();
#endif
        ctx.weight_cache_generation = cache.generation;
    }
    return lock;
}

bool ggml_cuda_weight_cache_launch(ggml_backend_cuda_context & ctx, const void * raw, size_t size, cudaStream_t stream) {
    if (!supported(ctx.device)) {
        return false;
    }
    GGML_ASSERT(size == sizeof(mmq_args));
    mmq_args args;
    memcpy(&args, raw, size);
    if (args.type_x != GGML_TYPE_Q8_0 || args.ids_dst || args.expert_bounds || args.ncols_dst != 512 ||
        args.ncols_y != 512 || args.ncols_max != 512 || args.nchannels_x != 1 || args.nchannels_y != 1 ||
        args.nsamples_x != 1 || args.nsamples_y != 1) {
        return false;
    }
    auto e = cache.entries.find(args.x);
    if (e == cache.entries.end() || e->second.rows != args.nrows_x || e->second.cols != args.ncols_x) {
        return false;
    }
    args.x = static_cast<const char *>(e->second.packed);
    if (args.nrows_x == 17408 && args.ncols_x == 5120) {
        ggml_cuda_launch_q8_bulk(ctx, &args, sizeof(args), stream);
    } else {
        ggml_cuda_launch_q8_packed(ctx, &args, sizeof(args), stream);
    }
    return true;
}
