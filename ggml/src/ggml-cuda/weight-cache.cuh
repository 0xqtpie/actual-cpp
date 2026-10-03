#pragma once

#include "common.cuh"
#include <mutex>

std::unique_lock<std::mutex> ggml_cuda_weight_cache_prepare(ggml_backend_cuda_context & ctx, ggml_cgraph * graph);
// Called only while the graph_compute preparation lock is held.
bool ggml_cuda_weight_cache_launch(ggml_backend_cuda_context & ctx, const void * args, size_t size, cudaStream_t stream);
void ggml_cuda_weight_cache_invalidate(ggml_backend_buffer_t buffer);
void ggml_cuda_weight_cache_make_room(int device, size_t bytes);
