// soa.cuh - Q8_0 structure-of-arrays weight layout for GB10 and sm_120.
//
// A repacked Q8_0 tensor keeps its base pointer, its number of rows and its byte count,
// but each row r (span 34*kb bytes, kb = K/32 blocks) is permuted in place:
//
//   row r: [ qs int8[K]  |  d fp16[kb] ]
//           ^ row base      ^ row base + K bytes
//
// 34*kb == 32*kb + 2*kb, so the row is exactly full and the total byte count is unchanged
// (zero extra VRAM). K % 256 == 0 makes every row base 16-byte aligned (34*kb % 16 == 0),
// which the SoA GEMM requires of its cp.async 16B chunks.
//
// The int8 values and the fp16 d are moved, never recomputed, and every SoA consumer
// keeps the dot order of its GGUF counterpart, so its output is bitwise identical.
//
// The repack is lazy: the MUL_MAT readers that understand the layout (MMVQ, MMQ, the SoA
// GEMM) repack a weight on first use. Only base tensors in USAGE_WEIGHTS CUDA buffers are
// eligible, MUL_MAT_ID never repacks, and the repack is refused while the stream captures.
// GET_ROWS reads the SoA layout directly. Every other compute op that writes or reads a
// repacked tensor first restores its GGUF bytes and pins it to GGUF, so a weight that graphs
// mutate is not repacked again (ggml_cuda_soa_restore_operands). Host byte paths convert:
// get_tensor returns GGUF bytes, a write of the whole tensor clears the mark, a partial write
// restores GGUF bytes on the device first, and raw device copies refuse so callers fall back
// to those.
//
// The mark is a sentinel stored in ggml_tensor::extra, which the CUDA backend in this tree
// never otherwise uses (there is no multi-GPU split buffer here).
//
// Device-side row addressing:
//   row base:             (const char *) vx + row * 34*kb
//   qs byte j of block b: row base + 32*b + j
//   d of block b:         ((const half *) (row base + K))[b]

#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"

// True when there is exactly one CUDA device, the build is CUDA (not HIP/MUSA) without forced
// cuBLAS and has an sm_80+ image for it, and the device is GB10 (cc 1210) or sm_120 (cc 1200); on by
// default there, off with GGML_CUDA_Q8_0_SOA=0/off/false. Cached.
bool ggml_cuda_q8_0_soa_enabled();

void ggml_cuda_soa_count(ggml_backend_cuda_context & ctx, ggml_cuda_soa_counter c, int64_t n = 1);

// Bumped whenever a tensor changes layout; a CUDA graph captured under an older epoch
// baked the old layout into its kernels and must be re-captured.
uint64_t ggml_cuda_soa_layout_epoch();

// True when t's storage (t or its view_src) holds SoA bytes. For byte-level paths.
bool ggml_cuda_soa_base_marked(const ggml_tensor * t);

// True when t is a repacked tensor or a whole-row view of one (same ne[0] and row stride,
// row-aligned offset), i.e. readable by the SoA kernels. Aborts on any other view of a
// repacked tensor, since no kernel can read it.
bool ggml_cuda_tensor_is_soa(const ggml_tensor * t);

// Repack t in place if it is eligible and not already repacked; returns the final state.
bool ggml_cuda_soa_ensure(ggml_backend_cuda_context & ctx, const ggml_tensor * t);

// For kernels that read two weights through one layout (fused gate/up): repacks both or
// neither. Returns true when a and b end up in the same layout.
bool ggml_cuda_soa_ensure_same(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b);

// MMVQ/MMQ entry: ensures the layout of src0 (and of a fused gate) and returns the SoA
// blocks-per-row kernel argument (0 = GGUF readers). Aborts when ids != nullptr and a
// weight is repacked, or when src0 and the gate differ in layout.
int ggml_cuda_soa_prepare_reader(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
        const ggml_tensor * gate, const ggml_tensor * ids);

// For a compute op that cannot read the SoA layout: restores GGUF bytes in every repacked
// tensor that node writes (dst or its view base) or reads (src), stream-ordered, and pins
// those tensors to GGUF. Aborts while the stream captures.
void ggml_cuda_soa_restore_operands(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// Host read of a repacked tensor: copies the n_copies ranges [offset + i*stride_tensor, +size)
// of t's GGUF bytes (offset relative to t->data) to data + i*stride_data. Only the rows
// covering the requested ranges are read and permuted. Synchronizes stream.
void ggml_cuda_soa_get_tensor(cudaStream_t stream, const ggml_tensor * t, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);

// Before writing GGUF bytes [offset, offset + size) of t (offset relative to t->data): a
// write that covers the whole base tensor only clears the mark; a partial write first
// restores GGUF bytes on the device (stream-ordered). Aborts while the stream captures.
void ggml_cuda_soa_prepare_write(cudaStream_t stream, const ggml_tensor * t, size_t offset, size_t size);

// Per-32-block X quantization of the SoA GEMM image for writers other than quantize_row_q8_x_fxb (fused norms), with
// its math so the bytes are the same: d_inv = 127/amax, q = roundf(x*d_inv) (half away from zero), d = 1/d_inv;
// amax == 0 -> q = 0, d = 0. amax is the block's fmaxf(0, |x|) maximum (any order: fmaxf is exact and drops NaN).
static __device__ __forceinline__ int8_t soa_x_quant_value(float x, float amax) {
    const float d_inv = 127.0f / amax;
    return amax == 0.0f ? (int8_t) 0 : (int8_t) roundf(x * d_inv);
}
static __device__ __forceinline__ float soa_x_quant_scale(float amax) {
    const float d_inv = 127.0f / amax;
    return amax == 0.0f ? 0.0f : 1.0f / d_inv;
}
// sum of the block's q over the warp that holds it (one element per lane), exact in int
static __device__ __forceinline__ int soa_x_quant_block_sum(int8_t q) {
    int sum = q;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, offset, 32);
    }
    return sum;
}
