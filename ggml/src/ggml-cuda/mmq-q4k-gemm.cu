// mmq-q4k-gemm.cu - int8 mma.sync Q4_K prefill GEMM (default on GB10 and sm_120, GGML_CUDA_Q4K_SOA=0 disables it).
//
// y[m][n] = sum_S ( sum_{b in S} fp32( d*sc_b[n] * dx_b[m] * dot_b ) ) - dmin[n] * sum_{b in S} m_b[n] * sx_b[m]
//   dot_b  exact int32 over the 32 K of sub-block b: GGUF nibbles (u8 0..15) x q8 activations (s8)
//   sc_b, m_b the 6-bit scale and min of sub-block b, d, dmin the superblock's fp16 factors
//   dx_b, sx_b the activation block's fp32 scale and f16 sum dx_b * sum(q) (DS4's f16 rounding)
//
// The weight is read in place: a Q4_K superblock is 144 B = 9 x 16 B, so every row and every superblock is
// 16-B aligned and cp.async.cg copies the GGUF bytes directly (no repack, no extra memory, no layout state).
// Byte l of a 64-value chunk holds value l (low nibble) and value 32+l (high nibble), so one ldmatrix.x4 over
// 16 rows x 32 bytes yields the m16n8k32 A fragments of both sub-blocks after a mask and a shift.
//
// CTA 256 weight rows x 128 tokens x 64 K/stage (one sub-block pair), 8 warps (4 x 2), warp tile 64 x 64,
// 3-stage cp.async ring, 1 CTA/SM. Per sub-block the epilogue is the Q8_0 SoA chain
// acc = RN(float(dot) * RN(d*sc_b * dx_b) + acc) (d*sc_b is exact in fp32). The min term runs once per
// superblock and output as one m16n8k8 f16 mma (A = the mins, exact in f16; B = the f16 sums) followed by
// acc = RN(-dmin * t + acc). GGML_CUDA_Q4K_GEMM_MINFFMA=1 builds the per-sub-block FFMA form instead (bench twin).
//
// X layout: Xq int8[M][K] row-major, Xd fp32[K/32][M], Xs f16[K/256][M][8].
// Not bitwise vs MMQ (same int8 activations, more precise scales, different rounding points).

#include "gemm-ring-gate.h"
#include "mmq-q4k-gemm.cuh"

#include "kqf16-mm.cuh"
#include "unary.cuh"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <climits>
#include <cstring>
#include <string>

#ifndef GGML_CUDA_Q4K_GEMM_PLANT
#define GGML_CUDA_Q4K_GEMM_PLANT 0
#endif
#ifndef GGML_CUDA_Q4K_GEMM_MINFFMA
#define GGML_CUDA_Q4K_GEMM_MINFFMA 0
#endif
#ifndef Q4G_PROBE
#define Q4G_PROBE 0
#endif

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
#define Q4G_DEVICE_CODE
#endif

#define Q4G_QK          32
#define Q4G_SB_K        256     // Q4_K superblock
#define Q4G_SB_BYTES    144
#define Q4G_BN          256     // weight rows per CTA
#define Q4G_BM          128     // tokens per CTA
#define Q4G_BK          64      // K per stage = one nibble chunk of 32 B per row
#define Q4G_KB_STAGE    (Q4G_BK / Q4G_QK)        // 2
#define Q4G_SB_STAGES   (Q4G_SB_K / Q4G_BK)      // 4
#define Q4G_STAGES      3
#define Q4G_NTHREADS    256
#define Q4G_WARPS_N     4
#define Q4G_WARPS_M     2
#define Q4G_WN          (Q4G_BN / Q4G_WARPS_N)   // 64
#define Q4G_WM          (Q4G_BM / Q4G_WARPS_M)   // 64
#define Q4G_MI          (Q4G_WN / 16)            // 4
#define Q4G_NI          (Q4G_WM / 8)             // 8
#define Q4G_SLICE_M     2048

// smem map (bytes): stage slot s at s*STAGE: [ sW 256 x 32 | sX 128 x 64 | sDX 2 x 128 fp32 ]
// then raw superblock headers [2][256][16], activation sums [2][128 tok][8 f16], decoded scales [2][256][64]:
// decoded row = [ d*sc fp32 x 8 (word s ^ 2*((row >> 1) & 3); odd s hold d*sc/16) | m f16 x 8 | -dmin fp32 | pad ]
#define Q4G_SW_ROW      32
#define Q4G_SW_BYTES    (Q4G_BN * Q4G_SW_ROW)                       // 8192
#define Q4G_SX_BYTES    (Q4G_BM * Q4G_BK)                           // 8192
#define Q4G_SDX_BYTES   (Q4G_KB_STAGE * Q4G_BM * 4)                 // 1024
#define Q4G_STAGE_BYTES (Q4G_SW_BYTES + Q4G_SX_BYTES + Q4G_SDX_BYTES) // 17408
#define Q4G_RH_BASE     (Q4G_STAGES * Q4G_STAGE_BYTES)              // 52224
#define Q4G_RH_SLOT     (Q4G_BN * 16)                               // 4096
#define Q4G_XS_BASE     (Q4G_RH_BASE + 2 * Q4G_RH_SLOT)             // 60416
#define Q4G_XS_SLOT     (Q4G_BM * 16)                               // 2048
#define Q4G_DEC_BASE    (Q4G_XS_BASE + 2 * Q4G_XS_SLOT)             // 64512
#define Q4G_DEC_ROW     64
#define Q4G_DEC_SLOT    (Q4G_BN * Q4G_DEC_ROW)                      // 16384
#define Q4G_SMEM_BYTES  (Q4G_DEC_BASE + 2 * Q4G_DEC_SLOT)           // 97280

#define Q4G_DUAL_BN        (Q4G_BN / 2)
#define Q4G_DUAL_SU_STRIDE (Q4G_DUAL_BN + 4)
#define Q4G_DUAL_SU_BYTES  (Q4G_BM * Q4G_DUAL_SU_STRIDE * 4)       // 67584
#define Q4G_DUAL_SQ_STRIDE (Q4G_DUAL_BN + 16)
#define Q4G_DUAL_SQ_BYTES  (Q4G_BM * Q4G_DUAL_SQ_STRIDE)           // 18432
static_assert(Q4G_DUAL_SU_BYTES + Q4G_DUAL_SQ_BYTES <= Q4G_SMEM_BYTES, "dual epilogue smem");
static_assert(Q4G_SMEM_BYTES <= 101376, "GB10 / sm_120 opt-in smem");
// mbarrier ring (RING kernels): the 3 stage slots without a CTA barrier per stage, as in mmq-soa-gemm.cu: per-slot
// full (NTHREADS cp.async.mbarrier.arrive.noinc) and empty (NTHREADS: every thread releases its own reads at the top
// of the next iteration) barriers in static shared memory (see mmq-soa-gemm.cu for why), refill of stage it - 2's
// slot with stage it + 1, warps up to one stage apart. A superblock's header is decoded one stage later than in the
// barrier loop (q == 1): every thread has then released the last stage that read the slot's previous superblock, and
// readers four stages on acquire it through their empty-barrier waits.
#define Q4G_RING_SMEM_BYTES Q4G_SMEM_BYTES  // dynamic
static_assert(Q4G_RING_SMEM_BYTES + 2 * 8 * Q4G_STAGES <= 101376, "GB10 / sm_120 opt-in smem");

#ifdef Q4G_DEVICE_CODE
static __device__ __forceinline__ void q4g_cp_async16(uint32_t saddr, const void * g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr), "l"(g) : "memory");
}
static __device__ __forceinline__ void q4g_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> static __device__ __forceinline__ void q4g_cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
static __device__ __forceinline__ void q4g_ldsm_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
static __device__ __forceinline__ uint32_t q4g_lds_u32(uint32_t addr) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr) : "memory");
    return v;
}
static __device__ __forceinline__ float q4g_lds_f32(uint32_t addr) {
    float v;
    asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(addr) : "memory");
    return v;
}
static __device__ __forceinline__ float2 q4g_lds_f2(uint32_t addr) {
    float2 v;
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(addr) : "memory");
    return v;
}
static __device__ __forceinline__ uint4 q4g_lds_u4(uint32_t addr) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    return v;
}
static __device__ __forceinline__ void q4g_sts_u32(uint32_t addr, uint32_t v) {
    asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(addr), "r"(v) : "memory");
}
static __device__ __forceinline__ void q4g_sts_u4(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
// D = A*B, A = GGUF nibbles as u8, B = q8 activations as s8
static __device__ __forceinline__ void q4g_mma_u8s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
// D = A*B over the 8 sub-blocks of a superblock: A = mins (f16), B = activation sums (f16), fp32 out
static __device__ __forceinline__ void q4g_mma_f16k8(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "f"(0.0f));
}
static __device__ __forceinline__ float q4g_half_lo(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) (w & 0xffffu))); }
static __device__ __forceinline__ float q4g_half_hi(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) (w >> 16))); }

// 32-B W rows: chunk' = chunk ^ ((row >> 2) & 1) puts 8 consecutive rows at one chunk in 8 distinct 16-B groups
static __device__ __forceinline__ int q4g_sw_off(int row, int kc) { return row * Q4G_SW_ROW + 16 * (kc ^ ((row >> 2) & 1)); }
static __device__ __forceinline__ int q4g_sx_off(int tok, int kc) { return Q4G_SW_BYTES + tok * Q4G_BK + 16 * (kc ^ ((tok >> 1) & 3)); }
static __device__ __forceinline__ int q4g_sdx_off(int j, int tok) { return Q4G_SW_BYTES + Q4G_SX_BYTES + (j * Q4G_BM + tok) * 4; }
static __device__ __forceinline__ int q4g_stage_base(int slot) { return slot * Q4G_STAGE_BYTES; }
static __device__ __forceinline__ int q4g_dsc_word(int row, int s) { return s ^ (2 * ((row >> 1) & 3)); }

// A: matrix q -> rows 8*(q&1), nibble bytes 16*(q>>1) => regs a0..a3 in mma order for both sub-blocks
static __device__ __forceinline__ int q4g_a_ldsm_off(int warp_n, int mi, int lane) {
    const int row = warp_n * Q4G_WN + 16 * mi + (lane & 7) + 8 * ((lane >> 3) & 1);
    return q4g_sw_off(row, lane >> 4);
}
static __device__ __forceinline__ int q4g_b_ldsm_off(int warp_m, int p, int j, int lane) {
    const int tok = warp_m * Q4G_WM + 16 * p + 8 * (lane >> 4) + (lane & 7);
    return q4g_sx_off(tok, 2 * j + ((lane >> 3) & 1));
}
static __device__ __forceinline__ int q4g_row(int warp_n, int mi, int h, int lane) { return warp_n * Q4G_WN + 16 * mi + (lane >> 2) + 8 * h; }
static __device__ __forceinline__ int q4g_dx_tok(int warp_m, int ni, int lane) { return warp_m * Q4G_WM + 8 * ni + 2 * (lane & 3); }
static __device__ __forceinline__ int q4g_out_tok(int warp_m, int ni, int r, int lane) { return warp_m * Q4G_WM + 8 * ni + 2 * (lane & 3) + (r & 1); }

// get_scale_min_k4 of sub-block s from the 12 packed bytes
static __device__ __forceinline__ void q4g_scale_min(const uint8_t (&q)[12], int s, int & sc, int & m) {
    if (s < 4) {
        sc = q[s] & 63;
        m  = q[s + 4] & 63;
    } else {
        sc = (q[s + 4] & 0xF) | ((q[s - 4] >> 6) << 4);
        m  = (q[s + 4] >> 4) | ((q[s] >> 6) << 4);
    }
}

// Decode one superblock header (d, dmin, 12 scale bytes) of tile-local row `row` into its decoded smem row.
static __device__ __forceinline__ void q4g_decode_row(uint32_t dst_row, uint4 h, int row) {
    const float d = q4g_half_lo(h.x), dmin = q4g_half_hi(h.x);
    uint8_t q[12];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        q[i]     = (uint8_t) (h.y >> (8 * i));
        q[4 + i] = (uint8_t) (h.z >> (8 * i));
        q[8 + i] = (uint8_t) (h.w >> (8 * i));
    }
    uint32_t mh[4];
#pragma unroll
    for (int s = 0; s < 8; s++) {
        int sc, m;
        q4g_scale_min(q, s, sc, m);
        // exact: 11 x 6 bits; odd sub-blocks read their nibbles in place as 16*q, so their scale carries the 1/16
        q4g_sts_u32(dst_row + 4 * q4g_dsc_word(row, s), __float_as_uint((s & 1) ? d * (float) sc * 0.0625f : d * (float) sc));
        const uint32_t mbits = __half_as_ushort(__int2half_rn(m));
        if (s & 1) {
            mh[s >> 1] |= mbits << 16;
        } else {
            mh[s >> 1] = mbits;
        }
    }
    q4g_sts_u4(dst_row + 32, mh[0], mh[1], mh[2], mh[3]);
    q4g_sts_u32(dst_row + 48, __float_as_uint(-dmin));
}

static __device__ __forceinline__ int q4g_split_g0(int z, int S, int G) { return (z * G) / S; }

#if __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
#define Q4G_RING_DEVICE_CODE
static __device__ __forceinline__ void q4g_ring_init(uint32_t bar, uint32_t count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
static __device__ __forceinline__ void q4g_ring_arrive(uint32_t bar) {
    asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.shared.b64 st, [%0];\n\t}\n" ::"r"(bar) : "memory");
}
// the barrier's pending count drops by one once every cp.async this thread issued before it has landed
static __device__ __forceinline__ void q4g_ring_cp_arrive(uint32_t bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" ::"r"(bar) : "memory");
}
static __device__ __forceinline__ void q4g_ring_wait(uint32_t bar, uint32_t parity) {
    asm volatile("{\n\t.reg .pred p;\n\tQ4G_RING_WAIT:\n\t"
                 "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n\t"
                 "@!p bra Q4G_RING_WAIT;\n\t}\n" ::"r"(bar), "r"(parity) : "memory");
}
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
#endif // Q4G_DEVICE_CODE

// grid.x = tiles (token tile fastest when K > wfast_max_k), grid.y = K splits (superblock granularity).
// Y: [S][M][N] fp32 (S == 1: dst itself). M is padded to Q4G_BM; rows >= m_valid are not stored.
// PLANT: 1 skips sub-block 1 (global index) -> the planted-bug build must fail every test.
// DUAL: gate/up dual tile + swiglu emit (W = gate, W2 = up, S == 1, Y unused): the int8 X image of silu(gate)*up
// (emit_xq/xd/xs, EMIT = Q4G_EMIT_Q8) or its rows emit_rows[M][N] as f16 (Q4G_EMIT_F16, for kqf16) or f32
// (Q4G_EMIT_F32, the GLU node's own output for any other ffn_down route).
#define Q4G_EMIT_Q8  0
#define Q4G_EMIT_F16 1
#define Q4G_EMIT_F32 2
// RING: the mbarrier ring main loop, bitwise to the CTA-barrier loop; Q4G_RING_SMEM_BYTES of smem.
//       PLANT 2 (RING only) releases each slot before its ldmatrix -> warps read refilled slots, tests must fail.
//       PLANT 3 (RING only) signals the full barrier without tracking the copies -> tests must fail under STALL.
// STALL (RING only, GGML_CUDA_RING_DEBUG_STALL=1, test only): one warp per CTA sleeps before each refill and after
//       each full wait, forcing late copies and the widest drift the ring allows (see mmq-soa-gemm.cu).
template <int PLANT, bool DUAL = false, int EMIT = Q4G_EMIT_Q8, bool RING = false, bool STALL = false>
static __global__ void __launch_bounds__(Q4G_NTHREADS, 1)
mmq_q4k_gemm_kernel(const char * __restrict__ W, const int8_t * __restrict__ Xq, const float * __restrict__ Xd,
                    const half * __restrict__ Xs, float * __restrict__ Y, int M, int m_valid, int N, int K, int S,
                    size_t row_bytes, int wfast_max_k,
                    const char * __restrict__ W2 = nullptr, int8_t * __restrict__ emit_xq = nullptr,
                    float * __restrict__ emit_xd = nullptr, half * __restrict__ emit_xs = nullptr,
                    void * __restrict__ emit_rows = nullptr) {
#ifdef Q4G_DEVICE_CODE
    extern __shared__ __align__(128) uint8_t smem[];
    const uint32_t sbase = (uint32_t) __cvta_generic_to_shared(smem);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_n = warp % Q4G_WARPS_N, warp_m = warp / Q4G_WARPS_N;
    const int tiles_m = M / Q4G_BM, tiles_n = N / (DUAL ? Q4G_DUAL_BN : Q4G_BN);
    const bool wfast = K <= wfast_max_k;
    const int tm = wfast ? blockIdx.x / tiles_n : blockIdx.x % tiles_m;
    const int tn = wfast ? blockIdx.x % tiles_n : blockIdx.x / tiles_m;
    const int z = blockIdx.y;
    const int n0 = tn * (DUAL ? Q4G_DUAL_BN : Q4G_BN), m0 = tm * Q4G_BM;
    const int G = K / Q4G_SB_K;
    const int g0 = q4g_split_g0(z, S, G), g1 = q4g_split_g0(z + 1, S, G);
    const int nsb = g1 - g0;
    const int s_begin = g0 * Q4G_SB_STAGES;
    const int nst = nsb * Q4G_SB_STAGES;

    // DUAL: tile-local rows [0, 128) are gate rows n0.., rows [128, 256) the same up rows (W2)
    const char * Wt  = W + (size_t) n0 * row_bytes;
    const char * Wt2 = DUAL ? W2 + (size_t) n0 * row_bytes : Wt;
    const int8_t * Xt = Xq + (size_t) m0 * K;
    const float * Xdt = Xd + m0;

    constexpr int W_CHUNKS = Q4G_SW_BYTES / 16 / Q4G_NTHREADS;   // 2: i == 0 rows 0..127, i == 1 rows 128..255
    constexpr int X_CHUNKS = Q4G_SX_BYTES / 16 / Q4G_NTHREADS;   // 2
    constexpr int DX_CHUNK_THREADS = Q4G_SDX_BYTES / 16;          // 64
    static_assert(W_CHUNKS == 2 && Q4G_NTHREADS / 2 == Q4G_DUAL_BN, "W loader: row = c >> 1 splits gate/up rows by i");

    // Per-thread 32-bit byte offsets inside the CTA's weight / X tiles (row_bytes * 256 and K * 128 fit), so the
    // loop keeps only uniform 64-bit bases.
    uint32_t w_off[W_CHUNKS], x_off[X_CHUNKS];
#pragma unroll
    for (int i = 0; i < W_CHUNKS; i++) {
        const int c = tid + Q4G_NTHREADS * i, row = c >> 1, kc = c & 1;
        w_off[i] = (uint32_t) ((DUAL ? (row & (Q4G_DUAL_BN - 1)) : row) * row_bytes) + 16 + 16 * kc;
    }
#pragma unroll
    for (int i = 0; i < X_CHUNKS; i++) {
        const int c = tid + Q4G_NTHREADS * i, row = c >> 2, kc = c & 3;
        x_off[i] = (uint32_t) (row * K) + 16 * kc;
    }
    const uint32_t h_off = (uint32_t) ((DUAL ? (tid & (Q4G_DUAL_BN - 1)) : tid) * row_bytes);
    const char * Wh = DUAL && tid >= Q4G_DUAL_BN ? Wt2 : Wt;

    auto load_stage = [&](int ls) {
        const int s = s_begin + ls;
        const uint32_t st = sbase + q4g_stage_base(ls % Q4G_STAGES);
        const int gsb = s / Q4G_SB_STAGES, q = s % Q4G_SB_STAGES;
        const uint32_t ws = (uint32_t) gsb * Q4G_SB_BYTES + 32 * q;
#pragma unroll
        for (int i = 0; i < W_CHUNKS; i++) {
            const int c = tid + Q4G_NTHREADS * i;
            q4g_cp_async16(st + q4g_sw_off(c >> 1, c & 1), (DUAL && i == 1 ? Wt2 : Wt) + w_off[i] + ws);
        }
        const uint32_t k0 = (uint32_t) s * Q4G_BK;
#pragma unroll
        for (int i = 0; i < X_CHUNKS; i++) {
            const int c = tid + Q4G_NTHREADS * i;
            q4g_cp_async16(st + q4g_sx_off(c >> 2, c & 3), Xt + x_off[i] + k0);
        }
        if (tid < DX_CHUNK_THREADS) {
            const int kb0 = s * Q4G_KB_STAGE;
            q4g_cp_async16(st + q4g_sdx_off(tid >> 5, 4 * (tid & 31)), Xdt + (size_t) (kb0 + (tid >> 5)) * M + 4 * (tid & 31));
        }
        if (q == 0) {
            const int lsb = ls / Q4G_SB_STAGES;
            if (lsb + 1 < nsb) {
                q4g_cp_async16(sbase + Q4G_RH_BASE + ((lsb + 1) & 1) * Q4G_RH_SLOT + tid * 16,
                               Wh + h_off + (uint32_t) (gsb + 1) * Q4G_SB_BYTES);
            }
            if (tid < Q4G_BM) {
                q4g_cp_async16(sbase + Q4G_XS_BASE + (lsb & 1) * Q4G_XS_SLOT + tid * 16,
                               Xs + ((size_t) gsb * M + m0 + tid) * 8);
            }
        }
    };

    float acc[Q4G_MI][Q4G_NI][4];
#pragma unroll
    for (int mi = 0; mi < Q4G_MI; mi++)
#pragma unroll
        for (int ni = 0; ni < Q4G_NI; ni++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[mi][ni][r] = 0.0f;

    // superblock g0's header straight from global; the loop's first barrier orders it before any reader
    q4g_decode_row(sbase + Q4G_DEC_BASE + tid * Q4G_DEC_ROW, *(const uint4 *) (Wh + h_off + (size_t) g0 * Q4G_SB_BYTES), tid);

    if constexpr (!RING) {
#pragma unroll
    for (int ls = 0; ls < Q4G_STAGES - 1; ls++) {
        if (ls < nst) load_stage(ls);
        q4g_cp_async_commit();
    }

    const int t4 = lane & 3, g8 = lane >> 2;
    for (int it = 0; it < nst; it++) {
        q4g_cp_async_wait<Q4G_STAGES - 2>();
        __syncthreads();
        {
            const int ls = it + Q4G_STAGES - 1;
            if (ls < nst) load_stage(ls);
            q4g_cp_async_commit();
        }
        const int lsb = it / Q4G_SB_STAGES, q = it % Q4G_SB_STAGES;
        if (Q4G_PROBE != 3 && q == 0 && lsb + 1 < nsb) {
            // next superblock's header landed with this stage's group; its readers start 4 barriers later
            const uint4 h = q4g_lds_u4(sbase + Q4G_RH_BASE + ((lsb + 1) & 1) * Q4G_RH_SLOT + tid * 16);
            q4g_decode_row(sbase + Q4G_DEC_BASE + ((lsb + 1) & 1) * Q4G_DEC_SLOT + tid * Q4G_DEC_ROW, h, tid);
        }

        const uint32_t st  = sbase + q4g_stage_base(it % Q4G_STAGES);
        const uint32_t dec = sbase + Q4G_DEC_BASE + (lsb & 1) * Q4G_DEC_SLOT;
        const uint32_t xss = sbase + Q4G_XS_BASE + (lsb & 1) * Q4G_XS_SLOT;

#pragma unroll
        for (int j = 0; j < Q4G_KB_STAGE; j++) {
            const int kbg = (s_begin + it) * Q4G_KB_STAGE + j;
            if (PLANT == 1 && kbg == 1) continue;
            const int sb = Q4G_KB_STAGE * q + j;  // sub-block in the superblock

            uint32_t b[Q4G_NI][2];
#pragma unroll
            for (int p = 0; p < Q4G_NI / 2; p++) {
                uint32_t r[4];
                q4g_ldsm_x4(r[0], r[1], r[2], r[3], st + q4g_b_ldsm_off(warp_m, p, j, lane));
#pragma unroll
                for (int qq = 0; qq < 4; qq++) b[2 * p + (qq >> 1)][qq & 1] = r[qq];
            }
            float2 dx[Q4G_NI];
#pragma unroll
            for (int ni = 0; ni < Q4G_NI; ni++) dx[ni] = q4g_lds_f2(st + q4g_sdx_off(j, q4g_dx_tok(warp_m, ni, lane)));
#if GGML_CUDA_Q4K_GEMM_MINFFMA
            float2 sx[Q4G_NI];
#pragma unroll
            for (int ni = 0; ni < Q4G_NI; ni++) {
                const int tok = q4g_dx_tok(warp_m, ni, lane);
                const uint32_t w0 = q4g_lds_u32(xss + tok * 16 + 4 * (sb >> 1));
                const uint32_t w1 = q4g_lds_u32(xss + (tok + 1) * 16 + 4 * (sb >> 1));
                sx[ni] = (sb & 1) ? make_float2(q4g_half_hi(w0), q4g_half_hi(w1)) : make_float2(q4g_half_lo(w0), q4g_half_lo(w1));
            }
#endif

            float dwj[Q4G_MI][2];
#pragma unroll
            for (int mi = 0; mi < Q4G_MI; mi++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int row = q4g_row(warp_n, mi, h, lane);
                    dwj[mi][h] = q4g_lds_f32(dec + row * Q4G_DEC_ROW + 4 * q4g_dsc_word(row, sb));
                }

#pragma unroll
            for (int mi = 0; mi < Q4G_MI; mi++) {
                uint32_t a[4];
                q4g_ldsm_x4(a[0], a[1], a[2], a[3], st + q4g_a_ldsm_off(warp_n, mi, lane));
#if Q4G_PROBE != 1
#pragma unroll
                for (int k = 0; k < 4; k++) a[k] &= j == 0 ? 0x0F0F0F0Fu : 0xF0F0F0F0u;
#endif
                const float dw[2] = { dwj[mi][0], dwj[mi][1] };
#if GGML_CUDA_Q4K_GEMM_MINFFMA
                float mw[2];
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int row = q4g_row(warp_n, mi, h, lane);
                    const uint32_t mword = q4g_lds_u32(dec + row * Q4G_DEC_ROW + 32 + 4 * (sb >> 1));
                    mw[h] = q4g_lds_f32(dec + row * Q4G_DEC_ROW + 48) * ((sb & 1) ? q4g_half_hi(mword) : q4g_half_lo(mword));
                }
#endif
#pragma unroll
                for (int ni = 0; ni < Q4G_NI; ni++) {
                    int d[4];
                    q4g_mma_u8s8(d, a, b[ni][0], b[ni][1]);
#pragma unroll
                    for (int r = 0; r < 4; r++) {
                        const int h = r >> 1;
                        const float fdot = __int2float_rn(d[r]);
                        const float p    = __fmul_rn(dw[h], (r & 1) ? dx[ni].y : dx[ni].x);
                        acc[mi][ni][r] = __fmaf_rn(fdot, p, acc[mi][ni][r]);
#if GGML_CUDA_Q4K_GEMM_MINFFMA
                        acc[mi][ni][r] = __fmaf_rn(mw[h], (r & 1) ? sx[ni].y : sx[ni].x, acc[mi][ni][r]);
#endif
                    }
                }
            }
        }
#if !GGML_CUDA_Q4K_GEMM_MINFFMA && Q4G_PROBE != 2
        if (q == Q4G_SB_STAGES - 1) {
            // min term of the superblock: t = sum_b m_b * sx_b (f16 mma, fp32 accumulate), acc += -dmin * t
            uint32_t bs[Q4G_NI];
#pragma unroll
            for (int ni = 0; ni < Q4G_NI; ni++) bs[ni] = q4g_lds_u32(xss + (warp_m * Q4G_WM + 8 * ni + g8) * 16 + 4 * t4);
#pragma unroll
            for (int mi = 0; mi < Q4G_MI; mi++) {
                const int r0 = q4g_row(warp_n, mi, 0, lane), r1 = q4g_row(warp_n, mi, 1, lane);
                const uint32_t a0 = q4g_lds_u32(dec + r0 * Q4G_DEC_ROW + 32 + 4 * t4);
                const uint32_t a1 = q4g_lds_u32(dec + r1 * Q4G_DEC_ROW + 32 + 4 * t4);
                const float nd0 = q4g_lds_f32(dec + r0 * Q4G_DEC_ROW + 48);
                const float nd1 = q4g_lds_f32(dec + r1 * Q4G_DEC_ROW + 48);
#pragma unroll
                for (int ni = 0; ni < Q4G_NI; ni++) {
                    float t[4];
                    q4g_mma_f16k8(t, a0, a1, bs[ni]);
                    acc[mi][ni][0] = __fmaf_rn(nd0, t[0], acc[mi][ni][0]);
                    acc[mi][ni][1] = __fmaf_rn(nd0, t[1], acc[mi][ni][1]);
                    acc[mi][ni][2] = __fmaf_rn(nd1, t[2], acc[mi][ni][2]);
                    acc[mi][ni][3] = __fmaf_rn(nd1, t[3], acc[mi][ni][3]);
                }
            }
        }
#endif
    }
    q4g_cp_async_wait<0>();
    } else {
#ifdef Q4G_RING_DEVICE_CODE
        constexpr int NS = Q4G_STAGES, RD = 1;  // slots, drift in stages
        const int t4 = lane & 3, g8 = lane >> 2;
        __shared__ alignas(8) uint64_t ring_bar[2 * NS];
        const uint32_t bar_full = (uint32_t) __cvta_generic_to_shared(ring_bar), bar_empty = bar_full + 8 * NS;
        if (tid == 0) {
#pragma unroll
            for (int s = 0; s < NS; s++) {
                q4g_ring_init(bar_full + 8 * s, Q4G_NTHREADS);
                q4g_ring_init(bar_empty + 8 * s, Q4G_NTHREADS);
            }
        }
        __syncthreads();  // also orders superblock g0's decoded header before any reader
        // load_stage(ls) fills slot ls % NS
        auto load_ring = [&](int ls, int slot) {
            load_stage(ls);
            if (PLANT == 3) {
                q4g_ring_arrive(bar_full + 8 * slot);
            } else {
                q4g_ring_cp_arrive(bar_full + 8 * slot);
            }
        };
#pragma unroll
        for (int ls = 0; ls < NS - 1 - RD; ls++) {
            if (ls < nst) load_ring(ls, ls);
        }
        int cs = 0, rs = NS - 1, ps = NS - 1 - RD;  // slots of stages it, it - 1, it + NS - 1 - RD (= it - 1 - RD)
        uint32_t cph = 0, pph = 0;                  // fill parities of stages it, it + NS - 1 - RD
#pragma unroll 1
        for (int it = 0; it < nst; it++) {
            if (PLANT != 2 && it > 0) q4g_ring_arrive(bar_empty + 8 * rs);
            if (it + NS - 1 - RD < nst) {
                if (it + NS - 1 - RD >= NS) q4g_ring_wait(bar_empty + 8 * ps, pph ^ 1u);
                if constexpr (STALL) {
                    if (warp == (int) (blockIdx.x % (Q4G_NTHREADS / 32))) __nanosleep(20000);
                }
                load_ring(it + NS - 1 - RD, ps);
            }
            q4g_ring_wait(bar_full + 8 * cs, cph);
            if (PLANT == 2) q4g_ring_arrive(bar_empty + 8 * cs);
            if constexpr (STALL) {
                if (warp == (int) (blockIdx.x % (Q4G_NTHREADS / 32))) __nanosleep(20000);
            }
            const int lsb = it / Q4G_SB_STAGES, q = it % Q4G_SB_STAGES;
            if (Q4G_PROBE != 3 && q == 1 && lsb + 1 < nsb) {
                // next superblock's header landed with stage q == 0's group (this thread's own copy)
                const uint4 h = q4g_lds_u4(sbase + Q4G_RH_BASE + ((lsb + 1) & 1) * Q4G_RH_SLOT + tid * 16);
                q4g_decode_row(sbase + Q4G_DEC_BASE + ((lsb + 1) & 1) * Q4G_DEC_SLOT + tid * Q4G_DEC_ROW, h, tid);
            }
            const uint32_t st  = sbase + q4g_stage_base(cs);
            const uint32_t dec = sbase + Q4G_DEC_BASE + (lsb & 1) * Q4G_DEC_SLOT;
            const uint32_t xss = sbase + Q4G_XS_BASE + (lsb & 1) * Q4G_XS_SLOT;

#pragma unroll
            for (int j = 0; j < Q4G_KB_STAGE; j++) {
                const int kbg = (s_begin + it) * Q4G_KB_STAGE + j;
                if (PLANT == 1 && kbg == 1) continue;
                const int sb = Q4G_KB_STAGE * q + j;  // sub-block in the superblock

                uint32_t b[Q4G_NI][2];
#pragma unroll
                for (int p = 0; p < Q4G_NI / 2; p++) {
                    uint32_t r[4];
                    q4g_ldsm_x4(r[0], r[1], r[2], r[3], st + q4g_b_ldsm_off(warp_m, p, j, lane));
#pragma unroll
                    for (int qq = 0; qq < 4; qq++) b[2 * p + (qq >> 1)][qq & 1] = r[qq];
                }
                float2 dx[Q4G_NI];
#pragma unroll
                for (int ni = 0; ni < Q4G_NI; ni++) dx[ni] = q4g_lds_f2(st + q4g_sdx_off(j, q4g_dx_tok(warp_m, ni, lane)));
#if GGML_CUDA_Q4K_GEMM_MINFFMA
                float2 sx[Q4G_NI];
#pragma unroll
                for (int ni = 0; ni < Q4G_NI; ni++) {
                    const int tok = q4g_dx_tok(warp_m, ni, lane);
                    const uint32_t w0 = q4g_lds_u32(xss + tok * 16 + 4 * (sb >> 1));
                    const uint32_t w1 = q4g_lds_u32(xss + (tok + 1) * 16 + 4 * (sb >> 1));
                    sx[ni] = (sb & 1) ? make_float2(q4g_half_hi(w0), q4g_half_hi(w1)) : make_float2(q4g_half_lo(w0), q4g_half_lo(w1));
                }
#endif

                float dwj[Q4G_MI][2];
#pragma unroll
                for (int mi = 0; mi < Q4G_MI; mi++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int row = q4g_row(warp_n, mi, h, lane);
                        dwj[mi][h] = q4g_lds_f32(dec + row * Q4G_DEC_ROW + 4 * q4g_dsc_word(row, sb));
                    }

#pragma unroll
                for (int mi = 0; mi < Q4G_MI; mi++) {
                    uint32_t a[4];
                    q4g_ldsm_x4(a[0], a[1], a[2], a[3], st + q4g_a_ldsm_off(warp_n, mi, lane));
#if Q4G_PROBE != 1
#pragma unroll
                    for (int k = 0; k < 4; k++) a[k] &= j == 0 ? 0x0F0F0F0Fu : 0xF0F0F0F0u;
#endif
                    const float dw[2] = { dwj[mi][0], dwj[mi][1] };
#if GGML_CUDA_Q4K_GEMM_MINFFMA
                    float mw[2];
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int row = q4g_row(warp_n, mi, h, lane);
                        const uint32_t mword = q4g_lds_u32(dec + row * Q4G_DEC_ROW + 32 + 4 * (sb >> 1));
                        mw[h] = q4g_lds_f32(dec + row * Q4G_DEC_ROW + 48) * ((sb & 1) ? q4g_half_hi(mword) : q4g_half_lo(mword));
                    }
#endif
#pragma unroll
                    for (int ni = 0; ni < Q4G_NI; ni++) {
                        int d[4];
                        q4g_mma_u8s8(d, a, b[ni][0], b[ni][1]);
#pragma unroll
                        for (int r = 0; r < 4; r++) {
                            const int h = r >> 1;
                            const float fdot = __int2float_rn(d[r]);
                            const float p    = __fmul_rn(dw[h], (r & 1) ? dx[ni].y : dx[ni].x);
                            acc[mi][ni][r] = __fmaf_rn(fdot, p, acc[mi][ni][r]);
#if GGML_CUDA_Q4K_GEMM_MINFFMA
                            acc[mi][ni][r] = __fmaf_rn(mw[h], (r & 1) ? sx[ni].y : sx[ni].x, acc[mi][ni][r]);
#endif
                        }
                    }
                }
            }
#if !GGML_CUDA_Q4K_GEMM_MINFFMA && Q4G_PROBE != 2
            if (q == Q4G_SB_STAGES - 1) {
                // min term of the superblock: t = sum_b m_b * sx_b (f16 mma, fp32 accumulate), acc += -dmin * t
                uint32_t bs[Q4G_NI];
#pragma unroll
                for (int ni = 0; ni < Q4G_NI; ni++) bs[ni] = q4g_lds_u32(xss + (warp_m * Q4G_WM + 8 * ni + g8) * 16 + 4 * t4);
#pragma unroll
                for (int mi = 0; mi < Q4G_MI; mi++) {
                    const int r0 = q4g_row(warp_n, mi, 0, lane), r1 = q4g_row(warp_n, mi, 1, lane);
                    const uint32_t a0 = q4g_lds_u32(dec + r0 * Q4G_DEC_ROW + 32 + 4 * t4);
                    const uint32_t a1 = q4g_lds_u32(dec + r1 * Q4G_DEC_ROW + 32 + 4 * t4);
                    const float nd0 = q4g_lds_f32(dec + r0 * Q4G_DEC_ROW + 48);
                    const float nd1 = q4g_lds_f32(dec + r1 * Q4G_DEC_ROW + 48);
#pragma unroll
                    for (int ni = 0; ni < Q4G_NI; ni++) {
                        float t[4];
                        q4g_mma_f16k8(t, a0, a1, bs[ni]);
                        acc[mi][ni][0] = __fmaf_rn(nd0, t[0], acc[mi][ni][0]);
                        acc[mi][ni][1] = __fmaf_rn(nd0, t[1], acc[mi][ni][1]);
                        acc[mi][ni][2] = __fmaf_rn(nd1, t[2], acc[mi][ni][2]);
                        acc[mi][ni][3] = __fmaf_rn(nd1, t[3], acc[mi][ni][3]);
                    }
                }
            }
#endif
            rs = cs;
            if (++cs == NS) { cs = 0; cph ^= 1u; }
            if (++ps == NS) { ps = 0; pph ^= 1u; }
        }
#else
        NO_DEVICE_CODE;
#endif // Q4G_RING_DEVICE_CODE
    }

    if constexpr (DUAL) {
        // Gate warps (warp_n 0-1) own 128 gate columns, up warps (2-3) the same up columns; the up values move
        // through smem and the gate warps emit quantize_row_q8_x_q4g<true>'s bytes for silu(gate)*up per
        // 32-column block: Xq, Xd and the f16 sum d * sum(q).
        float  * sU = (float *) smem;
        int8_t * sQ = (int8_t *) (smem + Q4G_DUAL_SU_BYTES);
        const int t4 = lane & 3, g8 = lane >> 2;
        const int wcol = (warp_n & 1) * Q4G_WN;
        __syncthreads();
        if (warp_n >= 2) {
#pragma unroll
            for (int mi = 0; mi < Q4G_MI; mi++)
#pragma unroll
                for (int ni = 0; ni < Q4G_NI; ni++)
#pragma unroll
                    for (int r = 0; r < 4; r++) {
                        const int col = wcol + 16 * mi + 8 * (r >> 1) + g8;
                        sU[q4g_out_tok(warp_m, ni, r, lane) * Q4G_DUAL_SU_STRIDE + col] = acc[mi][ni][r];
                    }
        }
        __syncthreads();
        if (warp_n < 2) {
#pragma unroll
            for (int ni = 0; ni < Q4G_NI; ni++) {
#pragma unroll
                for (int tk = 0; tk < 2; tk++) {
                    const int tok = warp_m * Q4G_WM + 8 * ni + 2 * t4 + tk;
                    float vals[Q4G_MI][2];
#pragma unroll
                    for (int mi = 0; mi < Q4G_MI; mi++)
#pragma unroll
                        for (int h = 0; h < 2; h++) {
                            const int col = wcol + 16 * mi + 8 * h + g8;
                            vals[mi][h] = ggml_cuda_op_silu_single(acc[mi][ni][2 * h + tk]) * sU[tok * Q4G_DUAL_SU_STRIDE + col];
                        }
                    if constexpr (EMIT != Q4G_EMIT_Q8) {
#pragma unroll
                        for (int mi = 0; mi < Q4G_MI; mi++)
#pragma unroll
                            for (int h = 0; h < 2; h++) {
                                const size_t o = (size_t) (m0 + tok) * N + n0 + wcol + 16 * mi + 8 * h + g8;
                                if constexpr (EMIT == Q4G_EMIT_F16) {
                                    ((half *) emit_rows)[o] = __float2half_rn(vals[mi][h]);
                                } else if (m0 + tok < m_valid) {
                                    ((float *) emit_rows)[o] = vals[mi][h];
                                }
                            }
                        continue;
                    }
#pragma unroll
                    for (int bb = 0; bb < Q4G_MI / 2; bb++) {
                        float amax = fmaxf(0.0f, fmaxf(fmaxf(fabsf(vals[2 * bb][0]), fabsf(vals[2 * bb][1])),
                                                       fmaxf(fabsf(vals[2 * bb + 1][0]), fabsf(vals[2 * bb + 1][1]))));
#pragma unroll
                        for (int off = 4; off <= 16; off <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                        const float d_inv = 127.0f / amax;
                        int isum = 0;
#pragma unroll
                        for (int mi = 2 * bb; mi < 2 * bb + 2; mi++)
#pragma unroll
                            for (int h = 0; h < 2; h++) {
                                const int col = wcol + 16 * mi + 8 * h + g8;
                                const int8_t qv = amax == 0.0f ? (int8_t) 0 : (int8_t) roundf(vals[mi][h] * d_inv);
                                sQ[tok * Q4G_DUAL_SQ_STRIDE + col] = qv;
                                isum += qv;
                            }
#pragma unroll
                        for (int off = 4; off <= 16; off <<= 1) isum += __shfl_xor_sync(0xFFFFFFFFu, isum, off);
                        if (g8 == 0) {
                            const int kb = (n0 + wcol) / Q4G_QK + bb;
                            const float dd = amax == 0.0f ? 0.0f : 1.0f / d_inv;
                            emit_xd[(size_t) kb * M + m0 + tok] = dd;
                            emit_xs[((size_t) (kb / 8) * M + m0 + tok) * 8 + kb % 8] = __float2half_rn(dd * (float) isum);
                        }
                    }
                }
            }
        }
        if constexpr (EMIT != Q4G_EMIT_Q8) {
            return;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < Q4G_BM * Q4G_DUAL_BN / 16 / Q4G_NTHREADS; i++) {
            const int c = tid + Q4G_NTHREADS * i;
            const int tok = c / (Q4G_DUAL_BN / 16), ch = c % (Q4G_DUAL_BN / 16);
            *(int4 *) (emit_xq + (size_t) (m0 + tok) * N + n0 + 16 * ch) = *(const int4 *) (sQ + tok * Q4G_DUAL_SQ_STRIDE + 16 * ch);
        }
    } else {
        float * Yz = Y + (size_t) z * M * N;
#pragma unroll
        for (int mi = 0; mi < Q4G_MI; mi++)
#pragma unroll
            for (int ni = 0; ni < Q4G_NI; ni++)
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    const int n = n0 + q4g_row(warp_n, mi, r >> 1, lane);
                    const int m = m0 + q4g_out_tok(warp_m, ni, r, lane);
                    if (m < m_valid) {
                        Yz[(size_t) m * N + n] = acc[mi][ni][r];
                    }
                }
    }
#else
    GGML_UNUSED_VARS(W, Xq, Xd, Xs, Y, M, m_valid, N, K, S, row_bytes, wfast_max_k, W2, emit_xq, emit_xd, emit_xs, emit_rows);
    NO_DEVICE_CODE;
#endif // Q4G_DEVICE_CODE
}

// fixed-order split fold: y = ((p0 + p1) + p2) + ...
static __global__ void mmq_q4k_reduce(const float4 * __restrict__ ws, float4 * __restrict__ y, size_t mn4, size_t stride4, int S) {
#ifdef Q4G_DEVICE_CODE
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= mn4) return;
    float4 v = ws[i];
    for (int z = 1; z < S; z++) {
        const float4 p = ws[(size_t) z * stride4 + i];
        v.x = __fadd_rn(v.x, p.x);
        v.y = __fadd_rn(v.y, p.y);
        v.z = __fadd_rn(v.z, p.z);
        v.w = __fadd_rn(v.w, p.w);
    }
    y[i] = v;
#else
    GGML_UNUSED_VARS(ws, y, mn4, stride4, S);
    NO_DEVICE_CODE;
#endif // Q4G_DEVICE_CODE
}

// X quantizer: one token per block.x, one 32-block per 8-lane group. D4 math (d_inv = 127/amax,
// q = roundf(x*d_inv), d = 1/d_inv, amax == 0 -> q = 0, d = 0) plus the block sum d * sum(q) as f16.
// Rows m >= m_valid (padding to Q4G_BM) are written as zeros without reading x.
// swiglu: x is the gate row, up the matching up row, xi = silu(xi) * ui before the amax.
template <bool swiglu = false>
static __global__ void quantize_row_q8_x_q4g(const float * __restrict__ x, int8_t * __restrict__ xq,
                                             float * __restrict__ xd, half * __restrict__ xs, int K, int M, int m_valid,
                                             const float * __restrict__ up = nullptr) {
#ifdef Q4G_DEVICE_CODE
    const int m = blockIdx.x;
    const int b = blockIdx.y * 32 + (threadIdx.x >> 3);
    if (b >= K / 32) {
        return;
    }
    const int lane = threadIdx.x & 7;
    const size_t xs_i = ((size_t) (b / 8) * M + m) * 8 + b % 8;
    if (m >= m_valid) {
        ((char4 *) (xq + (size_t) m * K + b * Q4G_QK))[lane] = make_char4(0, 0, 0, 0);
        if (lane == 0) {
            xd[(size_t) b * M + m] = 0.0f;
            xs[xs_i] = __float2half_rn(0.0f);
        }
        return;
    }
    const unsigned smask = 0xFFu << (8 * ((threadIdx.x & 31) >> 3));
    const float * xr = x + (size_t) m * K + b * Q4G_QK;
    float xi[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        xi[i] = xr[lane * 4 + i];
        if constexpr (swiglu) {
            xi[i] = ggml_cuda_op_silu_single(xi[i]) * up[(size_t) m * K + b * Q4G_QK + lane * 4 + i];
        }
        amax = fmaxf(amax, fabsf(xi[i]));
    }
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) amax = fmaxf(amax, __shfl_xor_sync(smask, amax, offset));
    const float d_inv = 127.0f / amax;
    char4 qv;
    qv.x = (int8_t) roundf(xi[0] * d_inv);
    qv.y = (int8_t) roundf(xi[1] * d_inv);
    qv.z = (int8_t) roundf(xi[2] * d_inv);
    qv.w = (int8_t) roundf(xi[3] * d_inv);
    if (amax == 0.0f) {
        qv = make_char4(0, 0, 0, 0);
    }
    int isum = qv.x + qv.y + qv.z + qv.w;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) isum += __shfl_xor_sync(smask, isum, offset);
    ((char4 *) (xq + (size_t) m * K + b * Q4G_QK))[lane] = qv;
    if (lane == 0) {
        const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;
        xd[(size_t) b * M + m] = d;
        xs[xs_i] = __float2half_rn(d * (float) isum);
    }
#else
    GGML_UNUSED_VARS(x, xq, xd, xs, K, M, m_valid, up);
    NO_DEVICE_CODE;
#endif // Q4G_DEVICE_CODE
}

// ---------------------------------------------------------------- host launcher

static const char * const q4g_counter_names[] = { "gemm", "ffn", "ffn_f16", "swiglu", "ffn_f32" };
static std::atomic<int64_t> q4g_counters[5];

int64_t ggml_cuda_q4k_gemm_counter(const char * name) {
    if (!ggml_cuda_q4k_gemm_enabled()) {
        return -1;
    }
    for (int i = 0; i < 5; i++) {
        if (strcmp(name, q4g_counter_names[i]) == 0) {
            return q4g_counters[i].load();
        }
    }
    return -1;
}

static int q4g_wfast_max_k(int device) {
    // GB10's 24 MB L2 cannot hold the weight bytes one token tile sweeps: token tile fastest (see mmq-soa-gemm.cu)
    return ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_DGX_SPARK ? 0 : 8192;
}

// The mbarrier-ring main loop (bitwise to the CTA-barrier loop) runs for padded slices of at least
// ggml_cuda_q4k_ring_min_m(cc) tokens (gemm-ring-gate.h: GB10 512, sm_120 256). GGML_CUDA_GEMM_RING=0 keeps the CTA-barrier loop.
static_assert(GGML_CUDA_RING_GATE_CC_GB10 == GGML_CUDA_CC_DGX_SPARK && GGML_CUDA_RING_GATE_CC_SM120 == GGML_CUDA_CC_BLACKWELL,
              "gemm-ring-gate.h cc literals must match common.cuh");
static_assert(GGML_CUDA_RING_GATE_MIN_ARCH == GGML_CUDA_CC_HOPPER, "gemm-ring-gate.h ring arch must match the device guard");
static_assert(GGML_CUDA_Q4K_GATE_SLICE_M == Q4G_SLICE_M, "gemm-ring-gate.h slice size must match the GEMM's");
static bool q4g_ring(int device, int M) {
    static const bool off = ggml_cuda_gemm_ring_env_off(getenv("GGML_CUDA_GEMM_RING"));
    const int cc = ggml_cuda_info().devices[device].cc;
    return !off && ggml_cuda_ring_compiled(ggml_cuda_highest_compiled_arch(cc)) && M >= ggml_cuda_q4k_ring_min_m(cc);
}

// GGML_CUDA_RING_DEBUG_STALL=1 (ctest only) launches the ring kernels' STALL twins
static bool q4g_ring_stall() {
    static const bool on = []() {
        const char * env = getenv("GGML_CUDA_RING_DEBUG_STALL");
        return env != nullptr && atoi(env) != 0;
    }();
    return on;
}

template <bool DUAL, int EMIT, typename... Args>
static void q4g_launch(ggml_backend_cuda_context & ctx, dim3 grid, int M, Args... args) {
    if (q4g_ring(ctx.device, M) && q4g_ring_stall()) {
        ctx.pf_fusion_counters[GGML_CUDA_PF_Q4K_RING]++;
        CUDA_SET_SHARED_MEMORY_LIMIT((mmq_q4k_gemm_kernel<GGML_CUDA_Q4K_GEMM_PLANT, DUAL, EMIT, true, true>), Q4G_RING_SMEM_BYTES);
        mmq_q4k_gemm_kernel<GGML_CUDA_Q4K_GEMM_PLANT, DUAL, EMIT, true, true><<<grid, Q4G_NTHREADS, Q4G_RING_SMEM_BYTES, ctx.stream()>>>(args...);
    } else if (q4g_ring(ctx.device, M)) {
        ctx.pf_fusion_counters[GGML_CUDA_PF_Q4K_RING]++;
        CUDA_SET_SHARED_MEMORY_LIMIT((mmq_q4k_gemm_kernel<GGML_CUDA_Q4K_GEMM_PLANT, DUAL, EMIT, true>), Q4G_RING_SMEM_BYTES);
        mmq_q4k_gemm_kernel<GGML_CUDA_Q4K_GEMM_PLANT, DUAL, EMIT, true><<<grid, Q4G_NTHREADS, Q4G_RING_SMEM_BYTES, ctx.stream()>>>(args...);
    } else {
        CUDA_SET_SHARED_MEMORY_LIMIT((mmq_q4k_gemm_kernel<GGML_CUDA_Q4K_GEMM_PLANT, DUAL, EMIT>), Q4G_SMEM_BYTES);
        mmq_q4k_gemm_kernel<GGML_CUDA_Q4K_GEMM_PLANT, DUAL, EMIT><<<grid, Q4G_NTHREADS, Q4G_SMEM_BYTES, ctx.stream()>>>(args...);
    }
    CUDA_CHECK(cudaGetLastError());
}

static int q4g_choose_split(int M, int N, int K, int nsm) {
    const int tiles = (M / Q4G_BM) * (N / Q4G_BN), G = K / Q4G_SB_K;
    const double per_sm_ops = 242e12 / 48.0 * 0.45;
    const double t_group = 2.0 * Q4G_BN * Q4G_BM * Q4G_SB_K / per_sm_ops;
    int best = 1;
    double best_t = 1e30;
    for (int S = 1; S <= 8 && S <= G; S++) {
        const double waves = std::ceil((double) tiles * S / nsm);
        const double per = std::ceil((double) G / S);
        double t = waves * per * t_group;
        if (S > 1) t += (S + 1) * 4.0 * M * N / 0.2e12 + 3e-6;
        if (t < best_t * 0.97) { best_t = t; best = S; }
    }
    return best;
}

bool ggml_cuda_q4k_gemm_enabled() {
    static const bool enabled = []() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_CUDA_FORCE_CUBLAS) || defined(GGML_CUDA_FORCE_MMQ)
        return false;
#else
        // default on; "0", "off" or "false" (any case) disables it
        if (const char * env = getenv("GGML_CUDA_Q4K_SOA"); env != nullptr) {
            std::string v = env;
            for (char & c : v) {
                c = (char) std::tolower((unsigned char) c);
            }
            if (v == "0" || v == "off" || v == "false") {
                return false;
            }
        }
        const auto & info = ggml_cuda_info();
        // GB10 and sm_120: q8_1-class int8 activations, the same class as upstream's Q4_K MMQ
        const int cc = info.devices[0].cc;
        return info.device_count == 1 && (cc == GGML_CUDA_CC_DGX_SPARK || cc == GGML_CUDA_CC_BLACKWELL) &&
            ggml_cuda_highest_compiled_arch(info.devices[0].cc) >= GGML_CUDA_CC_AMPERE;
#endif
    }();
    return enabled;
}

bool ggml_cuda_q4k_gemm_shape_ok(const ggml_tensor * src0, int64_t ne11) {
    if (src0->type != GGML_TYPE_Q4_K || !ggml_cuda_q4k_gemm_enabled()) {
        return false;
    }
    static const int64_t min_ne11 = []() {
        const char * env = getenv("GGML_CUDA_Q4K_SOA_MIN_NE11");
        // GB10 crossover (test-backend-ops perf vs MMQ / kqf16, q4k-soa/report.md): every >= 2048-row Qwen3.8 shape
        // wins from 256 tokens, the smallest size measured
        return env ? std::max<int64_t>((int64_t) std::atoll(env), Q4G_BM) : (int64_t) 256;
    }();
    // smallest launch the GEMM may run (gemm-ring-gate.h: sm_120 2048, GB10 0). GGML_CUDA_Q4K_SOA_MIN_SLICE overrides it
    // (0 lifts the sm_120 cap); a value that is not a non-negative decimal integer keeps the default.
    static const int64_t min_slice_m = []() {
        const int64_t def = ggml_cuda_q4k_gemm_min_slice_m(ggml_cuda_info().devices[0].cc);
        const char * env = getenv("GGML_CUDA_Q4K_SOA_MIN_SLICE");
        if (env == nullptr || env[0] == '\0') {
            return def;
        }
        char * end = nullptr;
        errno = 0;
        const long long v = std::strtoll(env, &end, 10);
        if (end == env || *end != '\0' || errno == ERANGE || v < 0) {
            GGML_LOG_WARN("%s: ignoring GGML_CUDA_Q4K_SOA_MIN_SLICE=%s (not a non-negative decimal integer)\n", __func__, env);
            return def;
        }
        return (int64_t) v;
    }();
    if (ne11 < min_ne11 || ne11 > INT_MAX || !ggml_cuda_q4k_gemm_slices_ok(ne11, min_slice_m)) {
        return false;
    }
    return src0->view_src == nullptr && ggml_is_contiguous(src0) && src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src0->ne[0] % Q4G_SB_K == 0 && src0->ne[1] % Q4G_BN == 0 && (uintptr_t) src0->data % 16 == 0 &&
        src0->ne[0] / Q4G_QK <= INT_MAX / Q4G_SLICE_M;
}

bool ggml_cuda_should_use_q4k_gemm(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    return src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        ggml_is_contiguous(src1) && ggml_is_contiguous(dst) && src1->ne[0] % 32 == 0 &&
        ggml_cuda_q4k_gemm_shape_ok(src0, src1->ne[1]);
}

static int64_t q4g_pad_m(int64_t M) { return (M + Q4G_BM - 1) / Q4G_BM * Q4G_BM; }
static int q4g_split_m(int64_t M) { return (int) std::min<int64_t>(q4g_pad_m(M), Q4G_SLICE_M); }
// one slice's X image: Xq [Msp][K] | Xd fp32 [K/32][Msp] | Xs f16 [K/256][Msp][8]
static size_t q4g_x_bytes(int64_t Msp, int64_t K) { return (size_t) Msp * K + (size_t) Msp * (K / 32) * 4 + (size_t) Msp * (K / 32) * 2; }

struct q4g_x_image {
    int8_t * xq; float * xd; half * xs;
};
static q4g_x_image q4g_x_at(int8_t * base, int64_t Msp, int64_t K) {
    float * xd = (float *) (base + (size_t) Msp * K);
    return { base, xd, (half *) (xd + (size_t) Msp * (K / 32)) };
}

template <bool swiglu>
static void q4g_quantize(const float * x, const float * up, const q4g_x_image & im, int K, int Msp, int Ms, cudaStream_t stream) {
    quantize_row_q8_x_q4g<swiglu><<<dim3((unsigned) Msp, (unsigned) ((K / 32 + 31) / 32)), 256, 0, stream>>>(
        x, im.xq, im.xd, im.xs, K, Msp, Ms, up);
    CUDA_CHECK(cudaGetLastError());
}

static void q4g_run(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, float * y, const q4g_x_image & im,
                    int M, int m_valid, int split_m, int N, int K, cudaStream_t stream) {
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int S = q4g_choose_split(split_m, N, K, nsm);
    ggml_cuda_pool_alloc<float> ws_a(ctx.pool());
    float * ws = nullptr;
    if (S > 1) {
        ws = ws_a.alloc((size_t) S * M * N);
    }
    const size_t row_bytes = (size_t) K / Q4G_SB_K * Q4G_SB_BYTES;
    dim3 grid((M / Q4G_BM) * (N / Q4G_BN), S);
    q4g_launch<false, Q4G_EMIT_Q8>(ctx, grid, M, (const char *) src0->data, im.xq, im.xd, im.xs, S == 1 ? y : ws, M, m_valid, N, K, S,
                                   row_bytes, q4g_wfast_max_k(ctx.device));
    if (S > 1) {
        const size_t mn4 = (size_t) m_valid * N / 4;
        mmq_q4k_reduce<<<(unsigned) ((mn4 + 255) / 256), 256, 0, stream>>>((const float4 *) ws, (float4 *) y, mn4, (size_t) M * N / 4, S);
        CUDA_CHECK(cudaGetLastError());
    }
}

// The X image of `input` that a fused producer already wrote in this graph walk (ggml_cuda_soa_x_emit_target with the
// xs plane), or nullptr. One slice only; the image is the producer's pure function of the input bytes.
static int8_t * q4g_cached_x(ggml_backend_cuda_context & ctx, const ggml_tensor * input, int64_t K, int64_t M) {
    const auto & sq = ctx.soa_x_quant;
    if (M > Q4G_SLICE_M || input->op == GGML_OP_NONE || ctx.curr_stream_no != 0 || ctx.mul_mat_id_fallback_active ||
            sq.src1 != input || sq.src1_data != input->data || sq.generation != ctx.soa_x_quant_generation ||
            sq.buffer == nullptr || !sq.has_xs || sq.ne10 != K || sq.ne11 != M) {
        return nullptr;
    }
    ctx.pf_fusion_counters[GGML_CUDA_PF_Q4K_X_HIT]++;
    return (int8_t *) sq.buffer;
}

void ggml_cuda_mul_mat_q4k_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && src0->ne[0] == src1->ne[0]);
    const int M = (int) src1->ne[1], N = (int) src0->ne[1], K = (int) src0->ne[0];
    q4g_counters[0]++;
    cudaStream_t stream = ctx.stream();
    if (int8_t * cached = q4g_cached_x(ctx, src1, K, M)) {
        const int Mp = (int) q4g_pad_m(M);
        q4g_run(ctx, src0, (float *) dst->data, q4g_x_at(cached, Mp, K), Mp, M, q4g_split_m(M), N, K, stream);
        return;
    }
    const int Mslice = q4g_split_m(M);
    ggml_cuda_pool_alloc<int8_t> x_a(ctx.pool(), q4g_x_bytes(Mslice, K));
    for (int m0 = 0; m0 < M; m0 += Q4G_SLICE_M) {
        const int Ms = std::min(Q4G_SLICE_M, M - m0);
        const int Msp = (int) q4g_pad_m(Ms);
        const q4g_x_image im = q4g_x_at(x_a.ptr, Msp, K);
        q4g_quantize<false>((const float *) src1->data + (size_t) m0 * K, nullptr, im, K, Msp, Ms, stream);
        q4g_run(ctx, src0, (float *) dst->data + (size_t) m0 * N, im, Msp, Ms, q4g_split_m(M), N, K, stream);
    }
}

bool ggml_cuda_q4k_gemm_ffn_ok(const ggml_tensor * w_gate, const ggml_tensor * w_up, int64_t ne11) {
    if (w_gate->ne[0] != w_up->ne[0] || w_gate->ne[1] != w_up->ne[1] || w_gate->ne[1] % Q4G_DUAL_BN != 0 ||
            w_gate->ne[1] / 32 > INT_MAX / Q4G_SLICE_M) {
        return false;
    }
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    return q4g_choose_split(q4g_split_m(ne11), (int) w_gate->ne[1], (int) w_gate->ne[0], nsm) == 1;
}

void ggml_cuda_mul_mat_q4k_gemm_ffn(ggml_backend_cuda_context & ctx, const ggml_tensor * w_gate,
                                    const ggml_tensor * w_up, const ggml_tensor * input,
                                    const ggml_tensor * w_down, ggml_tensor * dst) {
    const int64_t K = input->ne[0], M = input->ne[1];
    const int64_t F = w_gate->ne[1];
    const int64_t N = w_down->ne[1];
    GGML_ASSERT(w_gate->ne[0] == K && w_up->ne[0] == K && w_up->ne[1] == F && w_down->ne[0] == F && F % Q4G_DUAL_BN == 0);
    const bool down_int8 = w_down->type == GGML_TYPE_Q4_K;
    q4g_counters[down_int8 ? 1 : 2]++;
    cudaStream_t stream = ctx.stream();

    // Quantize the whole input before any ffn_down write: the allocator may place ffn_down's output over it.
    const int64_t Mslice = q4g_split_m(M);
    const size_t x_slice_bytes = q4g_x_bytes(Mslice, K);
    const int64_t n_slices = (M + Q4G_SLICE_M - 1) / Q4G_SLICE_M;
    int8_t * cached = q4g_cached_x(ctx, input, K, M);
    ggml_cuda_pool_alloc<int8_t> x_a(ctx.pool());
    int8_t * x_image = cached ? cached : x_a.alloc(x_slice_bytes * n_slices);
    // f16 route: every slice writes its rows of one [M][F] buffer and one kqf16 call runs ffn_down on all M rows,
    // exactly the call (and stream-K plan) of the unfused route
    ggml_cuda_pool_alloc<int8_t> h_a(ctx.pool(), down_int8 ? q4g_x_bytes(Mslice, F) : (size_t) n_slices * Mslice * F * sizeof(half));
    for (int64_t m0 = 0; m0 < M && cached == nullptr; m0 += Q4G_SLICE_M) {
        const int64_t Ms = std::min<int64_t>(Q4G_SLICE_M, M - m0);
        const int64_t Msp = q4g_pad_m(Ms);
        q4g_quantize<false>((const float *) input->data + (size_t) m0 * K, nullptr,
                            q4g_x_at(x_image + (m0 / Q4G_SLICE_M) * x_slice_bytes, Msp, K), (int) K, (int) Msp, (int) Ms, stream);
    }
    const size_t row_bytes = (size_t) K / Q4G_SB_K * Q4G_SB_BYTES;
    for (int64_t m0 = 0; m0 < M; m0 += Q4G_SLICE_M) {
        const int64_t Ms = std::min<int64_t>(Q4G_SLICE_M, M - m0);
        const int64_t Msp = q4g_pad_m(Ms);
        const q4g_x_image xi = q4g_x_at(x_image + (m0 / Q4G_SLICE_M) * x_slice_bytes, Msp, K);
        // padding rows have q = 0, d = 0, s = 0, so their emitted swiglu rows are zeros as well
        dim3 grid((unsigned) ((Msp / Q4G_BM) * (F / Q4G_DUAL_BN)), 1);
        if (down_int8) {
            const q4g_x_image hi = q4g_x_at(h_a.ptr, Msp, F);
            q4g_launch<true, Q4G_EMIT_Q8>(ctx, grid, (int) Msp, (const char *) w_gate->data, xi.xq, xi.xd, xi.xs, (float *) nullptr, (int) Msp,
                                          (int) Msp, (int) F, (int) K, 1, row_bytes, q4g_wfast_max_k(ctx.device),
                                          (const char *) w_up->data, hi.xq, hi.xd, hi.xs);
            q4g_run(ctx, w_down, (float *) dst->data + (size_t) m0 * N, hi, (int) Msp, (int) Ms, q4g_split_m(M), (int) N, (int) F, stream);
        } else {
            // rows past Ms of the last slice land in the buffer's slack (n_slices * Mslice >= M + padding)
            half * h = (half *) h_a.ptr + (size_t) m0 * F;
            q4g_launch<true, Q4G_EMIT_F16>(ctx, grid, (int) Msp, (const char *) w_gate->data, xi.xq, xi.xd, xi.xs, (float *) nullptr, (int) Msp,
                                           (int) Msp, (int) F, (int) K, 1, row_bytes, q4g_wfast_max_k(ctx.device),
                                           (const char *) w_up->data, (int8_t *) nullptr, (float *) nullptr, (half *) nullptr,
                                           (void *) h);
        }
    }
    if (!down_int8) {
        ggml_cuda_kqf16_mul_mat(ctx, w_down, (const half *) h_a.ptr, F, (float *) dst->data, N, M);
    }
}

void ggml_cuda_mul_mat_q4k_gemm_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * w_gate,
                                    const ggml_tensor * w_up, const ggml_tensor * input, ggml_tensor * glu) {
    const int64_t K = input->ne[0], M = input->ne[1], F = w_gate->ne[1];
    GGML_ASSERT(w_gate->ne[0] == K && w_up->ne[0] == K && w_up->ne[1] == F && F % Q4G_DUAL_BN == 0 &&
                glu->ne[0] == F && glu->ne[1] == M && glu->type == GGML_TYPE_F32);
    q4g_counters[4]++;
    cudaStream_t stream = ctx.stream();
    // The whole input is quantized before any GLU write: the allocator may place the GLU output over the input.
    const int64_t Mslice = q4g_split_m(M);
    const size_t x_slice_bytes = q4g_x_bytes(Mslice, K);
    ggml_cuda_pool_alloc<int8_t> x_a(ctx.pool(), x_slice_bytes * ((M + Q4G_SLICE_M - 1) / Q4G_SLICE_M));
    for (int64_t m0 = 0; m0 < M; m0 += Q4G_SLICE_M) {
        const int64_t Ms = std::min<int64_t>(Q4G_SLICE_M, M - m0);
        const int64_t Msp = q4g_pad_m(Ms);
        q4g_quantize<false>((const float *) input->data + (size_t) m0 * K, nullptr,
                            q4g_x_at(x_a.ptr + (m0 / Q4G_SLICE_M) * x_slice_bytes, Msp, K), (int) K, (int) Msp, (int) Ms, stream);
    }
    const size_t row_bytes = (size_t) K / Q4G_SB_K * Q4G_SB_BYTES;
    for (int64_t m0 = 0; m0 < M; m0 += Q4G_SLICE_M) {
        const int64_t Ms = std::min<int64_t>(Q4G_SLICE_M, M - m0);
        const int64_t Msp = q4g_pad_m(Ms);
        const q4g_x_image xi = q4g_x_at(x_a.ptr + (m0 / Q4G_SLICE_M) * x_slice_bytes, Msp, K);
        dim3 grid((unsigned) ((Msp / Q4G_BM) * (F / Q4G_DUAL_BN)), 1);
        // rows >= Ms (padding) are not stored: the GLU output holds exactly M rows
        q4g_launch<true, Q4G_EMIT_F32>(ctx, grid, (int) Msp, (const char *) w_gate->data, xi.xq, xi.xd, xi.xs, (float *) nullptr, (int) Msp,
                                       (int) Ms, (int) F, (int) K, 1, row_bytes, q4g_wfast_max_k(ctx.device),
                                       (const char *) w_up->data, (int8_t *) nullptr, (float *) nullptr, (half *) nullptr,
                                       (void *) ((float *) glu->data + (size_t) m0 * F));
    }
}

void ggml_cuda_mul_mat_q4k_gemm_swiglu(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                       const ggml_tensor * glu, ggml_tensor * dst) {
    GGML_ASSERT(glu->src[0] && glu->src[1] && src0->type == GGML_TYPE_Q4_K);
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    const int M = (int) gate->ne[1], N = (int) src0->ne[1], K = (int) src0->ne[0];
    GGML_ASSERT(gate->ne[0] == K && up->ne[0] == K);
    q4g_counters[3]++;
    cudaStream_t stream = ctx.stream();
    const int Mslice = q4g_split_m(M);
    ggml_cuda_pool_alloc<int8_t> x_a(ctx.pool(), q4g_x_bytes(Mslice, K));
    for (int m0 = 0; m0 < M; m0 += Q4G_SLICE_M) {
        const int Ms = std::min(Q4G_SLICE_M, M - m0);
        const int Msp = (int) q4g_pad_m(Ms);
        const q4g_x_image im = q4g_x_at(x_a.ptr, Msp, K);
        q4g_quantize<true>((const float *) gate->data + (size_t) m0 * K, (const float *) up->data + (size_t) m0 * K, im, K, Msp, Ms, stream);
        q4g_run(ctx, src0, (float *) dst->data + (size_t) m0 * N, im, Msp, Ms, q4g_split_m(M), N, K, stream);
    }
}
