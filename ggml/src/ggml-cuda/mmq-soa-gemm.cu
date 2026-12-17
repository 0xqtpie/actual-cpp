// mmq-soa-gemm.cu - int8 mma.sync Q8_0 GEMM reading the per-row SoA weight
// layout (soa.cuh).
//
// y[m][n] = sum_b fp32( dw[n][b] * dx[m][b] * dot_b ),  dot_b exact int32 over 32 K.
// CTA 256 weight rows x 128 tokens x 64 K/stage, 8 warps (4 x 2), warp tile 64 x 64,
// 3-stage cp.async.cg ring, ldmatrix.x4, exact I2F of the block dot, MMQ's fp32 epilogue chain, 1 CTA/SM,
// weight-tile-fastest raster for K <= 8192 (token-tile-fastest above) + deterministic split-K cut at 512-K
// boundaries.
//
// Weight layout is the SoA repack (soa.cuh): row n (span 34*kb bytes, multiple of 16 B for
// K % 256 == 0) = [ qs int8[K] | d fp16[kb] ], base = W + n*row_bytes. W qs chunk (16 B) of
// tile-local row r at W + (n0 + r)*row_bytes + k0 + 16*kc; W d 16-B chunk of DG window g of
// row r at the same row base + K + 32*g + 16*kc (K % 16 == 0 keeps it aligned).
// X is the fixture-B layout: Xq int8[M][K] row-major, Xd fp32[kb][M].
// X quantization is the quantize_mmq_q8_1 D4 math (d_inv = 127/amax, q = roundf(x*d_inv),
// d = 1/d_inv, amax == 0 -> q = 0, d = 0), so the int8 values and per-32 scales are identical
// to MMQ's; only the fp32 accumulation order across K-blocks differs (not bitwise).

#include "gemm-ring-gate.h"
#include "mmq-soa-gemm.cuh"

#include "unary.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstdint>

#ifndef GGML_CUDA_SOA_GEMM_PLANT
#define GGML_CUDA_SOA_GEMM_PLANT 0
#endif

// cp.async, ldmatrix and int8 mma.m16n8k32 need sm_80; the host side compiles everywhere and
// ggml_cuda_soa_gemm_shape_ok keeps the path off unless the device is sm_120 or GB10 (sm_121).
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
#define SOA_GEMM_DEVICE_CODE
#endif

// ---------------------------------------------------------------- tile config (fx_b_common.h)
#define SOA_GEMM_QK           32     // Q8_0 / q8_1 block
#define SOA_GEMM_BN           256    // weight rows (output channels) per CTA
#define SOA_GEMM_BM           128    // tokens per CTA
#define SOA_GEMM_BK           64     // K per pipeline stage
#define SOA_GEMM_KB_STAGE     (SOA_GEMM_BK / SOA_GEMM_QK)   // 2 K-blocks per stage
#define SOA_GEMM_STAGES       3      // cp.async ring depth
#define SOA_GEMM_NTHREADS     256    // 8 warps, all load and compute
#define SOA_GEMM_NWARPS       (SOA_GEMM_NTHREADS / 32)
#define SOA_GEMM_WARPS_N      4      // warp grid over (weight rows, tokens)
#define SOA_GEMM_WARPS_M      2
#define SOA_GEMM_WN           (SOA_GEMM_BN / SOA_GEMM_WARPS_N)  // 64 weight rows per warp
#define SOA_GEMM_WM           (SOA_GEMM_BM / SOA_GEMM_WARPS_M)  // 64 tokens per warp
#define SOA_GEMM_MI           (SOA_GEMM_WN / 16)   // 4 m16 tiles (weight rows)
#define SOA_GEMM_NI           (SOA_GEMM_WM / 8)    // 8 n8 tiles (tokens)
#define SOA_GEMM_DG_BLOCKS    16     // W scales fetched per 16 K-blocks (32 B per row)
#define SOA_GEMM_DG_STAGES    (SOA_GEMM_DG_BLOCKS / SOA_GEMM_KB_STAGE) // 8 stages per group
#define SOA_GEMM_DG_K         (SOA_GEMM_DG_BLOCKS * SOA_GEMM_QK)       // 512: split-K granularity
#define SOA_GEMM_DG_SLOTS     2
#define SOA_GEMM_WFAST_MAX_K  8192   // tile raster: weight tile fastest up to this K
#define SOA_GEMM_MIN_NE11_GB10 256   // smallest batch taking the GEMM on GB10 (see ggml_cuda_soa_gemm_shape_ok)
#define SOA_GEMM_SLICE_M      2048   // batches above this run as slices (ggml_cuda_mul_mat_soa_gemm_run)

// smem map (bytes): stage slot s at s*STAGE_BYTES: [ sW 256x64 | sX 128x64 | sDX 2x128 fp32 ]
// W-scale slots after the stages: [ slot0 256 rows x 32 B | slot1 ]
#define SOA_GEMM_SW_BYTES       (SOA_GEMM_BN * SOA_GEMM_BK)              // 16384
#define SOA_GEMM_SX_BYTES       (SOA_GEMM_BM * SOA_GEMM_BK)              // 8192
#define SOA_GEMM_SDX_BYTES      (SOA_GEMM_KB_STAGE * SOA_GEMM_BM * 4)    // 1024
#define SOA_GEMM_STAGE_BYTES    (SOA_GEMM_SW_BYTES + SOA_GEMM_SX_BYTES + SOA_GEMM_SDX_BYTES) // 25600
#define SOA_GEMM_SDW_ROW_BYTES  (SOA_GEMM_DG_BLOCKS * 2)                  // 32
#define SOA_GEMM_SDW_SLOT_BYTES (SOA_GEMM_BN * SOA_GEMM_SDW_ROW_BYTES)    // 8192
#define SOA_GEMM_SDW_BASE       (SOA_GEMM_STAGES * SOA_GEMM_STAGE_BYTES)  // 76800
#define SOA_GEMM_SMEM_BYTES     (SOA_GEMM_SDW_BASE + SOA_GEMM_DG_SLOTS * SOA_GEMM_SDW_SLOT_BYTES) // 93184

// gate/up dual tile (DUAL): 128 gate + 128 up rows per CTA. Epilogue smem reuses the stage ring:
// sU fp32 [128 tok][132] (stride 132: the 4 token lanes t of a store hit distinct bank groups),
// then sQ int8 [128 tok][144] (stride 144 = 9 x 16 B keeps 16-B rows aligned, t lanes 32 words apart).
#define SOA_DUAL_BN             (SOA_GEMM_BN / 2)                          // 128 columns per weight
#define SOA_DUAL_SU_STRIDE      (SOA_DUAL_BN + 4)
#define SOA_DUAL_SU_BYTES       (SOA_GEMM_BM * SOA_DUAL_SU_STRIDE * 4)    // 67584
#define SOA_DUAL_SQ_STRIDE      (SOA_DUAL_BN + 16)
#define SOA_DUAL_SQ_BYTES       (SOA_GEMM_BM * SOA_DUAL_SQ_STRIDE)        // 18432
static_assert(SOA_DUAL_SU_BYTES + SOA_DUAL_SQ_BYTES <= SOA_GEMM_SMEM_BYTES, "dual epilogue smem");

// mbarrier ring (RING kernels): the same 3 x 64-K stage slots without a CTA barrier per stage. Every thread copies
// its chunks of a stage and signals the slot's full barrier with cp.async.mbarrier.arrive.noinc (count NTHREADS).
// Every thread also releases the slot's empty barrier (count NTHREADS, a release-arrive of its own reads) at the top
// of the next iteration, after each of its ldmatrix / ld.shared of the slot was consumed inside the previous loop
// iteration (the loop backedge pins the release after the slot's last fragment load; ptxas may hoist an arrive above
// an LDSM within one block). Each read is thus ordered before the phase by its own thread's release-arrive, with no
// warp barrier for ptxas to elide (it emits no WARPSYNC for a __syncwarp in converged code). A thread refills the
// slot of stage it - 2 with stage it + 1 after acquiring that slot's empty phase, so warps drift up to one stage
// apart. The 2 x NS mbarriers are static shared memory, not part of the dynamic stage buffer: compute-sanitizer racecheck
// (2025.4 to 2026.4) does not credit mbarrier-based cp.async completion when the mbarrier shares the dynamic
// allocation with the copied bytes, and reports every stage read as a RAW hazard.
// STALL (GGML_CUDA_RING_DEBUG_STALL=1, test only): one warp per CTA sleeps before issuing each refill and again after
// each full wait. The first sleep makes its copies land last, so a full barrier that let readers through before every
// thread's copies landed hands them stale bytes; the second lets the other warps run the widest drift the ring
// allows, so a slot released too early is refilled before the sleeper reads it.
#define SOA_RING_SMEM_BYTES  SOA_GEMM_SMEM_BYTES  // dynamic
static_assert(SOA_RING_SMEM_BYTES + 2 * 8 * SOA_GEMM_STAGES <= 101376, "GB10 / sm_120 opt-in smem");
static_assert(SOA_GEMM_WARPS_N == 4 && SOA_GEMM_WN * 2 == SOA_DUAL_BN, "dual tile: warp_n 0-1 gate, 2-3 up");

// ---------------------------------------------------------------- int32 -> fp32 of the block dot
// mma runs with C = 0 and the exact block dot x (|x| <= 32*128*128 = 2^19) converts with I2F,
// which is exact below 2^24. I2F issues outside the FMA pipe, which the epilogue below saturates.
// The epilogue repeats MMQ's chain acc = RN(float(x) * RN(dw*dx) + acc) so a block
// contributes the same fp32 value as in mul_mat_q.

// ---------------------------------------------------------------- PTX wrappers
#ifdef SOA_GEMM_DEVICE_CODE
static __device__ __forceinline__ void soa_gemm_cp_async16(uint32_t saddr, const void * g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr), "l"(g) : "memory");
}
static __device__ __forceinline__ void soa_gemm_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N> static __device__ __forceinline__ void soa_gemm_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
static __device__ __forceinline__ void soa_gemm_ldsm_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr)
                 : "memory");
}
static __device__ __forceinline__ uint32_t soa_gemm_lds_u32(uint32_t addr) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr) : "memory");
    return v;
}
static __device__ __forceinline__ float2 soa_gemm_lds_f2(uint32_t addr) {
    float2 v;
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(addr) : "memory");
    return v;
}
// D = A*B (C = 0)
static __device__ __forceinline__ void soa_gemm_mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
#if __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
#define SOA_RING_DEVICE_CODE
static __device__ __forceinline__ void soa_ring_init(uint32_t bar, uint32_t count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
static __device__ __forceinline__ void soa_ring_arrive(uint32_t bar) {
    asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.shared.b64 st, [%0];\n\t}\n" ::"r"(bar) : "memory");
}
// the barrier's pending count drops by one once every cp.async this thread issued before it has landed
static __device__ __forceinline__ void soa_ring_cp_arrive(uint32_t bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" ::"r"(bar) : "memory");
}
static __device__ __forceinline__ void soa_ring_wait(uint32_t bar, uint32_t parity) {
    asm volatile("{\n\t.reg .pred p;\n\tSOA_RING_WAIT:\n\t"
                 "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n\t"
                 "@!p bra SOA_RING_WAIT;\n\t}\n" ::"r"(bar), "r"(parity) : "memory");
}
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
static __device__ __forceinline__ float soa_gemm_half_lo(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) (w & 0xffffu))); }
static __device__ __forceinline__ float soa_gemm_half_hi(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) (w >> 16))); }

// ---------------------------------------------------------------- swizzles (64-B rows)
// chunk' = chunk ^ ((row >> 1) & 3): any 8 consecutive rows (aligned to 8) at a fixed chunk land
// in 8 distinct 16-byte bank groups -> ldmatrix and cp.async stores are conflict-free.
static __device__ __forceinline__ int soa_gemm_sw_off(int row, int kc) { return row * SOA_GEMM_BK + 16 * (kc ^ ((row >> 1) & 3)); }
static __device__ __forceinline__ int soa_gemm_sx_off(int tok, int kc) { return SOA_GEMM_SW_BYTES + tok * SOA_GEMM_BK + 16 * (kc ^ ((tok >> 1) & 3)); }
static __device__ __forceinline__ int soa_gemm_sdx_off(int j, int tok) { return SOA_GEMM_SW_BYTES + SOA_GEMM_SX_BYTES + (j * SOA_GEMM_BM + tok) * 4; }
// W scales: row r has 16 halves = 8 words (one word = the 2 blocks of one stage) in 2 chunks;
// chunk' = chunk ^ ((r >> 2) & 1) makes 8 consecutive rows hit 8 distinct banks.
static __device__ __forceinline__ int soa_gemm_sdw_off(int dslot, int row, int word) {
    const int c = word >> 2, w = word & 3;
    return SOA_GEMM_SDW_BASE + dslot * SOA_GEMM_SDW_SLOT_BYTES + row * SOA_GEMM_SDW_ROW_BYTES + 16 * (c ^ ((row >> 2) & 1)) + 4 * w;
}
static __device__ __forceinline__ int soa_gemm_stage_base(int slot) { return slot * SOA_GEMM_STAGE_BYTES; }

// ---------------------------------------------------------------- fragment maps
// mma.m16n8k32.row.col s8: A = 16 weight rows x 32 k, B = 32 k x 8 tokens.
// ldmatrix.x4 lane l gives the row address of matrix l>>3, row l&7.
// A: matrix q -> rows 8*(q&1), k bytes 16*(q>>1)  => regs a0..a3 in mma order.
static __device__ __forceinline__ int soa_gemm_a_ldsm_off(int warp_n, int mi, int j, int lane) {
    const int row = warp_n * SOA_GEMM_WN + 16 * mi + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int kc  = 2 * j + (lane >> 4);
    return soa_gemm_sw_off(row, kc);
}
// B (one ldmatrix.x4 per n8 pair p): matrix q -> tokens 8*(q>>1), k bytes 16*(q&1)
//   => reg q goes to b[2p + (q>>1)][q & 1]
static __device__ __forceinline__ int soa_gemm_b_ldsm_off(int warp_m, int p, int j, int lane) {
    const int tok = warp_m * SOA_GEMM_WM + 16 * p + 8 * (lane >> 4) + (lane & 7);
    const int kc  = 2 * j + ((lane >> 3) & 1);
    return soa_gemm_sx_off(tok, kc);
}
static __device__ __forceinline__ int soa_gemm_b_reg_ni(int p, int q) { return 2 * p + (q >> 1); }
static __device__ __forceinline__ int soa_gemm_b_reg_hi(int q) { return q & 1; }
// W-scale word for the stage: rows g and g+8 of tile mi
static __device__ __forceinline__ int soa_gemm_dw_row(int warp_n, int mi, int h, int lane) { return warp_n * SOA_GEMM_WN + 16 * mi + (lane >> 2) + 8 * h; }
// X-scale float2 (tokens 2t, 2t+1 of tile ni)
static __device__ __forceinline__ int soa_gemm_dx_tok(int warp_m, int ni, int lane) { return warp_m * SOA_GEMM_WM + 8 * ni + 2 * (lane & 3); }
// accumulator r of (mi, ni): c0,c1 row g; c2,c3 row g+8; c0,c2 token 2t; c1,c3 token 2t+1
static __device__ __forceinline__ int soa_gemm_acc_h(int r) { return r >> 1; }
static __device__ __forceinline__ int soa_gemm_acc_tk(int r) { return r & 1; }
static __device__ __forceinline__ int soa_gemm_out_row(int warp_n, int mi, int r, int lane) { return warp_n * SOA_GEMM_WN + 16 * mi + (lane >> 2) + 8 * soa_gemm_acc_h(r); }
static __device__ __forceinline__ int soa_gemm_out_tok(int warp_m, int ni, int r, int lane) { return warp_m * SOA_GEMM_WM + 8 * ni + 2 * (lane & 3) + soa_gemm_acc_tk(r); }

// ---------------------------------------------------------------- split-K (fixed, documented order)
// K is cut in DG_K = 512 groups; split z owns groups [z*G/S, (z+1)*G/S). Each split accumulates
// from 0 in ascending K-block; the S partials are folded left to right: ((p0 + p1) + p2) + ...
static __device__ __forceinline__ int soa_gemm_split_g0(int z, int S, int G) { return (z * G) / S; }

#endif // SOA_GEMM_DEVICE_CODE

// ---------------------------------------------------------------- the GEMM kernel
// grid.x = tiles (raster: see wfast), grid.y = K splits. Y: [S][M][N] fp32 (S == 1: dst itself).
// M is the padded token count (multiple of SOA_GEMM_BM); only rows < m_valid are stored to Y.
// PLANT: 1 skips K-block 1 (global index) -> the planted-bug build must fail every test.
//        2 (RING only) releases each slot before its ldmatrix -> warps read refilled slots, tests must fail.
//        3 (RING only) signals the full barrier with a plain arrive right after issuing the copies, without
//          tracking their completion -> warps read slots before they land, tests must fail under STALL.
// DUAL: gate/up dual tile with the swiglu X emit for ffn_down (W = gate, W2 = up, N = FFN width,
// S == 1; Y unused, emit_xq/emit_xd receive the fixture-B image of silu(gate)*up).
// RING: the mbarrier ring main loop (SOA_RING_*), bitwise to the CTA-barrier loop; SOA_RING_SMEM_BYTES of smem.
// STALL (RING only): the debug stall described at SOA_RING_SMEM_BYTES.
template <int PLANT, bool DUAL = false, bool RING = false, bool STALL = false>
static __global__ void __launch_bounds__(SOA_GEMM_NTHREADS, 1)
mmq_soa_gemm_kernel(const char * __restrict__ W, const int8_t * __restrict__ Xq,
                    const float * __restrict__ Xd, float * __restrict__ Y, int M, int m_valid, int N, int K, int S,
                    size_t row_bytes, int wfast_max_k,
                    const char * __restrict__ W2 = nullptr, int8_t * __restrict__ emit_xq = nullptr,
                    float * __restrict__ emit_xd = nullptr) {
#ifdef SOA_GEMM_DEVICE_CODE
    extern __shared__ __align__(128) uint8_t smem[];
    const uint32_t sbase = (uint32_t) __cvta_generic_to_shared(smem);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_n = warp % SOA_GEMM_WARPS_N, warp_m = warp / SOA_GEMM_WARPS_N;
    const int tiles_m = M / SOA_GEMM_BM, tiles_n = N / (DUAL ? SOA_DUAL_BN : SOA_GEMM_BN);
    // Tile order only (each output's K chain is unchanged): weight tile fastest when K is short, token tile
    // fastest otherwise. Measured at the 600 W cap on sm_120: weight-fastest is 1.5-3% faster for K = 5120
    // and ~1% slower for K = 17408 (ffn_down).
    // wfast_max_k is 0 where L2 cannot hold the weight bytes one token tile sweeps (see soa_gemm_wfast_max_k).
    const bool wfast = K <= wfast_max_k;
    int tm = wfast ? blockIdx.x / tiles_n : blockIdx.x % tiles_m;
    int tn = wfast ? blockIdx.x % tiles_n : blockIdx.x / tiles_m;
    // DUAL: the grouped raster for every K on sm_120; GB10 (wfast_max_k == 0) runs it token-tile fastest too.
    if (DUAL && wfast_max_k != 0) {
        // Weight tile fastest inside two column halves, each spanning the weight bytes of one
        // plain gate GEMM: across the full dual width a wave would stream twice the weight bytes
        // per token tile and miss L2 (measured 1.41x slower than the two GEMMs at F = 17408).
        const int raster_g = (tiles_n + 1) / 2;
        const int grp = blockIdx.x / (raster_g * tiles_m);
        const int gw  = min(raster_g, tiles_n - grp * raster_g);
        const int r   = blockIdx.x - grp * raster_g * tiles_m;
        tm = r / gw;
        tn = grp * raster_g + r % gw;
    }
    const int z = blockIdx.y;
    const int n0 = tn * (DUAL ? SOA_DUAL_BN : SOA_GEMM_BN), m0 = tm * SOA_GEMM_BM;
    const int G = K / SOA_GEMM_DG_K;
    const int g0 = soa_gemm_split_g0(z, S, G), g1 = soa_gemm_split_g0(z + 1, S, G);
    const int s_begin = g0 * SOA_GEMM_DG_STAGES;           // global stage index of local stage 0
    const int nst = (g1 - g0) * SOA_GEMM_DG_STAGES;

    // SoA W: qs of tile-local row r at W + (n0 + r)*row_bytes, d section at + K bytes.
    // row_bytes % 16 == 0 and K % 16 == 0, so every 16-B cp.async chunk is aligned.
    // DUAL: tile-local rows [0, 128) are gate rows n0.., rows [128, 256) the same up rows (W2).
    const char * Wt = W + (size_t) n0 * row_bytes;
    const char * Wt2 = DUAL ? W2 + (size_t) n0 * row_bytes : Wt;
    const int8_t * Xt = Xq + (size_t) m0 * K;
    const float * Xdt = Xd + m0;

    constexpr int W_CHUNKS_PER_THREAD  = SOA_GEMM_SW_BYTES / 16 / SOA_GEMM_NTHREADS;         // 4
    constexpr int X_CHUNKS_PER_THREAD  = SOA_GEMM_SX_BYTES / 16 / SOA_GEMM_NTHREADS;          // 2
    constexpr int DX_CHUNK_THREADS     = SOA_GEMM_SDX_BYTES / 16;                             // 64
    constexpr int DW_CHUNKS_PER_THREAD = SOA_GEMM_SDW_SLOT_BYTES / 16 / SOA_GEMM_NTHREADS;    // 2
    // DUAL picks the gate (Wt) or up (Wt2) base from the chunk iteration alone, so the first
    // half of the iterations must cover exactly the 128 gate rows (row = c >> 2 / c >> 1 below)
    static_assert(SOA_GEMM_BK / 16 == 4 && W_CHUNKS_PER_THREAD % 2 == 0 &&
                  SOA_GEMM_NTHREADS * (W_CHUNKS_PER_THREAD / 2) / 4 == SOA_DUAL_BN, "dual W loader: gate/up row split");
    static_assert(SOA_GEMM_SDW_ROW_BYTES / 16 == 2 && DW_CHUNKS_PER_THREAD % 2 == 0 &&
                  SOA_GEMM_NTHREADS * (DW_CHUNKS_PER_THREAD / 2) / 2 == SOA_DUAL_BN, "dual W d loader: gate/up row split");

    // stage ls into stage slot `slot` (ls % SOA_GEMM_STAGES)
    auto load_stage = [&](int ls, int slot) {
        const int s = s_begin + ls;
        const uint32_t st = sbase + soa_gemm_stage_base(slot);
        const int k0 = s * SOA_GEMM_BK;
#pragma unroll
        for (int i = 0; i < W_CHUNKS_PER_THREAD; i++) {
            const int c = tid + SOA_GEMM_NTHREADS * i;        // chunk index
            const int row = c >> 2, kc = c & 3;                // row segment 64 B = 4 consecutive tids
            // DUAL: chunks i < 2 cover rows 0..127 (gate), i >= 2 rows 128..255 (up)
            const char * wsrc = DUAL ? (i < W_CHUNKS_PER_THREAD / 2 ? Wt : Wt2) + (size_t) (row & (SOA_DUAL_BN - 1)) * row_bytes
                                     : Wt + (size_t) row * row_bytes;
            soa_gemm_cp_async16(st + soa_gemm_sw_off(row, kc), wsrc + k0 + 16 * kc);
        }
#pragma unroll
        for (int i = 0; i < X_CHUNKS_PER_THREAD; i++) {
            const int c = tid + SOA_GEMM_NTHREADS * i;
            const int row = c >> 2, kc = c & 3;
            soa_gemm_cp_async16(st + soa_gemm_sx_off(row, kc), Xt + (size_t) row * K + k0 + 16 * kc);
        }
        if (tid < DX_CHUNK_THREADS) {
            // X d: blocks kb0+(0..1) of tokens m0 + 4*(tid&31) .. +3, block-major fp32 [kb][M]
            const int kb0 = s * SOA_GEMM_KB_STAGE;
            soa_gemm_cp_async16(st + soa_gemm_sdx_off(tid >> 5, 4 * (tid & 31)), Xdt + (size_t) (kb0 + (tid >> 5)) * M + 4 * (tid & 31));
        }
        if (ls % SOA_GEMM_DG_STAGES == 0) {
            const int dslot = (ls / SOA_GEMM_DG_STAGES) % SOA_GEMM_DG_SLOTS;
            const int g = s / SOA_GEMM_DG_STAGES;
            // W d: chunk c covers tile-local row c>>1's halves [16*g + 8*(c&1) .. +7], i.e. bytes
            // [32*g + 16*(c&1) .. +15] of that row's d section (row base + K).
#pragma unroll
            for (int i = 0; i < DW_CHUNKS_PER_THREAD; i++) {
                const int c = tid + SOA_GEMM_NTHREADS * i;
                const int row = c >> 1, hc = c & 1;
                // DUAL: chunk i == 0 covers rows 0..127 (gate), i == 1 rows 128..255 (up)
                const char * wsrc = DUAL ? (i < DW_CHUNKS_PER_THREAD / 2 ? Wt : Wt2) + (size_t) (row & (SOA_DUAL_BN - 1)) * row_bytes
                                         : Wt + (size_t) row * row_bytes;
                soa_gemm_cp_async16(sbase + soa_gemm_sdw_off(dslot, row, 4 * hc), wsrc + K + 32 * g + 16 * hc);
            }
        }
    };

    float acc[SOA_GEMM_MI][SOA_GEMM_NI][4];
#pragma unroll
    for (int mi = 0; mi < SOA_GEMM_MI; mi++)
#pragma unroll
        for (int ni = 0; ni < SOA_GEMM_NI; ni++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[mi][ni][r] = 0.0f;

    if constexpr (!RING) {
#pragma unroll
    for (int ls = 0; ls < SOA_GEMM_STAGES - 1; ls++) {
        if (ls < nst) load_stage(ls, ls % SOA_GEMM_STAGES);
        soa_gemm_cp_async_commit();
    }

    for (int it = 0; it < nst; it++) {
        soa_gemm_cp_async_wait<SOA_GEMM_STAGES - 2>();
        __syncthreads();
        {
            const int ls = it + SOA_GEMM_STAGES - 1;
            if (ls < nst) load_stage(ls, ls % SOA_GEMM_STAGES);
            soa_gemm_cp_async_commit();
        }

        const uint32_t st = sbase + soa_gemm_stage_base(it % SOA_GEMM_STAGES);
        const int dslot = (it / SOA_GEMM_DG_STAGES) % SOA_GEMM_DG_SLOTS;
        const int dword = it % SOA_GEMM_DG_STAGES;

        uint32_t dwv[SOA_GEMM_MI][2];  // half2: low = block 2*dword, high = block 2*dword+1 of the group
#pragma unroll
        for (int mi = 0; mi < SOA_GEMM_MI; mi++)
#pragma unroll
            for (int h = 0; h < 2; h++)
                dwv[mi][h] = soa_gemm_lds_u32(sbase + soa_gemm_sdw_off(dslot, soa_gemm_dw_row(warp_n, mi, h, lane), dword));

#pragma unroll
        for (int j = 0; j < SOA_GEMM_KB_STAGE; j++) {
            const int kbg = (s_begin + it) * SOA_GEMM_KB_STAGE + j;
            if (PLANT == 1 && kbg == 1) continue;  // planted bug: verification must fail

            uint32_t b[SOA_GEMM_NI][2];
#pragma unroll
            for (int p = 0; p < SOA_GEMM_NI / 2; p++) {
                uint32_t r[4];
                soa_gemm_ldsm_x4(r[0], r[1], r[2], r[3], st + soa_gemm_b_ldsm_off(warp_m, p, j, lane));
#pragma unroll
                for (int q = 0; q < 4; q++) b[soa_gemm_b_reg_ni(p, q)][soa_gemm_b_reg_hi(q)] = r[q];
            }
            float2 dx[SOA_GEMM_NI];
#pragma unroll
            for (int ni = 0; ni < SOA_GEMM_NI; ni++) dx[ni] = soa_gemm_lds_f2(st + soa_gemm_sdx_off(j, soa_gemm_dx_tok(warp_m, ni, lane)));

#pragma unroll
            for (int mi = 0; mi < SOA_GEMM_MI; mi++) {
                uint32_t a[4];
                soa_gemm_ldsm_x4(a[0], a[1], a[2], a[3], st + soa_gemm_a_ldsm_off(warp_n, mi, j, lane));
                float dw[2];
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    dw[h] = j == 0 ? soa_gemm_half_lo(dwv[mi][h]) : soa_gemm_half_hi(dwv[mi][h]);
                }
#pragma unroll
                for (int ni = 0; ni < SOA_GEMM_NI; ni++) {
                    int d[4];
                    soa_gemm_mma_s8(d, a, b[ni][0], b[ni][1]);
#pragma unroll
                    for (int r = 0; r < 4; r++) {
                        const int h = soa_gemm_acc_h(r);
                        // MMQ's per-block chain: acc = RN(float(dot) * RN(dw*dx) + acc); float(dot) is exact
                        const float fdot = __int2float_rn(d[r]);
                        const float p    = __fmul_rn(dw[h], soa_gemm_acc_tk(r) ? dx[ni].y : dx[ni].x);
                        acc[mi][ni][r] = __fmaf_rn(fdot, p, acc[mi][ni][r]);
                    }
                }
            }
        }
    }
    soa_gemm_cp_async_wait<0>();
    } else {
#ifdef SOA_RING_DEVICE_CODE
        constexpr int NS = SOA_GEMM_STAGES, RD = 1;  // slots, drift in stages
        __shared__ alignas(8) uint64_t ring_bar[2 * NS];
        const uint32_t bar_full = (uint32_t) __cvta_generic_to_shared(ring_bar), bar_empty = bar_full + 8 * NS;
        if (tid == 0) {
#pragma unroll
            for (int s = 0; s < NS; s++) {
                soa_ring_init(bar_full + 8 * s, SOA_GEMM_NTHREADS);
                soa_ring_init(bar_empty + 8 * s, SOA_GEMM_NTHREADS);
            }
        }
        __syncthreads();

        auto load_ring = [&](int ls, int slot) {
            load_stage(ls, slot);
            if (PLANT == 3) {
                soa_ring_arrive(bar_full + 8 * slot);
            } else {
                soa_ring_cp_arrive(bar_full + 8 * slot);
            }
        };

#pragma unroll
        for (int ls = 0; ls < NS - 1 - RD; ls++) {
            if (ls < nst) load_ring(ls, ls);
        }
        // Slot / parity bookkeeping. ptxas allocates the two instantiations differently: counters carried across
        // iterations spill inside the dual kernel's loop, counters derived from it inside the plain kernel's
        // (GB10 SASS), so each instantiation takes the form that keeps its loop free of local-memory traffic.
        int k_cs = 0, k_rs = NS - 1, k_ps = NS - 1 - RD;
        uint32_t k_cph = 0, k_pph = 0;
#pragma unroll 1
        for (int it = 0; it < nst; it++) {
            int cs, rs, ps;      // slots of stages it, it - 1, it + NS - 1 - RD (= slot of stage it - 1 - RD)
            uint32_t cph, eph;   // parities: fill of stage it, release of stage it - 1 - RD
            if constexpr (DUAL) {
                cs  = it % NS;
                cph = (uint32_t) (it / NS) & 1u;
                rs  = cs == 0 ? NS - 1 : cs - 1;
                ps  = cs + NS - 1 - RD >= NS ? cs - 1 - RD : cs + NS - 1 - RD;
                eph = cs + NS - 1 - RD >= NS ? cph : cph ^ 1u;
            } else {
                cs = k_cs; rs = k_rs; ps = k_ps; cph = k_cph; eph = k_pph ^ 1u;
            }
            if (PLANT != 2 && it > 0) soa_ring_arrive(bar_empty + 8 * rs);
            if (it + NS - 1 - RD < nst) {
                if (it + NS - 1 - RD >= NS) soa_ring_wait(bar_empty + 8 * ps, eph);
                if constexpr (STALL) {
                    if (warp == (int) (blockIdx.x % SOA_GEMM_NWARPS)) __nanosleep(20000);
                }
                load_ring(it + NS - 1 - RD, ps);
            }
            soa_ring_wait(bar_full + 8 * cs, cph);
            if (PLANT == 2) soa_ring_arrive(bar_empty + 8 * cs);
            if constexpr (STALL) {
                if (warp == (int) (blockIdx.x % SOA_GEMM_NWARPS)) __nanosleep(20000);
            }

            const uint32_t st = sbase + soa_gemm_stage_base(cs);
            const int dslot = (it / SOA_GEMM_DG_STAGES) % SOA_GEMM_DG_SLOTS;
            const int dword = it % SOA_GEMM_DG_STAGES;
            uint32_t dwv[SOA_GEMM_MI][2];
#pragma unroll
            for (int mi = 0; mi < SOA_GEMM_MI; mi++)
#pragma unroll
                for (int h = 0; h < 2; h++)
                    dwv[mi][h] = soa_gemm_lds_u32(sbase + soa_gemm_sdw_off(dslot, soa_gemm_dw_row(warp_n, mi, h, lane), dword));

#pragma unroll
            for (int j = 0; j < SOA_GEMM_KB_STAGE; j++) {
                const int kbg = (s_begin + it) * SOA_GEMM_KB_STAGE + j;
                if (PLANT == 1 && kbg == 1) continue;

                uint32_t b[SOA_GEMM_NI][2];
#pragma unroll
                for (int p = 0; p < SOA_GEMM_NI / 2; p++) {
                    uint32_t r[4];
                    soa_gemm_ldsm_x4(r[0], r[1], r[2], r[3], st + soa_gemm_b_ldsm_off(warp_m, p, j, lane));
#pragma unroll
                    for (int q = 0; q < 4; q++) b[soa_gemm_b_reg_ni(p, q)][soa_gemm_b_reg_hi(q)] = r[q];
                }
                float2 dx[SOA_GEMM_NI];
#pragma unroll
                for (int ni = 0; ni < SOA_GEMM_NI; ni++) dx[ni] = soa_gemm_lds_f2(st + soa_gemm_sdx_off(j, soa_gemm_dx_tok(warp_m, ni, lane)));

#pragma unroll
                for (int mi = 0; mi < SOA_GEMM_MI; mi++) {
                    uint32_t a[4];
                    soa_gemm_ldsm_x4(a[0], a[1], a[2], a[3], st + soa_gemm_a_ldsm_off(warp_n, mi, j, lane));
                    float dw[2];
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        dw[h] = j == 0 ? soa_gemm_half_lo(dwv[mi][h]) : soa_gemm_half_hi(dwv[mi][h]);
                    }
#pragma unroll
                    for (int ni = 0; ni < SOA_GEMM_NI; ni++) {
                        int d[4];
                        soa_gemm_mma_s8(d, a, b[ni][0], b[ni][1]);
#pragma unroll
                        for (int r = 0; r < 4; r++) {
                            const int h = soa_gemm_acc_h(r);
                            const float fdot = __int2float_rn(d[r]);
                            const float p    = __fmul_rn(dw[h], soa_gemm_acc_tk(r) ? dx[ni].y : dx[ni].x);
                            acc[mi][ni][r] = __fmaf_rn(fdot, p, acc[mi][ni][r]);
                        }
                    }
                }
            }
            if constexpr (!DUAL) {
                k_rs = k_cs;
                if (++k_cs == NS) { k_cs = 0; k_cph ^= 1u; }
                if (++k_ps == NS) { k_ps = 0; k_pph ^= 1u; }
            }
        }
#else
        NO_DEVICE_CODE;
#endif // SOA_RING_DEVICE_CODE
    }

    if constexpr (DUAL) {
        // Gate/up dual tile + swiglu emit. The CTA's 256 weight rows are 128 gate rows (warps
        // warp_n 0-1) and the same 128 up rows (warp_n 2-3), so S == 1 and every accumulator is
        // the value the separate gate / up GEMMs would store. The up warps hand their values to
        // the gate warps through smem; the gate warps apply quantize_row_q8_x_fxb<true>'s math
        // (v = silu(gate)*up, amax fmaxf tree, d_inv = 127/amax, q = roundf(v*d_inv),
        // d = 1/d_inv, amax == 0 -> q = 0, d = 0) per 32-column block, so Xq/Xd are bitwise the
        // swiglu quantizer's output. Neither f32 gate nor up is written.
        // Lane mapping (m16n8k32 accumulators): lane = 4*g + t; g owns columns 16*mi + 8*h + g of
        // the warp's 64 columns, t owns tokens 8*ni + 2*t + tk; r = 2*h + tk. A 32-column block
        // (mi = 2b, 2b+1) lives in the 8 lanes sharing t, so the amax butterfly is xor 4, 8, 16.
        float  * sU = (float *) smem;                                   // [BM][SOA_DUAL_SU_STRIDE]
        int8_t * sQ = (int8_t *) (smem + SOA_DUAL_SU_BYTES);            // [BM][SOA_DUAL_SQ_STRIDE]
        const int t2 = lane & 3, g4 = lane >> 2;
        const int wcol = (warp_n & 1) * SOA_GEMM_WN;                     // column base of this warp
        __syncthreads();  // every warp is done reading the stage ring
        if (warp_n >= 2) {
#pragma unroll
            for (int mi = 0; mi < SOA_GEMM_MI; mi++)
#pragma unroll
                for (int ni = 0; ni < SOA_GEMM_NI; ni++)
#pragma unroll
                    for (int r = 0; r < 4; r++) {
                        const int col = wcol + 16 * mi + 8 * soa_gemm_acc_h(r) + g4;
                        const int tok = soa_gemm_out_tok(warp_m, ni, r, lane);
                        sU[tok * SOA_DUAL_SU_STRIDE + col] = acc[mi][ni][r];
                    }
        }
        __syncthreads();
        if (warp_n < 2) {
#pragma unroll
            for (int ni = 0; ni < SOA_GEMM_NI; ni++) {
#pragma unroll
                for (int tk = 0; tk < 2; tk++) {
                    const int tok = warp_m * SOA_GEMM_WM + 8 * ni + 2 * t2 + tk;
                    float vals[SOA_GEMM_MI][2];
#pragma unroll
                    for (int mi = 0; mi < SOA_GEMM_MI; mi++)
#pragma unroll
                        for (int h = 0; h < 2; h++) {
                            const int col = wcol + 16 * mi + 8 * h + g4;
                            vals[mi][h] = ggml_cuda_op_silu_single(acc[mi][ni][2 * h + tk]) * sU[tok * SOA_DUAL_SU_STRIDE + col];
                        }
#pragma unroll
                    for (int b = 0; b < SOA_GEMM_MI / 2; b++) {
                        // seeded with 0 like the quantizer: fmaxf drops NaN, so an all-NaN block gives amax = 0
                        float amax = fmaxf(0.0f, fmaxf(fmaxf(fabsf(vals[2 * b][0]), fabsf(vals[2 * b][1])),
                                                       fmaxf(fabsf(vals[2 * b + 1][0]), fabsf(vals[2 * b + 1][1]))));
#pragma unroll
                        for (int off = 4; off <= 16; off <<= 1) {
                            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                        }
                        const float d_inv = 127.0f / amax;
#pragma unroll
                        for (int mi = 2 * b; mi < 2 * b + 2; mi++)
#pragma unroll
                            for (int h = 0; h < 2; h++) {
                                const int col = wcol + 16 * mi + 8 * h + g4;
                                sQ[tok * SOA_DUAL_SQ_STRIDE + col] =
                                    amax == 0.0f ? (int8_t) 0 : (int8_t) roundf(vals[mi][h] * d_inv);
                            }
                        if (g4 == 0) {
                            emit_xd[(size_t) ((n0 + wcol) / SOA_GEMM_QK + b) * M + m0 + tok] =
                                amax == 0.0f ? 0.0f : 1.0f / d_inv;
                        }
                    }
                }
            }
        }
        __syncthreads();
        // Xq rows of this tile: 128 tokens x 128 contiguous bytes, 16-B vector stores
#pragma unroll
        for (int i = 0; i < SOA_GEMM_BM * SOA_DUAL_BN / 16 / SOA_GEMM_NTHREADS; i++) {
            const int c = tid + SOA_GEMM_NTHREADS * i;
            const int tok = c / (SOA_DUAL_BN / 16), ch = c % (SOA_DUAL_BN / 16);
            *(int4 *) (emit_xq + (size_t) (m0 + tok) * N + n0 + 16 * ch) =
                *(const int4 *) (sQ + tok * SOA_DUAL_SQ_STRIDE + 16 * ch);
        }
    } else {
        float * Yz = Y + (size_t) z * M * N;
#pragma unroll
        for (int mi = 0; mi < SOA_GEMM_MI; mi++)
#pragma unroll
            for (int ni = 0; ni < SOA_GEMM_NI; ni++)
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    const int n = n0 + soa_gemm_out_row(warp_n, mi, r, lane);
                    const int m = m0 + soa_gemm_out_tok(warp_m, ni, r, lane);
                    if (m < m_valid) {
                        Yz[(size_t) m * N + n] = acc[mi][ni][r];
                    }
                }
    }
#else
    GGML_UNUSED_VARS(W, Xq, Xd, Y, M, m_valid, N, K, S, row_bytes, wfast_max_k, W2, emit_xq, emit_xd);
    NO_DEVICE_CODE;
#endif // SOA_GEMM_DEVICE_CODE
}

// fixed-order split fold: y = ((p0 + p1) + p2) + ...; split z's partials start at ws + z*stride4
static __global__ void mmq_soa_reduce(const float4 * __restrict__ ws, float4 * __restrict__ y, size_t mn4, size_t stride4, int S) {
#ifdef SOA_GEMM_DEVICE_CODE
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
#endif // SOA_GEMM_DEVICE_CODE
}

// ---------------------------------------------------------------- X quantizer (D4 math, fixture-B layout)
// One 256-thread block covers 32 (token, 32-block) pairs, 8 lanes per pair. Output:
//   Xq[m*K + 32*b .. +31], Xd[b*M + m]  (fp32). Rows m >= m_valid (the padding up to a multiple of
//   SOA_GEMM_BM) are written as q = 0, d = 0 without reading x.
// Identical int8 q and fp32 d to quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4> (quantize.cu):
// d_inv = 127/amax, q = roundf(x*d_inv) (half away from zero), d = 1/d_inv; amax == 0 -> q = 0, d = 0
// (the D4 GPU kernel gets there via x*inf = NaN -> cvt -> 0 and 1/inf = 0).
// With swiglu = true, x is the gate row and up the matching up row; xi = silu(xi)*ui
// before the amax, exactly as quantize_mmq_q8_1<..., true> (quantize.cu:506-513), so
// the quantized values are bitwise identical to the fused MMQ path's q8_1 bytes.
template <bool swiglu = false>
static __global__ void quantize_row_q8_x_fxb(const float * __restrict__ x, int8_t * __restrict__ xq,
                                             float * __restrict__ xd, int K, int M, int m_valid,
                                             const float * __restrict__ up = nullptr) {
#ifdef SOA_GEMM_DEVICE_CODE
    const int m = blockIdx.x;                          // one token per block.x
    const int b = blockIdx.y * 32 + (threadIdx.x >> 3); // one 32-block per 8-lane group
    if (b >= K / 32) {
        return;
    }
    const int lane = threadIdx.x & 7;
    if (m >= m_valid) {
        ((char4 *) (xq + (size_t) m * K + b * SOA_GEMM_QK))[lane] = make_char4(0, 0, 0, 0);
        if (lane == 0) {
            xd[(size_t) b * M + m] = 0.0f;
        }
        return;
    }
    // shuffle partner set of this 8-lane group within its warp
    const unsigned smask = 0xFFu << (8 * ((threadIdx.x & 31) >> 3));
    const float * xr = x + (size_t) m * K + b * SOA_GEMM_QK;

    float xi[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        xi[i] = xr[lane * 4 + i];
        if constexpr (swiglu) {
            xi[i] = ggml_cuda_op_silu_single(xi[i]) * up[(size_t) m * K + b * SOA_GEMM_QK + lane * 4 + i];
        }
        amax = fmaxf(amax, fabsf(xi[i]));
    }
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(smask, amax, offset));
    }

    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = (int8_t) roundf(xi[0] * d_inv);
    q.y = (int8_t) roundf(xi[1] * d_inv);
    q.z = (int8_t) roundf(xi[2] * d_inv);
    q.w = (int8_t) roundf(xi[3] * d_inv);

    if (amax == 0.0f) {
        q = make_char4(0, 0, 0, 0);
    }
    ((char4 *) (xq + (size_t) m * K + b * SOA_GEMM_QK))[lane] = q;
    if (lane == 0) {
        xd[(size_t) b * M + m] = amax == 0.0f ? 0.0f : 1.0f / d_inv;
    }
#else
    GGML_UNUSED_VARS(x, xq, xd, K, M, m_valid, up);
    NO_DEVICE_CODE;
#endif // SOA_GEMM_DEVICE_CODE
}

// ---------------------------------------------------------------- host launcher

// Weight-tile-fastest raster bound. GB10 (24 MB L2, ~240 GB/s DRAM shared with the CPU): a token tile's sweep
// over the weight tiles misses L2 for every production shape, so each of the M/128 token tiles would re-read
// the whole weight from DRAM; token-tile-fastest keeps the X image in L2 and reads each weight tile once.
static int soa_gemm_wfast_max_k(int device) {
    return ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_DGX_SPARK ? 0 : SOA_GEMM_WFAST_MAX_K;
}

// Bandwidth the split-K fold traffic is charged at. GB10 folds at DRAM speed (~0.2 TB/s, shared with the CPU):
// at the sm_120 figure it picks splits whose fold costs more than the waves they save (5120 x 6144 at 1024
// tokens: S = 3, 28% slower than S = 1). Full 2048-token slices keep the split choice the path was validated with.
static double soa_gemm_fold_bw(int device, int split_m) {
    return ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_DGX_SPARK && split_m < SOA_GEMM_SLICE_M ? 0.2e12 : 1.5e12;
}

// The mbarrier-ring main loop (bitwise to the CTA-barrier loop) runs for padded slices of at least
// ggml_cuda_soa_ring_min_m(cc) tokens (gemm-ring-gate.h: GB10 1024, sm_120 256, other archs never).
// GGML_CUDA_GEMM_RING=0 keeps the CTA-barrier loop everywhere.
static_assert(GGML_CUDA_RING_GATE_CC_GB10 == GGML_CUDA_CC_DGX_SPARK && GGML_CUDA_RING_GATE_CC_SM120 == GGML_CUDA_CC_BLACKWELL,
              "gemm-ring-gate.h cc literals must match common.cuh");
static_assert(GGML_CUDA_RING_GATE_MIN_ARCH == GGML_CUDA_CC_HOPPER, "gemm-ring-gate.h ring arch must match the device guard");
static bool soa_gemm_ring(int device, int M) {
    static const bool off = ggml_cuda_gemm_ring_env_off(getenv("GGML_CUDA_GEMM_RING"));
    const int cc = ggml_cuda_info().devices[device].cc;
    return !off && ggml_cuda_ring_compiled(ggml_cuda_highest_compiled_arch(cc)) && M >= ggml_cuda_soa_ring_min_m(cc);
}
// GGML_CUDA_RING_DEBUG_STALL=1 (ctest only) launches the ring kernels' STALL twins
static bool soa_gemm_ring_stall() {
    static const bool on = []() {
        const char * env = getenv("GGML_CUDA_RING_DEBUG_STALL");
        return env != nullptr && atoi(env) != 0;
    }();
    return on;
}

// split choice: minimise waves * K-per-split + fold traffic (fixture's wave model)
static int mmq_soa_gemm_choose_split(int M, int N, int K, int nsm, double fold_bw) {
    const int tiles = (M / SOA_GEMM_BM) * (N / SOA_GEMM_BN), G = K / SOA_GEMM_DG_K;
    const double per_sm_ops = 1071e12 / 188.0 * 0.65;
    const double t_group = 2.0 * SOA_GEMM_BN * SOA_GEMM_BM * SOA_GEMM_DG_K / per_sm_ops;
    int best = 1;
    double best_t = 1e30;
    for (int S = 1; S <= 8 && S <= G; S++) {
        const double waves = std::ceil((double) tiles * S / nsm);
        const double per = std::ceil((double) G / S);
        double t = waves * per * t_group;
        if (S > 1) t += (S + 1) * 4.0 * M * N / fold_bw + 3e-6;
        if (t < best_t * 0.97) { best_t = t; best = S; }
    }
    return best;
}

bool ggml_cuda_soa_gemm_shape_ok(const ggml_tensor * src0, int64_t ne11) {
    if (src0->type != GGML_TYPE_Q8_0 || !ggml_cuda_q8_0_soa_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (cc != GGML_CUDA_CC_BLACKWELL && cc != GGML_CUDA_CC_DGX_SPARK) {
        return false;
    }
    // Below min_ne11 the SoA MMQ reader is faster. GB10, measured per Qwen3.8 weight shape against that reader
    // at 256..4096 tokens: the GEMM wins from 256 tokens for weights of 2048+ rows, while 1024-row weights
    // (K/V projections) lose at every size from 512, so they keep the 2048 they shipped with. sm_120 keeps 2048.
    static const int64_t min_ne11_env = []() {
        const char * env = getenv("GGML_CUDA_Q8_0_SOA_GEMM_MIN_NE11");
        return env ? (int64_t) std::atoll(env) : (int64_t) -1;
    }();
    const int64_t min_ne11 = min_ne11_env >= 0 ? min_ne11_env :
        cc == GGML_CUDA_CC_DGX_SPARK && src0->ne[1] >= 2048 ? (int64_t) SOA_GEMM_MIN_NE11_GB10 : (int64_t) 2048;
    // Not even the override pads a batch smaller than one token tile: decode, speculative verification and small
    // parallel batches stay on MMVQ/MMQ.
    if (ne11 < std::max(min_ne11, (int64_t) SOA_GEMM_BM)) {
        return false;
    }
    // Optional cap: above max_ne11 the SoA MMQ reader (bitwise to master MMQ) takes over.
    // Default unlimited; batches above SOA_GEMM_SLICE_M run as SOA_GEMM_SLICE_M-token slices.
    static const int64_t max_ne11 = []() {
        const char * env = getenv("GGML_CUDA_Q8_0_SOA_GEMM_MAX_NE11");
        return env ? (int64_t) std::atoll(env) : INT64_MAX;
    }();
    if (ne11 > max_ne11) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    const int64_t ne00 = src0->ne[0], ne01 = src0->ne[1];
    // GB10 pads a ragged token count to the next SOA_GEMM_BM (actual-server's prompt chunks are e.g. 2044 tokens);
    // sm_120 keeps whole token tiles.
    if (ne00 % 512 != 0 || ne01 % 256 != 0 || (cc != GGML_CUDA_CC_DGX_SPARK && ne11 % SOA_GEMM_BM != 0)) {
        return false;
    }
    if (ne00 / 32 > 1024) { // matches the SoA eligibility bound
        return false;
    }
    return true;
}

bool ggml_cuda_should_use_mmq_soa_gemm(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
                                       int64_t ne11) {
    if (!ggml_cuda_tensor_is_soa(src0)) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    // 2-D plain GEMM only: no channels/samples, contiguous src1/dst. mul_mat_id never reaches
    // the caller arm. SoA eligibility already guaranteed contiguous 2-D K % 256 == 0 weights.
    if (src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    // ne10 % 32 for the X quantizer.
    if (src1->ne[0] % 32 != 0) {
        return false;
    }
    return ggml_cuda_soa_gemm_shape_ok(src0, ne11);
}

// Kernel-launch core shared by the plain / pair / swiglu entries: X is already quantized
// (fixture-B layout) at xq/xd; enqueues the GEMM (and the split-K fold when S > 1, with a
// pool-allocated workspace that stays in scope until the reduce kernel has been enqueued).
// Batches above SOA_GEMM_SLICE_M tokens run as independent slices of at most this many rows,
// and every slice of such a batch, a shorter tail included, uses the split-K count of a full
// slice (split_m). A token's output then depends only on its own row at every batch size
// >= SOA_GEMM_SLICE_M; smaller batches choose the split from their own size.
static int64_t soa_gemm_pad_m(int64_t M) {
    return (M + SOA_GEMM_BM - 1) / SOA_GEMM_BM * SOA_GEMM_BM;
}

static int soa_gemm_split_m(int64_t M) {
    return (int) std::min<int64_t>(soa_gemm_pad_m(M), SOA_GEMM_SLICE_M);
}

static void ggml_cuda_mul_mat_soa_gemm_run(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                           float * y, const int8_t * xq, const float * xd,
                                           int M, int m_valid, int split_m, int N, int K, size_t row_bytes, int nsm,
                                           cudaStream_t stream) {
    const int S = mmq_soa_gemm_choose_split(split_m, N, K, nsm, soa_gemm_fold_bw(ctx.device, split_m));

    ggml_cuda_pool_alloc<float> ws_a(ctx.pool());
    float * ws = nullptr;
    if (S > 1) {
        ws_a.alloc((size_t) S * M * N);
        ws = ws_a.ptr;
        GGML_ASSERT(ws != nullptr);
    }

    dim3 grid((M / SOA_GEMM_BM) * (N / SOA_GEMM_BN), S);
    if (soa_gemm_ring(ctx.device, M) && soa_gemm_ring_stall()) {
        ctx.pf_fusion_counters[GGML_CUDA_PF_SOA_RING]++;
        CUDA_SET_SHARED_MEMORY_LIMIT((mmq_soa_gemm_kernel<GGML_CUDA_SOA_GEMM_PLANT, false, true, true>), SOA_RING_SMEM_BYTES);
        mmq_soa_gemm_kernel<GGML_CUDA_SOA_GEMM_PLANT, false, true, true><<<grid, SOA_GEMM_NTHREADS, SOA_RING_SMEM_BYTES, stream>>>(
            (const char *) src0->data, xq, xd, S == 1 ? y : ws, M, m_valid, N, K, S, row_bytes, soa_gemm_wfast_max_k(ctx.device));
    } else if (soa_gemm_ring(ctx.device, M)) {
        ctx.pf_fusion_counters[GGML_CUDA_PF_SOA_RING]++;
        CUDA_SET_SHARED_MEMORY_LIMIT((mmq_soa_gemm_kernel<GGML_CUDA_SOA_GEMM_PLANT, false, true>), SOA_RING_SMEM_BYTES);
        mmq_soa_gemm_kernel<GGML_CUDA_SOA_GEMM_PLANT, false, true><<<grid, SOA_GEMM_NTHREADS, SOA_RING_SMEM_BYTES, stream>>>(
            (const char *) src0->data, xq, xd, S == 1 ? y : ws, M, m_valid, N, K, S, row_bytes, soa_gemm_wfast_max_k(ctx.device));
    } else {
        CUDA_SET_SHARED_MEMORY_LIMIT(mmq_soa_gemm_kernel<GGML_CUDA_SOA_GEMM_PLANT>, SOA_GEMM_SMEM_BYTES);
        mmq_soa_gemm_kernel<GGML_CUDA_SOA_GEMM_PLANT><<<grid, SOA_GEMM_NTHREADS, SOA_GEMM_SMEM_BYTES, stream>>>(
            (const char *) src0->data, xq, xd, S == 1 ? y : ws, M, m_valid, N, K, S, row_bytes, soa_gemm_wfast_max_k(ctx.device));
    }
    CUDA_CHECK(cudaGetLastError());

    if (S > 1) {
        const size_t mn4 = (size_t) m_valid * N / 4;
        mmq_soa_reduce<<<(unsigned) ((mn4 + 255) / 256), 256, 0, stream>>>(
            (const float4 *) ws, (float4 *) y, mn4, (size_t) M * N / 4, S);
        CUDA_CHECK(cudaGetLastError());
    }
}

void ggml_cuda_mul_mat_soa_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    ggml_cuda_soa_count(ctx, GGML_CUDA_SOA_GEMM);

    const int64_t ne00 = src0->ne[0];  // K
    const int64_t ne01 = src0->ne[1];  // N
    const int64_t ne10 = src1->ne[0];  // K
    const int64_t ne11 = src1->ne[1];  // M
    GGML_ASSERT(ne00 == ne10);

    const int M = (int) ne11, N = (int) ne01, K = (int) ne00;
    const size_t row_bytes = (size_t) K / 32 * 34;

    cudaStream_t stream = ctx.stream();
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;

    // X quantization (SoA layout). Same int8 q and fp32 d as the D4 MMQ quantizer, so the
    // activation values MMQ would have used are unchanged; the GEMM is not bitwise on top of them.
    // Shared-cache arm (plain graph nodes only): a second SoA GEMM on the same src1 in this
    // evaluation reuses the published bytes (bitwise identical: pure function of bytes written
    // once, before the first consumer). Dedicated cudaMalloc buffer outside the LIFO VMM pool,
    // growth forbidden during CUDA graph capture (falls back to per-op pool scratch), grown
    // buffers retired -- same contract as mmq_shared_quant (mmq.cu).
    if (M > SOA_GEMM_SLICE_M) {
        ggml_cuda_pool_alloc<int8_t> xq_a(ctx.pool(),
            (size_t) SOA_GEMM_SLICE_M * K + (size_t) SOA_GEMM_SLICE_M * (K / 32) * sizeof(float));
        GGML_ASSERT(xq_a.ptr != nullptr);
        for (int m0 = 0; m0 < M; m0 += SOA_GEMM_SLICE_M) {
            const int Ms = std::min(SOA_GEMM_SLICE_M, M - m0);
            const int Msp = (int) soa_gemm_pad_m(Ms);
            int8_t * xq = xq_a.ptr;
            float  * xd = (float *) (xq + (size_t) Msp * K);
            quantize_row_q8_x_fxb<false><<<dim3((unsigned) Msp, (unsigned) ((K / 32 + 31) / 32)), 256, 0, stream>>>(
                (const float *) src1->data + (size_t) m0 * K, xq, xd, K, Msp, Ms);
            CUDA_CHECK(cudaGetLastError());
            ggml_cuda_mul_mat_soa_gemm_run(ctx, src0, (float *) dst->data + (size_t) m0 * N, xq, xd, Msp, Ms,
                                           soa_gemm_split_m(M), N, K, row_bytes, nsm, stream);
        }
        return;
    }

    auto & sq = ctx.soa_x_quant;
    const int Mp = (int) soa_gemm_pad_m(M);
    const size_t x_bytes = (size_t) Mp * K + (size_t) Mp * (K / 32) * sizeof(float);
    const bool cache_candidate = src1->op != GGML_OP_NONE && src1->buffer != nullptr &&
        ctx.curr_stream_no == 0 && !ctx.mul_mat_id_fallback_active;
    bool shared_quant_hit = false;
    if (cache_candidate && sq.src1 == src1 && sq.src1_data == src1->data &&
            sq.generation == ctx.soa_x_quant_generation && sq.buffer &&
            sq.ne10 == K && sq.ne11 == M) {
        shared_quant_hit = true;
        ctx.pf_fusion_counters[GGML_CUDA_PF_SOA_X_HIT]++;
    }
    bool shared_quant_publish = false;
    if (cache_candidate && !shared_quant_hit) {
        if (sq.buffer_size < x_bytes) {
            if (!ctx.cuda_graph_capture_active) {
                // grow at least 2x so the retired buffers together stay smaller than the live one
                const size_t new_size = std::max(x_bytes, 2 * sq.buffer_size);
                void * new_buffer = nullptr;
                CUDA_CHECK(cudaMalloc(&new_buffer, new_size));
                if (sq.buffer != nullptr) {
                    sq.retired.push_back({sq.buffer, sq.buffer_size});
                }
                sq.buffer      = new_buffer;
                sq.buffer_size = new_size;
                shared_quant_publish = true;
            }
            // else: would need growth during capture: skip the cache for this op
        } else {
            shared_quant_publish = true;
        }
    }

    int8_t * xq = nullptr;
    float  * xd = nullptr;
    if (!shared_quant_hit && !shared_quant_publish) {
        ggml_cuda_pool_alloc<int8_t> xq_a(ctx.pool(), x_bytes);
        xq = xq_a.ptr;
        xd = (float *) (xq + (size_t) Mp * K);
        GGML_ASSERT(xq != nullptr);
        quantize_row_q8_x_fxb<false><<<dim3((unsigned) Mp, (unsigned) ((K / 32 + 31) / 32)), 256, 0, stream>>>(
            (const float *) src1->data, xq, xd, K, Mp, M);
        CUDA_CHECK(cudaGetLastError());
        ggml_cuda_mul_mat_soa_gemm_run(ctx, src0, (float *) dst->data, xq, xd, Mp, M, soa_gemm_split_m(M), N, K, row_bytes, nsm, stream);
        return;
    }

    xq = (int8_t *) sq.buffer;
    xd = (float *) (xq + (size_t) Mp * K);
    if (shared_quant_publish) {
        quantize_row_q8_x_fxb<false><<<dim3((unsigned) Mp, (unsigned) ((K / 32 + 31) / 32)), 256, 0, stream>>>(
            (const float *) src1->data, xq, xd, K, Mp, M);
        CUDA_CHECK(cudaGetLastError());
        sq.src1       = src1;
        sq.src1_data  = src1->data;
        sq.ne10       = K;
        sq.ne11       = M;
        sq.generation = ctx.soa_x_quant_generation;
        sq.has_xs     = false;
    }
    ggml_cuda_mul_mat_soa_gemm_run(ctx, src0, (float *) dst->data, xq, xd, Mp, M, soa_gemm_split_m(M), N, K, row_bytes, nsm, stream);
}

bool ggml_cuda_soa_x_emit_target(ggml_backend_cuda_context & ctx, const ggml_tensor * out, int64_t row_len,
                                 int8_t ** xq, float ** xd, half ** xs, int64_t * mp, int64_t * k) {
    const auto it = std::find_if(ctx.soa_x_emit.begin(), ctx.soa_x_emit.end(),
                                 [out](const auto & e) { return e.producer == out; });
    if (it == ctx.soa_x_emit.end()) {
        return false;
    }
    const ggml_tensor * src1 = it->src1;
    const bool want_xs = it->q4k;
    const int64_t K = src1->ne[0], M = src1->ne[1];
    if ((row_len > 0 && K != row_len) || (want_xs && K % 256 != 0) || src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) ||
            src1->ne[2] != 1 || src1->ne[3] != 1 || K % 32 != 0 || src1->data != out->data || ggml_nelements(src1) != ggml_nelements(out) || !ggml_is_contiguous(out) ||
            M > SOA_GEMM_SLICE_M || ctx.curr_stream_no != 0 || ctx.mul_mat_id_fallback_active) {
        return false;
    }
    auto & sq = ctx.soa_x_quant;
    const int64_t Mp = soa_gemm_pad_m(M);
    const size_t x_bytes = (size_t) Mp * K + (size_t) Mp * (K / 32) * (sizeof(float) + (want_xs ? sizeof(half) : 0));
    if (sq.buffer_size < x_bytes) {
        if (ctx.cuda_graph_capture_active) {
            return false;
        }
        // grow at least 2x so the retired buffers together stay smaller than the live one
        const size_t new_size = std::max(x_bytes, 2 * sq.buffer_size);
        void * new_buffer = nullptr;
        CUDA_CHECK(cudaMalloc(&new_buffer, new_size));
        if (sq.buffer != nullptr) {
            sq.retired.push_back({sq.buffer, sq.buffer_size});
        }
        sq.buffer      = new_buffer;
        sq.buffer_size = new_size;
    }
    int8_t * q = (int8_t *) sq.buffer;
    float  * d = (float *) (q + (size_t) Mp * K);
    half   * s = want_xs ? (half *) (d + (size_t) Mp * (K / 32)) : nullptr;
    if (Mp > M) {
        // padding rows: q = 0, d = 0 (and s = 0), as quantize_row_q8_x_fxb / quantize_row_q8_x_q4g write them
        CUDA_CHECK(cudaMemsetAsync(q + (size_t) M * K, 0, (size_t) (Mp - M) * K, ctx.stream()));
        CUDA_CHECK(cudaMemset2DAsync(d + M, (size_t) Mp * sizeof(float), 0, (size_t) (Mp - M) * sizeof(float),
                                     (size_t) (K / 32), ctx.stream()));
        if (want_xs) {
            CUDA_CHECK(cudaMemset2DAsync(s + (size_t) M * 8, (size_t) Mp * 8 * sizeof(half), 0,
                                         (size_t) (Mp - M) * 8 * sizeof(half), (size_t) (K / 256), ctx.stream()));
        }
    }
    sq.invalidate();
    sq.generation   = ctx.soa_x_quant_generation;
    sq.has_xs       = want_xs;
    sq.pending_src1 = src1;
    ctx.pf_fusion_counters[GGML_CUDA_PF_SOA_NORM_EMIT]++;
    *xq = q;
    *xd = d;
    *xs = s;
    *mp = Mp;
    *k  = K;
    return true;
}

// Pair arm (gate/up on one shared input): the caller owns the X quantization so both
// projections see the exact same bytes a plain two-mul_mat walk would have produced.
void ggml_cuda_mul_mat_soa_gemm_pair(ggml_backend_cuda_context & ctx, const ggml_tensor * w_first,
                                     const ggml_tensor * w_second, const ggml_tensor * input,
                                     ggml_tensor * first, ggml_tensor * second) {
    ggml_cuda_soa_count(ctx, GGML_CUDA_SOA_GEMM_PAIR);
    const int64_t K = input->ne[0], M = input->ne[1];
    GGML_ASSERT(w_first->ne[0] == K && w_second->ne[0] == K);

    cudaStream_t stream = ctx.stream();
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;

    const int64_t Mslice = soa_gemm_split_m(M);
    ggml_cuda_pool_alloc<int8_t> xq_a(ctx.pool(), (size_t) Mslice * K + (size_t) Mslice * (K / 32) * sizeof(float));
    GGML_ASSERT(xq_a.ptr != nullptr);
    const int64_t N1 = w_first->ne[1], N2 = w_second->ne[1];
    for (int64_t m0 = 0; m0 < M; m0 += SOA_GEMM_SLICE_M) {
        const int64_t Ms = std::min<int64_t>(SOA_GEMM_SLICE_M, M - m0);
        const int64_t Msp = soa_gemm_pad_m(Ms);
        int8_t * xq = xq_a.ptr;
        float  * xd = (float *) (xq + (size_t) Msp * K);
        quantize_row_q8_x_fxb<false><<<dim3((unsigned) Msp, (unsigned) ((K / 32 + 31) / 32)), 256, 0, stream>>>(
            (const float *) input->data + (size_t) m0 * K, xq, xd, (int) K, (int) Msp, (int) Ms);
        CUDA_CHECK(cudaGetLastError());

        ggml_cuda_mul_mat_soa_gemm_run(ctx, w_first, (float *) first->data + (size_t) m0 * N1, xq, xd, (int) Msp, (int) Ms,
                                       soa_gemm_split_m(M), (int) N1, (int) K, (size_t) K / 32 * 34, nsm, stream);
        ggml_cuda_mul_mat_soa_gemm_run(ctx, w_second, (float *) second->data + (size_t) m0 * N2, xq, xd, (int) Msp, (int) Ms,
                                       soa_gemm_split_m(M), (int) N2, (int) K, (size_t) K / 32 * 34, nsm, stream);
    }
}

bool ggml_cuda_soa_gemm_ffn_ok(const ggml_tensor * w_gate, const ggml_tensor * w_up, int64_t ne11) {
    if (w_gate->ne[0] != w_up->ne[0] || w_gate->ne[1] != w_up->ne[1] || w_gate->ne[1] % SOA_DUAL_BN != 0) {
        return false;
    }
    // The dual tile accumulates the whole K in one CTA, which equals the separate gate / up
    // GEMMs only where those run unsplit (S == 1) at this batch's split row count.
    const int device = ggml_cuda_get_device();
    const int nsm = ggml_cuda_info().devices[device].nsm;
    const int split_m = soa_gemm_split_m(ne11);
    return mmq_soa_gemm_choose_split(split_m, (int) w_gate->ne[1], (int) w_gate->ne[0], nsm, soa_gemm_fold_bw(device, split_m)) == 1;
}

// FFN arm (gate/up pair + GLU(swiglu) + ffn_down): one dual-tile GEMM computes gate and up for
// the same columns and emits the swiglu fixture-B X image, then ffn_down runs on it. Bitwise to
// the pair + swiglu arms: same X bytes, same per-output K chains (S == 1), same swiglu quantizer
// math, same ffn_down launch. The f32 gate / up / GLU tensors are never written (the caller has
// checked that the subgraph is their only reader).
void ggml_cuda_mul_mat_soa_gemm_ffn(ggml_backend_cuda_context & ctx, const ggml_tensor * w_gate,
                                    const ggml_tensor * w_up, const ggml_tensor * input,
                                    const ggml_tensor * w_down, ggml_tensor * dst) {
    ggml_cuda_soa_count(ctx, GGML_CUDA_SOA_GEMM_FFN);
    const int64_t K = input->ne[0], M = input->ne[1];
    const int64_t F = w_gate->ne[1];             // FFN width (ffn_down K)
    const int64_t N = w_down->ne[1];
    GGML_ASSERT(w_gate->ne[0] == K && w_up->ne[0] == K && w_up->ne[1] == F && w_down->ne[0] == F);
    GGML_ASSERT(F % SOA_DUAL_BN == 0);

    cudaStream_t stream = ctx.stream();
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const size_t row_bytes = (size_t) K / 32 * 34;

    // The whole input is quantized (one fixture-B image per slice) before any ffn_down write:
    // the allocator may place ffn_down's output over the input, which the down GEMM of an
    // earlier slice would otherwise overwrite before a later slice reads it.
    const int64_t Mslice = soa_gemm_split_m(M);
    const size_t x_slice_bytes = (size_t) Mslice * K + (size_t) Mslice * (K / 32) * sizeof(float);
    const int64_t n_slices = (M + SOA_GEMM_SLICE_M - 1) / SOA_GEMM_SLICE_M;
    // one slice whose image a fused producer of the input already wrote (soa_x_emit): read it from the cache
    const auto & sq = ctx.soa_x_quant;
    const bool cached = n_slices == 1 && input->op != GGML_OP_NONE && ctx.curr_stream_no == 0 &&
        !ctx.mul_mat_id_fallback_active && sq.src1 == input && sq.src1_data == input->data &&
        sq.generation == ctx.soa_x_quant_generation && sq.buffer && sq.ne10 == K && sq.ne11 == M;
    ggml_cuda_pool_alloc<int8_t> xq_a(ctx.pool());
    if (cached) {
        ctx.pf_fusion_counters[GGML_CUDA_PF_SOA_FFN_X_HIT]++;
    } else {
        xq_a.alloc(x_slice_bytes * n_slices);
        GGML_ASSERT(xq_a.ptr != nullptr);
    }
    int8_t * x_image = cached ? (int8_t *) sq.buffer : xq_a.ptr;
    ggml_cuda_pool_alloc<int8_t> hq_a(ctx.pool(), (size_t) Mslice * F + (size_t) Mslice * (F / 32) * sizeof(float));
    GGML_ASSERT(hq_a.ptr != nullptr);
    for (int64_t m0 = 0; m0 < M && !cached; m0 += SOA_GEMM_SLICE_M) {
        const int64_t Ms = std::min<int64_t>(SOA_GEMM_SLICE_M, M - m0);
        const int64_t Msp = soa_gemm_pad_m(Ms);
        int8_t * xq = x_image + (m0 / SOA_GEMM_SLICE_M) * x_slice_bytes;
        quantize_row_q8_x_fxb<false><<<dim3((unsigned) Msp, (unsigned) ((K / 32 + 31) / 32)), 256, 0, stream>>>(
            (const float *) input->data + (size_t) m0 * K, xq, (float *) (xq + (size_t) Msp * K), (int) K, (int) Msp, (int) Ms);
        CUDA_CHECK(cudaGetLastError());
    }

    for (int64_t m0 = 0; m0 < M; m0 += SOA_GEMM_SLICE_M) {
        const int64_t Ms = std::min<int64_t>(SOA_GEMM_SLICE_M, M - m0);
        const int64_t Msp = soa_gemm_pad_m(Ms);
        const int8_t * xq = x_image + (m0 / SOA_GEMM_SLICE_M) * x_slice_bytes;
        const float  * xd = (const float *) (xq + (size_t) Msp * K);
        int8_t * hq = hq_a.ptr;
        float  * hd = (float *) (hq + (size_t) Msp * F);

        // padding rows have q = 0, d = 0, so their emitted swiglu rows are q = 0, d = 0 as well
        dim3 grid((unsigned) ((Msp / SOA_GEMM_BM) * (F / SOA_DUAL_BN)), 1);
        if (soa_gemm_ring(ctx.device, (int) Msp) && soa_gemm_ring_stall()) {
            ctx.pf_fusion_counters[GGML_CUDA_PF_SOA_RING]++;
            CUDA_SET_SHARED_MEMORY_LIMIT((mmq_soa_gemm_kernel<GGML_CUDA_SOA_GEMM_PLANT, true, true, true>), SOA_RING_SMEM_BYTES);
            mmq_soa_gemm_kernel<GGML_CUDA_SOA_GEMM_PLANT, true, true, true><<<grid, SOA_GEMM_NTHREADS, SOA_RING_SMEM_BYTES, stream>>>(
                (const char *) w_gate->data, xq, xd, nullptr, (int) Msp, (int) Msp, (int) F, (int) K, 1, row_bytes,
                soa_gemm_wfast_max_k(ctx.device), (const char *) w_up->data, hq, hd);
        } else if (soa_gemm_ring(ctx.device, (int) Msp)) {
            ctx.pf_fusion_counters[GGML_CUDA_PF_SOA_RING]++;
            CUDA_SET_SHARED_MEMORY_LIMIT((mmq_soa_gemm_kernel<GGML_CUDA_SOA_GEMM_PLANT, true, true>), SOA_RING_SMEM_BYTES);
            mmq_soa_gemm_kernel<GGML_CUDA_SOA_GEMM_PLANT, true, true><<<grid, SOA_GEMM_NTHREADS, SOA_RING_SMEM_BYTES, stream>>>(
                (const char *) w_gate->data, xq, xd, nullptr, (int) Msp, (int) Msp, (int) F, (int) K, 1, row_bytes,
                soa_gemm_wfast_max_k(ctx.device), (const char *) w_up->data, hq, hd);
        } else {
            CUDA_SET_SHARED_MEMORY_LIMIT((mmq_soa_gemm_kernel<GGML_CUDA_SOA_GEMM_PLANT, true>), SOA_GEMM_SMEM_BYTES);
            mmq_soa_gemm_kernel<GGML_CUDA_SOA_GEMM_PLANT, true><<<grid, SOA_GEMM_NTHREADS, SOA_GEMM_SMEM_BYTES, stream>>>(
                (const char *) w_gate->data, xq, xd, nullptr, (int) Msp, (int) Msp, (int) F, (int) K, 1, row_bytes,
                soa_gemm_wfast_max_k(ctx.device), (const char *) w_up->data, hq, hd);
        }
        CUDA_CHECK(cudaGetLastError());

        ggml_cuda_mul_mat_soa_gemm_run(ctx, w_down, (float *) dst->data + (size_t) m0 * N, hq, hd, (int) Msp, (int) Ms,
                                       soa_gemm_split_m(M), (int) N, (int) F, (size_t) F / 32 * 34, nsm, stream);
    }
}

// Swiglu arm: X quantization folds silu(gate)*up with the same math as
// quantize_mmq_q8_1<..., true> (the fused MMQ path), then one GEMM on the SoA weight.
void ggml_cuda_mul_mat_soa_gemm_swiglu(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                       const ggml_tensor * glu, ggml_tensor * dst) {
    GGML_ASSERT(glu->src[0] && glu->src[1] && src0->type == GGML_TYPE_Q8_0);
    ggml_cuda_soa_count(ctx, GGML_CUDA_SOA_GEMM_SWIGLU);

    const int64_t ne00 = src0->ne[0];   // K
    const int64_t ne01 = src0->ne[1];   // N
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    GGML_ASSERT(gate->ne[0] == ne00 && up->ne[0] == ne00);

    const int M = (int) gate->ne[1], N = (int) ne01, K = (int) ne00;
    const size_t row_bytes = (size_t) K / 32 * 34;

    cudaStream_t stream = ctx.stream();
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;

    const int Mslice = soa_gemm_split_m(M);
    ggml_cuda_pool_alloc<int8_t> xq_a(ctx.pool(), (size_t) Mslice * K + (size_t) Mslice * (K / 32) * sizeof(float));
    GGML_ASSERT(xq_a.ptr != nullptr);
    for (int m0 = 0; m0 < M; m0 += SOA_GEMM_SLICE_M) {
        const int Ms = std::min(SOA_GEMM_SLICE_M, M - m0);
        const int Msp = (int) soa_gemm_pad_m(Ms);
        int8_t * xq = xq_a.ptr;
        float  * xd = (float *) (xq + (size_t) Msp * K);
        quantize_row_q8_x_fxb<true><<<dim3((unsigned) Msp, (unsigned) ((K / 32 + 31) / 32)), 256, 0, stream>>>(
            (const float *) gate->data + (size_t) m0 * K, xq, xd, K, Msp, Ms, (const float *) up->data + (size_t) m0 * K);
        CUDA_CHECK(cudaGetLastError());

        ggml_cuda_mul_mat_soa_gemm_run(ctx, src0, (float *) dst->data + (size_t) m0 * N, xq, xd, Msp, Ms,
                                       soa_gemm_split_m(M), N, K, row_bytes, nsm, stream);
    }
}
