#pragma once

// Fused Q4_K / Q6_K -> f16 tensor-core prefill GEMM for sm_120 (mma.sync m16n8k16, f32 accumulate, f32 out).
//
// D[t][w] = sum_k X[t][k] * B[w][k] with X f16 (row stride ldx), D f32 (row stride ldd) and B = the f16 values
// that dequantize_block_q4_K/q6_K<half> (dequantize.cuh) would write for the GGUF weight. No f16 copy of the weight
// is ever written: each CTA streams the GGUF blocks of its 128 weight rows and decodes them with dequantize.cuh's
// per-element arithmetic into the shared-memory B stage that the MMAs read one stage later, so the B operand is
// byte-identical to the dequant + cuBLAS route by construction (the lab fixture compares every decoded stage with
// the dequant kernel). Only the fp32 accumulation order differs from cuBLAS.
//
// Tile: 256 tokens x 128 weight rows x BK 32, 8 warps (4 tok x 2 w), warp tile 64 x 64; each weight element is
// decoded once per 256 tokens (two threads per weight row, 16 elements each per stage). Fragments are double
// buffered across the stage barrier (cutlass-style: the barrier sits before the stage's last k16 step).
// Wave quantization is handled by a deterministic stream-K split of the last waves (see Split).
// Requirements (checked by the caller): K % 256 == 0, N % 128 == 0, Q6_K: K / 256 % 4 == 0 (8-byte aligned rows);
// any M (token rows are predicated).
//
// This header is shared verbatim by ggml-cuda and the lab fixture, so it depends on CUDA headers only.

#include <cuda_fp16.h>
#include <cstdint>

namespace kqf16 {

constexpr int BT = 256, BW = 128, BK = 32, NTH = 256, QK = 256;
constexpr int Q4K_BYTES = 144, Q6K_BYTES = 210;
constexpr int SA_BYTES = BT * BK * 2;                  // 16 KB per A stage
constexpr int SB_BYTES = BW * BK * 2;                  // 8 KB per decoded B stage
// Q6_K raw ring: one slot per half superblock (4 stages); per row: ql window 72 B, qh window 40 B, scales 12 B, d 4 B
constexpr int Q6_RAW_ROW = 136, Q6_RAW_BYTES = BW * Q6_RAW_ROW;
constexpr int Q6_OQH = 72, Q6_OSC = 112, Q6_OD = 124;
// Q4_K raw ring: one slot per qs pair (2 stages); per row: header (dm, scales) 16 B + 32 qs bytes
constexpr int Q4_RAW_ROW = 48, Q4_RAW_BYTES = BW * Q4_RAW_ROW;
constexpr int Q4_SMEM = 4 * SA_BYTES + 2 * SB_BYTES + 3 * Q4_RAW_BYTES;  // 98 KB
constexpr int Q6_SMEM = 3 * SA_BYTES + 2 * SB_BYTES + 2 * Q6_RAW_BYTES;  // 98 KB

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define KQF16_DEVICE 1
#endif

#ifdef KQF16_DEVICE
static __device__ __forceinline__ uint32_t smem_u32(const void * p) { return (uint32_t) __cvta_generic_to_shared(p); }
static __device__ __forceinline__ void cp_async16(uint32_t dst, const void * src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes));
}
static __device__ __forceinline__ void cp_async8(uint32_t dst, const void * src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(dst), "l"(src));
}
static __device__ __forceinline__ void cp_async4(uint32_t dst, const void * src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src));
}
static __device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> static __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
static __device__ __forceinline__ void ldsm4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
static __device__ __forceinline__ void sts128(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d));
}
static __device__ __forceinline__ uint32_t lds32(uint32_t addr) {
    uint32_t v;
    asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
    return v;
}
static __device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const half2 h = __floats2half2_rn(a, b);
    return *(const uint32_t *) &h;
}
// 64-byte smem rows (BK 32 halves), two rows per 128-byte line, 16-byte chunks XOR-swizzled by line: conflict-free
// for ldmatrix (8 consecutive rows) and for the decoders' 16-byte stores.
static __device__ __forceinline__ uint32_t swz(int row, int ch) {
    return (uint32_t) ((row >> 1) * 128 + (((((row & 1) << 2) | ch) ^ ((row >> 1) & 7)) << 4));
}

// A stage: 256 token rows x 32 halves; rows >= M are zero-filled.
static __device__ __forceinline__ void load_a(uint32_t dst, const half * X, int64_t ldx, int tok0, int M, int k0, int tid) {
#pragma unroll
    for (int u = 0; u < 4; u++) {
        const int c = tid + u * NTH, row = c >> 2, ch = c & 3;
        const bool ok = tok0 + row < M;
        cp_async16(dst + swz(row, ch), X + (int64_t) (ok ? tok0 + row : tok0) * ldx + k0 + ch * 8, ok ? 16 : 0);
    }
}

struct Frag { uint32_t a[4][4]; uint32_t b[8][2]; };

static __device__ __forceinline__ void load_frag(Frag & f, uint32_t aS, uint32_t bS, int kk, int wt, int ww, int lane) {
#pragma unroll
    for (int mi = 0; mi < 4; mi++) {
        const int row = 64 * wt + 16 * mi + (lane & 7) + ((lane >> 3) & 1) * 8;
        ldsm4(f.a[mi][0], f.a[mi][1], f.a[mi][2], f.a[mi][3], aS + swz(row, kk * 2 + (lane >> 4)));
    }
#pragma unroll
    for (int p = 0; p < 4; p++) {
        const int n = 64 * ww + 16 * p + (lane & 7) + (lane >> 4) * 8;
        ldsm4(f.b[2 * p][0], f.b[2 * p][1], f.b[2 * p + 1][0], f.b[2 * p + 1][1], bS + swz(n, kk * 2 + ((lane >> 3) & 1)));
    }
}
static __device__ __forceinline__ void mma_frag(float (&acc)[4][8][4], const Frag & f) {
#pragma unroll
    for (int mi = 0; mi < 4; mi++)
#pragma unroll
        for (int ni = 0; ni < 8; ni++) mma16816(acc[mi][ni], f.a[mi], f.b[ni][0], f.b[ni][1]);
}

static __device__ __forceinline__ void store_d(const float (&acc)[4][8][4], float * D, int64_t ldd, int tok0, int w0, int M,
                                               int wt, int ww, int lane) {
    const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 4; mi++)
#pragma unroll
        for (int ni = 0; ni < 8; ni++) {
            const int t = tok0 + 64 * wt + 16 * mi + g;
            const int w = w0 + 64 * ww + 8 * ni + 2 * t4;
            if (t < M) *(float2 *) (D + (int64_t) t * ldd + w) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
            if (t + 8 < M) *(float2 *) (D + (int64_t) (t + 8) * ldd + w) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
        }
}

// Q4_K: 16 elements (this thread's half of sub-block j's 32; HI = odd j = high nibbles) of one row from 16 qs bytes
// and the block header h (dm, scales[12]): dequantize_q4_K's y = d*sc*q - dmin*m in f32, then RN to half. d*sc*q is
// exact in f32, so the single FFMA equals the FMUL+FADD or FFMA that master compiles to.
template <bool HI, bool PLANT>
static __device__ __forceinline__ void dec_q4k(const uint4 & h, const uint32_t (&q)[4], uint32_t (&o)[8], int j, bool plant) {
    const half2 dm = *(const half2 *) &h.x;
    const float dall = __low2float(dm), dmin = __high2float(dm);
    const uint32_t s0 = h.y, s1 = h.z, s2 = h.w;
    const uint32_t bj = __byte_perm(s0, s1, j), bj4 = __byte_perm(s0, s1, j + 4);
    const uint32_t bhi = __byte_perm(s1, s2, j), bjm4 = __byte_perm(s0, s1, j - 4);
    uint32_t sc, m;
    if (j < 4) { sc = bj & 63; m = bj4 & 63; }
    else { sc = (bhi & 0xF) | (((bjm4 & 0xFF) >> 6) << 4); m = ((bhi & 0xFF) >> 4) | (((bj & 0xFF) >> 6) << 4); }
    const float d1 = dall * (float) sc;
    const float m1 = dmin * (float) (PLANT && plant ? m + 1 : m);
    // q as the float 2^23 + q (one PRMT); fma(d1, 2^23 + q, -d1 * 2^23) = d1 * q exactly (<= 21 significant bits),
    // then one rounding in the subtraction: the same RN(d1*q - m1) as dequantize_q4_K (finite scales).
    const float c1 = -d1 * 8388608.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint32_t v = (HI ? (q[i] >> 4) : q[i]) & 0x0F0F0F0Fu;
        float f[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const float fq = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7650u | e));
            f[e] = __fadd_rn(__fmaf_rn(d1, fq, c1), -m1);
        }
        o[2 * i + 0] = pack_h2(f[0], f[1]);
        o[2 * i + 1] = pack_h2(f[2], f[3]);
    }
}
#endif // KQF16_DEVICE

// Work split. Tiles are numbered weight-tile fastest (tile = ttile * NW + wtile), or token-tile fastest
// (tile = wtile * NT + ttile) with tfast. Plain mode: one CTA per tile.
// Stream-K mode (ws != nullptr): the first sk_tiles tiles are shared by sk_ctas CTAs (blockIdx.x < sk_ctas), each
// taking an equal contiguous range of the sk_tiles * nb superblock iterations; the remaining tiles get one CTA each.
// sk_tiles >= sk_ctas, so a tile is split between at most two CTAs: the one holding its k = 0 segment (owner) and
// the next one, which writes its partial accumulators to ws[blockIdx.x] and raises flags[tile]; the owner adds that
// partial to its own (fixed order, so results are deterministic) and stores. The owner resets the flag.
// Forward progress assumes CTAs are dispatched in blockIdx order (the usual stream-K assumption): owner b spins until
// CTA b + 1 publishes, and b + 1 publishes its first segment before it waits on anything, so it only needs to start.
// tfast: token tile fastest in the tile index (GB10: L2 cannot hold the weight bytes one token tile sweeps).
struct Split { float * ws; int * flags; int sk_ctas, sk_tiles; int tfast; };

#ifdef KQF16_DEVICE
static __device__ __forceinline__ void sk_partial_out(const float (&acc)[4][8][4], float * ws, int * flag, int tid) {
    float4 * p = (float4 *) ws;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) p[(i * 8 + j) * NTH + tid] = make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
    __threadfence();
    __syncthreads();
    if (tid == 0) asm volatile("st.release.gpu.global.b32 [%0], %1;\n" :: "l"(flag), "r"(1) : "memory");
}
static __device__ __forceinline__ void sk_partial_in(float (&acc)[4][8][4], const float * ws, int * flag, int tid) {
    int v = 0;
    if (tid == 0) {
        do {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(flag) : "memory");
            if (!v) __nanosleep(256);
        } while (!v);
    }
    __syncthreads();
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(flag) : "memory");
    const float4 * p = (const float4 *) ws;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float4 q = __ldcg(p + (i * 8 + j) * NTH + tid);
            acc[i][j][0] += q.x; acc[i][j][1] += q.y; acc[i][j][2] += q.z; acc[i][j][3] += q.w;
        }
    __syncthreads();
    if (tid == 0) *flag = 0;
}

// Runs superblocks [sb0, sb1) of one tile into acc (zeroed here).
// GLU: the tile's 128 B rows are 64 rows of gate W and the same 64 rows of up W2 (see kq_f16_glu_gemm), w0 counts
// rows of both (output column w0 / 2).
template <bool PLANT, bool GLU = false>
static __device__ __forceinline__ void q4k_tile(float (&acc)[4][8][4], const half * X, int64_t ldx, const uint8_t * W,
                                                int M, int K, half * dump, int tok0, int w0, int sb0, int sb1,
                                                const uint8_t * W2 = nullptr) {
    extern __shared__ __align__(128) uint8_t kqf16_sm[];
    const uint32_t sA0 = smem_u32(kqf16_sm);
    const uint32_t sB0 = sA0 + 4 * SA_BYTES;
    const uint32_t sR0 = sB0 + 2 * SB_BYTES;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wt = warp & 3, ww = warp >> 2;
    const int nb = K / QK;
    const int s0 = 8 * sb0, s1 = 8 * sb1;
    // decoder: weight row w0 + drow, elements 16*dh .. 16*dh + 15 of a stage (dh-major: a warp covers 32 rows)
    const int drow = tid & (BW - 1), dh = tid >> 7;

#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.0f;
    __syncthreads();   // the previous tile's last fragment loads read this smem

    // pair p = stages 2p (low nibbles) and 2p+1 (high) of qs[32*(p&3) ..] of block p>>2; raw slot p % 3 holds the
    // block header and this pair's 32 qs bytes of every row
    // GLU: B row r is gate (r & 8 == 0) or up row w0 / 2 + 8 * (r >> 4) + (r & 7), so mma n tiles 2p and 2p + 1 of a
    // warp hold the gate and up values of the same 8 output columns in the same thread
    const uint8_t * wrow = GLU ?
        ((drow & 8) ? W2 : W) + (int64_t) (w0 / 2 + 8 * (drow >> 4) + (drow & 7)) * nb * Q4K_BYTES :
        W + (int64_t) (w0 + drow) * nb * Q4K_BYTES;
    auto issue_raw = [&](int p) {
        const uint8_t * blk = wrow + (p >> 2) * Q4K_BYTES;
        const uint32_t dst = sR0 + (p % 3) * Q4_RAW_BYTES + drow * Q4_RAW_ROW;
        cp_async16(dst + 16 + 16 * dh, blk + 16 + 32 * (p & 3) + 16 * dh, 16);
        if (dh == 0) cp_async16(dst, blk, 16);
    };
    // A(s) into the ring of 4; with raw_p >= 0 also raw pair raw_p (same commit group)
    auto issue = [&](int s, int raw_p) {
        if (s < s1) load_a(sA0 + (s & 3) * SA_BYTES, X, ldx, tok0, M, s * BK, tid);
        if (raw_p >= 0) issue_raw(raw_p);
        cp_commit();
    };
    auto load_raw = [&](int p, uint4 & hh, uint32_t (&q)[4]) {
        const uint32_t src = sR0 + (p % 3) * Q4_RAW_BYTES + drow * Q4_RAW_ROW;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(hh.x), "=r"(hh.y), "=r"(hh.z), "=r"(hh.w) : "r"(src));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(src + 16 + 16 * dh));
    };
    auto store_dec = [&](int s, const uint32_t (&o)[8]) {
        const uint32_t dst = sB0 + (s & 1) * SB_BYTES;
        sts128(dst + swz(drow, 2 * dh), o[0], o[1], o[2], o[3]);
        sts128(dst + swz(drow, 2 * dh + 1), o[4], o[5], o[6], o[7]);
        if (dump && tok0 == 0 && s < s1) {
            uint4 * d4 = (uint4 *) (dump + (int64_t) (w0 + drow) * K + s * BK + 16 * dh);
            d4[0] = make_uint4(o[0], o[1], o[2], o[3]);
            d4[1] = make_uint4(o[4], o[5], o[6], o[7]);
        }
    };

    // Raw pair p is decoded in stages 2p-1 (low nibbles) and 2p (high); it is issued at stage 2p-4 (the prologue for
    // the first two pairs), so the wait at the end of stage 2p-2 completes it, and its slot's previous pair p-3 was
    // last read in stage 2p-6.
    const int p0 = s0 / 2, p1 = s1 / 2;
    issue(s0, -1);
    issue_raw(p0);
    issue_raw(p0 + 1 < p1 ? p0 + 1 : p0);
    cp_commit();
    issue(s0 + 1, -1); issue(s0 + 2, -1);
    cp_wait<2>();
    __syncthreads();
    {
        uint4 h; uint32_t q[4], o[8];
        load_raw(p0, h, q);
        dec_q4k<false, PLANT>(h, q, o, 0, false);
        store_dec(s0, o);
    }
    __syncthreads();

    Frag f0, f1;
    load_frag(f0, sA0 + (s0 & 3) * SA_BYTES, sB0, 0, wt, ww, lane);
    for (int p = p0; p < p1; p++) {
        const int s = 2 * p;
        uint32_t o[8];
        // stage s; decode stage s+1 = high nibbles of pair p
        issue(s + 3, p + 2 < p1 ? p + 2 : -1);
        {
            uint4 h; uint32_t q[4];
            load_raw(p, h, q);
            dec_q4k<true, PLANT>(h, q, o, 2 * (p & 3) + 1, PLANT && drow == 7 && (p >> 2) == 1);
        }
        load_frag(f1, sA0 + (s & 3) * SA_BYTES, sB0 + (s & 1) * SB_BYTES, 1, wt, ww, lane);
        mma_frag(acc, f0);
        store_dec(s + 1, o);
        cp_wait<2>();
        __syncthreads();
        load_frag(f0, sA0 + ((s + 1) & 3) * SA_BYTES, sB0 + ((s + 1) & 1) * SB_BYTES, 0, wt, ww, lane);
        mma_frag(acc, f1);

        // stage s+1; decode stage s+2 = low nibbles of pair p+1 (the last one, stage s1, is not used)
        issue(s + 4, -1);
        {
            uint4 h; uint32_t q[4];
            load_raw(p + 1 < p1 ? p + 1 : p, h, q);
            dec_q4k<false, PLANT>(h, q, o, 2 * ((p + 1) & 3), PLANT && drow == 7 && ((p + 1) >> 2) == 1);
        }
        load_frag(f1, sA0 + ((s + 1) & 3) * SA_BYTES, sB0 + ((s + 1) & 1) * SB_BYTES, 1, wt, ww, lane);
        mma_frag(acc, f0);
        store_dec(s + 2, o);   // the last one (stage s1) lands in a buffer nobody reads
        cp_wait<2>();
        __syncthreads();
        load_frag(f0, sA0 + ((s + 2) & 3) * SA_BYTES, sB0 + ((s + 2) & 1) * SB_BYTES, 0, wt, ww, lane);
        mma_frag(acc, f1);
    }
}

// Q6_K: block_q6_K is 210 bytes, so raw bytes are staged per half superblock (4 stages, ip = (s >> 2) & 1) with
// coalesced cp.async into a 2-slot ring. Row starts are 8-byte aligned, so every window of a slot has the same
// misalignment o8 = 2*b mod 8 (b = superblock): ql [64ip, +64) and qh [128+32ip, +32) are copied as 8-byte-aligned
// windows (9 and 5 units), the 8 scales [192+8ip, +8) and d [208, +2) as 4-byte words starting par = 2*b mod 4
// bytes early. For even b (par = 0) the d word is bytes [208, 212), the first 2 of them in block b + 1; that stays
// inside the row because its last block b = nb - 1 is odd (shape_ok requires nb % 4 == 0). When o8 == 0 the decoders
// read the 4 never-written bytes after a ql/qh window (wl[4], wh[4]); the zero funnel shift discards them.
// Element: dequantize_q6_K's d*sc*(q-32), exact in f32 (<= 23 significant bits), then RN to half.
template <bool PLANT>
static __device__ __forceinline__ void q6k_tile(float (&acc)[4][8][4], const half * X, int64_t ldx, const uint8_t * W,
                                                int M, int K, half * dump, int tok0, int w0, int sb0, int sb1) {
    extern __shared__ __align__(128) uint8_t kqf16_sm[];
    const uint32_t sA0 = smem_u32(kqf16_sm);
    const uint32_t sB0 = sA0 + 3 * SA_BYTES;
    const uint32_t sR0 = sB0 + 2 * SB_BYTES;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wt = warp & 3, ww = warp >> 2;
    const int nb = K / QK;
    const int s0 = 8 * sb0, s1 = 8 * sb1;
    const int64_t rowbytes = (int64_t) nb * Q6K_BYTES;
    const int drow = tid & (BW - 1), dh = tid >> 7;   // dh-major: a warp's raw reads cover 32 rows
    const uint8_t * Wt = W + (int64_t) w0 * rowbytes;

#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.0f;
    __syncthreads();   // the previous tile's last fragment loads and decodes read this smem

    // raw slot for half superblock g (block g >> 1, ip g & 1), slot g & 1
    auto issue_raw = [&](int g) {
        const int b = g >> 1, ip = g & 1;
        const int o8 = (2 * b) & 7, par = (2 * b) & 3;
        const uint32_t rdst = sR0 + (g & 1) * Q6_RAW_BYTES;
        const int64_t boff = (int64_t) Q6K_BYTES * b;
        const int nql = o8 ? 9 : 8, nqh = o8 ? 5 : 4, nsc = par ? 3 : 2;
#pragma unroll
        for (int u = 0; u < 5; u++) {   // ql: 128 rows x 9 units of 8 B
            const int c = tid + u * NTH, row = c / 9, un = c - 9 * row;
            if (c < BW * 9 && un < nql) {
                cp_async8(rdst + row * Q6_RAW_ROW + 8 * un, Wt + row * rowbytes + boff + 64 * ip - o8 + 8 * un);
            }
        }
#pragma unroll
        for (int u = 0; u < 3; u++) {   // qh: 128 rows x 5 units of 8 B
            const int c = tid + u * NTH, row = c / 5, un = c - 5 * row;
            if (c < BW * 5 && un < nqh) {
                cp_async8(rdst + row * Q6_RAW_ROW + Q6_OQH + 8 * un, Wt + row * rowbytes + boff + 128 + 32 * ip - o8 + 8 * un);
            }
        }
#pragma unroll
        for (int u = 0; u < 2; u++) {   // scales: 128 rows x 3 words, d: 128 rows x 1 word
            const int c = tid + u * NTH, row = c >> 2, un = c & 3;
            const int64_t src = row * rowbytes + boff + (un < 3 ? 192 + 8 * ip - par + 4 * un : 208 - par);
            if (un < nsc || un == 3) {
                cp_async4(rdst + row * Q6_RAW_ROW + Q6_OSC + 4 * un, Wt + src);
            }
        }
    };
    // A(s) into the ring of 3; with raw_g >= 0 also raw half raw_g (same commit group)
    auto issue = [&](int s, int raw_g) {
        if (s < s1) load_a(sA0 + (s % 3) * SA_BYTES, X, ldx, tok0, M, s * BK, tid);
        if (raw_g >= 0) issue_raw(raw_g);
        cp_commit();
    };

    auto decode = [&](int s, uint32_t (&o)[8]) {
        const int g = s >> 2, b = g >> 1, qq = s & 3;
        const int o8 = (2 * b) & 7, par = (2 * b) & 3;
        const uint32_t src = sR0 + (g & 1) * Q6_RAW_BYTES + drow * Q6_RAW_ROW;
        // this thread's 16 ql bytes start at window byte o8 + 32*(qq&1) + 16*dh, its 16 qh bytes at o8 + 16*dh
        const int xl = o8 + 32 * (qq & 1) + 16 * dh, xh = o8 + 16 * dh;
        const uint32_t sh = 8 * (xl & 3);   // = 8 * (xh & 3)
        uint32_t wl[5], wh[5];
#pragma unroll
        for (int i = 0; i < 5; i++) {
            wl[i] = lds32(src + (xl & ~3) + 4 * i);
            wh[i] = lds32(src + Q6_OQH + (xh & ~3) + 4 * i);
        }
        const int xs = par + 2 * qq + dh;   // scale sc[8*ip + 2*qq + dh] inside the scale words
        int sc = (int) (int8_t) (lds32(src + Q6_OSC + (xs & ~3)) >> (8 * (xs & 3)));
        if (PLANT && drow == 7 && b == 1 && dh == 0) sc += 1;
        const uint16_t dbits = (uint16_t) (lds32(src + Q6_OD) >> (8 * par));
        const float ds = __half2float(*(const half *) &dbits) * (float) sc;
        const uint32_t sl = 4 * (qq >> 1), shh = 2 * qq;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const uint32_t ql = __funnelshift_r(wl[k], wl[k + 1], sh);
            const uint32_t qh = __funnelshift_r(wh[k], wh[k + 1], sh);
            const uint32_t q = ((ql >> sl) & 0x0F0F0F0Fu) | (((qh >> shh) & 0x03030303u) << 4);
            float f[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const float fq = __uint_as_float(__byte_perm(q, 0x4B000000u, 0x7650u | e));   // 2^23 + q
                f[e] = __fmul_rn(ds, __fadd_rn(fq, -8388640.0f));                           // ds * (q - 32)
            }
            o[2 * k + 0] = pack_h2(f[0], f[1]);
            o[2 * k + 1] = pack_h2(f[2], f[3]);
        }
    };
    auto store_dec = [&](int s, const uint32_t (&o)[8]) {
        const uint32_t dst = sB0 + (s & 1) * SB_BYTES;
        sts128(dst + swz(drow, 2 * dh), o[0], o[1], o[2], o[3]);
        sts128(dst + swz(drow, 2 * dh + 1), o[4], o[5], o[6], o[7]);
        if (dump && tok0 == 0 && s < s1) {
            uint4 * d4 = (uint4 *) (dump + (int64_t) (w0 + drow) * K + s * BK + 16 * dh);
            d4[0] = make_uint4(o[0], o[1], o[2], o[3]);
            d4[1] = make_uint4(o[4], o[5], o[6], o[7]);
        }
    };

    // prologue: group 0 = A(s0) + raw half s0/4, group 1 = A(s0+1)
    issue(s0, s0 >> 2);
    issue(s0 + 1, -1);
    cp_wait<1>();
    __syncthreads();
    { uint32_t o[8]; decode(s0, o); store_dec(s0, o); }
    cp_wait<0>();
    __syncthreads();

    // stage s: A ring of 3 with 2 stages of lookahead. Raw half g+1 is issued at stage 4g, after decode(4g-1) (the
    // last reader of its slot, half g-1) ran in stage 4g-2; it is complete after the wait at the end of stage 4g+1,
    // before decode(4g+4) runs in stage 4g+3.
    Frag f0, f1;
    load_frag(f0, sA0 + (s0 % 3) * SA_BYTES, sB0 + (s0 & 1) * SB_BYTES, 0, wt, ww, lane);
    for (int s = s0; s < s1; s++) {
        uint32_t o[8];
        issue(s + 2, (s & 3) == 0 && s + 4 < s1 ? (s >> 2) + 1 : -1);
        decode(s + 1 < s1 ? s + 1 : s, o);
        load_frag(f1, sA0 + (s % 3) * SA_BYTES, sB0 + (s & 1) * SB_BYTES, 1, wt, ww, lane);
        mma_frag(acc, f0);
        if (s + 1 < s1) store_dec(s + 1, o);
        cp_wait<1>();
        __syncthreads();
        load_frag(f0, sA0 + ((s + 1) % 3) * SA_BYTES, sB0 + ((s + 1) & 1) * SB_BYTES, 0, wt, ww, lane);
        mma_frag(acc, f1);
    }
}
#endif // KQF16_DEVICE

// dump (lab fixture only, nullptr in ggml; plain mode): every decoded B stage of token tile 0 also goes to dump[w][k].
template <bool Q6, bool PLANT>
__global__ void __launch_bounds__(NTH, 1)
kq_f16_gemm(const half * __restrict__ X, int64_t ldx, const uint8_t * __restrict__ W, float * __restrict__ D, int64_t ldd,
            int M, int N, int K, half * __restrict__ dump, Split sp) {
#ifdef KQF16_DEVICE
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wt = warp & 3, ww = warp >> 2;
    const int nb = K / QK, NW = N / BW, NT = (M + BT - 1) / BT;
    float acc[4][8][4];
    auto tok_of = [&](int tile) { return (sp.tfast ? tile % NT : tile / NW) * BT; };
    auto w_of   = [&](int tile) { return (sp.tfast ? tile / NT : tile % NW) * BW; };
    auto run = [&](int tile, int sb0, int sb1) {
        const int tok0 = tok_of(tile), w0 = w_of(tile);
        if constexpr (Q6) q6k_tile<PLANT>(acc, X, ldx, W, M, K, dump, tok0, w0, sb0, sb1);
        else q4k_tile<PLANT>(acc, X, ldx, W, M, K, dump, tok0, w0, sb0, sb1);
    };
    auto store = [&](int tile) {
        store_d(acc, D, ldd, tok_of(tile), w_of(tile), M, wt, ww, lane);
    };
    if ((int) blockIdx.x >= sp.sk_ctas) {
        const int tile = sp.sk_tiles + (int) blockIdx.x - sp.sk_ctas;
        run(tile, 0, nb);
        store(tile);
        return;
    }
    const int64_t total = (int64_t) sp.sk_tiles * nb;
    int it = (int) (total * blockIdx.x / sp.sk_ctas);
    const int it1 = (int) (total * (blockIdx.x + 1) / sp.sk_ctas);
    while (it < it1) {
        const int tile = it / nb, sb0 = it - tile * nb;
        const int sb1 = min(nb, sb0 + (it1 - it));
        run(tile, sb0, sb1);
        if (sb0 > 0) {
            sk_partial_out(acc, sp.ws + (int64_t) blockIdx.x * (BT * BW), sp.flags + tile, tid);
        } else {
            if (sb1 < nb) {   // the next CTA holds [sb1, nb) of this tile and wrote it as its first segment
                sk_partial_in(acc, sp.ws + (int64_t) (blockIdx.x + 1) * (BT * BW), sp.flags + tile, tid);
            }
            store(tile);
        }
        it += sb1 - sb0;
    }
#else
    (void) X; (void) ldx; (void) W; (void) D; (void) ldd; (void) M; (void) N; (void) K; (void) dump; (void) sp;
#ifdef NO_DEVICE_CODE
    NO_DEVICE_CODE;   // the host gate (cp_async_available) never dispatches to an image without the kernel body
#endif
#endif
}

// Fused gate/up + GLU for Q4_K: H[t][c] = Epi()(G[t][c], U[t][c]) as f16 (round to nearest), where G and U are the
// f32 values kq_f16_gemm<false, false> stores for gate weight Wg and up weight Wu (N rows each). Each CTA decodes 64
// rows of both into one 128-row B tile, so every output runs the same superblock loop, MMA sequence and k order as in
// kq_f16_gemm and G, U are bit-identical to it in plain mode (no stream-K split here: the caller only fuses shapes that
// plan() runs plain). Tiles: 2 * N / BW weight tiles of 64 output columns.
template <class Epi>
__global__ void __launch_bounds__(NTH, 1)
kq_f16_glu_gemm(const half * __restrict__ X, int64_t ldx, const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
                half * __restrict__ H, int64_t ldh, int M, int N, int K, int tfast) {
#ifdef KQF16_DEVICE
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wt = warp & 3, ww = warp >> 2;
    const int nb = K / QK, NW = 2 * N / BW, NT = (M + BT - 1) / BT;
    const int tile = blockIdx.x;
    const int tok0 = (tfast ? tile % NT : tile / NW) * BT;
    const int w0 = (tfast ? tile / NT : tile % NW) * BW;
    float acc[4][8][4];
    q4k_tile<false, true>(acc, X, ldx, Wg, M, K, nullptr, tok0, w0, 0, nb, Wu);
    const int g = lane >> 2, t4 = lane & 3;
    const Epi epi;
#pragma unroll
    for (int mi = 0; mi < 4; mi++)
#pragma unroll
        for (int p = 0; p < 4; p++) {
            const int t = tok0 + 64 * wt + 16 * mi + g;
            const int c = w0 / 2 + 32 * ww + 8 * p + 2 * t4;
            const float (&G)[4] = acc[mi][2 * p], (&U)[4] = acc[mi][2 * p + 1];
            if (t < M) {
                *(half2 *) (H + (int64_t) t * ldh + c) = __halves2half2(__float2half_rn(epi(G[0], U[0])), __float2half_rn(epi(G[1], U[1])));
            }
            if (t + 8 < M) {
                *(half2 *) (H + (int64_t) (t + 8) * ldh + c) = __halves2half2(__float2half_rn(epi(G[2], U[2])), __float2half_rn(epi(G[3], U[3])));
            }
        }
#else
    (void) X; (void) ldx; (void) Wg; (void) Wu; (void) H; (void) ldh; (void) M; (void) N; (void) K; (void) tfast;
#ifdef NO_DEVICE_CODE
    NO_DEVICE_CODE;
#endif
#endif
}

// Host side. q6: false = Q4_K, true = Q6_K.
// Q6_K needs nb = K / 256 to be a multiple of 4: 8-byte aligned rows for the cp.async windows, and an odd last block
// per row so that the d word read of q6k_tile stays inside the row.
static inline bool shape_ok(bool q6, int64_t N, int64_t K) {
    return K % QK == 0 && N % BW == 0 && (!q6 || (K / QK) % 4 == 0) && K / BK < (1 << 20);
}

// Stream-K plan for T tiles on n_sm SMs: share the last partial wave plus one full wave (sk_tiles = T mod n_sm +
// n_sm) among n_sm CTAs when the partial wave would leave at least half the SMs idle; otherwise plain (measured:
// stream-K loses ~1.5% on ssm_out and gate/up, whose last waves are 70-79% full, and wins 2-13% below 50%).
static inline Split plan(int M, int N, int n_sm) {
    const int T = (N / BW) * ((M + BT - 1) / BT);
    Split sp = { nullptr, nullptr, 0, 0, 0 };
    const int rem = T % n_sm;
    if (T > n_sm && rem != 0 && rem < n_sm / 2) {
        sp.sk_ctas = n_sm;
        sp.sk_tiles = rem + n_sm;
    }
    return sp;
}
static inline size_t ws_floats(const Split & sp) { return (size_t) sp.sk_ctas * BT * BW; }

static inline int smem_bytes(bool q6) { return q6 ? Q6_SMEM : Q4_SMEM; }

// sp from plan(); when sp.sk_ctas > 0 the caller provides sp.ws (ws_floats) and sp.flags (sk_tiles ints, zeroed).
// The caller raises the kernel's dynamic shared memory limit to smem_bytes(q6) on the current device first.
template <bool PLANT = false>
static inline void launch(bool q6, const half * X, int64_t ldx, const void * W, float * D, int64_t ldd, int M, int N, int K,
                          Split sp, cudaStream_t stream, half * dump = nullptr) {
    const int T = (N / BW) * ((M + BT - 1) / BT);
    const dim3 grid(sp.sk_ctas + T - sp.sk_tiles);
    if (q6) {
        kq_f16_gemm<true, PLANT><<<grid, NTH, Q6_SMEM, stream>>>(X, ldx, (const uint8_t *) W, D, ldd, M, N, K, dump, sp);
    } else {
        kq_f16_gemm<false, PLANT><<<grid, NTH, Q4_SMEM, stream>>>(X, ldx, (const uint8_t *) W, D, ldd, M, N, K, dump, sp);
    }
}

} // namespace kqf16
