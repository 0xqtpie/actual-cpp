#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-float.cuh"
#include "common-math.cuh"
#include "mmq-few.cuh"
#include "convert.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"
#include "soa.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <atomic>
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iterator>
#include <string>
#include <type_traits>

// NVIDIA only: the kernel uses the NVIDIA int8 MMA fragment layout and cp.async.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

using namespace ggml_cuda_mma;

// Few-row MMQ: int8 MMA mat-mul for 2-32 src1 columns. A CUDA block has 16 src0 rows (32 for 2 column groups on large matrices).
// Its warps split K in units of 256 values and copy raw src0 rows into their own cp.async ring, src1 is quantized to the MMA fragment layout.
// Q8_0 weights in the SoA layout (soa.cuh) are read in place by their own reader: a ring stage holds the int8 values of
// its units followed by their fp16 scales, and the dot products are those of the GGUF reader in the same order.
// MUL_MAT_ID: one column group per expert and CUDA block, for short rows the warps split the rows instead of K (64 rows per block).

// Upstream stops at 3 column groups. A 4th still beats MMQ on GB10; 6 and 8 groups measured behind it on most shapes.
static constexpr int MMQ_FEW_MAX_NCG = 4;  // max. number of column groups
static constexpr int MMQ_FEW_NROWS   = 16; // src0 rows of one MMA tile
static constexpr int MMQ_FEW_NWARPS  = 4;

template <ggml_type type>
static constexpr __host__ __device__ int mmq_few_unit_size_of() {
    return QK_K/ggml_cuda_type_traits<type>::qk*ggml_cuda_type_traits<type>::bs;
}

// src0 bytes per 256 values, 0 for the types without a few-row decoder.
static constexpr __host__ __device__ int mmq_few_unit_size(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:   return mmq_few_unit_size_of<GGML_TYPE_Q8_0>();
        case GGML_TYPE_Q3_K:   return mmq_few_unit_size_of<GGML_TYPE_Q3_K>();
        case GGML_TYPE_Q4_K:   return mmq_few_unit_size_of<GGML_TYPE_Q4_K>();
        case GGML_TYPE_Q5_K:   return mmq_few_unit_size_of<GGML_TYPE_Q5_K>();
        case GGML_TYPE_Q6_K:   return mmq_few_unit_size_of<GGML_TYPE_Q6_K>();
        case GGML_TYPE_IQ3_S:  return mmq_few_unit_size_of<GGML_TYPE_IQ3_S>();
        case GGML_TYPE_IQ4_NL: return mmq_few_unit_size_of<GGML_TYPE_IQ4_NL>();
        case GGML_TYPE_IQ4_XS: return mmq_few_unit_size_of<GGML_TYPE_IQ4_XS>();
        default:               return 0;
    }
}

// Q4_K and Q5_K also need the src1 sums for their mins.
static constexpr __host__ __device__ mmq_q8_1_ds_layout mmq_few_ds_layout(const ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ? MMQ_Q8_1_DS_LAYOUT_DS4 : MMQ_Q8_1_DS_LAYOUT_D4;
}

// Units of 256 values per ring stage: 1 for Q6_K, 3 column groups (fewer free registers) and 32-row tiles (2 blocks per SM), else 2.
static constexpr __host__ __device__ int mmq_few_nunits_stage(const ggml_type type, const int ncg, const int nmt) {
    return type == GGML_TYPE_Q6_K || ncg > 2 || nmt > 1 ? 1 : 2;
}

// A third ring stage only makes Q6_K faster, the other types get slower on large matrices.
static constexpr __host__ __device__ int mmq_few_nstages(const ggml_type type) {
    return type == GGML_TYPE_Q6_K ? 3 : 2;
}

// The src0 data of a ring stage does not fill whole 16 byte chunks, it is copied from the preceding 16 byte boundary.
static constexpr __host__ __device__ bool mmq_few_unaligned(const ggml_type type, const int nunits_stage) {
    return (nunits_stage*mmq_few_unit_size(type)) % 16 != 0;
}

// for unaligned data the max. over the 8 possible start offsets
static constexpr __host__ __device__ int mmq_few_nchunks(const ggml_type type, const int nunits_stage) {
    const int nbytes = nunits_stage*mmq_few_unit_size(type);
    return mmq_few_unaligned(type, nunits_stage) ? (14 + nbytes + 15)/16 : nbytes/16;
}

// Unaligned rows are padded to an odd number of 16 byte chunks against bank conflicts, for aligned rows the padding costs more than it saves.
static constexpr __host__ __device__ int mmq_few_sram_stride(const ggml_type type, const int nunits_stage) {
    const int nchunks = mmq_few_nchunks(type, nunits_stage);
    return mmq_few_unaligned(type, nunits_stage) && nchunks % 2 == 0 ? 16*(nchunks + 1) : 16*nchunks;
}

// With Q6_K and Q8_0 two CUDA blocks with 32-row tiles would not fit into an SM.
static constexpr __host__ __device__ bool mmq_few_tall_supported(const ggml_type type) {
    return type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
           type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS;
}

// MUL_MAT_ID with fewer than 2 units of 256 values per warp: the warps split the rows, each warp has its own 16 rows.
static constexpr __host__ __device__ bool mmq_few_ksplit(const bool has_ids, const int nunits) {
    return !has_ids || nunits >= 2*MMQ_FEW_NWARPS;
}

static __host__ __device__ __forceinline__ int mmq_few_nunits_stage_launch(
        const ggml_type type, const int ncg, const int nmt, const bool has_ids, const int nunits) {
    return has_ids && !mmq_few_ksplit(has_ids, nunits) ? 1 : mmq_few_nunits_stage(type, ncg, nmt);
}

#if defined(CP_ASYNC_AVAILABLE)

// The src1 fragments of a lane for one unit of 256 values, see quantize.cuh.
struct mmq_few_y_frag {
    int4 qs[4];
    int4 ds[4];
};

static __device__ __forceinline__ void mmq_few_load_y(mmq_few_y_frag & yf, const int4 * y) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yf.qs[j] = y[j*WARP_SIZE + threadIdx.x];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yf.ds[j] = y[4*WARP_SIZE + 4*(threadIdx.x % 4) + j];
    }
}

static __device__ __forceinline__ int2 mmq_few_get_b(const mmq_few_y_frag & yf, const int s) {
    const int4 q = yf.qs[s/2];
    return s % 2 == 0 ? make_int2(q.x, q.y) : make_int2(q.z, q.w);
}

template <mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ float2 mmq_few_get_d(const mmq_few_y_frag & yf, const int s) {
    if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
        const float * d = (const float *) &yf.ds[s/2];
        return make_float2(d[2*(s % 2) + 0], d[2*(s % 2) + 1]);
    } else {
        const half2 * ds = (const half2 *) &yf.ds[s/2];
        return make_float2(__low2float(ds[2*(s % 2) + 0]), __low2float(ds[2*(s % 2) + 1]));
    }
}

static __device__ __forceinline__ float2 mmq_few_get_sum(const mmq_few_y_frag & yf, const int s) {
    const half2 * ds = (const half2 *) &yf.ds[s/2];
    return make_float2(__high2float(ds[2*(s % 2) + 0]), __high2float(ds[2*(s % 2) + 1]));
}

// C.x[0], C.x[1]: row g, columns 2t and 2t+1. C.x[2], C.x[3]: row g+8.
static __device__ __forceinline__ tile<16, 8, int> mmq_few_mma(const int (&lo)[2], const int (&hi)[2], const int2 b) {
    tile<16, 8, int> A;
    A.x[0] = lo[0];
    A.x[1] = lo[1];
    A.x[2] = hi[0];
    A.x[3] = hi[1];
    tile<8, 8, int> B;
    B.x[0] = b.x;
    B.x[1] = b.y;
    tile<16, 8, int> C;
    mma(C, A, B);
    return C;
}

static __device__ __forceinline__ tile<16, 8, int> mmq_few_mma_k16(const int (&a)[2], const int b) {
    tile<16, 4, int> A;
    A.x[0] = a[0];
    A.x[1] = a[1];
    tile<8, 4, int> B;
    B.x[0] = b;
    tile<16, 8, int> C;
    mma(C, A, B);
    return C;
}

// sum_d += d * (C * ls) of sub-block s for all column groups, ls are the src0 row scales
template <ggml_type type, int ncg, typename scale_t>
static __device__ __forceinline__ void mmq_few_mma_add(
        const int (&lo)[2], const int (&hi)[2], const scale_t (&ls)[2], const mmq_few_y_frag (&yf)[ncg], const int s, float (&sum_d)[ncg][4]) {
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
        const tile<16, 8, int> C = mmq_few_mma(lo, hi, mmq_few_get_b(yf[c], s));

        const float2 d = mmq_few_get_d<mmq_few_ds_layout(type)>(yf[c], s);
        sum_d[c][0] += d.x * float(C.x[0]*ls[0]);
        sum_d[c][1] += d.y * float(C.x[1]*ls[0]);
        sum_d[c][2] += d.x * float(C.x[2]*ls[1]);
        sum_d[c][3] += d.y * float(C.x[3]*ls[1]);
    }
}

// Same with one k=16 MMA per half of sub-block s, the int8 scales of the halves are bytes 0 and 1 of sc[r].
template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_mma_k16_add(
        const int (&lo)[2], const int (&hi)[2], const int (&sc)[2], const mmq_few_y_frag (&yf)[ncg], const int s, float (&sum_d)[ncg][4]) {
    const int sc_lo[2] = {(int8_t) sc[0], (int8_t) sc[1]};
    const int sc_hi[2] = {(int8_t) (sc[0] >> 8), (int8_t) (sc[1] >> 8)};
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
        const int2 b = mmq_few_get_b(yf[c], s);
        const tile<16, 8, int> C_lo = mmq_few_mma_k16(lo, b.x);
        const tile<16, 8, int> C_hi = mmq_few_mma_k16(hi, b.y);

        const float2 d = mmq_few_get_d<mmq_few_ds_layout(type)>(yf[c], s);
        sum_d[c][0] += d.x * float(C_lo.x[0]*sc_lo[0] + C_hi.x[0]*sc_hi[0]);
        sum_d[c][1] += d.y * float(C_lo.x[1]*sc_lo[0] + C_hi.x[1]*sc_hi[0]);
        sum_d[c][2] += d.x * float(C_lo.x[2]*sc_lo[1] + C_hi.x[2]*sc_hi[1]);
        sum_d[c][3] += d.y * float(C_lo.x[3]*sc_lo[1] + C_hi.x[3]*sc_hi[1]);
    }
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_add_scaled(float (&sum)[ncg][4], const float (&d)[2], const float (&sum_d)[ncg][4]) {
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            sum[c][l] += d[l/2]*sum_d[c][l];
        }
    }
}

// vec_dot: one unit of 256 values of the 16 rows of a warp, x[0] and x[1] are the rows g and g+8 of lane (g, t).
// The lane decodes the values [4t, 4t + 4) and [16 + 4t, 16 + 4t + 4) of each sub-block, its A fragments.

template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q45_K(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    using block_t = std::conditional_t<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>;
    const int t = threadIdx.x % 4;

    int   qs[2][4][2];
    [[maybe_unused]] int qh[2][2]; // Q5_K: bit s holds the high bit of sub-block s
    int   sc[2][2];
    int   mn[2][2];
    float d[2];
    float dmin[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const block_t * bx = (const block_t *) x[r];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            qs[r][j][0] = get_int_b4(bx->qs + 32*j,      t);
            qs[r][j][1] = get_int_b4(bx->qs + 32*j + 16, t);
        }
        if constexpr (type == GGML_TYPE_Q5_K) {
            qh[r][0] = get_int_b4(bx->qh,      t);
            qh[r][1] = get_int_b4(bx->qh + 16, t);
        }
        const int4 hdr = *(const int4 *) bx; // dm and the 12 scale bytes
        const int scales[3] = {hdr.y, hdr.z, hdr.w};
        sc[r][0] = unpack_scales_q45_K(scales, 0);
        sc[r][1] = unpack_scales_q45_K(scales, 1);
        mn[r][0] = unpack_scales_q45_K(scales, 2);
        mn[r][1] = unpack_scales_q45_K(scales, 3);
        const float2 dm = __half22float2(bx->dm);
        d[r]    = dm.x;
        dmin[r] = dm.y;
    }

    float sum_d[ncg][4] = {{0.0f}};
    float sum_m[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int j     = s/2;
        const int shift = 4*(s % 2);
        int lo[2];
        int hi[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            lo[r] = (qs[r][j][0] >> shift) & 0x0F0F0F0F;
            hi[r] = (qs[r][j][1] >> shift) & 0x0F0F0F0F;
            if constexpr (type == GGML_TYPE_Q5_K) {
                lo[r] |= ((qh[r][0] >> s) & 0x01010101) << 4;
                hi[r] |= ((qh[r][1] >> s) & 0x01010101) << 4;
            }
        }
        const int   ls[2] = {(sc[0][s/4] >> (8*(s % 4))) & 0xFF, (sc[1][s/4] >> (8*(s % 4))) & 0xFF};
        const float m0    = (mn[0][s/4] >> (8*(s % 4))) & 0xFF;
        const float m1    = (mn[1][s/4] >> (8*(s % 4))) & 0xFF;
        mmq_few_mma_add<type>(lo, hi, ls, yf, s, sum_d);
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            const float2 sm = mmq_few_get_sum(yf[c], s);
            sum_m[c][0] += m0 * sm.x;
            sum_m[c][1] += m0 * sm.y;
            sum_m[c][2] += m1 * sm.x;
            sum_m[c][3] += m1 * sm.y;
        }
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            sum[c][l] += d[l/2]*sum_d[c][l] - dmin[l/2]*sum_m[c][l];
        }
    }
}

// Q6_K and Q3_K have a scale per 16 values: one k=16 MMA per half of a sub-block.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q6_K(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        d[r] = __half2float(((const block_q6_K *) x[r])->d);
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        int ql[2][2][2]; // [row][ql offset 0 or 32][lo or hi]
        int qh[2][2];
        int sc[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_q6_K * bx = (const block_q6_K *) x[r];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                ql[r][k][0] = get_int_b2(bx->ql + 64*n + 32*k,      t);
                ql[r][k][1] = get_int_b2(bx->ql + 64*n + 32*k + 16, t);
            }
            qh[r][0] = get_int_b2(bx->qh + 32*n,      t);
            qh[r][1] = get_int_b2(bx->qh + 32*n + 16, t);
            sc[r][0] = get_int_b2(bx->scales + 8*n, 0);
            sc[r][1] = get_int_b2(bx->scales + 8*n, 1);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s = 4*n + j;
            int lo[2];
            int hi[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                lo[r] = __vsub4(((ql[r][j % 2][0] >> (4*(j/2))) & 0x0F0F0F0F) | (((qh[r][0] >> (2*j)) & 0x03030303) << 4), 0x20202020);
                hi[r] = __vsub4(((ql[r][j % 2][1] >> (4*(j/2))) & 0x0F0F0F0F) | (((qh[r][1] >> (2*j)) & 0x03030303) << 4), 0x20202020);
            }
            const int sc_s[2] = {sc[0][j/2] >> (16*(j % 2)), sc[1][j/2] >> (16*(j % 2))}; // scales 2s and 2s+1
            mmq_few_mma_k16_add<GGML_TYPE_Q6_K>(lo, hi, sc_s, yf, s, sum_d);
        }
    }
    mmq_few_add_scaled(sum, d, sum_d);
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q3_K(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    int   hm[2][2];
    int   sc[2][4]; // the 16 scales of a row as int8, minus 32
    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const block_q3_K * bx = (const block_q3_K *) x[r];
        hm[r][0] = ~get_int_b2(bx->hmask,      t); // a set bit means that 4 is subtracted
        hm[r][1] = ~get_int_b2(bx->hmask + 16, t);
#pragma unroll
        for (int ksc = 0; ksc < 4; ++ksc) {
            sc[r][ksc] = unpack_scales_q3_K(bx->scales, ksc);
        }
        d[r] = __half2float(bx->d);
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        int qs[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_q3_K * bx = (const block_q3_K *) x[r];
            qs[r][0] = get_int_b2(bx->qs + 32*n,      t);
            qs[r][1] = get_int_b2(bx->qs + 32*n + 16, t);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s = 4*n + j;
            int lo[2];
            int hi[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                lo[r] = __vsub4((qs[r][0] >> (2*j)) & 0x03030303, ((hm[r][0] >> s) & 0x01010101) << 2);
                hi[r] = __vsub4((qs[r][1] >> (2*j)) & 0x03030303, ((hm[r][1] >> s) & 0x01010101) << 2);
            }
            const int sc_s[2] = {sc[0][s/2] >> (16*(s % 2)), sc[1][s/2] >> (16*(s % 2))}; // scales 2s and 2s+1
            mmq_few_mma_k16_add<GGML_TYPE_Q3_K>(lo, hi, sc_s, yf, s, sum_d);
        }
    }
    mmq_few_add_scaled(sum, d, sum_d);
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_iq4_xs(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    float d[2];
    int   scales_h[2];
    int   scales_l[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const block_iq4_xs * bx = (const block_iq4_xs *) x[r];
        d[r]        = __half2float(bx->d);
        scales_h[r] = bx->scales_h;
        scales_l[r] = get_int_b4(bx->scales_l, 0);
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        int ls[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_iq4_xs * bx = (const block_iq4_xs *) x[r];
            const int2 v = get_int_from_table_16(get_int_b4(bx->qs + 16*s, t), kvalues_iq4nl);
            lo[r] = v.x;
            hi[r] = v.y;
            ls[r] = (((scales_l[r] >> (4*s)) & 0x0F) | (((scales_h[r] >> (2*s)) & 0x03) << 4)) - 32;
        }
        mmq_few_mma_add<GGML_TYPE_IQ4_XS>(lo, hi, ls, yf, s, sum_d);
    }
    mmq_few_add_scaled(sum, d, sum_d);
}

// Q8_0 and IQ4_NL have a block with its own scale per 32 values.
template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q8_0_iq4_nl(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int   lo[2];
        int   hi[2];
        float d[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if constexpr (type == GGML_TYPE_Q8_0) {
                const block_q8_0 * bx = (const block_q8_0 *) x[r] + s;
                lo[r] = get_int_b2(bx->qs,      t);
                hi[r] = get_int_b2(bx->qs + 16, t);
                d[r]  = __half2float(bx->d);
            } else {
                const block_iq4_nl * bx = (const block_iq4_nl *) x[r] + s;
                const int2 v = get_int_from_table_16(get_int_b2(bx->qs, t), kvalues_iq4nl);
                lo[r] = v.x;
                hi[r] = v.y;
                d[r]  = __half2float(bx->d);
            }
        }
        mmq_few_mma_add<type>(lo, hi, d, yf, s, sum);
    }
}

// Q8_0 in the SoA layout: qs[r] are the 256 int8 values of the unit, d[r] its 8 block scales.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q8_0_soa(
        const char * const (&qs)[2], const half * const (&dh)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int   lo[2];
        int   hi[2];
        float d[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            lo[r] = get_int_b4(qs[r] + 32*s,      t);
            hi[r] = get_int_b4(qs[r] + 32*s + 16, t);
            d[r]  = __half2float(dh[r][s]);
        }
        mmq_few_mma_add<GGML_TYPE_Q8_0>(lo, hi, d, yf, s, sum);
    }
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_iq3_s(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        d[r] = __half2float(((const block_iq3_s *) x[r])->d);
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        int ls[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_iq3_s * bx = (const block_iq3_s *) x[r];
            const int qh = bx->qh[s];
            // the values [4k, 4k + 4) of a sub-block come from grid entry k, with the signs in bits 4*(k%2) of byte k/2
            const int k_lo = t;
            const int k_hi = 4 + t;
            const int grid_lo = iq3s_grid[bx->qs[8*s + k_lo] | (((qh >> k_lo) & 1) << 8)];
            const int grid_hi = iq3s_grid[bx->qs[8*s + k_hi] | (((qh >> k_hi) & 1) << 8)];
            const int sign_lo = (bx->signs[4*s + k_lo/2] >> (4*(k_lo % 2))) & 0x0F;
            const int sign_hi = (bx->signs[4*s + k_hi/2] >> (4*(k_hi % 2))) & 0x0F;
            const int mask_lo = __vcmpne4(((sign_lo & 0x03) << 7) | ((sign_lo & 0x0C) << 21), 0x00000000);
            const int mask_hi = __vcmpne4(((sign_hi & 0x03) << 7) | ((sign_hi & 0x0C) << 21), 0x00000000);
            lo[r] = __vsub4(grid_lo ^ mask_lo, mask_lo);
            hi[r] = __vsub4(grid_hi ^ mask_hi, mask_hi);
            ls[r] = 1 + 2*((bx->scales[s/2] >> (4*(s % 2))) & 0x0F);
        }
        mmq_few_mma_add<GGML_TYPE_IQ3_S>(lo, hi, ls, yf, s, sum_d);
    }
    mmq_few_add_scaled(sum, d, sum_d);
}

template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    if constexpr (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL) {
        mmq_few_vec_dot_q8_0_iq4_nl<type, ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        mmq_few_vec_dot_q3_K<ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        mmq_few_vec_dot_q45_K<type, ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        mmq_few_vec_dot_q6_K<ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        mmq_few_vec_dot_iq3_s<ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        mmq_few_vec_dot_iq4_xs<ncg>(x, yf, sum);
    } else {
        static_assert(type == GGML_TYPE_COUNT, "unsupported type");
    }
}

#endif // defined(CP_ASYNC_AVAILABLE)

// soa: x holds Q8_0 rows in the SoA layout, [qs int8[K] | d fp16[K/32]], K = 256*nunits
// has_ids: MUL_MAT_ID, blockIdx.y is a pair produced by quantize_mmq_few_id_q8_1.
template <ggml_type type, int ncg, int nmt, bool soa = false, bool has_ids = false, bool fused = false>
__launch_bounds__(MMQ_FEW_NWARPS*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_q_few(
        const char * x, const int4 * y_ptr, float * dst,
        const int nunits, const int nrows_x, const int ncols_dst, const int64_t stride_row_x, const int stride_col_dst,
        const int channel_ratio, const int64_t stride_channel_x, const int stride_channel_dst,
        const int sample_ratio, const int64_t stride_sample_x, const int stride_sample_dst, const bool x_is_constant, const int * pairs,
        const char * x_gate = nullptr, const ggml_glu_op glu_op = GGML_GLU_OP_SWIGLU, const float glu_limit = 0.0f) {
#if defined(CP_ASYNC_AVAILABLE)
    constexpr int nwarps    = MMQ_FEW_NWARPS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == WARP_SIZE, "unsupported warp size");
    static_assert(!has_ids || (ncg == 1 && nmt == 1), "unsupported MUL_MAT_ID config");
    static_assert(!fused || (has_ids && !soa && ncg == 1 && nmt == 1), "unsupported fused config");

    constexpr int  unit_size        = mmq_few_unit_size(type);
    constexpr int  nrows            = nmt*MMQ_FEW_NROWS;
    constexpr int  nunits_stage_max = mmq_few_nunits_stage(type, ncg, nmt);
    const int      nunits_stage     = mmq_few_nunits_stage_launch(type, ncg, nmt, has_ids, nunits);
    constexpr int  nstages          = mmq_few_nstages(type);
    const bool     unaligned        = mmq_few_unaligned(type, nunits_stage);
    const int      nchunks          = mmq_few_nchunks(type, nunits_stage);
    const int      sram_stride      = mmq_few_sram_stride(type, nunits_stage);
    const int      nbytes_stage     = nrows*sram_stride;
    const int      ncopies          = nrows*nchunks;
    static_assert(unit_size > 0, "unsupported type");
    static_assert(!soa || (type == GGML_TYPE_Q8_0 && !mmq_few_unaligned(type, nunits_stage_max)), "the SoA layout is a Q8_0 layout of 16 byte aligned rows");

    extern __shared__ char data_mmq_few[];
    char * ring = data_mmq_few + threadIdx.y*nstages*nbytes_stage;

    const bool ksplit   = mmq_few_ksplit(has_ids, nunits);
    const int  row0_blk = blockIdx.x*(ksplit ? nrows : nwarps*nrows);
    const int  row0     = ksplit ? row0_blk : row0_blk + threadIdx.y*nrows;
    const int  iu_begin = ksplit ? nunits_stage*threadIdx.y : 0;
    const int  iu_step  = ksplit ? nunits_stage*nwarps : nunits_stage;

    const int channel_dst = blockIdx.y;
    const int sample_dst  = blockIdx.z;
    const int nchannels   = gridDim.y;

    int ncols = ncols_dst;
    [[maybe_unused]] const int * pair = nullptr;
    if constexpr (has_ids) {
        ggml_cuda_pdl_sync(); // the pairs come from the preceding kernel
        pair  = pairs + channel_dst*MMQ_FEW_PAIR_INTS;
        ncols = pair[1];
        if (ncols == 0) {
            return;
        }
        x += int64_t(pair[0])*stride_channel_x;
        if constexpr (fused) {
            x_gate += int64_t(pair[0])*stride_channel_x;
        }
    } else {
        x   += int64_t(sample_dst/sample_ratio)*stride_sample_x + int64_t(channel_dst/channel_ratio)*stride_channel_x;
        dst += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;
    }
    const int4 * GGML_CUDA_RESTRICT y = y_ptr + (int64_t(sample_dst)*nchannels + channel_dst)*nunits*ncg*MMQ_FEW_Q8_1_INT4;

    auto load_y = [&](mmq_few_y_frag (&yf)[ncg], const int iu) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            mmq_few_load_y(yf[c], y + (int64_t(iu)*ncg + c)*MMQ_FEW_Q8_1_INT4);
        }
    };

    auto run_k_loop = [&](const char * x_base, float (&acc)[nmt][ncg][4], const bool do_pdl_wait) {
        // No bounds check for the units, the gate makes nunits a multiple of nunits_stage.
        // The extra bytes of unaligned data are inside the allocation, which ggml aligns and pads to 128 bytes.
        auto load_stage = [&](const int stage, const int iu0) {
            const unsigned int dst_stage = ggml_cuda_cvta_generic_to_shared(ring + stage*nbytes_stage);
#pragma unroll
            for (int c0 = 0; c0 < ncopies; c0 += warp_size) {
                const int c  = c0 + threadIdx.x;
                const int i  = c / nchunks;
                const int ic = c % nchunks;
                if (ncopies % warp_size == 0 || c < ncopies) {
                    const int row = min(row0 + i, nrows_x - 1);
                    const char * src = x_base + int64_t(row)*stride_row_x + int64_t(iu0)*unit_size;
                    if constexpr (soa) {
                        const int nchunks_qs = nunits_stage*(QK_K/16);
                        const char * row_x = x_base + int64_t(row)*stride_row_x;
                        src = ic < nchunks_qs ? row_x + int64_t(iu0)*QK_K + 16*ic :
                                                row_x + int64_t(nunits)*QK_K + int64_t(iu0)*16 + 16*(ic - nchunks_qs);
                        cp_async_cg_16<0>(dst_stage + i*sram_stride + 16*ic, src);
                    } else if (unaligned) {
                        const int off = (uintptr_t) src % 16;
                        if (16*ic < off + nunits_stage*unit_size) {
                            cp_async_cg_16<0>(dst_stage + i*sram_stride + 16*ic, src - off + 16*ic);
                        }
                    } else {
                        cp_async_cg_16<0>(dst_stage + i*sram_stride + 16*ic, src + 16*ic);
                    }
                }
            }
        };

        // offsets of the rows of this lane from their 16 byte boundary
        int off_row[2*nmt] = {0};
        if (unaligned) {
#pragma unroll
            for (int r = 0; r < 2*nmt; ++r) {
                const int row = min(row0 + int(threadIdx.x)/4 + 8*r, nrows_x - 1);
                off_row[r] = (uintptr_t) (x_base + int64_t(row)*stride_row_x) % 16;
            }
        }

        // Only weights, which no preceding kernel writes, are read before the PDL wait.
        if (do_pdl_wait && !x_is_constant) {
            ggml_cuda_pdl_sync();
        }

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // DGX Spark DRAM serves the short row pieces of the stage copies slowly, so the rows of the block are first prefetched into L2 in address order.
        {
            const int     tid       = threadIdx.y*warp_size + threadIdx.x;
            const int     nrows_blk = min(ksplit ? nrows : nwarps*nrows, nrows_x - row0_blk);
            const int64_t row_bytes = int64_t(nunits)*unit_size;
            const bool    contig    = stride_row_x == row_bytes;
            for (int ir = 0; ir < (contig ? 1 : nrows_blk); ++ir) {
                const uintptr_t p0 = (uintptr_t) (x_base + int64_t(row0_blk + ir)*stride_row_x);
                const uintptr_t p1 = p0 + (contig ? nrows_blk*row_bytes : row_bytes);
                for (uintptr_t p = (p0 & ~uintptr_t(127)) + 128*tid; p < p1; p += 128*nwarps*warp_size) {
                    ggml_cuda_prefetch_l2((const void *) p);
                }
            }
        }
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_GB10

#pragma unroll
        for (int stage = 0; stage < nstages - 1; ++stage) {
            const int iu0 = iu_begin + stage*iu_step;
            if (iu0 < nunits) {
                load_stage(stage, iu0);
            }
            cp_async_commit_group();
        }
        if (do_pdl_wait && x_is_constant) {
            ggml_cuda_pdl_sync();
        }

        // The next src1 fragments are loaded right after the MMAs that use the current ones, an earlier load is slower.
        mmq_few_y_frag yf[nunits_stage_max][ncg];
        if (iu_begin < nunits) {
#pragma unroll
            for (int k = 0; k < nunits_stage; ++k) {
                load_y(yf[k], iu_begin + k);
            }
        }

        for (int iter = 0, iu0 = iu_begin; iu0 < nunits; ++iter, iu0 += iu_step) {
            const int iu_load = iu0 + (nstages - 1)*iu_step;
            if (iu_load < nunits) {
                load_stage((iter + nstages - 1) % nstages, iu_load);
            }
            cp_async_commit_group();

            const bool has_next = iu0 + iu_step < nunits;

            cp_async_wait_group<nstages - 1>();
            ggml_cuda_syncwarp();

            const char * xs = ring + (iter % nstages)*nbytes_stage;
            const int off_stage = unaligned ? (iu0*unit_size) % 16 : 0;
#pragma unroll
            for (int k = 0; k < nunits_stage; ++k) {
#pragma unroll
                for (int m = 0; m < nmt; ++m) {
                    if constexpr (soa) {
                        const char * const row_s[2] = {
                            xs + (MMQ_FEW_NROWS*m + threadIdx.x/4 + 0)*sram_stride,
                            xs + (MMQ_FEW_NROWS*m + threadIdx.x/4 + 8)*sram_stride,
                        };
                        const char * const qs[2] = {row_s[0] + k*QK_K, row_s[1] + k*QK_K};
                        const half * const dh[2] = {
                            (const half *) (row_s[0] + nunits_stage*QK_K + k*16),
                            (const half *) (row_s[1] + nunits_stage*QK_K + k*16),
                        };
                        mmq_few_vec_dot_q8_0_soa<ncg>(qs, dh, yf[k], acc[m]);
                    } else {
                        const char * const xr[2] = {
                            xs + (MMQ_FEW_NROWS*m + threadIdx.x/4 + 0)*sram_stride + (off_row[2*m + 0] + off_stage) % 16 + k*unit_size,
                            xs + (MMQ_FEW_NROWS*m + threadIdx.x/4 + 8)*sram_stride + (off_row[2*m + 1] + off_stage) % 16 + k*unit_size,
                        };
                        mmq_few_vec_dot<type, ncg>(xr, yf[k], acc[m]);
                    }
                }
                if (has_next) {
                    load_y(yf[k], iu0 + iu_step + k);
                }
            }

            ggml_cuda_syncwarp(); // the stage is overwritten in the next iteration
        }
        cp_async_wait_all();
    };

    float sum[nmt][ncg][4] = {{{0.0f}}};
    run_k_loop(x, sum, true);

    float sum_gate[nmt][ncg][4] = {{{0.0f}}};
    if constexpr (fused) {
        run_k_loop(x_gate, sum_gate, false);
    }

    ggml_cuda_pdl_lc();

    // reduce the sums over the warps as one flat array
    if (ksplit) {
        constexpr int nsum = nmt*ncg*4;
        float * sum_flat = &sum[0][0][0];

        float * buf_sum = (float *) data_mmq_few;
        __syncthreads();
        if (threadIdx.y > 0) {
#pragma unroll
            for (int i = 0; i < nsum; ++i) {
                buf_sum[((threadIdx.y - 1)*nsum + i)*warp_size + threadIdx.x] = sum_flat[i];
            }
            if constexpr (fused) {
                float * sum_gate_flat = &sum_gate[0][0][0];
                float * buf_gate      = buf_sum + (nwarps - 1)*nsum*warp_size;
#pragma unroll
                for (int i = 0; i < nsum; ++i) {
                    buf_gate[((threadIdx.y - 1)*nsum + i)*warp_size + threadIdx.x] = sum_gate_flat[i];
                }
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }
#pragma unroll
        for (int w = 0; w < nwarps - 1; ++w) {
#pragma unroll
            for (int i = 0; i < nsum; ++i) {
                sum_flat[i] += buf_sum[(w*nsum + i)*warp_size + threadIdx.x];
            }
            if constexpr (fused) {
                float * sum_gate_flat = &sum_gate[0][0][0];
                float * buf_gate      = buf_sum + (nwarps - 1)*nsum*warp_size;
#pragma unroll
                for (int i = 0; i < nsum; ++i) {
                    sum_gate_flat[i] += buf_gate[(w*nsum + i)*warp_size + threadIdx.x];
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < nmt; ++m) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int i = row0 + MMQ_FEW_NROWS*m + tile<16, 8, int>::get_i(l);
                const int j = c*MMQ_FEW_NCOLS + tile<16, 8, int>::get_j(l);
                if (i < nrows_x && j < ncols) {
                    const float val = fused ? ggml_cuda_op_glu_single(glu_op, sum_gate[m][c][l], sum[m][c][l], glu_limit) : sum[m][c][l];
                    if constexpr (has_ids) {
                        const int e = pair[2 + j]; // token*n_expert_used + slot
                        dst[int64_t(e / ncols_dst)*stride_channel_dst + int64_t(e % ncols_dst)*stride_col_dst + i] = val;
                    } else {
                        dst[int64_t(j)*stride_col_dst + i] = val;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y_ptr, dst, nunits, nrows_x, ncols_dst, stride_row_x, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_dst, x_is_constant, pairs, x_gate, glu_op, glu_limit);
    NO_DEVICE_CODE;
#endif // defined(CP_ASYNC_AVAILABLE)
}

// ggml_is_constant (static in ggml.c) on the tensor that a view points to
static bool mmq_few_is_constant(const ggml_tensor * src0) {
    const ggml_tensor * x_root = src0->view_src ? src0->view_src : src0;
    return x_root->buffer && ggml_backend_buffer_get_usage(x_root->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        !(x_root->flags & GGML_TENSOR_FLAG_PARAM);
}

// MUL_MAT_ID: grid y is the pairs, the kernel takes the expert from the pair and does not use the channel and sample ratios.
template <ggml_type type, int ncg, int nmt, bool soa = false, bool has_ids = false, bool fused = false>
static void launch_mul_mat_q_few(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, cudaStream_t stream, const int * pairs = nullptr, const int npairs_max = 0,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    const int nunits = ne00 / QK_K;
    const int nunits_stage = mmq_few_nunits_stage_launch(type, ncg, nmt, has_ids, nunits);
    GGML_ASSERT(nunits % nunits_stage == 0);

    const int warp_size     = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int nbytes_shared = MMQ_FEW_NWARPS*mmq_few_nstages(type)*nmt*MMQ_FEW_NROWS*mmq_few_sram_stride(type, nunits_stage);
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q_few<type, ncg, nmt, soa, has_ids, fused>), nbytes_shared);

    const bool x_is_constant = mmq_few_is_constant(src0) && (!fusion || mmq_few_is_constant(fusion->gate));

    const int  nrows_blk = (mmq_few_ksplit(has_ids, nunits) ? 1 : MMQ_FEW_NWARPS)*nmt*MMQ_FEW_NROWS;
    const dim3 block_nums((ne01 + nrows_blk - 1) / nrows_blk, has_ids ? npairs_max : ne12, ne13);
    const dim3 block_dims(warp_size, MMQ_FEW_NWARPS, 1);
    const ggml_cuda_kernel_launch_params params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_q_few<type, ncg, nmt, soa, has_ids, fused>, params,
        (const char *) src0->data, src1_q, (float *) dst->data,
        nunits, (int) ne01, (int) ne1, (int64_t) nb01, (int) (nb1/sizeof(float)),
        (int) (ne12/ne02), (int64_t) nb02, (int) (nb2/sizeof(float)),
        (int) (ne13/ne03), (int64_t) nb03, (int) (nb3/sizeof(float)), x_is_constant, pairs,
        fusion ? (const char *) fusion->gate->data : nullptr,
        fusion ? fusion->glu_op : GGML_GLU_OP_SWIGLU,
        fusion ? fusion->glu_limit : 0.0f);
}

static int mmq_few_ncg(const int64_t ncols) {
    return (ncols + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
}

// With 2 column groups, 32-row tiles halve the src1 loads per src0 byte. With 3 column groups they spill registers.
static int mmq_few_nmt(const ggml_type type, const int ncg, const int64_t nrows_x) {
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    return mmq_few_tall_supported(type) && ncg == 2 && nrows_x >= int64_t(nsm)*2*MMQ_FEW_NROWS ? 2 : 1;
}

template <ggml_type type>
static void launch_mul_mat_q_few_switch_ncg(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, const int * pairs, const int npairs_max, const int ncg, const bool soa, cudaStream_t stream,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr) {
    GGML_ASSERT(!(pairs && soa));
    if (pairs) {
        if (fusion) {
            launch_mul_mat_q_few<type, 1, 1, false, true, true>(src0, src1, dst, src1_q, stream, pairs, npairs_max, fusion);
        } else {
            launch_mul_mat_q_few<type, 1, 1, false, true, false>(src0, src1, dst, src1_q, stream, pairs, npairs_max);
        }
        return;
    }
    if constexpr (type == GGML_TYPE_Q8_0) {
        if (soa) {
            switch (ncg) {
                case 1: launch_mul_mat_q_few<GGML_TYPE_Q8_0, 1, 1, true>(src0, src1, dst, src1_q, stream); return;
                case 2: launch_mul_mat_q_few<GGML_TYPE_Q8_0, 2, 1, true>(src0, src1, dst, src1_q, stream); return;
                case 3: launch_mul_mat_q_few<GGML_TYPE_Q8_0, 3, 1, true>(src0, src1, dst, src1_q, stream); return;
                case 4: launch_mul_mat_q_few<GGML_TYPE_Q8_0, 4, 1, true>(src0, src1, dst, src1_q, stream); return;
                default: GGML_ABORT("fatal error");
            }
        }
    }
    GGML_ASSERT(!soa);
    switch (ncg) {
        case 1:
            launch_mul_mat_q_few<type, 1, 1, false>(src0, src1, dst, src1_q, stream);
            break;
        case 2:
            if constexpr (mmq_few_tall_supported(type)) {
                if (mmq_few_nmt(type, 2, src0->ne[1]) == 2) {
                    launch_mul_mat_q_few<type, 2, 2, false>(src0, src1, dst, src1_q, stream);
                    break;
                }
            }
            launch_mul_mat_q_few<type, 2, 1, false>(src0, src1, dst, src1_q, stream);
            break;
        case 3:
            launch_mul_mat_q_few<type, 3, 1, false>(src0, src1, dst, src1_q, stream);
            break;
        case 4:
            launch_mul_mat_q_few<type, 4, 1, false>(src0, src1, dst, src1_q, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    // a fusion without a gate holds only a weight scale (NVFP4, F8_E4M3), this kernel does not take those types
    if (fusion && !fusion->gate) {
        GGML_ASSERT(!fusion->x_scale && !fusion->x_bias);
        fusion = nullptr;
    }
    if (fusion) {
        GGML_ASSERT(ids && fusion->gate && !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
        GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_shape(fusion->gate, src0) && ggml_are_same_stride(fusion->gate, src0));
    }

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == sizeof(float));
    GGML_ASSERT(nb0  == sizeof(float));
    GGML_ASSERT(ne00 % QK_K == 0);

    cudaStream_t stream = ctx.stream();

    // Repacks an eligible Q8_0 weight on its first use, before the launches below: the kernel reads weights ahead of
    // its PDL wait, which is safe only because no launch between a weight's last write and this kernel ends early.
    const bool soa = !ids && ggml_cuda_soa_prepare_reader(ctx, src0, nullptr, nullptr) != 0;
    GGML_ASSERT(!ids || !soa);

    const int nunits = ne00 / QK_K;
    const int ncg    = ids ? 1 : mmq_few_ncg(ne11);

    ggml_cuda_pool_alloc<int>  pairs(ctx.pool());
    ggml_cuda_pool_alloc<int4> src1_q_id(ctx.pool());
    const int4 * src1_q = nullptr;
    int npairs_max = 0;
    if (ids) {
        GGML_ASSERT(ids->type == GGML_TYPE_I32);
        GGML_ASSERT(ids->nb[0] == ggml_type_size(ids->type));
        GGML_ASSERT(ne1 == ids->ne[0] && ne13 == 1 && ne3 == 1);

        const int64_t n_expert_used = ids->ne[0];
        const int64_t n_tokens      = ids->ne[1];
        const int64_t nentries      = n_tokens*n_expert_used;
        const int64_t nused         = std::min(ne02, nentries);
        // an expert with c > 0 entries has ceil(c/MMQ_FEW_NCOLS) pairs, c <= n_tokens holds only without the hash kernel (it allows repeated ids in a token)
        npairs_max = (int) (nused + (nentries - nused)/MMQ_FEW_NCOLS);
        if (!quantize_mmq_few_id_use_hash(ne02, n_expert_used, n_tokens)) {
            npairs_max = (int) std::min<int64_t>(npairs_max, ne02*((n_tokens + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS));
        }

        pairs.alloc(int64_t(npairs_max)*MMQ_FEW_PAIR_INTS);
        src1_q = src1_q_id.alloc(int64_t(npairs_max)*nunits*MMQ_FEW_Q8_1_INT4);
        quantize_mmq_few_id_q8_1_cuda(src1->data, src1->type, (const int32_t *) ids->data, (void *) src1_q, pairs.get(), mmq_few_ds_layout(src0->type),
            ne00, nb11/sizeof(float), nb12/sizeof(float), ne11, ne02, n_expert_used, n_tokens, ids->nb[1]/sizeof(int32_t), npairs_max,
            dst->data, ne0, nb1/nb0, nb2/nb0, dst->type, stream);
        ctx.mmq_few_launches++;
    } else {
    // One src1 image per graph evaluation, input and layout, as for MMVQ and MMQ (common.cuh): the image is a pure
    // function of the input bytes and the layout, and lives in a buffer of this context that is only grown outside
    // CUDA graph capture.
    const mmq_q8_1_ds_layout ds_layout   = mmq_few_ds_layout(src0->type);
    const size_t             nbytes_y    = size_t(ne12)*ne13*nunits*ncg*MMQ_FEW_Q8_1_INT4*sizeof(int4);
    auto &                   sq          = ctx.mmq_few_shared_quant;
    const bool               sq_eligible = ne12 == 1 && ne13 == 1 && ctx.curr_stream_no == 0 && !ctx.mul_mat_id_fallback_active &&
        nb11 == sizeof(float)*ne10;
    const bool sq_hit = sq_eligible && sq.src1 == src1 && sq.src1_data == src1->data && sq.buffer != nullptr &&
        sq.generation == ctx.mmq_few_shared_quant_generation && sq.ne11 == ne11 && sq.ne10_padded == ne10 &&
        sq.type_x != GGML_TYPE_COUNT && mmq_few_ds_layout(sq.type_x) == ds_layout && sq.buffer_size >= nbytes_y;
    bool sq_publish = false;
    if (sq_eligible && !sq_hit) {
        if (sq.buffer_size >= nbytes_y) {
            sq_publish = true;
        } else if (!ctx.cuda_graph_capture_active) {
            // grow at least 2x so the retired buffers together stay smaller than the live one
            const size_t new_size = std::max(nbytes_y, 2*sq.buffer_size);
            void * new_buffer = nullptr;
            CUDA_CHECK(cudaMalloc(&new_buffer, new_size));
            if (sq.buffer != nullptr) {
                sq.retired.push_back({sq.buffer, sq.buffer_size});
            }
            sq.buffer      = new_buffer;
            sq.buffer_size = new_size;
            sq_publish     = true;
        }
    }

    ggml_cuda_pool_alloc<int4> src1_q_own(ctx.pool());
    src1_q = (const int4 *) sq.buffer;
    if (sq_hit) {
        ctx.mmq_few_quant_hits++;
    } else {
        if (sq_publish) {
            sq.src1        = src1;
            sq.src1_data   = src1->data;
            sq.type_x      = src0->type;
            sq.generation  = ctx.mmq_few_shared_quant_generation;
            sq.ne11        = ne11;
            sq.ne10_padded = ne10;
        } else {
            src1_q = src1_q_own.alloc(nbytes_y/sizeof(int4));
        }
        quantize_mmq_few_q8_1_cuda(src1->data, src1->type, (void *) src1_q, ds_layout, /*nvfp4_order =*/ false, ne10, nb11/sizeof(float), nb12/sizeof(float), nb13/sizeof(float),
            ne11, ne12, ne13, stream);
    }

    ctx.mmq_few_launches++;
    if (soa) {
        ggml_cuda_soa_count(ctx, GGML_CUDA_SOA_MMQ_FEW);
    }
    }

    switch (src0->type) {
        case GGML_TYPE_Q8_0:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q8_0>(src0, src1, dst, src1_q, pairs.get(), npairs_max, ncg, soa, stream, fusion);
            break;
        case GGML_TYPE_Q3_K:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q3_K>(src0, src1, dst, src1_q, pairs.get(), npairs_max, ncg, soa, stream, fusion);
            break;
        case GGML_TYPE_Q4_K:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q4_K>(src0, src1, dst, src1_q, pairs.get(), npairs_max, ncg, soa, stream, fusion);
            break;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q5_K>(src0, src1, dst, src1_q, pairs.get(), npairs_max, ncg, soa, stream, fusion);
            break;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q6_K>(src0, src1, dst, src1_q, pairs.get(), npairs_max, ncg, soa, stream, fusion);
            break;
        case GGML_TYPE_IQ3_S:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_IQ3_S>(src0, src1, dst, src1_q, pairs.get(), npairs_max, ncg, soa, stream, fusion);
            break;
        case GGML_TYPE_IQ4_NL:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_IQ4_NL>(src0, src1, dst, src1_q, pairs.get(), npairs_max, ncg, soa, stream, fusion);
            break;
        case GGML_TYPE_IQ4_XS:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_IQ4_XS>(src0, src1, dst, src1_q, pairs.get(), npairs_max, ncg, soa, stream, fusion);
            break;
        default:
            GGML_ABORT("unsupported type for few-row MMQ");
    }
}

// GGML_CUDA_MMQ_FEW: unset or empty keeps the measured routes of the device (none off DGX Spark); "0", "off" or "false"
// (any case) never uses the kernel; "upstream" uses upstream's ranges on every device that supports the kernel; "all"
// (tests and measurements) uses it for every mat-mul it supports. Any other value is reported once and ignored.
enum mmq_few_mode { MMQ_FEW_MODE_OFF, MMQ_FEW_MODE_ROUTES, MMQ_FEW_MODE_ALL, MMQ_FEW_MODE_UPSTREAM };

int ggml_cuda_mmq_few_parse_mode(const char * value) {
    if (value == nullptr || value[0] == '\0') {
        return MMQ_FEW_MODE_ROUTES;
    }
    std::string v = value;
    for (char & c : v) {
        c = (char) std::tolower((unsigned char) c);
    }
    if (v == "0" || v == "off" || v == "false") {
        return MMQ_FEW_MODE_OFF;
    }
    if (v == "all") {
        return MMQ_FEW_MODE_ALL;
    }
    if (v == "upstream") {
        return MMQ_FEW_MODE_UPSTREAM;
    }
    return -1;
}

static mmq_few_mode mmq_few_env_mode() {
    static const mmq_few_mode cached = []() {
        const char * env  = getenv("GGML_CUDA_MMQ_FEW");
        const int    mode = ggml_cuda_mmq_few_parse_mode(env);
        if (mode < 0) {
            GGML_LOG_WARN("ggml_cuda: ignoring GGML_CUDA_MMQ_FEW='%s' (expected 0, off, false, upstream or all); the default routes stay in use\n", env);
            return MMQ_FEW_MODE_ROUTES;
        }
        return (mmq_few_mode) mode;
    }();
    return cached;
}

// test hook: -1 follows the environment, otherwise a mmq_few_mode
static std::atomic<int> mmq_few_mode_override{-1};

int ggml_cuda_mmq_few_set_mode_override(const int mode) {
    return mmq_few_mode_override.exchange(mode);
}

static mmq_few_mode mmq_few_current_mode() {
    const int mode = mmq_few_mode_override.load(std::memory_order_relaxed);
    return mode < 0 ? mmq_few_env_mode() : (mmq_few_mode) mode;
}

bool ggml_cuda_mmq_few_device_supported(const int cc) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    GGML_UNUSED(cc);
    return false;
#else
    // NVIDIA Ampere to Blackwell, with a device image that holds the kernel (cp.async, int8 MMA)
    if (!ampere_mma_available(cc) || cc >= GGML_CUDA_CC_RUBIN) {
        return false;
    }
    // on DGX Spark the kernel needs its L2 prefetch, which is only in the DGX Spark device code
    return cc != GGML_CUDA_CC_GB10 || ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10;
#endif // GGML_CUDA_FORCE_CUBLAS
}

bool ggml_cuda_mmq_few_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    const bool has_ids = dst->op == GGML_OP_MUL_MAT_ID;
    if (!ggml_cuda_mmq_few_device_supported(cc)) {
        return false;
    }
    if (mmq_few_unit_size(src0->type) == 0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->ne[1] < 1 || src1->ne[1] > MMQ_FEW_MAX_NCG*MMQ_FEW_NCOLS || src0->ne[0] % QK_K != 0) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->ne[2] < 1 || src0->ne[3] < 1 ||
            (!has_ids && (src1->ne[2] % src0->ne[2] != 0 || src1->ne[3] % src0->ne[3] != 0))) {
        return false;
    }
    // The padding of a compute-buffer weight that is a view cannot be relied on, see ggml_cuda_mul_mat.
    if (src0->buffer == nullptr || (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src)) {
        return false;
    }
    // a view of a Q8_0 SoA-repacked weight is left to the readers that validate it
    if (src0->view_src != nullptr && ggml_cuda_soa_base_marked(src0)) {
        return false;
    }
    // the row must hold a whole number of ring stages of the launched kernel
    const int ncg          = has_ids ? 1 : mmq_few_ncg(src1->ne[1]);
    const int nmt          = has_ids ? 1 : mmq_few_nmt(src0->type, ncg, src0->ne[1]);
    const int nunits_stage = mmq_few_nunits_stage_launch(src0->type, ncg, nmt, has_ids, src0->ne[0] / QK_K);
    if (src0->ne[0] % (nunits_stage*QK_K) != 0) {
        return false;
    }
    // unaligned data needs the alignment of the decoder loads
    const int x_alignment = mmq_few_unaligned(src0->type, nunits_stage) ? (ggml_type_size(src0->type) % 4 == 0 ? 4 : 2) : 16;
    return ggml_cuda_is_aligned(src0, x_alignment) && ggml_cuda_is_aligned(src1, 16);
}

// Where the kernel replaces MMVQ (up to 8 src1 columns) and MMQ: a mat-mul is routed to it when one row of the device's
// table matches its weight type, row length K, weight rows M and number of src1 columns. With fewer than 8 units of
// 256 values per row the warps idle, so no route starts below K = 2048.
struct mmq_few_route {
    ggml_type type;
    int64_t   k_min;     // src0 row length, inclusive
    int64_t   k_max;
    int64_t   m_min;     // src0 rows
    int       ncols_min; // src1 columns, inclusive
    int       ncols_max;
};

static constexpr int64_t MMQ_FEW_K_MIN = 8*QK_K;
static constexpr int64_t MMQ_FEW_K_ANY = INT64_MAX;

// DGX Spark GB10, measured against aci's MMVQ and MMQ on the Qwen3.8-27B projections (K = 5120 and 6144, and the
// K = 17408 ffn_down) inside batched decode, where the kernel also overlaps its weight reads with the preceding launch.
// Rows of 8192 values or more are the long class: there MMVQ stays ahead for Q6_K up to 8 columns and MMQ for Q8_0
// from 17 columns (three column groups) and for Q4_K from 25 (four). Weights of fewer than 256 rows fill too few blocks.
static constexpr int64_t MMQ_FEW_K_LONG = 8192;

static constexpr mmq_few_route mmq_few_routes_gb10[] = {
    {GGML_TYPE_Q8_0, MMQ_FEW_K_MIN,  MMQ_FEW_K_LONG - 1, 256, 2, 32},
    {GGML_TYPE_Q8_0, MMQ_FEW_K_LONG, MMQ_FEW_K_ANY,      256, 2, 16},
    {GGML_TYPE_Q4_K, MMQ_FEW_K_MIN,  MMQ_FEW_K_LONG - 1, 256, 2, 32},
    {GGML_TYPE_Q4_K, MMQ_FEW_K_LONG, MMQ_FEW_K_ANY,      256, 2, 24},
    {GGML_TYPE_Q6_K, MMQ_FEW_K_MIN,  MMQ_FEW_K_LONG - 1, 256, 2, 32},
    {GGML_TYPE_Q6_K, MMQ_FEW_K_LONG, MMQ_FEW_K_ANY,      256, 9, 32},
};

// Upstream's minimums and its 24 column limit (ggml-org/llama.cpp#31533, tuned on RTX 5090 against upstream's MMVQ and
// MMQ). Not measured against this tree's kernels on any device, so no device uses it unless GGML_CUDA_MMQ_FEW=upstream.
static constexpr mmq_few_route mmq_few_routes_upstream[] = {
    {GGML_TYPE_Q3_K,   MMQ_FEW_K_MIN, MMQ_FEW_K_ANY, 1, 3, 24},
    {GGML_TYPE_Q5_K,   MMQ_FEW_K_MIN, MMQ_FEW_K_ANY, 1, 3, 24},
    {GGML_TYPE_Q4_K,   MMQ_FEW_K_MIN, MMQ_FEW_K_ANY, 1, 4, 24},
    {GGML_TYPE_IQ4_NL, MMQ_FEW_K_MIN, MMQ_FEW_K_ANY, 1, 4, 24},
    {GGML_TYPE_Q6_K,   MMQ_FEW_K_MIN, MMQ_FEW_K_ANY, 1, 4, 24},
    {GGML_TYPE_Q8_0,   MMQ_FEW_K_MIN, MMQ_FEW_K_ANY, 1, 5, 24},
    {GGML_TYPE_IQ3_S,  MMQ_FEW_K_MIN, MMQ_FEW_K_ANY, 1, 5, 24},
    {GGML_TYPE_IQ4_XS, MMQ_FEW_K_MIN, MMQ_FEW_K_ANY, 1, 6, 24},
};

template <size_t n_routes>
static bool mmq_few_table_routes(const mmq_few_route (&routes)[n_routes], const ggml_type type, const int64_t ne00, const int64_t ne01, const int64_t ncols) {
    for (const mmq_few_route & r : routes) {
        if (r.type == type && ne00 >= r.k_min && ne00 <= r.k_max && ne01 >= r.m_min && ncols >= r.ncols_min && ncols <= r.ncols_max) {
            return true;
        }
    }
    return false;
}

bool ggml_cuda_mmq_few_route_table(const int mode, const int cc, const ggml_type type, const int64_t ne00, const int64_t ne01, const int64_t ncols) {
    switch (mode) {
        case MMQ_FEW_MODE_ALL:
            return ncols >= 2;
        case MMQ_FEW_MODE_UPSTREAM:
            return mmq_few_table_routes(mmq_few_routes_upstream, type, ne00, ne01, ncols);
        case MMQ_FEW_MODE_ROUTES:
            // only DGX Spark has measured routes: every other device keeps MMVQ and MMQ for every mat-mul
            return cc == GGML_CUDA_CC_GB10 && mmq_few_table_routes(mmq_few_routes_gb10, type, ne00, ne01, ncols);
        default:
            return false;
    }
}

bool ggml_cuda_mmq_few_routed(const ggml_type type, const int cc, const int64_t ne00, const int64_t ne01, const int64_t ncols) {
    return ggml_cuda_mmq_few_route_table(mmq_few_current_mode(), cc, type, ne00, ne01, ncols);
}

bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    return ggml_cuda_mmq_few_routed(src0->type, cc, src0->ne[0], src0->ne[1], src1->ne[1]) && ggml_cuda_mmq_few_supported(src0, src1, dst, cc);
}

bool ggml_cuda_should_use_mmq_few_id(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * dst, const int cc) {
    if (!ids || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->ne[0] < 1 ||
            ids->ne[1] < 1 || ids->ne[1] > MMQ_FEW_MAX_NCG*MMQ_FEW_NCOLS || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            !ggml_cuda_is_aligned(ids, 16) ||
            dst->op != GGML_OP_MUL_MAT_ID || src1->ne[2] != ids->ne[1] || src1->ne[3] != 1 ||
            (src1->ne[1] != 1 && src1->ne[1] != ids->ne[0])) {
        return false;
    }

    int min_tokens = 0;
    switch (mmq_few_current_mode()) {
        case MMQ_FEW_MODE_OFF:
            return false;
        case MMQ_FEW_MODE_ALL:
            min_tokens = 2;
            break;
        case MMQ_FEW_MODE_UPSTREAM:
        case MMQ_FEW_MODE_ROUTES:
            if (cc == GGML_CUDA_CC_GB10) {
                min_tokens = src0->type == GGML_TYPE_IQ4_XS || src0->type == GGML_TYPE_IQ4_NL ? 8 : 2;
            } else {
                min_tokens = get_mmvq_mmid_max_batch(src0->type, cc) + 1;
            }
            break;
        default:
            return false;
    }
    if (ids->ne[1] < min_tokens || (2*src0->ne[2] + 1)*sizeof(int) > ggml_cuda_info().devices[ggml_cuda_get_device()].smpb) {
        return false;
    }
    return ggml_cuda_mmq_few_supported(src0, src1, dst, cc);
}

// ids != nullptr: MUL_MAT_ID. This kernel takes F32 src1 and dst only.
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, const int cc) {
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    // the src1 quantizer launches ne12*ne13 CUDA blocks in z, the limit is 65535
    if (!ids && src1->ne[2]*src1->ne[3] > 65535) {
        return false;
    }
    return ids ? ggml_cuda_should_use_mmq_few_id(src0, src1, ids, dst, cc) : ggml_cuda_should_use_mmq_few(src0, src1, dst, cc);
}

#else // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst, fusion);
    GGML_ABORT("few-row MMQ is not supported on HIP or MUSA");
}

int ggml_cuda_mmq_few_set_mode_override(const int mode) {
    GGML_UNUSED(mode);
    return -1;
}

int ggml_cuda_mmq_few_parse_mode(const char * value) {
    GGML_UNUSED(value);
    return 0;
}

bool ggml_cuda_mmq_few_device_supported(const int cc) {
    GGML_UNUSED(cc);
    return false;
}

bool ggml_cuda_mmq_few_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    GGML_UNUSED_VARS(src0, src1, dst, cc);
    return false;
}

bool ggml_cuda_mmq_few_route_table(const int mode, const int cc, const ggml_type type, const int64_t ne00, const int64_t ne01, const int64_t ncols) {
    GGML_UNUSED_VARS(mode, cc, type, ne00, ne01, ncols);
    return false;
}

bool ggml_cuda_mmq_few_routed(const ggml_type type, const int cc, const int64_t ne00, const int64_t ne01, const int64_t ncols) {
    GGML_UNUSED_VARS(type, cc, ne00, ne01, ncols);
    return false;
}

bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    GGML_UNUSED_VARS(src0, src1, dst, cc);
    return false;
}

bool ggml_cuda_should_use_mmq_few_id(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * dst, const int cc) {
    GGML_UNUSED_VARS(src0, src1, ids, dst, cc);
    return false;
}

bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, const int cc) {
    GGML_UNUSED_VARS(src0, src1, ids, dst, cc);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
