// Q4_K / Q6_K / Q8_0 x f32 GEMM on the f16 tensor ops (GGML_METAL_Q4K_TENSOR for Q4_K/Q6_K,
// GGML_METAL_Q8_0_TENSOR for Q8_0).
//
// Not part of the libraries compiled at backend init: the backend compiles this source on its own, only when one of
// those flags is set on a tensor-API device, and enables each weight type only after an on-device self-test that
// compares it with kernel_mul_mm (ggml_metal_device_init_q4kt): bit for bit with GGML_METAL_Q4KT_EXACT=1; by default
// bit for bit except a row whose small values leave f16, which must stay within 2^-20 of that row's largest output.
//
// With GGML_METAL_Q4KT_EXACT=1, bitwise equal to the tensor path of kernel_mul_mm (static K):
//   - weights: the half values of dequantize_q4_K / dequantize_q6_K / dequantize_q8_0. The decoders below form the
//     same f32 products (all exact in f32: d*sc*q needs at most 11+7+8 significant bits, Q8_0's d*q 11+8) and round
//     them to half the same way.
//   - activations: kernel_mul_mm's matmul2d (relaxed precision) takes its f32 operand truncated to tf32 (8-bit
//     exponent, 10-bit mantissa, round toward zero; measured on M5). A half holds
//     that value exactly when it lies in the f16 normal range, so kernel_cvt_q4kt scales each token row by 2^s
//     (largest |x| into [2^15, 2^16)), stores 2^s * tf32(x) as half and checks every value converts exactly; the GEMM
//     multiplies the token's outputs by 2^-s, which undoes the scale exactly (every product and partial sum carries
//     the same power of two as long as neither domain overflows or underflows). A row that does not fit (a nonzero
//     |x| more than ~2^30 below the row's largest or below 2^-100, a largest |x| of 2^40 or more, or a non-finite
//     value) is flagged, and a threadgroup whose 128 tokens include a flagged row runs kernel_mul_mm's own f32
//     operand instead.
//   - kernel_cvt_q4kt_exact flags every such row (GGML_METAL_Q4KT_EXACT=1). The default kernel_cvt_q4kt flags only
//     a largest |x| of 2^40 or more and non-finite values: a row whose small values do not fit keeps the half
//     operand, which rounds them to f16 subnormals or zero: at most 2^-40 of the row's largest |x| per value, so
//     those rows are not bitwise to kernel_mul_mm. A row whose largest |x| is below 2^-84 gets only the clamped
//     scale 2^100, so all of it may round to subnormals or zero; its error stays below 2^-84 per value.
//   - the same matmul2d (128 tokens x 64 rows x 32 K, 4 simdgroups, multiply_accumulate) over K in order.
// What changes: activations are read as half (half the bytes of the f32 stream that every 64-row tile re-reads),
// weights are decoded (16-byte loads for Q4_K; 2-byte loads for Q6_K and Q8_0, whose blocks are only 2-byte aligned)
// into a double-buffered threadgroup tile (one barrier per K step).

#include "common.h"
#include "dequantize.h"

#ifdef GGML_METAL_HAS_TENSOR

using namespace mpp::tensor_ops;

#define Q4KT_CVT_NT 1024   // threads per token row
#define Q4KT_CVT_NV 8      // float4 per thread held in registers: rows up to 32768 values (host gate)

// One threadgroup per token row m of src1 -> xh[m][0..ne00) (half), xs[m] = 2^-s, xf[m] = 1 if the row needs the
// f32 operand. The row is read from device once and held in registers between the row maximum and the conversion.
template <bool EXACT>
kernel void kernel_cvt_q4kt(
        constant ggml_metal_kargs_mul_mm_q8i & args,
        device const char  * src1,
        device       half  * xh,
        device       float * xs,
        device       int   * xf,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort sg    [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int NSG = Q4KT_CVT_NT/32;
    const int m  = tgpig;
    const int k4 = args.ne00/4;
    device const float4 * x = (device const float4 *) (src1 + (uint64_t) m*args.nb11);

    float4 r[Q4KT_CVT_NV];
    float amax = 0.0f;
    FOR_UNROLL (int j = 0; j < Q4KT_CVT_NV; j++) {
        const int c = tid + j*Q4KT_CVT_NT;
        r[j] = c < k4 ? x[c] : float4(0.0f);
        const float4 v = fabs(r[j]);
        amax = max(amax, max(max(v.x, v.y), max(v.z, v.w)));   // NaN is dropped here and caught below
    }
    amax = simd_max(amax);
    if (lane == 0) {
        shmem[sg] = amax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    amax = shmem[0];
    for (int i = 1; i < NSG; i++) {
        amax = max(amax, shmem[i]);
    }

    int e = 0;
    if (amax > 0.0f && isfinite(amax)) {
        frexp(amax, e);                 // amax in [2^(e-1), 2^e)
    }
    const int s = clamp(16 - e, -100, 100);

    // amax >= 2^40 is refused: then s >= -24, so every value >= 2^-100 scales to a normal f32 (the exactness test
    // below sees an underflow), and |x|*|w|*K stays below 2^(40+16+15) on both sides of the scale (no overflow
    // that only one side would see)
    bool bad = !isfinite(amax) || e > 40;
    device half4 * h = (device half4 *) (xh + (uint64_t) m*args.ne00);
    FOR_UNROLL (int j = 0; j < Q4KT_CVT_NV; j++) {
        const int c = tid + j*Q4KT_CVT_NT;
        if (c < k4) {
            const float4 v  = r[j];
            const uint4  u  = as_type<uint4>(v) & 0xFFFFE000u;                   // tf32, round toward zero
            const float4 t  = as_type<float4>(u);
            const float4 ts = float4(ldexp(t.x, s), ldexp(t.y, s), ldexp(t.z, s), ldexp(t.w, s));
            const half4  hv = half4(ts);
            // nonzero values below 2^-100 are refused by their bits, not by float compares that may flush subnormals
            const bool4 tiny = (u & 0x7FFFFFFFu) != 0u && ((u >> 23) & 0xFFu) < 27u;
            bad = bad || any(isnan(v)) || (EXACT && (any(float4(hv) != ts) || any(tiny)));
            h[c] = hv;
        }
    }
    bad = simd_any(bad);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        shmem[sg] = bad ? 1.0f : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float any_bad = 0.0f;
        for (int i = 0; i < NSG; i++) {
            any_bad = max(any_bad, shmem[i]);
        }
        xs[m] = ldexp(1.0f, -s);
        xf[m] = any_bad > 0.0f;
    }
}

typedef decltype(kernel_cvt_q4kt<false>) kernel_cvt_q4kt_t;

template [[host_name("kernel_cvt_q4kt")]]       kernel kernel_cvt_q4kt_t kernel_cvt_q4kt<false>;
template [[host_name("kernel_cvt_q4kt_exact")]] kernel kernel_cvt_q4kt_t kernel_cvt_q4kt<true>;

// 16 weights of sub-block j (16*kc .. 16*kc + 15) of a Q4_K super-block -> dst (16 halves); dequantize_q4_K with il = 4*(j/2) + 2*(j%2) + kc
static inline void q4kt_dec16_q4_K(device const char * blk, int j, int kc, threadgroup half * dst) {
    device const half * dh = (device const half *) blk;
    const uint4 qv = *(device const uint4 *) (blk + 16 + 32*(j/2) + 16*kc);
    const uchar2 sm = get_scale_min_k4_just2(j & 6, j & 1, (device const uchar *) blk + 4);
    const float d    = (j & 1) == 0 ? dh[0] : dh[0] / 16.h;
    const float dmin = dh[1];
    const float dl   = d * sm[0];
    const float ml   = dmin * sm[1];
    const uint mask  = (j & 1) == 0 ? 0x0F0F0F0F : 0xF0F0F0F0;
    threadgroup half4 * d4 = (threadgroup half4 *) dst;
    FOR_UNROLL (int w = 0; w < 4; w++) {
        const uint u = qv[w] & mask;
        d4[w] = half4(dl * (float) (u & 0xFF) - ml, dl * (float) ((u >> 8) & 0xFF) - ml, dl * (float) ((u >> 16) & 0xFF) - ml, dl * (float) (u >> 24) - ml);
    }
}

// 16 weights il*16 .. il*16 + 15 of a Q6_K super-block -> dst; dequantize_q6_K(il). Its per-byte-lane scales
// dl0/256^k times q*256^k give the same exact product d*sc*q, so one scale serves all four lanes.
static inline void q4kt_dec16_q6_K(device const char * blk, int il, threadgroup half * dst) {
    device const ushort * ql = (device const ushort *) blk + 32*(il/8) + 16*((il/2)&1) + 8*(il&1);
    device const ushort * qh = (device const ushort *) (blk + 128) + 16*(il/8) + 8*(il&1);
    const half  d_all = *(device const half *) (blk + 208);
    const float sc    = ((device const int8_t *) (blk + 192))[il];
    const float dl    = d_all * sc;
    const float ml    = d_all * sc * 32.f;
    const int s2 = (il/2) & 3;
    const uint kmask1 = s2 > 1 ? (s2 > 2 ? 0xC0C0C0C0 : 0x30303030) : (s2 > 0 ? 0x0C0C0C0C : 0x03030303);
    const uint kmask2 = s2 > 1 ? 0xF0F0F0F0 : 0x0F0F0F0F;
    const uint shr_h  = s2 > 2 ? 2 : 0;
    const uint shl_h  = s2 > 1 ? 0 : (s2 > 0 ? 2 : 4);
    const uint shr_l  = s2 > 1 ? 4 : 0;
    threadgroup half4 * d4 = (threadgroup half4 *) dst;
    FOR_UNROLL (int i = 0; i < 4; i++) {
        const uint low  = (ql[2*i] | ((uint) ql[2*i + 1] << 16)) & kmask2;
        const uint high = (qh[2*i] | ((uint) qh[2*i + 1] << 16)) & kmask1;
        const uint q = ((high << shl_h) >> shr_h) | (low >> shr_l);
        d4[i] = half4(dl * (float) (q & 0xFF) - ml, dl * (float) ((q >> 8) & 0xFF) - ml, dl * (float) ((q >> 16) & 0xFF) - ml, dl * (float) (q >> 24) - ml);
    }
}

// 16 weights 16*kc .. 16*kc + 15 of a Q8_0 block -> dst; dequantize_q8_0(il = kc). 34-byte blocks: 2-byte loads.
static inline void q4kt_dec16_q8_0(device const char * blk, int kc, threadgroup half * dst) {
    const float d = *(device const half *) blk;
    device const ushort * qs = (device const ushort *) (blk + 2) + 8*kc;
    threadgroup half4 * d4 = (threadgroup half4 *) dst;
    FOR_UNROLL (int i = 0; i < 4; i++) {
        const char4 q = as_type<char4>((uint) qs[2*i] | ((uint) qs[2*i + 1] << 16));
        d4[i] = half4(float4(q) * d);
    }
}

#define Q4KT_NRA 64    // weight rows per threadgroup
#define Q4KT_NRB 128   // tokens per threadgroup
#define Q4KT_NSG 4
#define Q4KT_CAP(NB) (Q4KT_NRA*(NB)/(32*Q4KT_NSG))   // destination elements per thread

typedef tensor<device      half,  dextents<int32_t, 2>, tensor_inline> q4kt_tb_t;
typedef tensor<device      float, dextents<int32_t, 2>, tensor_inline> q4kt_tbf_t;
typedef tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> q4kt_ta_t;

// src1: the f32 activations; xh, xs, xf: kernel_cvt_q4kt's output. dst: [ne11][ne0] f32.
// Requires ne00 % 256 == 0 (Q4_K, Q6_K) or ne00 % 32 == 0 (Q8_0). The last weight tile of an op whose ne01 is not a
// multiple of 64 repeats the last row and stores only the rows that exist (the host allows that under 64 tokens).
// NB: tokens per threadgroup (Q4KT_NRB; 32 or 64 for ops under 64 tokens, the tile kernel_mul_mm uses is 32).
template <int QT, int NB>
kernel void kernel_mul_mm_q4kt(
        constant ggml_metal_kargs_mul_mm_q8i & args,
        device const char  * src0,
        device const char  * src1,
        device const half  * xh,
        device const float * xs,
        device const int   * xf,
        device       float * dst,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort sg    [[simdgroup_index_in_threadgroup]]) {
    constexpr int NRA = Q4KT_NRA, NRB = NB, NT = 32*Q4KT_NSG;
    constexpr int STAGE = NRA*32*sizeof(half);
    constexpr int BS = QT == 0 ? 144 : QT == 1 ? 210 : 34;   // block_q4_K / block_q6_K / block_q8_0 bytes
    constexpr int QK = QT == 2 ? 32 : 256;                   // weights per block

    const int K = args.ne00, M = args.ne11;
    const int ra = tgpig.y*NRA, rb = tgpig.x*NRB;

    // does any of this tile's tokens need the f32 operand?
    threadgroup int * sflag = (threadgroup int *) (shmem + 2*STAGE);
    {
        const bool f = simd_any(xf[min(rb + min((int) tid, NRB - 1), M - 1)] != 0);
        if (tid % 32 == 0) {
            sflag[sg] = f;
        }
    }

    matmul2d<matmul2d_descriptor(NRB, NRA, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<Q4KT_NSG>> mm;

    auto load_a = [&](int buf, int k0) {
        threadgroup half * sa = (threadgroup half *) (shmem + buf*STAGE);
        FOR_UNROLL (int w = tid; w < NRA*2; w += NT) {
            const int row = w/2, kc = w%2;
            // rows past ne01 (a tile of an op whose ne01 is not a multiple of 64) repeat the last row; they are not stored
            device const char * blk = src0 + (uint64_t) args.nb01*min(ra + row, args.ne01 - 1) + BS*(k0/QK);
            if (QT == 0) {
                q4kt_dec16_q4_K(blk, (k0/32)%8, kc, sa + row*32 + 16*kc);
            } else if (QT == 1) {
                q4kt_dec16_q6_K(blk, 2*((k0/32)%8) + kc, sa + row*32 + 16*kc);
            } else {
                q4kt_dec16_q8_0(blk, kc, sa + row*32 + 16*kc);
            }
        }
    };

    load_a(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool use_f32 = false;
    FOR_UNROLL (int i = 0; i < Q4KT_NSG; i++) {
        use_f32 = use_f32 || sflag[i] != 0;
    }

    // the tile origin in 64-bit and a tile-sized tensor: a slice's byte offset is int32 and wraps past 2 GiB of output
    // (the Qwen3.8 output head at ubatch 4096: 248320 x 4096 f32), as in kernel_mul_mm
    auto tD = tensor(dst + (uint64_t) rb*args.ne0 + ra, dextents<int32_t, 2>(min(NRA, args.ne01 - ra), min(NRB, M - rb)), array<int, 2>({1, args.ne0}));
    const int S = K/32;

    if (!use_f32) {
        auto cT = mm.template get_destination_cooperative_tensor<q4kt_tb_t, q4kt_ta_t, float>();
        for (int s = 0; s < S; s++) {
            const int buf = s & 1;
            if (s + 1 < S) {
                load_a(buf ^ 1, 32*(s + 1));
            }
            q4kt_ta_t tA((threadgroup half *) (shmem + buf*STAGE), dextents<int32_t, 2>(32, NRA), array<int, 2>({1, 32}));
            q4kt_tb_t tB((device half *) xh + 32*s + (uint64_t) rb*K, dextents<int32_t, 2>(32, M - rb), array<int, 2>({1, K}));
            mm.run(tB, tA, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // undo the per-token scale 2^s (exact). The loop must be unrolled: a runtime index into the cooperative
        // tensor moves the whole accumulator out of registers (-25% on the GEMM). Elements past Q4KT_CAP(NB) would
        // stay scaled, which the device self-test would catch.
        const int cap = cT.get_capacity();
        FOR_UNROLL (uint16_t i = 0; i < Q4KT_CAP(NB); i++) {
            if (i < cap && cT.is_valid_element(i)) {
                const auto ix = cT.get_multidimensional_index(i);
                cT[i] *= xs[min(rb + (int) ix[1], M - 1)];
            }
        }
        cT.store(tD);
    } else {
        // kernel_mul_mm's operand: f32 activations straight from src1
        auto cT = mm.template get_destination_cooperative_tensor<q4kt_tbf_t, q4kt_ta_t, float>();
        const int nb11 = args.nb11/sizeof(float);
        for (int s = 0; s < S; s++) {
            const int buf = s & 1;
            if (s + 1 < S) {
                load_a(buf ^ 1, 32*(s + 1));
            }
            q4kt_ta_t  tA((threadgroup half *) (shmem + buf*STAGE), dextents<int32_t, 2>(32, NRA), array<int, 2>({1, 32}));
            q4kt_tbf_t tB((device float *) src1 + 32*s + (uint64_t) rb*nb11, dextents<int32_t, 2>(32, M - rb), array<int, 2>({1, nb11}));
            mm.run(tB, tA, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        cT.store(tD);
    }
}

typedef decltype(kernel_mul_mm_q4kt<0, Q4KT_NRB>) kernel_mul_mm_q4kt_t;

template [[host_name("kernel_mul_mm_q4kt_q4_K")]] kernel kernel_mul_mm_q4kt_t kernel_mul_mm_q4kt<0, Q4KT_NRB>;
template [[host_name("kernel_mul_mm_q4kt_q6_K")]] kernel kernel_mul_mm_q4kt_t kernel_mul_mm_q4kt<1, Q4KT_NRB>;
template [[host_name("kernel_mul_mm_q4kt_q8_0")]] kernel kernel_mul_mm_q4kt_t kernel_mul_mm_q4kt<2, Q4KT_NRB>;
template [[host_name("kernel_mul_mm_q4kt_q4_K_32")]] kernel kernel_mul_mm_q4kt_t kernel_mul_mm_q4kt<0, 32>;
template [[host_name("kernel_mul_mm_q4kt_q6_K_32")]] kernel kernel_mul_mm_q4kt_t kernel_mul_mm_q4kt<1, 32>;
template [[host_name("kernel_mul_mm_q4kt_q8_0_32")]] kernel kernel_mul_mm_q4kt_t kernel_mul_mm_q4kt<2, 32>;
template [[host_name("kernel_mul_mm_q4kt_q4_K_64")]] kernel kernel_mul_mm_q4kt_t kernel_mul_mm_q4kt<0, 64>;
template [[host_name("kernel_mul_mm_q4kt_q6_K_64")]] kernel kernel_mul_mm_q4kt_t kernel_mul_mm_q4kt<1, 64>;
template [[host_name("kernel_mul_mm_q4kt_q8_0_64")]] kernel kernel_mul_mm_q4kt_t kernel_mul_mm_q4kt<2, 64>;

#endif
