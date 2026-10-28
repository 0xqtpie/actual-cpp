// Q8_0 x int8-activation GEMM on the int8 tensor ops (GGML_METAL_Q8_0_INT8).
//
// Not part of the libraries compiled at backend init: the backend compiles this source on its own, only
// when GGML_METAL_Q8_0_INT8 is set on a tensor-API device, and enables the path only after an on-device
// self-test (ggml_metal_device_init_q8i). A compile or self-test failure disables only this path.
//
// Numerics are the ggml-cuda MMQ / mmq-soa-gemm contract:
//   activations: per (token, 32-block) d_inv = 127/amax (IEEE), q = round(x*d_inv), dx = 1/d_inv; amax == 0 -> q = 0, dx = 0
//   y[m][n] = sequential over K-blocks b: acc = RN(float(dot_b) * RN(dw_b[n]*dx_b[m]) + acc), dot_b exact int32

#include "common.h"

#ifdef GGML_METAL_HAS_TENSOR

// Activation quantizer: one thread per (token, 32-block); xq[m*K + 32b + i] int8, xd[b*M + m] f32.
kernel void kernel_quantize_q8_x(
        constant ggml_metal_kargs_mul_mm_q8i & args,
        device const char * src1,
        device       char * xq,
        device      float * xd,
        uint gid [[thread_position_in_grid]]) {
    const int kb = args.ne00/32;
    if ((int) gid >= args.ne11*kb) {
        return;
    }
    const int m = gid / kb;
    const int b = gid % kb;

    device const float4 * x = (device const float4 *) (src1 + (uint64_t) m*args.nb11) + 8*b;

    float4 v[8];
    float amax = 0.0f;
    FOR_UNROLL (int i = 0; i < 8; i++) {
        v[i] = x[i];
        amax = max(amax, max(max(fabs(v[i].x), fabs(v[i].y)), max(fabs(v[i].z), fabs(v[i].w))));
    }
    const float dinv = precise::divide(127.0f, amax);

    device char4 * q = (device char4 *) (xq + (uint64_t) m*args.ne00) + 8*b;
    FOR_UNROLL (int i = 0; i < 8; i++) {
        q[i] = amax == 0.0f ? char4(0) : char4(round(v[i]*dinv));
    }
    xd[(uint64_t) b*args.ne11 + m] = amax == 0.0f ? 0.0f : precise::divide(1.0f, dinv);
}

// Tile: 128 tokens x 64 weight rows per threadgroup, 8 simdgroups (4 x 2), each simdgroup runs one
// 32x32x32 int8 matmul2d per K-block at execution_simdgroup scope and folds it into fp32 with the
// per-block epilogue. Two K-blocks per stage, register-staged loads into a double-buffered,
// per-K-block dense threadgroup tile (the tensor op needs row stride 32 to run at full rate).
// More accumulator registers per thread (64x32 ops, ping-pong destinations) fall off a register
// cliff on M5 (3-4x slower), so the per-simdgroup tile stays 32x32.
#define Q8I_TM  128
#define Q8I_TN  64
#define Q8I_KS  2
#define Q8I_NT  256
#define Q8I_CAP 32   // destination elements per thread the kernel holds; the self-test rejects a larger capacity

constexpr constant auto q8i_desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
using q8i_tile_t = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;

// The destination element map of the GEMM's 32x32 op as the API reports it, for the backend's self-test:
// out[0] = capacity, then per (lane, element < Q8I_CAP): valid, n (weight row), m (token).
kernel void kernel_mul_mm_q8i_map(
        device int * out,
        ushort lane [[thread_index_in_simdgroup]]) {
    mpp::tensor_ops::matmul2d<q8i_desc, execution_simdgroup> mm;
    auto cD = mm.get_destination_cooperative_tensor<q8i_tile_t, q8i_tile_t, int32_t>();

    const int cap = cD.get_capacity();
    if (lane == 0) {
        out[0] = cap;
    }
    for (int i = 0; i < Q8I_CAP; i++) {
        device int * o = out + 1 + 3*(lane*Q8I_CAP + i);
        const bool valid = i < cap && cD.is_valid_element((uint16_t) i);
        o[0] = valid;
        o[1] = -1;
        o[2] = -1;
        if (valid) {
            const auto ix = cD.get_multidimensional_index((uint16_t) i);
            o[1] = ix[0];
            o[2] = ix[1];
        }
    }
}

// FM == false: per-element (n, m) from the API's get_multidimensional_index / is_valid_element, queried once
// above the K loop; scalar stores. Correct for any layout with capacity <= Q8I_CAP.
// FM == true: the fixed map n = tn + (i&3) + 16*((i>>3)&1), m = tm + 8*(((i>>2)&1) + 2*(i>>4)) with
// (tn, tm) the index of element 0, which lets the scales load as 2 float4 + 4 scalars and the stores
// go out as float4. Dispatched only where the self-test found exactly this map on the running device.
template <bool FM>
METAL_FUNC void mul_mm_q8_0_i8_impl(
        constant ggml_metal_kargs_mul_mm_q8i & args,
        device const char  * src0,
        device const char  * xq,
        device const float * xd,
        device       char  * dst,
        threadgroup  char  * shmem,
        uint3  tgpig,
        ushort tid,
        ushort sg) {
    constexpr int TM = Q8I_TM, TN = Q8I_TN, KS = Q8I_KS, NT = Q8I_NT;
    constexpr int SX = TM*32*KS, SW = TN*32*KS, SDX = KS*TM*4, SDW = KS*TN*4;
    constexpr int STAGE = SX + SW + SDX + SDW;
    constexpr int XCH = TM*2*KS, XPT = XCH/NT;   // 16-byte X chunks
    constexpr int WCH = TN*KS*4, WPT = WCH/NT;   //  8-byte W chunks (Q8_0 qs are only 2-byte aligned)

    const int K = args.ne00, M = args.ne11, kb_n = K/32;
    const uint64_t nb01 = args.nb01;
    const int m0 = tgpig.x*TM;
    const int n0 = tgpig.y*TN;
    const int sgm = sg % 4, sgn = sg / 4;

    uint4 rx[XPT]; uint2 rw[WPT]; float rdx; float rdw;

    auto gload = [&](int s) {
        const int kb0 = s*KS;
        FOR_UNROLL (int i = 0; i < XPT; i++) {
            const int c = tid + i*NT;
            const int r = c/(2*KS), cc = c%(2*KS);
            const int m = min(m0 + r, M - 1);
            rx[i] = *(device const uint4 *) (xq + (uint64_t) m*K + 32*kb0 + 16*cc);
        }
        FOR_UNROLL (int i = 0; i < WPT; i++) {
            const int c = tid + i*NT;
            const int r = c/(4*KS), j = (c/4)%KS, q = c%4;
            device const ushort * p = (device const ushort *) (src0 + (uint64_t) (n0 + r)*nb01 + 34*(kb0 + j) + 2 + 8*q);
            rw[i] = uint2(uint(p[0]) | (uint(p[1]) << 16), uint(p[2]) | (uint(p[3]) << 16));
        }
        {
            const int c = tid; // KS*TM == NT
            rdx = xd[(uint64_t) (kb0 + c/TM)*M + min(m0 + c%TM, M - 1)];
        }
        if (tid < KS*TN) {
            const int c = tid;
            rdw = (float) *(device const half *) (src0 + (uint64_t) (n0 + c%TN)*nb01 + 34*(kb0 + c/TN));
        }
    };
    auto tstore = [&](int buf) {
        threadgroup char * st = shmem + buf*STAGE;
        FOR_UNROLL (int i = 0; i < XPT; i++) {
            const int c = tid + i*NT;
            const int r = c/(2*KS), cc = c%(2*KS);
            *(threadgroup uint4 *) (st + (cc/2)*TM*32 + r*32 + 16*(cc%2)) = rx[i];
        }
        FOR_UNROLL (int i = 0; i < WPT; i++) {
            const int c = tid + i*NT;
            const int r = c/(4*KS), j = (c/4)%KS, q = c%4;
            *(threadgroup uint2 *) (st + SX + j*TN*32 + r*32 + 8*q) = rw[i];
        }
        ((threadgroup float *) (st + SX + SW))[tid] = rdx;
        if (tid < KS*TN) {
            ((threadgroup float *) (st + SX + SW + SDX))[tid] = rdw;
        }
    };

    mpp::tensor_ops::matmul2d<q8i_desc, execution_simdgroup> mm;
    auto cD = mm.get_destination_cooperative_tensor<q8i_tile_t, q8i_tile_t, int32_t>();

    // the element map is loop-invariant: query it once
    int tn = 0, tm = 0;
    ushort em[Q8I_CAP]; // API map: n | m << 8 within the 32x32 op, 0xffff for an element that is not valid
    if (FM) {
        const auto i0 = cD.get_multidimensional_index((uint16_t) 0);
        tn = i0[0];
        tm = i0[1];
    } else {
        const int cap = cD.get_capacity();
        FOR_UNROLL (int i = 0; i < Q8I_CAP; i++) {
            em[i] = 0xffff;
            if (i < cap && cD.is_valid_element((uint16_t) i)) {
                const auto ix = cD.get_multidimensional_index((uint16_t) i);
                em[i] = (ushort) (ix[0] | (ix[1] << 8));
            }
        }
    }

    float acc[Q8I_CAP];
    FOR_UNROLL (int i = 0; i < Q8I_CAP; i++) {
        acc[i] = 0.0f;
    }

    const int S = kb_n/KS;
    gload(0);
    tstore(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int s = 0; s < S; s++) {
        const int buf = s & 1;
        if (s + 1 < S) {
            gload(s + 1);
            tstore(buf ^ 1);
        }
        threadgroup char * st = shmem + buf*STAGE;
        FOR_UNROLL (int j = 0; j < KS; j++) {
            q8i_tile_t tX((threadgroup int8_t *) (st + j*TM*32 + (32*sgm)*32),      dextents<int32_t, 2>(32, 32), array<int, 2>({1, 32}));
            q8i_tile_t tW((threadgroup int8_t *) (st + SX + j*TN*32 + (32*sgn)*32), dextents<int32_t, 2>(32, 32), array<int, 2>({1, 32}));
            mm.run(tX, tW, cD);

            threadgroup const float * sdx = (threadgroup const float *) (st + SX + SW)       + j*TM + 32*sgm;
            threadgroup const float * sdw = (threadgroup const float *) (st + SX + SW + SDX) + j*TN + 32*sgn;
            if (FM) {
                const float4 dw0 = *(threadgroup const float4 *) (sdw + tn);
                const float4 dw1 = *(threadgroup const float4 *) (sdw + tn + 16);
                const float dw[8] = { dw0.x, dw0.y, dw0.z, dw0.w, dw1.x, dw1.y, dw1.z, dw1.w };
                float dx[4];
                FOR_UNROLL (int r = 0; r < 4; r++) {
                    dx[r] = sdx[tm + 8*r];
                }
                FOR_UNROLL (int i = 0; i < Q8I_CAP; i++) {
                    const float p = dw[(i & 3) + 4*((i >> 3) & 1)] * dx[((i >> 2) & 1) + 2*(i >> 4)];
                    acc[i] = fma((float) cD[i], p, acc[i]);
                }
            } else {
                FOR_UNROLL (int i = 0; i < Q8I_CAP; i++) {
                    if (em[i] != 0xffff) {
                        const float p = sdw[em[i] & 0xff] * sdx[em[i] >> 8];
                        acc[i] = fma((float) cD[i], p, acc[i]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float * y = (device float *) dst;
    if (FM) {
        FOR_UNROLL (int i = 0; i < Q8I_CAP; i += 4) {
            const int m = m0 + 32*sgm + tm + 8*(((i >> 2) & 1) + 2*(i >> 4));
            const int n = n0 + 32*sgn + tn + 16*((i >> 3) & 1);
            if (m < M) {
                *(device float4 *) (y + (uint64_t) m*args.ne0 + n) = float4(acc[i], acc[i + 1], acc[i + 2], acc[i + 3]);
            }
        }
    } else {
        FOR_UNROLL (int i = 0; i < Q8I_CAP; i++) {
            if (em[i] != 0xffff) {
                const int m = m0 + 32*sgm + (em[i] >> 8);
                const int n = n0 + 32*sgn + (em[i] & 0xff);
                if (m < M) {
                    y[(uint64_t) m*args.ne0 + n] = acc[i];
                }
            }
        }
    }
}

kernel void kernel_mul_mm_q8_0_i8(
        constant ggml_metal_kargs_mul_mm_q8i & args,
        device const char  * src0,
        device const char  * xq,
        device const float * xd,
        device       char  * dst,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort sg    [[simdgroup_index_in_threadgroup]]) {
    mul_mm_q8_0_i8_impl<false>(args, src0, xq, xd, dst, shmem, tgpig, tid, sg);
}

kernel void kernel_mul_mm_q8_0_i8_fm(
        constant ggml_metal_kargs_mul_mm_q8i & args,
        device const char  * src0,
        device const char  * xq,
        device const float * xd,
        device       char  * dst,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort sg    [[simdgroup_index_in_threadgroup]]) {
    mul_mm_q8_0_i8_impl<true>(args, src0, xq, xd, dst, shmem, tgpig, tid, sg);
}

#endif
