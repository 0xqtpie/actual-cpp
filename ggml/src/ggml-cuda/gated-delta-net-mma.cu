#include "gated-delta-net-mma.cuh"
#include "mma.cuh"
#include "cp-async.cuh"

#include <cctype>
#include <climits>
#include <cstdlib>
#include <mutex>
#include <string>

// GDN single-kernel chunked prefill on tensor cores. Structure ported from upstream 62df1815b
// (qvac-fabric #257): one block owns V value columns, advances the recurrent state in f32
// registers across C-token chunks, and solves the intra-chunk delta rule in closed form (WY
// representation) with ldmatrix/mma tiles out of shared memory.
//
// Numerics: upstream splits every operand into a bf16 high part plus a bf16 residual and issues
// three mma products preserving the first-order cross terms; the dropped second-order term
// leaves ~2^-16 relative error per product (that class failed our accuracy check against an fp32 reference).
// This port keeps the schedule but splits into f16 hi + f16 residual prescaled by 2^11:
//   hi = f16(x), lo = f16((x - hi) * 2048)
// Two 11-bit mantissas give a 22-bit product representation; f16*f16 products are exact in the
// f32 mma accumulator. The 2^11 prescale keeps the residual plane in the normal f16 range for
// every |x| >= 2^-14 (a plain residual goes subnormal below |x| ~ 0.125 and subnormal mma
// inputs are not guaranteed to survive), so the cross products al*bh + ah*bl are accumulated
// into a separate f32 accumulator folded back with 2^-11 once per tile. Dropped terms are
// O(2^-22) relative. Not bitwise: changes reduction order and carries ~2^-22 truncation vs the
// fp32 recurrent/chunked references.

namespace ggml_cuda_gated_delta_net_mma {
constexpr int   D         = 128;
constexpr float RES_SCALE = 2048.0f;      // 2^11 residual prescale
constexpr float RES_INV   = 1.0f / 2048.0f;
using f16 = half;

template <int R, int C> struct matrix {
    f16 hi[R * C], lo[R * C];

    static __device__ __forceinline__ int index(int r, int c) {
        return 2 * ggml_cuda_mma::swizzle<C / 2, half2>(r * (C / 2) + c / 2, r) + c % 2;
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
        const int    i   = index(r, c);
        const auto   h   = __float22half2_rn(x);
        const float2 hx  = make_float2(__half2float(__low2half(h)), __half2float(__high2half(h)));
        *reinterpret_cast<half2 *>(hi + i) = h;
        *reinterpret_cast<half2 *>(lo + i) =
            __float22half2_rn(make_float2((x.x - hx.x) * RES_SCALE, (x.y - hx.y) * RES_SCALE));
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        const int  i = index(r, c);
        const f16  h = __float2half_rn(x);
        hi[i]        = h;
        lo[i]        = __float2half_rn((x - __half2float(h)) * RES_SCALE);
    }

    // reconstruct the f32 value of element (r, c)
    __device__ __forceinline__ float read(int r, int c) const {
        const int i = index(r, c);
        return __half2float(hi[i]) + __half2float(lo[i]) * RES_INV;
    }
};

template <int C, int V> struct alignas(128) shared {
    matrix<C, D> q, k;
    matrix<C, C> p, inverse;
    matrix<C, V> delta;

    union {
        matrix<D, V> state;
        matrix<C, V> solved;
    } scratch;

    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

#if defined(AMPERE_MMA_AVAILABLE)
using namespace ggml_cuda_mma;
using acc    = tile<16, 8, float>;
using a_tile = tile<16, 8, half2>;
using b_tile = tile<8, 8, half2>;

template <class tile_t, bool TRANS, int R, int C>
__device__ __forceinline__ tile_t load(const matrix<R, C> & m, int row, int col, bool low) {
    tile_t       t;
    const f16 * data = low ? m.lo : m.hi;
    const auto * packed = reinterpret_cast<const half2 *>(data);
    if constexpr (TRANS) {
        load_ldmatrix_trans_swizzled<C / 2>(t, packed, col * (C / 2) + row / 2);
    } else {
        load_ldmatrix_swizzled<C / 2>(t, packed, row * (C / 2) + col / 2);
    }
    return t;
}

// B is addressed as B-transpose. hi planes hold f16(x); lo planes hold f16((x-hi)*2^11), so
// the cross products must be rescaled by 2^-11: they accumulate into a separate f32 tile
// folded back once per product. The second-order term al*bl (~2^-22 relative) is dropped.
template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product(acc & c, const matrix<AR, AC> & a, const matrix<BR, BC> & b, int row, int col) {
    static_assert(K % 16 == 0, "bad K");
    acc cross;
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto ah = load<a_tile, TA>(a, row, k, false);
        const auto al = load<a_tile, TA>(a, row, k, true);
        const auto bh = load<b_tile, TB>(b, col, k, false);
        const auto bl = load<b_tile, TB>(b, col, k, true);
        mma(cross, al, bh);
        mma(cross, ah, bl);
        mma(c, ah, bh);
    }
#pragma unroll
    for (int i = 0; i < acc::ne; ++i) {
        c.x[i] += cross.x[i] * RES_INV;
    }
}

template <int R, int C> __device__ __forceinline__ void store(matrix<R, C> & m, const acc & x, int r, int c) {
#pragma unroll
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
}
#endif // defined(AMPERE_MMA_AVAILABLE)

// Each block owns V independent value columns and advances by C tokens.
// Keep recurrent state in FP32; pack high/residual f16 operands inside the block.
template <int C, int V, int BLOCKS = 1>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single(ggml_cuda_gdn_mma_args a) {
#if defined(AMPERE_MMA_AVAILABLE)
    static_assert(ggml_cuda_get_physical_warp_size() == 32, "GDN MMA requires 32-lane warps");
    constexpr int WARPS = 8;
    constexpr int N = 8;
    static_assert(C >= 16 && (C & (C - 1)) == 0 && V % N == 0 && D % V == 0, "invalid GDN tile");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto &                                         s    = *reinterpret_cast<shared<C, V> *>(bytes);
    const int                                      lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int                                      slice = blockIdx.x % (D / V);
    const int                                      h     = (blockIdx.x / (D / V)) % a.H;
    const int                                      seq   = blockIdx.x / ((D / V) * a.H);
    const int                                      v0    = slice * V;
    const int64_t                                  soff  = ((int64_t) seq * a.H + h) * D * D;
    const int64_t                                  qoff  = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t                                  voff  = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t                                  goff  = seq * a.sb3 + h * a.sb1;
    float *                                        out   = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    constexpr int                                  STATE_TILES = (D / 16) * (V / N);
    constexpr int                                  PER_WARP    = STATE_TILES / WARPS;
    static_assert(STATE_TILES % WARPS == 0, "state must divide across warps");
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tile_index = warp + j * WARPS, r = (tile_index / (V / N)) * 16, c = (tile_index % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }
    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        t += warp;
        q = k = make_float4(0, 0, 0, 0);
        if (t < a.n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * lane;
            if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                q = *reinterpret_cast<const float4 *>(a.q + off);
                k = *reinterpret_cast<const float4 *>(a.k + off);
            } else {
                q = make_float4(a.q[off], a.q[off + 1], a.q[off + 2], a.q[off + 3]);
                k = make_float4(a.k[off], a.k[off + 1], a.k[off + 2], a.k[off + 3]);
            }
        }
    };
    // Carry the first eight input rows across chunks to hide global-load latency.
    constexpr bool PREFETCH = C == 16 && V == 32;
    float4         next_q, next_k;
    if constexpr (PREFETCH) {
        read_qk(0, next_q, next_k);
    }
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / 8; ++j) {
            const int t = warp + 8 * j, d = 4 * lane;
            float4    q, k;
            if (PREFETCH && j == 0) {
                q = next_q;
                k = next_k;
            } else {
                read_qk(t0 + 8 * j, q, k);
            }
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        // Load gates in parallel before the FP32 prefix scan.
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += 32) {
                const int   t    = base + lane;
                float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
                const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
                for (int offset = 1; offset < 32; offset *= 2) {
                    const float previous = __shfl_up_sync(0xffffffff, g, offset, 32);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = __shfl_sync(0xffffffff, g, 31, 32);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * WARPS;
            store(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();
        if constexpr (PREFETCH) {
            if (t0 + C < a.n_tokens) {
                read_qk(t0 + C, next_q, next_k);
            }
        }
        // V32 overlaps Gram work with one output tile per projection warp.
        constexpr bool SPLIT_PROJECTION = C == 16 && V == 32;
        acc            base_output[((C / 16) * (V / N) + WARPS - 1) / WARPS];
        // delta = beta * (v - decay * K S), base output = decay * Q S
        auto           project = [&]() {
            if constexpr (V == 32) {
                if (warp < 4) {
                    return;
                }
            }
            for (int ti = (V == 32 ? warp - 4 : warp); ti < (C / 16) * (V / N); ti += (V == 32 ? 4 : WARPS)) {
                const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
                acc       qs, ks;
                product<D, false, true>(qs, s.q, s.scratch.state, r, c);
                product<D, false, true>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int   t = r + acc::get_i(i), v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = t < valid ? a.v[voff + (t0 + t) * a.sv2 + v] : 0.f;
                    s.delta.store(t, v, s.beta[t] * (vv - decay * ks.x[i]));
                    base_output[ti / WARPS].x[i] = decay * qs.x[i];
                }
            }
        };
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N) && (V != 32 || warp < 4); ti += (V == 32 ? 4 : WARPS)) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        if constexpr (V == 32) {
            project();
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += WARPS) {
            float x[(C + 31) / 32];
#pragma unroll
            for (int j = 0; j < (C + 31) / 32; ++j) {
                const int col = lane + 32 * j;
                x[j]          = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = __shfl_sync(0xffffffff, x[pivot / 32], pivot % 32, 32);
#pragma unroll
                for (int j = 0; j < (C + 31) / 32; ++j) {
                    const int col = lane + 32 * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + 31) / 32; ++j) {
                if (lane + 32 * j < C) {
                    s.inverse.store(row, lane + 32 * j, x[j]);
                }
            }
        }
        if constexpr (V != 32) {
            project();
        }
        __syncthreads();
        // solved = inverse * delta
        for (int ti = warp; ti < (C / 16) * (V / N); ti += WARPS) {
            const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.inverse, s.delta, r, c);
            store(s.scratch.solved, x, r, c);
        }
        __syncthreads();
        // out = base output + P * solved
        for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < (C / 16) * (V / N) && (!SPLIT_PROJECTION || warp >= 4);
             ti += WARPS) {
            const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = r + acc::get_i(i), v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = base_output[ti / WARPS].x[i] + x.x[i];
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
        for (int i = tid; i < C * V; i += 256) {
            const int   t = i / V, v = i % V;
            const float x = s.scratch.solved.read(t, v);
            s.delta.store(t, v, x * expf(s.prefix[valid - 1] - s.prefix[t]));
        }
        __syncthreads();
        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * WARPS, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            product<C, true, true>(state[j], s.k, s.delta, r, c);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * WARPS, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE)
}

// Whole-head form with S^T in registers: warp w keeps rows v in [16w, 16w+16) of S^T as 16 m16n8
// f32 tiles (d in [8j, 8j+8)) and feeds them to the tensor cores as the A operand, so the state, delta and solved
// blocks never round-trip through shared memory. Every product is the transpose of gdn_single<16, 128>'s, with the
// same hi/lo splits, the same k order and the same cross-term order, so outputs and state are bitwise equal to it.
struct shared_rows {
    static constexpr int V_PITCH = D + 4;  // conflict-free column reads of the staged v rows
    matrix<16, D> q, k;
    matrix<16, 16> p, inverse;
    float lower[16 * 16], prefix[16], beta[16];
    float raw_q[16 * D], raw_k[16 * D], raw_v[16 * V_PITCH];  // next chunk's f32 rows, filled by cp.async

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * 16 + c; }
};

#if defined(AMPERE_MMA_AVAILABLE)
// hi/lo A fragment of the 16x16 block whose columns 0-7 are t0 and 8-15 are t1 (accumulator layout in, A layout out)
__device__ __forceinline__ void split_a(const acc & t0, const acc & t1, a_tile & hi, a_tile & lo) {
    const float2 v[4] = { make_float2(t0.x[0], t0.x[1]), make_float2(t0.x[2], t0.x[3]), make_float2(t1.x[0], t1.x[1]),
                          make_float2(t1.x[2], t1.x[3]) };
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const half2  h  = __float22half2_rn(v[l]);
        const float2 hx = make_float2(__half2float(__low2half(h)), __half2float(__high2half(h)));
        hi.x[l]         = h;
        lo.x[l]         = __float22half2_rn(make_float2((v[l].x - hx.x) * RES_SCALE, (v[l].y - hx.y) * RES_SCALE));
    }
}

// one k step of the transposed product: gdn_single's lo*hi cross term is A_hi*B_lo here, then A_lo*B_hi, then hi*hi
template <bool TB, int R, int C>
__device__ __forceinline__ void product_t(acc & c, acc & cross, const a_tile & ah, const a_tile & al,
                                          const matrix<R, C> & b, int col, int k) {
    const auto bh = load<b_tile, TB>(b, col, k, false);
    const auto bl = load<b_tile, TB>(b, col, k, true);
    mma(cross, ah, bl);
    mma(cross, al, bh);
    mma(c, ah, bh);
}

__device__ __forceinline__ void fold(acc & c, const acc & cross) {
#pragma unroll
    for (int i = 0; i < acc::ne; ++i) {
        c.x[i] += cross.x[i] * RES_INV;
    }
}
#endif // defined(AMPERE_MMA_AVAILABLE)

static __global__ __launch_bounds__(256, 1) void gdn_rows(ggml_cuda_gdn_mma_args a) {
#if defined(AMPERE_MMA_AVAILABLE)
    static_assert(ggml_cuda_get_physical_warp_size() == 32, "GDN MMA requires 32-lane warps");
    constexpr int C = 16;
    extern __shared__ __align__(128) unsigned char bytes[];
    auto &        s    = *reinterpret_cast<shared_rows *>(bytes);
    const int     lane = threadIdx.x, warp = threadIdx.y;
    const int     h    = blockIdx.x % a.H;
    const int     seq  = blockIdx.x / a.H;
    const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float *       out  = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D;
    const int     vr   = 16 * warp;

    acc state[D / 8];
#pragma unroll
    for (int j = 0; j < D / 8; ++j) {
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (vr + acc::get_i(i)) * D + 8 * j + acc::get_j(i)];
        }
    }
    // next chunk's q, k and v rows go to shared memory with cp.async while the current chunk computes; rows past
    // the end of the sequence are zero, as gdn_single's guarded loads make them
    auto issue_chunk = [&](int64_t t0) {
        const int tid = warp * 32 + lane;
#pragma unroll
        for (int r = 0; r < 6; ++r) {
            const int     idx = tid + 256 * r;              // 0..1535: q rows, k rows, v rows (16 x 32 pieces each)
            const int     mat = idx / 512, row = (idx % 512) / 32, piece = idx % 32;
            const int64_t t   = t0 + row;
            float * dst = mat == 0 ? s.raw_q + row * D : mat == 1 ? s.raw_k + row * D : s.raw_v + row * shared_rows::V_PITCH;
            dst += 4 * piece;
            if (t < a.n_tokens) {
                const float * src = mat == 0 ? a.q + qoff + t * a.sq2 : mat == 1 ? a.k + qoff + t * a.sq2 : a.v + voff + t * a.sv2;
                cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(dst), src + 4 * piece);
            } else {
                *reinterpret_cast<float4 *>(dst) = make_float4(0, 0, 0, 0);
            }
        }
    };
    auto read_gates = [&](int64_t t0, float & g, float & beta) {
        const int64_t t = t0 + lane;
        g = beta = 0.f;
        if (lane < C && t < a.n_tokens) {
            g    = a.g[goff + t * a.sb2];
            beta = a.beta[goff + t * a.sb2];
        }
    };
    float ng = 0.f, nbeta = 0.f;
    issue_chunk(0);
    if (warp == 0) {
        read_gates(0, ng, nbeta);
    }
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
        cp_async_wait_all();
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int    t = warp + 8 * j, d = 4 * lane;
            const float4 q = *reinterpret_cast<const float4 *>(s.raw_q + t * D + d);
            const float4 k = *reinterpret_cast<const float4 *>(s.raw_k + t * D + d);
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        if (warp == 0) {
            float g = ng;
#pragma unroll
            for (int offset = 1; offset < 32; offset *= 2) {
                const float previous = __shfl_up_sync(0xffffffff, g, offset, 32);
                if (lane >= offset) {
                    g += previous;
                }
            }
            g += 0.f;
            if (lane < C) {
                s.prefix[lane] = g;
                s.beta[lane]   = nbeta;
            }
        }
        float cv[2][acc::ne];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                cv[nt][i] = s.raw_v[(8 * nt + acc::get_j(i)) * shared_rows::V_PITCH + vr + acc::get_i(i)];
            }
        }
        __syncthreads();
        if (t0 + C < a.n_tokens) {
            issue_chunk(t0 + C);
            if (warp == 0) {
                read_gates(t0 + C, ng, nbeta);
            }
        }
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay): gdn_single's tiles, warps 0-3
        if (warp < 4) {
            const bool gram = warp < 2;
            const int  r = 0, c = (warp % 2) * 8;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v  = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[shared_rows::lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        // (Q S)^T and (K S)^T for this warp's rows
        acc qs[2], ks[2];
        {
            acc qx[2], kx[2];
#pragma unroll
            for (int kk = 0; kk < D / 16; ++kk) {
                a_tile sh, sl;
                split_a(state[2 * kk], state[2 * kk + 1], sh, sl);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    product_t<false>(qs[nt], qx[nt], sh, sl, s.q, 8 * nt, 16 * kk);
                    product_t<false>(ks[nt], kx[nt], sh, sl, s.k, 8 * nt, 16 * kk);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                fold(qs[nt], qx[nt]);
                fold(ks[nt], kx[nt]);
            }
        }
        // delta^T = beta * (v - decay * (K S)^T), base output^T = decay * (Q S)^T
        acc delta[2], base[2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   t     = 8 * nt + acc::get_j(i);
                const float decay = expf(s.prefix[t]);
                delta[nt].x[i]    = s.beta[t] * (cv[nt][i] - decay * ks[nt].x[i]);
                base[nt].x[i]     = decay * qs[nt].x[i];
            }
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution (gdn_single's, two rows per warp)
        for (int row = warp; row < C; row += 8) {
            float x = lane == row ? 1.f : (lane < row ? -s.lower[shared_rows::lower_index(row, lane)] : 0.f);
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = __shfl_sync(0xffffffff, x, pivot, 32);
                if (lane < pivot) {
                    x -= xp * s.lower[shared_rows::lower_index(pivot, lane)];
                }
            }
            if (lane < C) {
                s.inverse.store(row, lane, x);
            }
        }
        __syncthreads();
        // solved^T = delta^T inverse^T
        acc solved[2];
        {
            a_tile dh, dl;
            split_a(delta[0], delta[1], dh, dl);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                acc x;
                product_t<false>(solved[nt], x, dh, dl, s.inverse, 8 * nt, 0);
                fold(solved[nt], x);
            }
        }
        // out^T = base^T + solved^T P^T, with solved as its hi/lo split (gdn_single's shared copy)
        a_tile sh, sl;
        split_a(solved[0], solved[1], sh, sl);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            acc o, x;
            product_t<false>(o, x, sh, sl, s.p, 8 * nt, 0);
            fold(o, x);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = 8 * nt + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + vr + acc::get_i(i)] = base[nt].x[i] + o.x[i];
                }
            }
        }
        // S^T = decay(chunk) * S^T + (solved^T * decay to chunk end) K, solved read back from its hi/lo split
        acc u[2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   t  = 8 * nt + acc::get_j(i);
                const f16   hi = __float2half_rn(solved[nt].x[i]);
                const f16   lo = __float2half_rn((solved[nt].x[i] - __half2float(hi)) * RES_SCALE);
                const float x  = __half2float(hi) + __half2float(lo) * RES_INV;
                u[nt].x[i]     = x * expf(s.prefix[valid - 1] - s.prefix[t]);
            }
        }
        a_tile uh, ul;
        split_a(u[0], u[1], uh, ul);
        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < D / 8; ++j) {
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            acc x;
            product_t<true>(state[j], x, uh, ul, s.k, 8 * j, 0);
            fold(state[j], x);
        }
    }
#pragma unroll
    for (int j = 0; j < D / 8; ++j) {
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (vr + acc::get_i(i)) * D + 8 * j + acc::get_j(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE)
}

template <int C, int V, int BLOCKS = 1> bool init(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        if (sizeof(shared<C, V>) > ggml_cuda_info().devices[device].smpbo) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_single<C, V, BLOCKS>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared<C, V>));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}

// gdn_rows is on wherever the whole-head path runs; GGML_CUDA_GDN_ROWS=0 (or off/false) keeps gdn_single<16, 128>
// there instead. Unset or empty means on.
static bool rows_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_GDN_ROWS");
        if (env == nullptr || env[0] == '\0') {
            return true;
        }
        std::string v(env);
        for (char & c : v) {
            c = (char) tolower((unsigned char) c);
        }
        return !(v == "0" || v == "off" || v == "false");
    }();
    return enabled;
}

// gdn_rows needs its staging rows in dynamic shared memory; when they do not fit the device, the aligned whole-head
// launch falls back to gdn_single<16, 128> instead of failing
static bool init_rows(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        if (sizeof(shared_rows) > ggml_cuda_info().devices[device].smpbo) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_rows, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 sizeof(shared_rows));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}

enum class gdn_path { ar, slice32_one_block, slice32_two_blocks, slice64, whole_head, whole_head_rows };

static gdn_path select_gdn_mma_path(int device, const ggml_cuda_gdn_mma_args & a) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    if (!a.eligible || a.H_k != 16 || (a.H != 16 && a.H != 32 && a.H != 48 && a.H != 64) || a.n_tokens < GGML_CUDA_GDN_MMA_MIN_TOKENS ||
        a.n_tokens > INT64_MAX - 32 || a.rq3 <= 0 || a.n_seqs <= 0 || a.n_seqs > INT_MAX / (a.H * 4)) {
        return gdn_path::ar;
    }
    const auto & info = ggml_cuda_info().devices[device];
    if (info.cc != GGML_CUDA_CC_BLACKWELL && info.cc != GGML_CUDA_CC_DGX_SPARK) {
        return gdn_path::ar;
    }
    // Value splitting pays off when whole heads leave at least half the SMs idle.
    if (a.H * a.n_seqs * 2 <= info.nsm) {
        // A grid that already fits in one wave benefits from a larger register budget.
        if (a.H * a.n_seqs * 4 <= info.nsm) {
            return init<16, 32, 1>(device) ? gdn_path::slice32_one_block : gdn_path::ar;
        }
        return init<16, 32, 2>(device) ? gdn_path::slice32_two_blocks : gdn_path::ar;
    }
    // gdn_rows stages rows with 16-byte cp.async; other layouts keep gdn_single<16, 128>
    const bool aligned = ((uintptr_t) a.q | (uintptr_t) a.k | (uintptr_t) a.v) % 16 == 0 && a.sq1 % 4 == 0 &&
                         a.sq2 % 4 == 0 && a.sq3 % 4 == 0 && a.sv1 % 4 == 0 && a.sv2 % 4 == 0 && a.sv3 % 4 == 0;
    if (aligned && rows_enabled() && init_rows(device)) {
        return gdn_path::whole_head_rows;
    }
    return init<16, 128>(device) ? gdn_path::whole_head : gdn_path::ar;
}
}  // namespace
using namespace ggml_cuda_gated_delta_net_mma;

bool ggml_cuda_gdn_mma_launch(int device, const ggml_cuda_gdn_mma_args & a, cudaStream_t stream) {
    if (!a.state_out) {
        return false;
    }
    const auto path = select_gdn_mma_path(device, a);
    if (path == gdn_path::ar) {
        return false;
    }
    if (path == gdn_path::slice32_two_blocks) {
        gdn_single<16, 32, 2><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else if (path == gdn_path::slice32_one_block) {
        gdn_single<16, 32, 1><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else if (path == gdn_path::whole_head_rows) {
        gdn_rows<<<a.H * a.n_seqs, dim3(32, 8), sizeof(shared_rows), stream>>>(a);
    } else {
        gdn_single<16, 128><<<a.H * a.n_seqs, dim3(32, 8), sizeof(shared<16, 128>), stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
