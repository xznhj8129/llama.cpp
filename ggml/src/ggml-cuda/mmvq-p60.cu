#include "mmvq-p60.cuh"
#include "p60-mega.cuh"
#include "unary.cuh"

// A row has NSB superblocks. Lane slot L = sb*4 + q reads superblock sb, quarter q (64 weights, sub-blocks 2q and 2q+1),
// so LPR = 4*NSB lanes cover a row and a warp does 32/LPR rows per pass.
// Half bits 0x6400|n == 1024+n, so quants go to half2 with one AND+OR. x is stored per lane slot in matching pair order.

// Convert x to the per-lane fp16 layout and compute the min-term sums (unused by q8_0).
// x is scaled by a power of 2 so that max|x| lands in [16, 32): 8-term half2 sums of q*x stay below fp16 max even
// for q8_0 (|q| <= 127), and small x do not drop into fp16 subnormals. inv_scale undoes it.
// One block per x row: blockIdx.x = token*ne11 + i11, row offset (blockIdx.x / ne11)*s12 + (blockIdx.x % ne11)*s11.
// blockDim = (32, min(lpr, 32)), lpr = K/64 lane slots.
static __global__ void __launch_bounds__(1024) mmvq_p60_prep_x(
        const float * __restrict__ x, half2 * __restrict__ xp, float2 * __restrict__ ss, float * __restrict__ inv_scale,
        const int lpr, const int ne11, const int64_t s11, const int64_t s12) {
    const int ly = threadIdx.y, k = threadIdx.x, ny = blockDim.y;
    const int g = k >> 3, i = k & 7;
    const float * xc = x + (blockIdx.x / ne11)*s12 + (blockIdx.x % ne11)*s11;
    const int off = (g >= 2 ? 32 : 0) + 4*i + (g & 1);

    // lpr <= 64 and ny = min(lpr, 32), so each thread owns at most 2 lane slots
    float a[2], b[2];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int l = ly + j*ny;
        a[j] = l < lpr ? xc[64*l + off]     : 0.0f;
        b[j] = l < lpr ? xc[64*l + off + 2] : 0.0f;
        amax = fmaxf(amax, fmaxf(fabsf(a[j]), fabsf(b[j])));
    }

    __shared__ float smax[32];
    amax = warp_reduce_max(amax);
    if (k == 0) {
        smax[ly] = amax;
    }
    __syncthreads();
    amax = warp_reduce_max(k < ny ? smax[k] : 0.0f);
    int e = 0;
    frexpf(amax, &e); // amax = f * 2^e, f in [0.5, 1)
    const float scale = amax > 0.0f ? ldexpf(1.0f, 5 - e) : 1.0f;
    if (ly == 0 && k == 0) {
        inv_scale[blockIdx.x] = 1.0f / scale;
    }

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int l = ly + j*ny;
        if (l >= lpr) {
            break;
        }
        xp[(blockIdx.x*lpr + l)*32 + k] = __floats2half2_rn(a[j]*scale, b[j]*scale);
        if (ss) {
            const float lo = warp_reduce_sum(k < 16 ? a[j] + b[j] : 0.0f);
            const float hi = warp_reduce_sum(k < 16 ? 0.0f : a[j] + b[j]);
            if (k == 0) {
                ss[blockIdx.x*lpr + l] = make_float2(lo, hi);
            }
        }
    }
}

static __device__ __forceinline__ half2 p60_as_h2(const uint32_t u) {
    half2 h;
    memcpy(&h, &u, sizeof(h));
    return h;
}

// Scales and mins of sub-blocks 2q and 2q+1, same decode as get_scale_min_k4 (q4_K and q5_K).
static __device__ __forceinline__ void p60_scales_k4(const uint32_t s0, const uint32_t s1, const uint32_t s2, const int q,
                                                     float & sc0, float & m0, float & sc1, float & m1) {
    const int sh = 16 * (q & 1);
    const uint32_t a = (s0 >> sh) & 0xFFFF, b = (s1 >> sh) & 0xFFFF, c = (s2 >> sh) & 0xFFFF;
    uint32_t sc, mn;
    if (q < 2) {
        sc = a & 0x3F3F;
        mn = b & 0x3F3F;
    } else {
        sc = (c & 0x0F0F) | ((a & 0xC0C0) >> 2);
        mn = ((c >> 4) & 0x0F0F) | ((b & 0xC0C0) >> 2);
    }
    sc0 = sc & 0xFF; sc1 = sc >> 8; m0 = mn & 0xFF; m1 = mn >> 8;
}

template <ggml_type type> struct p60_traits;

template <> struct p60_traits<GGML_TYPE_Q4_K> {
    static constexpr int nload = 3; // dm + scales, qs low half, qs high half

    static __device__ __forceinline__ void load(const char * row, const int sb, const int q, uint4 * d) {
        const block_q4_K * b = (const block_q4_K *) row + sb;
        d[0] = __ldg((const uint4 *) b);
        d[1] = __ldg((const uint4 *) b->qs + 2*q);
        d[2] = __ldg((const uint4 *) b->qs + 2*q + 1);
    }

    // value bits for (pair A/B, low/high sub-block): h is unused
    static __device__ __forceinline__ uint32_t hbits(const uint32_t, const int) {
        return 0;
    }
};

template <> struct p60_traits<GGML_TYPE_Q5_K> {
    static constexpr int nload = 5; // dm + scales, qh[0:16], qh[16:32], qs low half, qs high half

    static __device__ __forceinline__ void load(const char * row, const int sb, const int q, uint4 * d) {
        const block_q5_K * b = (const block_q5_K *) row + sb;
        d[0] = __ldg((const uint4 *) b);
        d[1] = __ldg((const uint4 *) b->qh);
        d[2] = __ldg((const uint4 *) b->qh + 1);
        d[3] = __ldg((const uint4 *) b->qs + 2*q);
        d[4] = __ldg((const uint4 *) b->qs + 2*q + 1);
    }

    // 5th bit of the two weights in a pair, moved to bit 4 of each half: qh byte j bit s holds weight j
    static __device__ __forceinline__ uint32_t hbits(const uint32_t h, const int s) {
        return ((h >> s) & 0x00010001) << 4;
    }
};

template <ggml_type type>
static __device__ __forceinline__ float p60_dot(const uint4 * d, const uint32_t * xw, const float2 sums, const float inv, const int q) {
    using tr = p60_traits<type>;
    const uint4 qa = d[tr::nload - 2], qb = d[tr::nload - 1];
    const uint32_t w[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
    uint32_t h[8] = { 0 };
    if constexpr (type == GGML_TYPE_Q5_K) {
        h[0] = d[1].x; h[1] = d[1].y; h[2] = d[1].z; h[3] = d[1].w;
        h[4] = d[2].x; h[5] = d[2].y; h[6] = d[2].z; h[7] = d[2].w;
    }
    const int sL = 2*q, sH = 2*q + 1;
    const half2 k1024 = __float2half2_rn(1024.0f);

    half2 aL = __float2half2_rn(0.0f), bL = aL, aH = aL, bH = aL;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t v = w[i];
        const uint32_t vaL = ( v        & 0x000F000F) | tr::hbits(h[i], sL)     | 0x64006400;
        const uint32_t vbL = ((v >>  8) & 0x000F000F) | tr::hbits(h[i], sL + 8) | 0x64006400;
        const uint32_t vaH = ((v >>  4) & 0x000F000F) | tr::hbits(h[i], sH)     | 0x64006400;
        const uint32_t vbH = ((v >> 12) & 0x000F000F) | tr::hbits(h[i], sH + 8) | 0x64006400;
        aL = __hfma2(__hsub2(p60_as_h2(vaL), k1024), p60_as_h2(xw[i]),      aL);
        bL = __hfma2(__hsub2(p60_as_h2(vbL), k1024), p60_as_h2(xw[8 + i]),  bL);
        aH = __hfma2(__hsub2(p60_as_h2(vaH), k1024), p60_as_h2(xw[16 + i]), aH);
        bH = __hfma2(__hsub2(p60_as_h2(vbH), k1024), p60_as_h2(xw[24 + i]), bH);
    }
    const float2 fL = __half22float2(__hadd2(aL, bL));
    const float2 fH = __half22float2(__hadd2(aH, bH));
    const float qxL = (fL.x + fL.y) * inv;
    const float qxH = (fH.x + fH.y) * inv;
    const float2 dm = __half22float2(p60_as_h2(d[0].x));
    float sc0, m0, sc1, m1;
    p60_scales_k4(d[0].y, d[0].z, d[0].w, q, sc0, m0, sc1, m1);
    return dm.x * (sc0*qxL + sc1*qxH) - dm.y * (m0*sums.x + m1*sums.y);
}

// One warp per block, R*C passes of 32/LPR rows each. MUL_MAT_ID: blockIdx.y = token*n_used + slot, ids < 0 = expert not in this pack.
template <ggml_type type, int NSB, int R, int C>
static __global__ void __launch_bounds__(32) mmvq_p60(
        const char * __restrict__ vx, const uint4 * __restrict__ xp, const float2 * __restrict__ ss, const float * __restrict__ inv_scale,
        const int32_t * __restrict__ ids, float * __restrict__ dst,
        const int64_t stride_row_x, const int64_t stride_channel_x, const int n_used, const int ids_stride,
        const int ne11, const int64_t s1, const int64_t s2) {
    constexpr int LPR   = 4*NSB;
    constexpr int RPP   = 32/LPR;
    constexpr int ROWS  = RPP*R*C;
    constexpr int NLOAD = p60_traits<type>::nload;
    static_assert(LPR <= 32 && 32 % LPR == 0, "bad row length");

    const int lane  = threadIdx.x;
    const int slot  = blockIdx.y % n_used;
    const int token = blockIdx.y / n_used;
    const int row0  = blockIdx.x * ROWS;
    const int L = lane % LPR, rsub = lane / LPR;
    const int sb = L >> 2, q = L & 3;

    float * dst_c = dst + slot*s1 + token*s2;

    int expert = 0, channel_y = 0;
    if (ids) {
        expert = ids[token*ids_stride + slot];
        if (expert < 0) {
            for (int i = lane; i < ROWS; i += 32) {
                dst_c[row0 + i] = 0.0f;
            }
            return;
        }
        channel_y = token*ne11 + slot % ne11;
    }

    const char * x_e = vx + expert*stride_channel_x;

    uint4 buf[2][NLOAD*R];
    auto load_chunk = [&](const int c, uint4 * d) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            p60_traits<type>::load(x_e + (row0 + (c*R + r)*RPP + rsub)*stride_row_x, sb, q, d + NLOAD*r);
        }
    };
    load_chunk(0, buf[0]);

    uint4 xv[8];
    const uint4 * xp_c = xp + (channel_y*LPR + L)*8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        xv[i] = __ldg(xp_c + i);
    }
    const float2 sums = __ldg(ss + channel_y*LPR + L);
    const float  inv  = __ldg(inv_scale + channel_y);
    const uint32_t * xw = (const uint32_t *) xv;

#pragma unroll
    for (int c = 0; c < C; ++c) {
        const uint4 * cur = buf[c & 1];
        if (c + 1 < C) {
            load_chunk(c + 1, buf[(c + 1) & 1]);
        }
        float out[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            out[r] = p60_dot<type>(cur + NLOAD*r, xw, sums, inv, q);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int off = LPR/2; off > 0; off >>= 1) {
                out[r] += __shfl_xor_sync(0xffffffff, out[r], off);
            }
        }
        if (L == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                dst_c[row0 + (c*R + r)*RPP + rsub] = out[r];
            }
        }
    }
}

// q8_0 blocks 2L and 2L+1 of lane slot L: 68 bytes = 17 words, w[0] = d0 | q0[0:2], w[8] = q0[30:32] | d1.
// int8 to half: (q ^ 0x80) | 0x6400 == 1024 + q + 128 exactly. Result is not scaled by inv_scale yet.
static __device__ __forceinline__ float p60_dot_q8_0(const uint32_t * w, const uint32_t * xw) {
    const half2 k1152 = __float2half2_rn(1152.0f);
    float res = 0.0f;
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const float d = __half2float(__ushort_as_half((unsigned short) (blk == 0 ? w[0] & 0xFFFF : w[8] >> 16)));
        half2 a = __float2half2_rn(0.0f), b = a;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = blk == 0 ? __byte_perm(w[i], w[i + 1], 0x5432) : w[9 + i];
            const uint32_t u = q ^ 0x80808080;
            a = __hfma2(__hsub2(p60_as_h2(( u       & 0x00FF00FF) | 0x64006400), k1152), p60_as_h2(xw[16*blk + i]),     a);
            b = __hfma2(__hsub2(p60_as_h2(((u >> 8) & 0x00FF00FF) | 0x64006400), k1152), p60_as_h2(xw[16*blk + 8 + i]), b);
        }
        const float2 f = __half22float2(__hadd2(a, b));
        res += d * (f.x + f.y);
    }
    return res;
}

// Dense q8_0 MUL_MAT for one column. 34-byte blocks do not allow aligned 16-byte loads per lane, so each chunk of
// R*RPP rows is loaded with coalesced 16-byte loads into shared memory and every lane then reads its 68 bytes from there.
// x is loaded once, and the next chunk is in flight during the math.
template <int NSLOT, int R, int C>
static __global__ void __launch_bounds__(32) mmvq_p60_q8_0(
        const char * __restrict__ vx, const uint4 * __restrict__ xp, const float * __restrict__ inv_scale, float * __restrict__ dst,
        const int64_t stride_row_x) {
    constexpr int LANES = NSLOT < 32 ? NSLOT : 32; // lanes per row
    constexpr int RPP   = 32 / LANES;              // rows per pass
    constexpr int NPASS = NSLOT / LANES;           // passes over a row
    constexpr int CH    = NSLOT*68/16;             // 16-byte chunks per row
    constexpr int RCH   = R*RPP;                   // rows per chunk
    constexpr int CHC   = RCH*CH;
    constexpr int PER   = (CHC + 31)/32;

    __shared__ uint4 sm[CHC];

    const int lane = threadIdx.x;
    const int L = lane % LANES, rsub = lane / LANES;
    const int row0 = blockIdx.x * RCH*C;

    uint4 g[2][PER];
    auto load_chunk = [&](const int c, uint4 * d) {
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int idx = lane + 32*j;
            if (CHC % 32 == 0 || idx < CHC) {
                d[j] = __ldg((const uint4 *) (vx + (row0 + c*RCH + idx/CH)*stride_row_x) + idx % CH);
            }
        }
    };
    load_chunk(0, g[0]);

    uint4 xv[NPASS][8];
#pragma unroll
    for (int p = 0; p < NPASS; ++p) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            xv[p][i] = __ldg(xp + (L + LANES*p)*8 + i);
        }
    }
    const float inv = __ldg(inv_scale);

#pragma unroll
    for (int c = 0; c < C; ++c) {
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int idx = lane + 32*j;
            if (CHC % 32 == 0 || idx < CHC) {
                sm[idx] = g[c & 1][j];
            }
        }
        __syncwarp();
        if (c + 1 < C) {
            load_chunk(c + 1, g[(c + 1) & 1]);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = 0.0f;
#pragma unroll
            for (int p = 0; p < NPASS; ++p) {
                uint32_t w[17];
                const uint32_t * sw = (const uint32_t *) (sm + (r*RPP + rsub)*CH) + 17*(L + LANES*p);
#pragma unroll
                for (int j = 0; j < 17; ++j) {
                    w[j] = sw[j];
                }
                v += p60_dot_q8_0(w, (const uint32_t *) xv[p]);
            }
#pragma unroll
            for (int off = LANES/2; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xffffffff, v, off);
            }
            if (L == 0) {
                dst[row0 + c*RCH + r*RPP + rsub] = v * inv;
            }
        }
        __syncwarp();
    }
}

template <int NSLOT, int R, int C>
static void mmvq_p60_q8_0_launch(const char * vx, const char * prep, const size_t xp_bytes, const size_t ss_bytes, float * dst,
        const int64_t nrows, const int64_t nb01, cudaStream_t stream) {
    constexpr int ROWS = (32/(NSLOT < 32 ? NSLOT : 32))*R*C;
    GGML_ASSERT(nrows % ROWS == 0);
    mmvq_p60_q8_0<NSLOT, R, C><<<nrows / ROWS, 32, 0, stream>>>(
        vx, (const uint4 *) prep, (const float *) (prep + xp_bytes + ss_bytes), dst, nb01);
}

template <ggml_type type, int NSB, int R, int C>
static void mmvq_p60_launch(const char * vx, const char * prep, const size_t xp_bytes, const size_t ss_bytes, const int32_t * ids, float * dst,
        const int64_t nrows, const int64_t nb01, const int64_t nb02, const int n_used, const int n_tokens, const int ids_stride,
        const int ne11, const int64_t s1, const int64_t s2, cudaStream_t stream) {
    constexpr int ROWS = (32/(4*NSB))*R*C;
    GGML_ASSERT(nrows % ROWS == 0);
    const dim3 grid(nrows / ROWS, n_used*n_tokens);
    mmvq_p60<type, NSB, R, C><<<grid, 32, 0, stream>>>(
        vx, (const uint4 *) prep, (const float2 *) (prep + xp_bytes), (const float *) (prep + xp_bytes + ss_bytes),
        ids, dst, nb01, nb02, n_used, ids_stride, ne11, s1, s2);
}

// Same output as mmvq_p60_prep_x for any lpr: two passes over x (max, then convert). blockDim = (32, 32).
static __global__ void __launch_bounds__(1024) mmvq_p60_prep_x_wide(
        const float * __restrict__ x, half2 * __restrict__ xp, float2 * __restrict__ ss, float * __restrict__ inv_scale,
        const int lpr, const int64_t s11) {
    const int ly = threadIdx.y, k = threadIdx.x, ny = blockDim.y;
    const int g = k >> 3, i = k & 7;
    const float * xc = x + blockIdx.x*s11;
    const int off = (g >= 2 ? 32 : 0) + 4*i + (g & 1);

    float amax = 0.0f;
    for (int l = ly; l < lpr; l += ny) {
        amax = fmaxf(amax, fmaxf(fabsf(xc[64*l + off]), fabsf(xc[64*l + off + 2])));
    }
    __shared__ float smax[32];
    amax = warp_reduce_max(amax);
    if (k == 0) {
        smax[ly] = amax;
    }
    __syncthreads();
    amax = warp_reduce_max(k < ny ? smax[k] : 0.0f);
    int e = 0;
    frexpf(amax, &e);
    const float scale = amax > 0.0f ? ldexpf(1.0f, 5 - e) : 1.0f;
    if (ly == 0 && k == 0) {
        inv_scale[blockIdx.x] = 1.0f / scale;
    }

    for (int l = ly; l < lpr; l += ny) {
        const float a = xc[64*l + off], b = xc[64*l + off + 2];
        xp[(blockIdx.x*lpr + l)*32 + k] = __floats2half2_rn(a*scale, b*scale);
        const float lo = warp_reduce_sum(k < 16 ? a + b : 0.0f);
        const float hi = warp_reduce_sum(k < 16 ? 0.0f : a + b);
        if (k == 0) {
            ss[blockIdx.x*lpr + l] = make_float2(lo, hi);
        }
    }
}

// Half of a lane slot for the multi-column kernel: lane pair (2s, 2s+1) splits the 32 qs bytes of slot s, half hh takes
// qs words 4hh..4hh+3 (and qh words 4hh..4hh+3 for q5_K), so it uses x uint4 hh, 2+hh, 4+hh, 6+hh of the slot.
template <ggml_type type> struct p60_half;

template <> struct p60_half<GGML_TYPE_Q4_K> {
    static constexpr int nload = 2; // dm + scales, qs half
    static __device__ __forceinline__ void load(const char * row, const int sb, const int q, const int hh, uint4 * d) {
        const block_q4_K * b = (const block_q4_K *) row + sb;
        d[0] = __ldg((const uint4 *) b);
        d[1] = __ldg((const uint4 *) b->qs + 2*q + hh);
    }
};

template <> struct p60_half<GGML_TYPE_Q5_K> {
    static constexpr int nload = 3; // dm + scales, qh half, qs half
    static __device__ __forceinline__ void load(const char * row, const int sb, const int q, const int hh, uint4 * d) {
        const block_q5_K * b = (const block_q5_K *) row + sb;
        d[0] = __ldg((const uint4 *) b);
        d[1] = __ldg((const uint4 *) b->qh + hh);
        d[2] = __ldg((const uint4 *) b->qs + 2*q + hh);
    }
};

// p60_dot for NC columns on half a slot: each weight pair is decoded once and used for all columns.
// The min term of the slot is added by half 0 only.
template <ggml_type type, int NC>
static __device__ __forceinline__ void p60_dot_mc(const uint4 * d, const uint4 (*xv)[4], const float2 * sums, const float * inv,
                                                  const int q, const int hh, float * acc) {
    using tr = p60_traits<type>;
    const uint4 qs = d[p60_half<type>::nload - 1];
    const uint32_t w[4] = { qs.x, qs.y, qs.z, qs.w };
    uint32_t h[4] = { 0 };
    if constexpr (type == GGML_TYPE_Q5_K) {
        h[0] = d[1].x; h[1] = d[1].y; h[2] = d[1].z; h[3] = d[1].w;
    }
    const int sL = 2*q, sH = 2*q + 1;
    const half2 k1024 = __float2half2_rn(1024.0f);

    half2 aL[NC], bL[NC], aH[NC], bH[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        aL[c] = bL[c] = aH[c] = bH[c] = __float2half2_rn(0.0f);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t v = w[i];
        const half2 waL = __hsub2(p60_as_h2(( v        & 0x000F000F) | tr::hbits(h[i], sL)     | 0x64006400), k1024);
        const half2 wbL = __hsub2(p60_as_h2(((v >>  8) & 0x000F000F) | tr::hbits(h[i], sL + 8) | 0x64006400), k1024);
        const half2 waH = __hsub2(p60_as_h2(((v >>  4) & 0x000F000F) | tr::hbits(h[i], sH)     | 0x64006400), k1024);
        const half2 wbH = __hsub2(p60_as_h2(((v >> 12) & 0x000F000F) | tr::hbits(h[i], sH + 8) | 0x64006400), k1024);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            aL[c] = __hfma2(waL, p60_as_h2((&xv[c][0].x)[i]), aL[c]);
            bL[c] = __hfma2(wbL, p60_as_h2((&xv[c][1].x)[i]), bL[c]);
            aH[c] = __hfma2(waH, p60_as_h2((&xv[c][2].x)[i]), aH[c]);
            bH[c] = __hfma2(wbH, p60_as_h2((&xv[c][3].x)[i]), bH[c]);
        }
    }
    const float2 dm = __half22float2(p60_as_h2(d[0].x));
    float sc0, m0, sc1, m1;
    p60_scales_k4(d[0].y, d[0].z, d[0].w, q, sc0, m0, sc1, m1);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float2 fL = __half22float2(__hadd2(aL[c], bL[c]));
        const float2 fH = __half22float2(__hadd2(aH[c], bH[c]));
        const float qxL = (fL.x + fL.y) * inv[c];
        const float qxH = (fH.x + fH.y) * inv[c];
        acc[c] += dm.x * (sc0*qxL + sc1*qxH) - (hh == 0 ? dm.y * (m0*sums[c].x + m1*sums[c].y) : 0.0f);
    }
}

// Dense MUL_MAT for NC columns and long rows (K a multiple of 1024). K is cut into segments of 16 lane slots, one per
// warp pass, two lanes per slot. Each warp loads x of its segment once (all columns) and walks all ROWS rows of the block,
// then the segment sums meet in shared memory. blockDim = (32, W), W <= P60_MC_MAXW.
#define P60_MC_MAXW 6
template <ggml_type type, int NC, int R, int C>
static __global__ void __launch_bounds__(32*P60_MC_MAXW) mmvq_p60_mc(
        const char * __restrict__ vx, const uint4 * __restrict__ xp, const float2 * __restrict__ ss, const float * __restrict__ inv_scale,
        float * __restrict__ dst, const int64_t stride_row_x, const int lpr, const int64_t s1) {
    constexpr int ROWS  = R*C;
    constexpr int NLOAD = p60_half<type>::nload;

    const int lane = threadIdx.x, wid = threadIdx.y, nw = blockDim.y;
    const int hh = lane & 1;
    const int row0 = blockIdx.x*ROWS;

    float acc[ROWS][NC];
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            acc[i][c] = 0.0f;
        }
    }

    for (int seg = wid; seg < lpr/16; seg += nw) {
        const int L = seg*16 + (lane >> 1);
        const int sb = L >> 2, q = L & 3;

        uint4 buf[2][NLOAD*R];
        auto load_chunk = [&](const int ch, uint4 * d) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                p60_half<type>::load(vx + (row0 + ch*R + r)*stride_row_x, sb, q, hh, d + NLOAD*r);
            }
        };
        load_chunk(0, buf[0]);

        uint4 xv[NC][4];
        float2 sums[NC];
        float inv[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                xv[c][j] = __ldg(xp + (c*lpr + L)*8 + 2*j + hh);
            }
            sums[c] = __ldg(ss + c*lpr + L);
            inv[c]  = __ldg(inv_scale + c);
        }

#pragma unroll
        for (int ch = 0; ch < C; ++ch) {
            const uint4 * cur = buf[ch & 1];
            if (ch + 1 < C) {
                load_chunk(ch + 1, buf[(ch + 1) & 1]);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                p60_dot_mc<type, NC>(cur + NLOAD*r, xv, sums, inv, q, hh, acc[ch*R + r]);
            }
        }
    }

    __shared__ float red[P60_MC_MAXW][ROWS][NC];
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float v = warp_reduce_sum(acc[i][c]);
            if (lane == 0) {
                red[wid][i][c] = v;
            }
        }
    }
    __syncthreads();
    const int t = wid*32 + lane;
    if (t < ROWS*NC) {
        const int rl = t / NC, c = t % NC;
        float v = 0.0f;
        for (int j = 0; j < nw; ++j) {
            v += red[j][rl][c];
        }
        dst[c*s1 + row0 + rl] = v;
    }
}

template <ggml_type type, int NC, int R, int C>
static void mmvq_p60_mc_launch(const char * vx, const char * prep, const size_t xp_bytes, const size_t ss_bytes, float * dst,
        const int64_t nrows, const int64_t nb01, const int lpr, const int64_t s1, cudaStream_t stream) {
    constexpr int ROWS = R*C;
    GGML_ASSERT(nrows % ROWS == 0);
    const int nseg = lpr/16;
    const dim3 block(32, std::min(nseg, P60_MC_MAXW));
    mmvq_p60_mc<type, NC, R, C><<<nrows / ROWS, block, 0, stream>>>(
        vx, (const uint4 *) prep, (const float2 *) (prep + xp_bytes), (const float *) (prep + xp_bytes + ss_bytes), dst, nb01, lpr, s1);
}

// Prep cache (ctx.p60_x_cache): a few slots keyed on the tensor the matvecs read (or view), its data
// pointer, the stream, the row count, row stride and K. Rows of a cached prep are always evenly spaced.
static bool p60_cache_usable(const ggml_backend_cuda_context & ctx, cudaStream_t stream) {
    for (const auto & e : ctx.p60_x_cache) {
        if (e.stream != nullptr && e.stream != stream) {
            return false; // a buffer written on another stream would need an event
        }
    }
    return true;
}

static char * p60_cache_find(ggml_backend_cuda_context & ctx, const ggml_tensor * base, const void * data,
        cudaStream_t stream, int64_t nrows, int64_t row_stride, int64_t k) {
    for (auto & e : ctx.p60_x_cache) {
        if (e.mem != nullptr && e.src1 == base && e.data == data && e.stream == stream &&
                e.nrows == nrows && e.s[0] == row_stride && e.s[1] == k) {
            return e.mem;
        }
    }
    return nullptr;
}

static char * p60_cache_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * base, const void * data,
        cudaStream_t stream, int64_t nrows, int64_t row_stride, int64_t k, size_t bytes) {
    auto & e = ctx.p60_x_cache[ctx.p60_x_cache_next];
    ctx.p60_x_cache_next = (ctx.p60_x_cache_next + 1) % ctx.p60_x_cache_n;
    if (bytes > e.cap) {
        if (e.mem != nullptr) {
            CUDA_CHECK(cudaFree(e.mem));
        }
        ggml_cuda_set_device(ctx.device);
        CUDA_CHECK(cudaMalloc((void **) &e.mem, bytes));
        e.cap = bytes;
    }
    e.src1 = base; e.data = data; e.stream = stream; e.nrows = nrows; e.s[0] = row_stride; e.s[1] = k;
    return e.mem;
}

static size_t p60_prep_bytes(int64_t nrows, int lpr, size_t * xp_bytes, size_t * ss_bytes) {
    *xp_bytes = nrows*lpr*32*sizeof(half2);
    *ss_bytes = nrows*lpr*sizeof(float2);
    return *xp_bytes + *ss_bytes + nrows*sizeof(float);
}

// Dense MUL_MAT with 2-3 columns (speculative verify) and K >= 5120 (Qwen3.8-27B). GGML_CUDA_P60_MC=0 disables it.
static bool p60_mul_mat_mc(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    static const bool enabled = getenv("GGML_CUDA_P60_MC") == nullptr || atoi(getenv("GGML_CUDA_P60_MC")) != 0;
    GGML_TENSOR_BINARY_OP_LOCALS;
    if (!enabled || (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K) || src1->type != GGML_TYPE_F32 ||
            dst->type != GGML_TYPE_F32 || ne11 < 2 || ne11 > 3 || ne00 < 5120 || ne00 % 1024 != 0 || ne01 % 8 != 0 ||
            ne1 != ne11 || ne02 != 1 || ne12 != 1 || ne03 != 1 || ne13 != 1 || nb10 != sizeof(float) || nb0 != sizeof(float) ||
            src0->nb[1] % 16 != 0 || ((uintptr_t) src0->data) % 16 != 0) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const int     lpr = ne00/64;
    const int64_t s11 = nb11 / sizeof(float);

    size_t xp_bytes, ss_bytes;
    const size_t prep_bytes = p60_prep_bytes(ne11, lpr, &xp_bytes, &ss_bytes);
    const ggml_tensor * base = src1->view_src ? src1->view_src : src1;
    const bool cacheable = p60_cache_usable(ctx, stream);
    ggml_cuda_pool_alloc<char> prep_scoped(ctx.pool());
    char * prep = cacheable ? p60_cache_find(ctx, base, src1->data, stream, ne11, s11, ne00) : nullptr;
    if (prep == nullptr) {
        prep = cacheable ? p60_cache_claim(ctx, base, src1->data, stream, ne11, s11, ne00, prep_bytes) : prep_scoped.alloc(prep_bytes);
        mmvq_p60_prep_x_wide<<<ne11, dim3(32, 32), 0, stream>>>(
            (const float *) src1->data, (half2 *) prep, (float2 *) (prep + xp_bytes), (float *) (prep + xp_bytes + ss_bytes), lpr, s11);
        CUDA_CHECK(cudaGetLastError());
    }

    const char * vx    = (const char *) src0->data;
    float      * dst_d = (float *) dst->data;
    const int64_t s1   = nb1 / sizeof(float);
    if (src0->type == GGML_TYPE_Q4_K) {
        if (ne11 == 2) {
            mmvq_p60_mc_launch<GGML_TYPE_Q4_K, 2, 2, 4>(vx, prep, xp_bytes, ss_bytes, dst_d, ne01, nb01, lpr, s1, stream);
        } else {
            mmvq_p60_mc_launch<GGML_TYPE_Q4_K, 3, 2, 4>(vx, prep, xp_bytes, ss_bytes, dst_d, ne01, nb01, lpr, s1, stream);
        }
    } else {
        if (ne11 == 2) {
            mmvq_p60_mc_launch<GGML_TYPE_Q5_K, 2, 2, 4>(vx, prep, xp_bytes, ss_bytes, dst_d, ne01, nb01, lpr, s1, stream);
        } else {
            mmvq_p60_mc_launch<GGML_TYPE_Q5_K, 3, 2, 4>(vx, prep, xp_bytes, ss_bytes, dst_d, ne01, nb01, lpr, s1, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_mmvq_p60(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_P60_MMVQ");
        return e == nullptr || atoi(e) != 0;
    }();
    if (!enabled) {
        return false;
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    if (fusion && (fusion->gate || fusion->x_bias || fusion->gate_bias || fusion->x_scale || fusion->gate_scale)) {
        return false;
    }
    if (!ids && p60_mul_mat_mc(ctx, src0, src1, dst)) {
        return true;
    }
    if (!ids && src0->ne[1] >= 2048 && ggml_cuda_p60_mul_mat_q8_0_t(ctx, src0, src1, dst)) {
        return true;
    }
    const bool is_q8_0 = src0->type == GGML_TYPE_Q8_0;
    if ((src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K && !is_q8_0) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    // small q8_0 matrices do not have enough rows to hide latency, stock MMVQ is faster there
    if (is_q8_0 && (ids || src0->ne[0] < 2048 || src0->ne[1] < 2048)) {
        return false;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    // every config below covers at most 16 rows per warp
    if ((ne00 != 2048 && ne00 != 512 && (!is_q8_0 || ne00 != 4096)) || ne01 % 16 != 0) {
        return false;
    }
    if (nb10 != sizeof(float) || nb0 != sizeof(float)) {
        return false;
    }
    if (src0->nb[1] % 16 != 0 || src0->nb[2] % 16 != 0 || ((uintptr_t) src0->data) % 16 != 0) {
        return false; // 16-byte weight loads
    }

    // MUL_MAT_ID: src1 [K, ne11 = n_used or 1, n_tokens], dst [rows, n_used, n_tokens], ids [n_used, n_tokens]
    int n_used = 1, n_tokens = 1, ids_stride = 0;
    if (ids) {
        n_used   = ne1;
        n_tokens = ne2;
        if (ne3 != 1 || ne13 != 1 || ne12 != n_tokens || (ne11 != 1 && ne11 != n_used) ||
                ids->type != GGML_TYPE_I32 || ids->ne[0] != n_used || ids->ne[1] != n_tokens) {
            return false;
        }
        ids_stride = ids->nb[1] / sizeof(int32_t);
    } else if (ne1 != 1 || ne11 != 1 || ne02 != 1 || ne12 != 1 || ne03 != 1 || ne13 != 1) {
        return false;
    }
    // One token: in a full graph only the output layer and ffn_down (K = 512) gain; the other matvecs slow
    // unrelated kernels more than they save. With 2+ tokens (speculative verify) all of them gain.
    // GGML_CUDA_P60_ALL=1 takes every supported case.
    static const bool all = getenv("GGML_CUDA_P60_ALL") != nullptr && atoi(getenv("GGML_CUDA_P60_ALL")) != 0;
    const int64_t n_tok = ids ? ne2 : ne11;
    if (!all && n_tok == 1 && ne01 < 100000 && ne00 != 512) {
        return false;
    }

    const int     lpr     = ne00/64;
    const int64_t nrows_y = ids ? ne11*ne12 : ne11;
    const int64_t s11 = nb11 / sizeof(float);
    const int64_t s12 = nb12 / sizeof(float);

    cudaStream_t stream = ctx.stream();

    // gate and up share src1, ffn_down reads the fused swiglu output: reuse the prep when it is cached.
    // Key on the viewed tensor, so the routed experts (MUL_MAT_ID on a reshape) and the shared expert (MUL_MAT) share it.
    size_t xp_bytes, ss_bytes;
    const size_t prep_bytes = p60_prep_bytes(nrows_y, lpr, &xp_bytes, &ss_bytes);
    const ggml_tensor * base = src1->view_src ? src1->view_src : src1;
    int64_t row_stride = -1; // rows evenly spaced, else not cacheable
    if (!ids) {
        row_stride = s11;
    } else if (ne11 == 1) {
        row_stride = s12;
    } else if (s12 == ne11*s11) {
        row_stride = s11;
    }
    const bool cacheable = row_stride >= 0 && p60_cache_usable(ctx, stream);
    ggml_cuda_pool_alloc<char> prep_scoped(ctx.pool());
    char * prep = cacheable ? p60_cache_find(ctx, base, src1->data, stream, nrows_y, row_stride, ne00) : nullptr;
    if (prep == nullptr) {
        prep = cacheable ? p60_cache_claim(ctx, base, src1->data, stream, nrows_y, row_stride, ne00, prep_bytes)
                         : prep_scoped.alloc(prep_bytes);
        mmvq_p60_prep_x<<<nrows_y, dim3(32, std::min(lpr, 32)), 0, stream>>>(
            (const float *) src1->data, (half2 *) prep, is_q8_0 && !cacheable ? nullptr : (float2 *) (prep + xp_bytes),
            (float *) (prep + xp_bytes + ss_bytes), lpr, ne11, s11, s12);
        CUDA_CHECK(cudaGetLastError());
    }

    const char    * vx    = (const char *) src0->data;
    const int32_t * ids_d = ids ? (const int32_t *) ids->data : nullptr;
    float         * dst_d = (float *) dst->data;
    const int       ne11_ = ids ? ne11 : 1;
    const int64_t   s1    = nb1 / sizeof(float);
    const int64_t   s2    = nb2 / sizeof(float);

    switch (src0->type) {
        case GGML_TYPE_Q4_K:
            if (ne00 == 2048) {
                mmvq_p60_launch<GGML_TYPE_Q4_K, 8, 2, 4>(vx, prep, xp_bytes, ss_bytes, ids_d, dst_d, ne01, nb01, nb02, n_used, n_tokens, ids_stride, ne11_, s1, s2, stream);
            } else {
                mmvq_p60_launch<GGML_TYPE_Q4_K, 2, 2, 2>(vx, prep, xp_bytes, ss_bytes, ids_d, dst_d, ne01, nb01, nb02, n_used, n_tokens, ids_stride, ne11_, s1, s2, stream);
            }
            break;
        case GGML_TYPE_Q5_K:
            if (ne00 == 2048) {
                mmvq_p60_launch<GGML_TYPE_Q5_K, 8, 1, 4>(vx, prep, xp_bytes, ss_bytes, ids_d, dst_d, ne01, nb01, nb02, n_used, n_tokens, ids_stride, ne11_, s1, s2, stream);
            } else {
                mmvq_p60_launch<GGML_TYPE_Q5_K, 2, 1, 4>(vx, prep, xp_bytes, ss_bytes, ids_d, dst_d, ne01, nb01, nb02, n_used, n_tokens, ids_stride, ne11_, s1, s2, stream);
            }
            break;
        case GGML_TYPE_Q8_0:
            if (ne00 == 2048) {
                mmvq_p60_q8_0_launch<32, 2, 2>(vx, prep, xp_bytes, ss_bytes, dst_d, ne01, nb01, stream);
            } else {
                mmvq_p60_q8_0_launch<64, 1, 2>(vx, prep, xp_bytes, ss_bytes, dst_d, ne01, nb01, stream);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());

    return true;
}

// [x0 + x1 (+ x2) ->] RMS norm * weight for 2048-wide rows, optionally also writing the mmvq-p60 x layout so the
// matvecs that read this output skip mmvq_p60_prep_x. With adds, the sum (the residual stream) is stored too.
// Thread (k, l) owns the same 2 values as in mmvq_p60_prep_x and reads them before anything is written, so the
// outputs may alias the inputs. The sum is (x0 + x1) + x2, the graph's order. One block per row.
template <int NADD, bool PREP, bool Q8>
static __global__ void __launch_bounds__(1024) p60_add_rms_norm_mul(
        const float * x0, const float * x1, const float * x2, const int64_t stride_row, float * sum,
        const float * __restrict__ w, float * dst,
        half2 * __restrict__ xp, float2 * __restrict__ ss, float * __restrict__ inv_scale, block_q8_1 * __restrict__ q8,
        const float eps) {
    constexpr int ncols = 2048;
    constexpr int lpr   = ncols/64;
    const int k = threadIdx.x, l = threadIdx.y, row = blockIdx.x;
    const int g = k >> 3, i = k & 7;
    const int c0 = 64*l + (g >= 2 ? 32 : 0) + 4*i + (g & 1);
    const int c1 = c0 + 2;

    const int64_t r0 = row*stride_row;
    float a = x0[r0 + c0], b = x0[r0 + c1];
    if constexpr (NADD >= 1) {
        a += x1[r0 + c0];
        b += x1[r0 + c1];
    }
    if constexpr (NADD >= 2) {
        a += x2[r0 + c0];
        b += x2[r0 + c1];
    }
    if constexpr (NADD >= 1) {
        sum[row*ncols + c0] = a;
        sum[row*ncols + c1] = b;
    }

    __shared__ float red[32];
    float t = warp_reduce_sum(a*a + b*b);
    if (k == 0) {
        red[l] = t;
    }
    __syncthreads();
    t = warp_reduce_sum(red[k]);
    const float rs = rsqrtf(t/ncols + eps);
    const float ya = a*rs*w[c0];
    const float yb = b*rs*w[c1];
    dst[row*ncols + c0] = ya;
    dst[row*ncols + c1] = yb;

    if constexpr (Q8) {
        // stock quantize_q8_1 layout for MMVQ: a block of 32 is held by 16 lanes, 2 values each
        float qmax = fmaxf(fabsf(ya), fabsf(yb));
        float qsum = ya + yb;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            qmax = fmaxf(qmax, __shfl_xor_sync(0xffffffff, qmax, off));
            qsum += __shfl_xor_sync(0xffffffff, qsum, off);
        }
        const float d = qmax / 127.0f;
        block_q8_1 * blk = q8 + row*(ncols/QK8_1) + 2*l + (k >> 4);
        const int iq = 4*i + (g & 1);
        blk->qs[iq]     = qmax == 0.0f ? 0 : roundf(ya / d);
        blk->qs[iq + 2] = qmax == 0.0f ? 0 : roundf(yb / d);
        if ((k & 15) == 0) {
            blk->ds = make_half2(d, qsum);
        }
    }
    if constexpr (!PREP) {
        return;
    }
    __syncthreads();

    float amax = warp_reduce_max(fmaxf(fabsf(ya), fabsf(yb)));
    if (k == 0) {
        red[l] = amax;
    }
    __syncthreads();
    amax = warp_reduce_max(red[k]);
    int e = 0;
    frexpf(amax, &e);
    const float scale = amax > 0.0f ? ldexpf(1.0f, 5 - e) : 1.0f;
    if (l == 0 && k == 0) {
        inv_scale[row] = 1.0f / scale;
    }
    xp[(row*lpr + l)*32 + k] = __floats2half2_rn(ya*scale, yb*scale);
    const float lo = warp_reduce_sum(k < 16 ? ya + yb : 0.0f);
    const float hi = warp_reduce_sum(k < 16 ? 0.0f : ya + yb);
    if (k == 0) {
        ss[row*lpr + l] = make_float2(lo, hi);
    }
}

static bool p60_env_on(const char * name) {
    const char * e = getenv(name);
    return e == nullptr || atoi(e) != 0;
}

// x[0..nadd] are summed (nadd adds) into sum_dst, then normalized into mul_tensor. Prep is written only for 2+ rows
// (the token-count policy: with one token the matvecs that read a norm output stay on stock MMVQ).
static bool p60_fused_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * const * x, const int nadd, ggml_tensor * sum_dst,
        const ggml_tensor * rms_norm, ggml_tensor * mul_tensor, const bool need_extra) {
    static const bool enabled = (getenv("GGML_CUDA_P60_MMVQ") == nullptr || atoi(getenv("GGML_CUDA_P60_MMVQ")) != 0);
    static const bool all     = getenv("GGML_CUDA_P60_ALL")  != nullptr && atoi(getenv("GGML_CUDA_P60_ALL"))  != 0;
    static const bool prep_on = p60_env_on("GGML_CUDA_P60_FUSE_NORM");
    static const bool q8_on   = p60_env_on("GGML_CUDA_P60_FUSE_Q8");
    if (!enabled) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }

    const ggml_tensor * w = mul_tensor->src[0] == rms_norm ? mul_tensor->src[1] : mul_tensor->src[0];
    const int64_t nrows = x[0]->ne[1];
    if (w->type != GGML_TYPE_F32 || mul_tensor->type != GGML_TYPE_F32 || w->ne[0] != 2048 || ggml_nelements(w) != 2048 ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(mul_tensor) || nrows > 8) {
        return false;
    }
    for (int j = 0; j <= nadd; ++j) {
        if (x[j]->type != GGML_TYPE_F32 || x[j]->ne[0] != 2048 || x[j]->ne[1] != nrows || x[j]->ne[2] != 1 || x[j]->ne[3] != 1 ||
                x[j]->nb[0] != sizeof(float) || x[j]->nb[1] != x[0]->nb[1]) {
            return false;
        }
    }
    if (nadd > 0 && (!ggml_is_contiguous(sum_dst) || !ggml_are_same_shape(sum_dst, mul_tensor))) {
        return false;
    }
    // Each thread reads its elements before it writes the same positions, so an output may alias an input exactly
    // (the allocator puts adds in place), but not partially or at another offset.
    if (nadd > 0) {
        const ggml_tensor * outs[2] = { sum_dst, mul_tensor };
        for (const ggml_tensor * o : outs) {
            const char * o0 = (const char *) o->data, * o1 = o0 + ggml_nbytes(o);
            for (int j = 0; j <= nadd; ++j) {
                const char * a0 = (const char *) x[j]->data, * a1 = a0 + ggml_nbytes(x[j]);
                if (a0 < o1 && o0 < a1 && (a0 != o0 || !ggml_is_contiguous(x[j]))) {
                    return false;
                }
            }
            const char * w0 = (const char *) w->data, * w1 = w0 + ggml_nbytes(w);
            if (w0 < o1 && o0 < w1) {
                return false;
            }
        }
    }

    cudaStream_t stream = ctx.stream();
    const bool prep = prep_on && (nrows >= 2 || all) && p60_cache_usable(ctx, stream);
    // stock MMVQ (the dense matvecs, and everything with one token) reads q8_1: write it into the q8_1 cache
    const bool q8 = q8_on && (ctx.q8_1_cache_stream == nullptr || ctx.q8_1_cache_stream == stream);
    if (need_extra && !prep && !q8) {
        return false; // a plain RMS norm * weight: stock does the same work
    }

    char * pr = nullptr;
    size_t xp_bytes = 0, ss_bytes = 0;
    if (prep) {
        // same key the matvecs compute for this tensor: MUL_MAT reads it directly, MUL_MAT_ID through a reshape view
        const size_t prep_bytes = p60_prep_bytes(nrows, 2048/64, &xp_bytes, &ss_bytes);
        pr = p60_cache_claim(ctx, mul_tensor, mul_tensor->data, stream, nrows, mul_tensor->nb[1] / sizeof(float), 2048, prep_bytes);
    }

    block_q8_1 * q81 = nullptr;
    if (q8) {
        // the key ggml_cuda_mul_mat_vec_q computes for src1 == mul_tensor (2048 needs no row padding)
        const size_t q8_1_size = nrows*2048*sizeof(block_q8_1)/QK8_1;
        if (q8_1_size > ctx.q8_1_cache_cap) {
            if (ctx.q8_1_cache_mem != nullptr) {
                CUDA_CHECK(cudaFree(ctx.q8_1_cache_mem)); // only this buffer: q8_1_cache_free() also frees the p60 slots
            }
            ggml_cuda_set_device(ctx.device);
            CUDA_CHECK(cudaMalloc((void **) &ctx.q8_1_cache_mem, q8_1_size));
            ctx.q8_1_cache_cap = q8_1_size;
        }
        q81 = (block_q8_1 *) ctx.q8_1_cache_mem;
        ctx.q8_1_cache_src1   = mul_tensor;
        ctx.q8_1_cache_data   = mul_tensor->data;
        ctx.q8_1_cache_stream = stream;
        ctx.q8_1_cache_size   = q8_1_size;
        ctx.q8_1_cache_s[0]   = 2048;
        ctx.q8_1_cache_s[1]   = mul_tensor->nb[1] / sizeof(float);
        ctx.q8_1_cache_s[2]   = mul_tensor->nb[2] / sizeof(float);
        ctx.q8_1_cache_s[3]   = mul_tensor->nb[3] / sizeof(float);
    }

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    const float * x0 = (const float *) x[0]->data;
    const float * x1 = nadd >= 1 ? (const float *) x[1]->data : nullptr;
    const float * x2 = nadd >= 2 ? (const float *) x[2]->data : nullptr;
    float * sum = nadd > 0 ? (float *) sum_dst->data : nullptr;
    half2  * xp = prep ? (half2  *) pr : nullptr;
    float2 * ss = prep ? (float2 *) (pr + xp_bytes) : nullptr;
    float  * is = prep ? (float  *) (pr + xp_bytes + ss_bytes) : nullptr;
    const int64_t sr = x[0]->nb[1] / sizeof(float);
    const dim3 grid(nrows), block(32, 32);
#define P60_NORM_LAUNCH(N, P, Q) p60_add_rms_norm_mul<N, P, Q><<<grid, block, 0, stream>>>(x0, x1, x2, sr, sum, (const float *) w->data, (float *) mul_tensor->data, xp, ss, is, q81, eps)
    switch (nadd*4 + (prep ? 2 : 0) + (q8 ? 1 : 0)) {
        case  0: P60_NORM_LAUNCH(0, false, false); break;
        case  1: P60_NORM_LAUNCH(0, false, true);  break;
        case  2: P60_NORM_LAUNCH(0, true,  false); break;
        case  3: P60_NORM_LAUNCH(0, true,  true);  break;
        case  4: P60_NORM_LAUNCH(1, false, false); break;
        case  5: P60_NORM_LAUNCH(1, false, true);  break;
        case  6: P60_NORM_LAUNCH(1, true,  false); break;
        case  7: P60_NORM_LAUNCH(1, true,  true);  break;
        case  8: P60_NORM_LAUNCH(2, false, false); break;
        case  9: P60_NORM_LAUNCH(2, false, true);  break;
        case 10: P60_NORM_LAUNCH(2, true,  false); break;
        case 11: P60_NORM_LAUNCH(2, true,  true);  break;
        default: GGML_ABORT("fatal error");
    }
#undef P60_NORM_LAUNCH
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_p60_rms_norm_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * rms_norm, ggml_tensor * mul_tensor) {
    const ggml_tensor * x[1] = { rms_norm->src[0] };
    return p60_fused_norm(ctx, x, 0, nullptr, rms_norm, mul_tensor, /*need_extra =*/ true);
}

bool ggml_cuda_p60_add_rms_norm_mul(ggml_backend_cuda_context & ctx, ggml_tensor * add0, ggml_tensor * add1,
        const ggml_tensor * rms_norm, ggml_tensor * mul_tensor) {
    static const bool enabled = p60_env_on("GGML_CUDA_P60_FUSE_ADD");
    if (!enabled || rms_norm->src[0] != add1 || (mul_tensor->src[0] != rms_norm && mul_tensor->src[1] != rms_norm)) {
        return false;
    }
    if (add0 == nullptr) {
        const ggml_tensor * x[2] = { add1->src[0], add1->src[1] };
        return p60_fused_norm(ctx, x, 1, add1, rms_norm, mul_tensor, false);
    }
    // add1 = add0 + other (either operand order); add0 itself is not stored, it has no other users
    const ggml_tensor * other = add1->src[0] == add0 ? add1->src[1] : add1->src[1] == add0 ? add1->src[0] : nullptr;
    if (other == nullptr || add1->src[0] != add0) {
        return false; // keep (x0 + x1) + x2 in the graph's operand order
    }
    const ggml_tensor * x[3] = { add0->src[0], add0->src[1], other };
    return p60_fused_norm(ctx, x, 2, add1, rms_norm, mul_tensor, false);
}

// silu(gate) * up for rows of K = 64*lpr that also writes the mmvq-p60 x layout, so ffn_down skips
// mmvq_p60_prep_x. Same thread mapping as p60_rms_norm_mul. One block per row, blockDim = (32, lpr).
static __global__ void __launch_bounds__(1024) p60_swiglu(
        const char * __restrict__ gate, const char * __restrict__ up, float * __restrict__ dst, const int64_t ne1,
        const int64_t g1, const int64_t g2, const int64_t u1, const int64_t u2,
        half2 * __restrict__ xp, float2 * __restrict__ ss, float * __restrict__ inv_scale) {
    const int k = threadIdx.x, l = threadIdx.y, lpr = blockDim.y, row = blockIdx.x;
    const int g = k >> 3, i = k & 7;
    const int c0 = 64*l + (g >= 2 ? 32 : 0) + 4*i + (g & 1);
    const int c1 = c0 + 2;
    const int64_t i1 = row % ne1, i2 = row / ne1;
    const float * gr = (const float *) (gate + i1*g1 + i2*g2);
    const float * ur = (const float *) (up   + i1*u1 + i2*u2);

    const float ya = ggml_cuda_op_silu_single(gr[c0]) * ur[c0];
    const float yb = ggml_cuda_op_silu_single(gr[c1]) * ur[c1];
    dst[(int64_t) row*64*lpr + c0] = ya;
    dst[(int64_t) row*64*lpr + c1] = yb;

    __shared__ float red[32];
    float amax = warp_reduce_max(fmaxf(fabsf(ya), fabsf(yb)));
    if (k == 0) {
        red[l] = amax;
    }
    __syncthreads();
    amax = warp_reduce_max(k < lpr ? red[k] : 0.0f);
    int e = 0;
    frexpf(amax, &e);
    const float scale = amax > 0.0f ? ldexpf(1.0f, 5 - e) : 1.0f;
    if (l == 0 && k == 0) {
        inv_scale[row] = 1.0f / scale;
    }
    xp[(row*lpr + l)*32 + k] = __floats2half2_rn(ya*scale, yb*scale);
    const float lo = warp_reduce_sum(k < 16 ? ya + yb : 0.0f);
    const float hi = warp_reduce_sum(k < 16 ? 0.0f : ya + yb);
    if (k == 0) {
        ss[row*lpr + l] = make_float2(lo, hi);
    }
}

bool ggml_cuda_p60_swiglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_P60_MMVQ");
        const char * f = getenv("GGML_CUDA_P60_FUSE_GLU");
        return (e == nullptr || atoi(e) != 0) && (f == nullptr || atoi(f) != 0);
    }();
    if (!enabled) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }

    const ggml_tensor * gate = dst->src[0];
    const ggml_tensor * up   = dst->src[1];
    const int64_t K     = dst->ne[0];
    const int64_t nrows = ggml_nrows(dst);
    // only the routed experts: their ffn_down is a MUL_MAT_ID that mmvq-p60 takes, the shared expert's is a small stock matmul
    const ggml_tensor * gate_src = gate->view_src ? gate->view_src : gate;
    if (gate_src->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    if (up == nullptr || gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            K % 64 != 0 || K > 2048 || nrows > 64 || dst->ne[3] != 1 || !ggml_is_contiguous(dst) ||
            gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
            !ggml_are_same_shape(gate, dst) || !ggml_are_same_shape(up, dst)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    if (!p60_cache_usable(ctx, stream)) {
        return false;
    }

    // ffn_down reads dst directly: rows evenly spaced by K
    const int lpr = K/64;
    size_t xp_bytes, ss_bytes;
    const size_t prep_bytes = p60_prep_bytes(nrows, lpr, &xp_bytes, &ss_bytes);
    char * prep = p60_cache_claim(ctx, dst, dst->data, stream, nrows, K, K, prep_bytes);

    p60_swiglu<<<nrows, dim3(32, lpr), 0, stream>>>(
        (const char *) gate->data, (const char *) up->data, (float *) dst->data, dst->ne[1],
        gate->nb[1], gate->nb[2], up->nb[1], up->nb[2],
        (half2 *) prep, (float2 *) (prep + xp_bytes), (float *) (prep + xp_bytes + ss_bytes));
    CUDA_CHECK(cudaGetLastError());
    return true;
}
