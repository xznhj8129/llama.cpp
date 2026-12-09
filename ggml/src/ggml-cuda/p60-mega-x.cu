#include "p60-mega-x.cuh"
#ifdef GGML_USE_HIP
#include <hip/hip_cooperative_groups.h>
#else
#include <cooperative_groups.h>
#endif
#include "vecdotq.cuh"
#include "unary.cuh"

// mmvq_x::vdr is only read by the single-token helper; the multi-token path uses lean<type>.
#pragma nv_diag_suppress 177

#include <cstdio>
#include <type_traits>

// Exact persistent kernels (GGML_CUDA_P60_MEGAX=1, generation steps tagged by GGML_CUDA_P60_EXACT): every token gives
// bit-identical results to the stock single-token kernels. Each warp emulates the thread layout and reduction order of
// the stock kernel it replaces (mul_mat_vec_q with 4 warps, mul_mat_vec_f with 8 warps, rms_norm_f32<1024>,
// quantize_q8_1, topk_moe_cuda<256>, moe_weighted_reduction_f32), and the float expressions are copied from them.

namespace {

constexpr int NT = 512, NW = NT / 32;
constexpr int D = 2048, NE = 256, NU = 8, FF = 512, TMAX = 6;

__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
#define P60X_TM(i) if (P.tm && blockIdx.x == 0 && threadIdx.x == 0) P.tm[i] = gtimer()

// Cooperative-grid synchronization has per-launch state, including on CUDA graph replay.
// All threads in this cooperatively launched grid must reach every phase boundary.
__device__ __forceinline__ void grid_sync() {
    cooperative_groups::this_grid().sync();
}

// the parts of mmvq.cu's tables for the types used here
template <ggml_type type> struct mmvq_x;
template <> struct mmvq_x<GGML_TYPE_Q8_0> { [[maybe_unused]] static constexpr int vdr __attribute__((unused)) = VDR_Q8_0_Q8_1_MMVQ; static constexpr int bs = 34;
    static __device__ __forceinline__ float f(const void * vbq, const block_q8_1 * bq8_1, const int & kbx, const int & iqs) { return vec_dot_q8_0_q8_1(vbq, bq8_1, kbx, iqs); } };
template <> struct mmvq_x<GGML_TYPE_Q4_K> { [[maybe_unused]] static constexpr int vdr __attribute__((unused)) = VDR_Q4_K_Q8_1_MMVQ; static constexpr int bs = 144;
    static __device__ __forceinline__ float f(const void * vbq, const block_q8_1 * bq8_1, const int & kbx, const int & iqs) { return vec_dot_q4_K_q8_1(vbq, bq8_1, kbx, iqs); } };
template <> struct mmvq_x<GGML_TYPE_Q5_K> { [[maybe_unused]] static constexpr int vdr __attribute__((unused)) = VDR_Q5_K_Q8_1_MMVQ; static constexpr int bs = 176;
    static __device__ __forceinline__ float f(const void * vbq, const block_q8_1 * bq8_1, const int & kbx, const int & iqs) { return vec_dot_q5_K_q8_1(vbq, bq8_1, kbx, iqs); } };
template <> struct mmvq_x<GGML_TYPE_Q6_K> { [[maybe_unused]] static constexpr int vdr __attribute__((unused)) = VDR_Q6_K_Q8_1_MMVQ; static constexpr int bs = 210;
    static __device__ __forceinline__ float f(const void * vbq, const block_q8_1 * bq8_1, const int & kbx, const int & iqs) { return vec_dot_q6_K_q8_1(vbq, bq8_1, kbx, iqs); } };

// mul_mat_vec_q, ncols_dst = 1, 4 warps: one output row from one warp. Lane l plays thread l of each of the 4 warps.
template <ggml_type type>
__attribute__((used)) __device__ __forceinline__ float mmvq_row(const void * row, const block_q8_1 * y, const int ncols_x, const int lane) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = mmvq_x<type>::vdr;
    constexpr int nwarps = 4;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*WARP_SIZE / qi;
    float part[nwarps];
#pragma unroll
    for (int w = 0; w < nwarps; w++) {
        const int tid = WARP_SIZE*w + lane;
        float tmp = 0.0f;
        for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (tid % (qi/vdr));
            tmp += mmvq_x<type>::f(row, &y[kby], kbx, kqs);
        }
        part[w] = tmp;
    }
    float tmp = part[0];
#pragma unroll
    for (int l = 0; l < nwarps-1; ++l) {
        tmp += part[l + 1];
    }
    return warp_reduce_sum<WARP_SIZE>(tmp);
}

// ---- lean exact vec_dot: same float expressions as vecdotq.cuh, but the integer parts are computed more cheaply (an
// int is the same value however it is computed): int -> float without I2F (quarter rate on sm_60), the q8_1 scales and
// the sums of the q8_1 values (dot2 of the k-quants) come from per-token tables, and the weight-side unpacking of a
// row is done once for all tokens.

// exact for |x| < 2^22
__device__ __forceinline__ float i2f_exact(const int x) {
    return __int_as_float(0x4B400000 + x) - 12582912.0f;
}

// per-token tables for a q8_1 vector of nb blocks: d (as float) and the sums of ints q and q + 4 of each block (dot2)
struct ytab {
    const block_q8_1 * y;
    const float * d8;   // [nb]
    const float * s2;   // [nb][4] (integers, exact)
};

__device__ __forceinline__ void make_ytab(const block_q8_1 * y, float * d8, float * s2, const int nb, const int i0, const int step) {
    for (int b = i0; b < nb; b += step) {
        d8[b] = __low2float(y[b].ds);
        const int * q = (const int *) y[b].qs;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            s2[4*b + k] = i2f_exact(ggml_cuda_dp4a(0x01010101, q[k + 4], ggml_cuda_dp4a(0x01010101, q[k], 0)));
        }
    }
}

template <ggml_type type> struct lean;

template <> struct lean<GGML_TYPE_Q8_0> {
    static constexpr int qk = QK8_0, qi = QI8_0, vdr = VDR_Q8_0_Q8_1_MMVQ;
    struct W { int v[VDR_Q8_0_Q8_1_MMVQ]; float d; };
    static __device__ __forceinline__ W load(const void * vbq, const int kbx, const int iqs) {
        const block_q8_0 * bq8_0 = (const block_q8_0 *) vbq + kbx;
        W w;
#pragma unroll
        for (int i = 0; i < vdr; ++i) w.v[i] = get_int_b2(bq8_0->qs, iqs + i);
        w.d = bq8_0->d;
        return w;
    }
    // b = q8_1 block index of kbx
    static __device__ __forceinline__ float dot(const W & w, const ytab & Y, const int b, const int iqs) {
        const block_q8_1 * bq8_1 = Y.y + b;
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < vdr; ++i) sumi = ggml_cuda_dp4a(w.v[i], get_int_b4(bq8_1->qs, iqs + i), sumi);
        const float d8_0 = w.d, d8_1 = Y.d8[b];
        return d8_0*d8_1 * i2f_exact(sumi);
    }
};

template <> struct lean<GGML_TYPE_Q4_K> {
    static constexpr int qk = QK_K, qi = QI4_K, vdr = VDR_Q4_K_Q8_1_MMVQ;
    struct W { int v[2]; float sc[2], m[2]; float2 dm; };
    static __device__ __forceinline__ W load(const void * vbq, const int kbx, const int iqs) {
        const block_q4_K * bq4_K = (const block_q4_K *) vbq + kbx;
        const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));
        const int * q4 = (const int *)(bq4_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
        W w;
        w.v[0] = q4[0];
        w.v[1] = q4[4];
        const uint16_t * scales = (const uint16_t *)bq4_K->scales;
        const int j  = bq8_offset/2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm + 0];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t * sc = (const uint8_t *)aux;
        w.sc[0] = i2f_exact(sc[0]); w.sc[1] = i2f_exact(sc[1]); w.m[0] = i2f_exact(sc[2]); w.m[1] = i2f_exact(sc[3]);
        w.dm = __half22float2(bq4_K->dm);
        return w;
    }
    static __device__ __forceinline__ float dot(const W & w, const ytab & Y, const int b0, const int iqs) {
        const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const int b = b0 + bq8_offset + i;
            const int * q8 = (const int *)Y.y[b].qs + ((iqs/2)%4);
            const int v0i = (w.v[0] >> (4*i)) & 0x0F0F0F0F;
            const int v1i = (w.v[1] >> (4*i)) & 0x0F0F0F0F;
            const int dot1 = ggml_cuda_dp4a(v1i, q8[4], ggml_cuda_dp4a(v0i, q8[0], 0));
            const float dot2 = Y.s2[4*b + (iqs/2)%4];
            const float d8 = Y.d8[b];
            const float p1 = i2f_exact(dot1) * w.sc[i];   // == (float) (dot1 * sc[i]), exact
            const float p2 = dot2 * w.m[i];                // == (float) (dot2 * m[i]), exact
            sumf_d += d8 * p1;
            sumf_m += d8 * p2;
        }
        return w.dm.x*sumf_d - w.dm.y*sumf_m;
    }
};

template <> struct lean<GGML_TYPE_Q5_K> {
    static constexpr int qk = QK_K, qi = QI5_K, vdr = VDR_Q5_K_Q8_1_MMVQ;
    struct W { int vl[2], vh[2]; float sc[2], m[2]; float2 dm; };
    static __device__ __forceinline__ W load(const void * vbq, const int kbx, const int iqs) {
        const block_q5_K * bq5_K = (const block_q5_K *) vbq + kbx;
        const int bq8_offset = QR5_K * ((iqs/2) / (QI8_1/2));
        const int * ql = (const int *)(bq5_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
        const int * qh = (const int *)(bq5_K->qh + 4 * ((iqs/2)%4));
        W w;
        w.vl[0] = ql[0];
        w.vl[1] = ql[4];
        w.vh[0] = qh[0] >> bq8_offset;
        w.vh[1] = qh[4] >> bq8_offset;
        const uint16_t * scales = (const uint16_t *)bq5_K->scales;
        const int j  = bq8_offset/2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm + 0];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t * sc = (const uint8_t *)aux;
        w.sc[0] = i2f_exact(sc[0]); w.sc[1] = i2f_exact(sc[1]); w.m[0] = i2f_exact(sc[2]); w.m[1] = i2f_exact(sc[3]);
        w.dm = __half22float2(bq5_K->dm);
        return w;
    }
    static __device__ __forceinline__ float dot(const W & w, const ytab & Y, const int b0, const int iqs) {
        const int bq8_offset = QR5_K * ((iqs/2) / (QI8_1/2));
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const int b = b0 + bq8_offset + i;
            const int * q8 = (const int *)Y.y[b].qs + ((iqs/2)%4);
            const int vl0i = (w.vl[0] >> (4*i)) & 0x0F0F0F0F;
            const int vl1i = (w.vl[1] >> (4*i)) & 0x0F0F0F0F;
            const int vh0i = ((w.vh[0] >> i) << 4) & 0x10101010;
            const int vh1i = ((w.vh[1] >> i) << 4) & 0x10101010;
            const int v0i = vl0i | vh0i;
            const int v1i = vl1i | vh1i;
            const int dot1 = ggml_cuda_dp4a(v0i, q8[0], ggml_cuda_dp4a(v1i, q8[4], 0));
            const float dot2 = Y.s2[4*b + (iqs/2)%4];
            const float d8 = Y.d8[b];
            const float p1 = i2f_exact(dot1) * w.sc[i];   // == (float) (dot1 * sc[i]), exact
            const float p2 = dot2 * w.m[i];                // == (float) (dot2 * m[i]), exact
            sumf_d += d8 * p1;
            sumf_m += d8 * p2;
        }
        return w.dm.x*sumf_d - w.dm.y*sumf_m;
    }
};

template <> struct lean<GGML_TYPE_Q6_K> {
    static constexpr int qk = QK_K, qi = QI6_K, vdr = VDR_Q6_K_Q8_1_MMVQ;
    struct W { int vl, vh; float sc[2]; float d; };
    static __device__ __forceinline__ W load(const void * vbq, const int kbx, const int iqs) {
        const block_q6_K * bq6_K = (const block_q6_K *) vbq + kbx;
        const int scale_offset = (QI6_K/4) * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/8);
        const int vh_shift = 2 * ((iqs % (QI6_K/2)) / (QI6_K/4));
        W w;
        w.vl = get_int_b2(bq6_K->ql, iqs);
        w.vh = get_int_b2(bq6_K->qh, (QI6_K/4) * (iqs / (QI6_K/2)) + iqs % (QI6_K/4)) >> vh_shift;
        const int8_t * scales = bq6_K->scales + scale_offset;
        w.sc[0] = i2f_exact(scales[0]); w.sc[1] = i2f_exact(scales[4]);
        w.d = bq6_K->d;
        return w;
    }
    static __device__ __forceinline__ float dot(const W & w, const ytab & Y, const int b0, const int iqs) {
        const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/4);
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            const int b = b0 + bq8_offset + 2*i;

            const int vil = (w.vl >> (4*i)) & 0x0F0F0F0F;
            const int vih = ((w.vh >> (4*i)) << 4) & 0x30303030;
            const int vi = __vsubss4((vil | vih), 0x20202020);
            const float d8 = Y.d8[b];
            const float p = i2f_exact(ggml_cuda_dp4a(vi, get_int_b4(Y.y[b].qs, iqs % QI8_1), 0)) * w.sc[i];
            sumf += d8 * p;
        }
        return w.d*sumf;
    }
};

// mul_mat_vec_q rows (ncols_dst = 1, 4 warps) for up to TMAX tokens (bit t of mask): the weight unpacking is shared
template <ggml_type type, int TT>
__device__ __forceinline__ void mmvq_row_t(const void * row, const int ncols_x, const ytab * Y, const unsigned mask,
        const int lane, float * out) {
    using L = lean<type>;
    constexpr int nwarps = 4;
    const int blocks_per_row_x = ncols_x / L::qk;
    constexpr int blocks_per_iter = L::vdr * nwarps*WARP_SIZE / L::qi;
    float part[TT][nwarps];
#pragma unroll
    for (int t = 0; t < TT; t++)
#pragma unroll
        for (int w = 0; w < nwarps; w++) part[t][w] = 0.0f;
#pragma unroll
    for (int w = 0; w < nwarps; w++) {
        const int tid = WARP_SIZE*w + lane;
        for (int kbx = tid / (L::qi/L::vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (L::qk/QK8_1);
            const int kqs = L::vdr * (tid % (L::qi/L::vdr));
            const typename L::W wd = L::load(row, kbx, kqs);
#pragma unroll
            for (int t = 0; t < TT; t++) {
                if (mask & (1u << t)) part[t][w] += L::dot(wd, Y[t], kby, kqs);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TT; t++) {
        if (mask & (1u << t)) {
            float tmp = part[t][0];
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp += part[t][l + 1];
            }
            tmp = warp_reduce_sum<WARP_SIZE>(tmp);
            out[t] = tmp;
        }
    }
}

// mul_mat_vec_f<float, float, ncols_dst = 1, block_size = 256>, K = 2048: one output row from one warp
[[maybe_unused]] __device__ __forceinline__ float mmvf_row(const float * x, const float * y, const int lane) {
    constexpr int block_size = 256, ncols2 = D / 2;
    const float2 * x2 = (const float2 *) x;
    const float2 * y2 = (const float2 *) y;
    float ws[block_size / WARP_SIZE];
#pragma unroll
    for (int w = 0; w < block_size / WARP_SIZE; w++) {
        const int tid = WARP_SIZE*w + lane;
        float sumf = 0.0f;
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const float2 tmpx = x2[col2];
            const float2 tmpy = __ldcg(y2 + col2);
            ggml_cuda_mad(sumf, tmpx.x, tmpy.x);
            ggml_cuda_mad(sumf, tmpx.y, tmpy.y);
        }
        ws[w] = warp_reduce_sum<WARP_SIZE>(sumf);
    }
    float sumf = 0.0f;
#pragma unroll
    for (int w = 0; w < block_size / WARP_SIZE; w++) {
        if (lane == w) {
            sumf = ws[w];
        }
    }
    return warp_reduce_sum<WARP_SIZE>(sumf);
}

// rms_norm_f32<1024, do_multiply> on one 2048 row, by one block of 512 threads (each plays threads tid and tid + 512)
__device__ __forceinline__ void rms_norm_row(const float * x, const float * mul, float * dst, const float eps, float * s_sum) {
    constexpr int block_size = 1024, max_cache = 4, ncols = D;
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
    float tmp[2], xv[2][max_cache];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int tid = threadIdx.x + h*NT;
        tmp[h] = 0.0f;
#pragma unroll
        for (int k = 0; k < max_cache; ++k) {
            const int col  = tid + k*block_size;
            const float xi = col < ncols ? x[col] : 0.0f;
            xv[h][k] = xi;
            tmp[h]  += xi * xi;
        }
        tmp[h] = warp_reduce_sum<WARP_SIZE>(tmp[h]);
    }
    if (lane == 0) {
        s_sum[warp]      = tmp[0];
        s_sum[warp + NW] = tmp[1];
    }
    __syncthreads();
    float t = s_sum[lane];
    t = warp_reduce_sum<WARP_SIZE>(t);
    const float mean = t / ncols;
    const float scale = rsqrtf(mean + eps);
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int tid = threadIdx.x + h*NT;
#pragma unroll
        for (int k = 0; k < max_cache; ++k) {
            const int col = tid + k*block_size;
            if (col < ncols) {
                dst[col] = scale * xv[h][k] * mul[col];
            }
        }
    }
    __syncthreads();
}

// quantize_q8_1 of one 32-value block by one warp (lane = value)
__device__ __forceinline__ void quantize_block(const float xi, block_q8_1 * yb, const int lane) {
    float amax = fabsf(xi);
    float sum = xi;
    amax = warp_reduce_max<QK8_1>(amax);
    sum  = warp_reduce_sum<QK8_1>(sum);
    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    yb->qs[lane] = q;
    if (lane == 0) {
        yb->ds = make_half2(d, sum);
    }
}

// topk_moe_cuda<256, false> with softmax, with_norm, scale 1: one warp, one token
__device__ __forceinline__ void topk_moe_warp(const float * logits, int * ids, float * weights, const float clamp_val, const int lane) {
    constexpr int n_experts = NE, n_expert_used = NU;
    constexpr int experts_per_thread = n_experts / WARP_SIZE;
    float wt[experts_per_thread];
#pragma unroll
    for (int i = 0; i < n_experts; i += WARP_SIZE) {
        wt[i / WARP_SIZE] = __ldcg(logits + i + lane);
    }
    {   // softmax_warp_inplace<experts_per_thread, false>
        float max_val = -INFINITY;
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            max_val = max(max_val, wt[i]);
        }
        max_val = warp_reduce_max(max_val);
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            const float val = expf(wt[i] - max_val);
            wt[i]           = val;
            sum += val;
        }
        sum = warp_reduce_sum(sum);
        const float inv_sum = 1.0f / sum;
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            wt[i] *= inv_sum;
        }
    }
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }
    float wt_sum = 0.f;
    float output_weights[experts_per_thread];
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] = 0.f;
    }
    for (int k = 0; k < n_expert_used; k++) {
        float max_val    = wt[0];
        int   max_expert = lane;
#pragma unroll
        for (int i = 1; i < experts_per_thread; i++) {
            const int expert = lane + i * WARP_SIZE;
            if (wt[i] > max_val) {
                max_val    = wt[i];
                max_expert = expert;
            }
        }
#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
            const float val    = __shfl_xor_sync(0xFFFFFFFF, max_val, mask, WARP_SIZE);
            const int   expert = __shfl_xor_sync(0xFFFFFFFF, max_expert, mask, WARP_SIZE);
            if (val > max_val || (val == max_val && expert < max_expert)) {
                max_val    = val;
                max_expert = expert;
            }
        }
        if ((max_expert & (WARP_SIZE - 1)) == lane) {
            wt[max_expert / WARP_SIZE] = -INFINITY;
        }
        if ((k & (WARP_SIZE - 1)) == lane) {
            output_weights[k / WARP_SIZE] = max_val;
        }
        if ((max_expert & (WARP_SIZE - 1)) == lane) {
            ids[k] = max_expert;
            wt_sum += max_val;
        }
    }
    wt_sum              = warp_reduce_sum(wt_sum);
    wt_sum              = max(wt_sum, clamp_val);
    const float inv_sum = 1.0f / wt_sum;
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] *= inv_sum;
    }
    const float scale_val = 1.0f;
    if (lane < n_expert_used) {
        weights[lane] = output_weights[0] * scale_val;
    }
}

__device__ __forceinline__ float silu_x(float x) {
    return ggml_cuda_op_silu_single(x);
}

template <ggml_type type>
__device__ __forceinline__ size_t row_bytes(int ncols) {
    return (size_t) (ncols / ggml_cuda_type_traits<type>::qk) * mmvq_x<type>::bs;
}

struct moe_x_params {
    ggml_cuda_p60_mega_moe_args a;
    int T;
    float * xn;          // [T][D] normed input (f32)
    block_q8_1 * yq;     // [T][D/32] normed input (q8_1)
    float * logits;      // [T][NE]
    float * sgl;         // [T] shared expert gate logit
    float * shgu;        // [T][2][FF] shared gate | up
    float * egu;         // [T][NU][2][FF] expert gate | up
    block_q8_1 * eact;   // [T][NU][FF/32] expert swiglu (q8_1)
    float * shd;         // [T][D] shared expert down
    float * dbg;         // [T][NU+2][D] debug: expert down per slot, moe sum, gated shared expert (or nullptr)
    unsigned long long * tm; // debug: globaltimer of block 0 at phase ends (or nullptr)
};

// Stream of weight rows through a per-warp smem stage: row m + 1 is loaded into registers while row m is computed from
// smem by the stock vec_dot functions. LD is the load unit (int4 needs 16-byte aligned rows).
template <typename LD, int NBYTES, typename SrcFn, typename CompFn>
__device__ __forceinline__ void stream_rows(const int M, uint8_t * stage, const int lane, SrcFn src, CompFn comp) {
    static_assert(NBYTES % sizeof(LD) == 0, "row size");
    constexpr int NL = NBYTES / sizeof(LD), PER = (NL + WARP_SIZE - 1) / WARP_SIZE;
    LD buf[PER];
    auto ld = [&](int m) {
        const LD * p = (const LD *) src(m);
#pragma unroll
        for (int i = 0; i < PER; i++) {
            const int idx = i*WARP_SIZE + lane;
            if (idx < NL) buf[i] = __ldg(p + idx);
        }
    };
    if (M > 0) ld(0);
    for (int m = 0; m < M; m++) {
#pragma unroll
        for (int i = 0; i < PER; i++) {
            const int idx = i*WARP_SIZE + lane;
            if (idx < NL) ((LD *) stage)[idx] = buf[i];
        }
        __syncwarp();
        if (m + 1 < M) ld(m + 1);
        comp(m, stage);
        __syncwarp();
    }
}

// mul_mat_vec_f rows (block_size 256, K = 2048) for T tokens: the weight row is read once
template <int TT>
__device__ __forceinline__ void mmvf_row_t(const float * x, const float * y, const int lane, float * out) {
    constexpr int block_size = 256, ncols2 = D / 2, NWV = block_size / WARP_SIZE;
    const float2 * x2 = (const float2 *) x;
    const float2 * y2 = (const float2 *) y;
    float sumf[TT][NWV];
#pragma unroll
    for (int t = 0; t < TT; t++)
#pragma unroll
        for (int w = 0; w < NWV; w++) sumf[t][w] = 0.0f;
#pragma unroll
    for (int w = 0; w < NWV; w++) {
        const int tid = WARP_SIZE*w + lane;
#pragma unroll
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const float2 tmpx = __ldg(x2 + col2);
#pragma unroll
            for (int t = 0; t < TT; t++) {
                {
                    const float2 tmpy = __ldcg(y2 + t*ncols2 + col2);
                    ggml_cuda_mad(sumf[t][w], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[t][w], tmpx.y, tmpy.y);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TT; t++) {
        {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < NWV; w++) {
                const float r = warp_reduce_sum<WARP_SIZE>(sumf[t][w]);
                if (lane == w) v = r;
            }
            v = warp_reduce_sum<WARP_SIZE>(v);
            if (lane == 0) out[t] = v;
        }
    }
}

[[maybe_unused]] constexpr int Q8C = 32*34; // a 1024-wide q8_0 chunk (half of a 2048 row)
constexpr int YQ_BYTES  = TMAX*(D/QK8_1)*sizeof(block_q8_1);
constexpr int YT_BYTES  = TMAX*(D/QK8_1)*(sizeof(float) + 4*sizeof(float));       // d8 + s2 tables of yq
constexpr int ET_BYTES  = TMAX*NU*(FF/QK8_1)*(sizeof(float) + 4*sizeof(float));  // d8 + s2 tables of eact
template <ggml_type tg> constexpr __host__ __device__ int ubuf_bytes() {
    constexpr int u1 = YQ_BYTES + YT_BYTES;
    constexpr int u4 = ET_BYTES + NW*TMAX*NU*(int) sizeof(float);
    return u1 > u4 ? u1 : u4;
}

template <int TT, ggml_type tg, ggml_type td>
__global__ void __launch_bounds__(NT, 1) p60_mega_moe_x_kernel(const moe_x_params P) {
    __shared__ float s_sum[2*NW];
    __shared__ int   sel[TMAX][NU];
    __shared__ float selw[TMAX][NU];
    __shared__ float sig[TMAX];
    __shared__ block_q8_1 shact[TMAX][FF/QK8_1];
    __shared__ int   uid[TMAX*NU], umask[TMAX*NU], n_u;
    __shared__ unsigned char uslot[TMAX*NU][TMAX];
    __shared__ float shd8[TMAX][FF/QK8_1];
    __shared__ __align__(16) uint8_t ubuf[ubuf_bytes<tg>()];
    const ggml_cuda_p60_mega_moe_args & A = P.a;
    constexpr int T = TT;
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
    const int gw = warp * gridDim.x + blockIdx.x, nwg = NW * gridDim.x;
    P60X_TM(0);

    // phase 0: rms_norm * w per token (block t), then quantize_q8_1
    if ((int) blockIdx.x < T) {
        const int t = blockIdx.x;
        rms_norm_row(A.x_in + t*D, A.norm, P.xn + t*D, A.eps, s_sum);
        for (int b = warp; b < D/QK8_1; b += NW) {
            quantize_block(__ldcg(P.xn + t*D + b*QK8_1 + lane), P.yq + t*(D/QK8_1) + b, lane);
        }
    }
    P60X_TM(1);
    grid_sync();

    block_q8_1 * yq_s = (block_q8_1 *) ubuf;          // [T][D/32]
    float * yq_d8 = (float *) (ubuf + YQ_BYTES);       // [T][D/32]
    float * yq_s2 = yq_d8 + TMAX*(D/QK8_1); // [T][D/32][4]
    for (int i = threadIdx.x; i < T*(D/QK8_1)*(int) sizeof(block_q8_1)/4; i += NT) {
        ((int *) yq_s)[i] = __ldcg((const int *) P.yq + i);
    }
    __syncthreads();
    make_ytab(yq_s, yq_d8, yq_s2, T*(D/QK8_1), threadIdx.x, NT);
    __syncthreads();
    ytab Yq[TT];
#pragma unroll
    for (int t = 0; t < TT; t++) Yq[t] = { yq_s + t*(D/QK8_1), yq_d8 + t*(D/QK8_1), yq_s2 + 4*t*(D/QK8_1) };
    const unsigned all = (1u << T) - 1;

    // phase 1: router + shared expert gate logit (f32 rows), shared gate / up (q8_0 rows in two chunks)
    {
        constexpr int NR = NE + 1;
        for (int k = gw; k < NR; k += nwg) {
            float out[TT];
            mmvf_row_t<TT>(k < NE ? A.router + (size_t) k*D : A.sgate, P.xn, lane, out);
            if (lane == 0) {
                for (int t = 0; t < T; t++) {
                    if (k < NE) P.logits[t*NE + k] = out[t]; else P.sgl[t] = out[t];
                }
            }
        }
        for (int j = gw >= NR ? gw - NR : gw + ((NR - gw + nwg - 1) / nwg) * nwg - NR; j < 2*FF; j += nwg) {
            float out[TT];
            mmvq_row_t<GGML_TYPE_Q8_0, TT>((j < FF ? A.sg : A.su) + (size_t) (j % FF) * row_bytes<GGML_TYPE_Q8_0>(D), D, Yq, all, lane, out);
            if (lane == 0) {
                for (int t = 0; t < T; t++) P.shgu[t*2*FF + j] = out[t];
            }
        }
    }
    P60X_TM(2);
    grid_sync();

    // per block: top-8 + weights per token, shared expert gate sigmoid, shared swiglu quantized to q8_1, the distinct
    // experts of all tokens (uid) with the tokens that use them (umask) and in which slot (uslot)
    if (warp < T) {
        topk_moe_warp(P.logits + warp*NE, sel[warp], selw[warp], A.clamp, lane);
    }
    if (threadIdx.x < T) {
        const float x = __ldcg(P.sgl + threadIdx.x);
        sig[threadIdx.x] = 1.0f / (1.0f + expf(-x));
    }
    for (int u = warp; u < T*(FF/QK8_1); u += NW) {
        const int t = u / (FF/QK8_1), b = u % (FF/QK8_1), i = b*QK8_1 + lane;
        const float g = __ldcg(P.shgu + t*2*FF + i), up = __ldcg(P.shgu + t*2*FF + FF + i);
        quantize_block(silu_x(g) * up, &shact[t][b], lane);
    }
    __syncthreads();
    for (int b = threadIdx.x; b < T*(FF/QK8_1); b += NT) {
        shd8[b / (FF/QK8_1)][b % (FF/QK8_1)] = __low2float(shact[b / (FF/QK8_1)][b % (FF/QK8_1)].ds);
    }
    if (threadIdx.x == 0) {
        int n = 0;
        for (int t = 0; t < T; t++) {
            for (int e = 0; e < NU; e++) {
                int u = 0;
                while (u < n && uid[u] != sel[t][e]) u++;
                if (u == n) { uid[n] = sel[t][e]; umask[n] = 0; n++; }
                umask[u] |= 1 << t;
                uslot[u][t] = (unsigned char) e;
            }
        }
        n_u = n;
    }
    __syncthreads();

    // phase 2: expert gate / up rows (each distinct expert row once, for every token that uses it), shared down (q8_0, K = 512)
    {
        const int nu = n_u, ne_jobs = nu*2*FF;
        for (int k = gw; k < ne_jobs; k += nwg) {
            const int u = k / (2*FF), j = k % (2*FF);
            const unsigned mask = umask[u];
            float out[TT];
            mmvq_row_t<tg, TT>((j < FF ? A.gate : A.up) + ((size_t) uid[u]*FF + j % FF) * row_bytes<tg>(D), D, Yq, mask, lane, out);
            if (lane == 0) {
                for (int t = 0; t < T; t++) {
                    if (mask & (1u << t)) P.egu[(t*NU + uslot[u][t])*2*FF + j] = out[t];
                }
            }
        }
        ytab Ys[TT];
#pragma unroll
        for (int t = 0; t < TT; t++) Ys[t] = { shact[t], shd8[t], nullptr };
        for (int r = gw >= ne_jobs ? gw - ne_jobs : gw + ((ne_jobs - gw + nwg - 1) / nwg) * nwg - ne_jobs; r < D; r += nwg) {
            float out[TT];
            mmvq_row_t<GGML_TYPE_Q8_0, TT>(A.sd + (size_t) r * row_bytes<GGML_TYPE_Q8_0>(FF), FF, Ys, all, lane, out);
            if (lane == 0) {
                for (int t = 0; t < T; t++) P.shd[t*D + r] = out[t];
            }
        }
    }
    P60X_TM(3);
    grid_sync();

    // phase 3: expert swiglu, quantized to q8_1
    for (int u = gw; u < T*NU*(FF/QK8_1); u += nwg) {
        const int te = u / (FF/QK8_1), b = u % (FF/QK8_1), i = b*QK8_1 + lane;
        const float g = __ldcg(P.egu + te*2*FF + i), up = __ldcg(P.egu + te*2*FF + FF + i);
        quantize_block(silu_x(g) * up, P.eact + te*(FF/QK8_1) + b, lane);
    }
    P60X_TM(4);
    grid_sync();

    // phase 4: expert down rows (each distinct expert row once), weighted sum (moe_weighted_reduction_f32), shared
    // expert gate, residual adds
    {
        float * ea_d8 = (float *) ubuf;                          // [T][NU][FF/32]
        float * ea_s2 = ea_d8 + TMAX*NU*(FF/QK8_1);   // [T][NU][FF/32][4]
        float * res = (float *) (ubuf + ET_BYTES) + warp*TMAX*NU;
        __syncthreads();
        make_ytab(P.eact, ea_d8, ea_s2, T*NU*(FF/QK8_1), threadIdx.x, NT);
        __syncthreads();
        const int nu = n_u;
        for (int r = gw; r < D; r += nwg) {
            for (int u = 0; u < nu; u++) {
                const unsigned mask = umask[u];
                ytab Ye[TT];
#pragma unroll
                for (int t = 0; t < TT; t++) {
                    const int te = (t*NU + ((mask >> t) & 1 ? uslot[u][t] : 0))*(FF/QK8_1);
                    Ye[t] = { P.eact + te, ea_d8 + te, ea_s2 + 4*te };
                }
                float out[TT];
                mmvq_row_t<td, TT>(A.down + ((size_t) uid[u]*D + r) * row_bytes<td>(FF), FF, Ye, mask, lane, out);
                if (lane == 0) {
                    for (int t = 0; t < T; t++) {
                        if (mask & (1u << t)) res[t*NU + uslot[u][t]] = out[t];
                    }
                }
            }
            __syncwarp();
            if (lane < T) {
                const int t = lane;
                float sum = 0.0f;
                for (int e = 0; e < NU; e++) {
                    const float v = res[t*NU + e];
                    const float scale = 1.0f;
                    if (P.dbg) P.dbg[(t*(NU+2) + e)*D + r] = v;
                    if (e == 0) {
                        sum = (v * scale) * selw[t][0];
                    } else {
                        sum += (v * scale) * selw[t][e];
                    }
                }
                const float shg = __ldcg(P.shd + t*D + r) * sig[t];
                if (P.dbg) { P.dbg[(t*(NU+2) + NU)*D + r] = sum; P.dbg[(t*(NU+2) + NU + 1)*D + r] = shg; }
                float result = sum;
                result = result + shg;
                result = result + A.x_in[t*D + r];
                A.x_out[t*D + r] = result;
            }
            __syncwarp();
        }
    }
    P60X_TM(5);
}

} // namespace

void ggml_cuda_p60_mega_moe_x(ggml_backend_cuda_context & ctx, const ggml_cuda_p60_mega_moe_args & args, int T) {
    GGML_ASSERT(T >= 1 && T <= TMAX);
    const size_t n_xn = (size_t) T*D, n_yq = (size_t) T*(D/QK8_1)*sizeof(block_q8_1)/sizeof(float);
    const size_t n_lg = (size_t) T*NE, n_sg = 8, n_shgu = (size_t) T*2*FF, n_egu = (size_t) T*NU*2*FF;
    const size_t n_eact = (size_t) T*NU*(FF/QK8_1)*sizeof(block_q8_1)/sizeof(float) + 8, n_shd = (size_t) T*D;
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(), n_xn + n_yq + n_lg + n_sg + n_shgu + n_egu + n_eact + n_shd + 64);
    moe_x_params kp = {};
    kp.a = args;
    kp.T = T;
    float * p = scratch.get();
    kp.xn = p;                    p += n_xn;
    kp.yq = (block_q8_1 *) p;     p += n_yq;
    kp.logits = p;                p += n_lg;
    kp.sgl = p;                   p += n_sg;
    kp.shgu = p;                  p += n_shgu;
    kp.egu = p;                   p += n_egu;
    kp.eact = (block_q8_1 *) p;   p += n_eact;
    kp.shd = p;
    static const int dump_il = getenv("GGML_CUDA_P60_MEGAX_DUMP") ? atoi(getenv("GGML_CUDA_P60_MEGAX_DUMP")) : -1;
    const bool dump = args.il == dump_il || dump_il == 99;
    ggml_cuda_pool_alloc<float> dbg(ctx.pool(), dump ? (size_t) T*(NU+2)*D : 1);
    kp.dbg = dump ? dbg.get() : nullptr;
    static const bool timing = getenv("GGML_CUDA_P60_MEGAX_TIME") != nullptr;
    static unsigned long long * tm_d = nullptr;
    if (timing && tm_d == nullptr) CUDA_CHECK(cudaMalloc(&tm_d, 16*sizeof(unsigned long long)));
    kp.tm = timing ? tm_d : nullptr;
    const int nblk = ggml_cuda_info().devices[ctx.device].nsm;
    void * kargs[] = { &kp };
    void (*kernel)(const moe_x_params) = nullptr;
    const bool g5 = args.gate_type == GGML_TYPE_Q5_K, d6 = args.down_type == GGML_TYPE_Q6_K;
#define P60X_K(TT) \
    if      (!g5 && !d6) kernel = p60_mega_moe_x_kernel<TT, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K>; \
    else if (!g5 &&  d6) kernel = p60_mega_moe_x_kernel<TT, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K>; \
    else if ( g5 &&  d6) kernel = p60_mega_moe_x_kernel<TT, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K>; \
    else                 kernel = p60_mega_moe_x_kernel<TT, GGML_TYPE_Q5_K, GGML_TYPE_Q5_K>;
    switch (T) {
        case 1: P60X_K(1) break;
        case 2: P60X_K(2) break;
        case 3: P60X_K(3) break;
        case 4: P60X_K(4) break;
        case 5: P60X_K(5) break;
        default: P60X_K(6) break;
    }
#undef P60X_K
    ggml_cuda_set_device(ctx.device);
    CUDA_CHECK(cudaLaunchCooperativeKernel((const void *) kernel, dim3(nblk), dim3(NT), kargs, 0, ctx.stream()));
    if (timing) {
        unsigned long long h[6];
        CUDA_CHECK(cudaMemcpyAsync(h, tm_d, sizeof(h), cudaMemcpyDeviceToHost, ctx.stream()));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        fprintf(stderr, "megax-moe T=%d il=%d phases us: %.1f %.1f %.1f %.1f %.1f total %.1f\n", T, args.il,
            (h[1]-h[0])/1e3, (h[2]-h[1])/1e3, (h[3]-h[2])/1e3, (h[4]-h[3])/1e3, (h[5]-h[4])/1e3, (h[5]-h[0])/1e3);
    }
    // GGML_CUDA_P60_MEGAX_DUMP=layer: write token 0's intermediates of that layer as float arrays (debug)
    if (dump) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        std::vector<float> h(D);
        char fn[64]; snprintf(fn, sizeof(fn), "megax_dump_%d.bin", args.il);
        FILE * f = fopen(fn, "wb");
        auto put = [&](const char * name, const float * src, int n) {
            h.resize(n);
            CUDA_CHECK(cudaMemcpy(h.data(), src, n*sizeof(float), cudaMemcpyDeviceToHost));
            fprintf(f, "%s\t%d\n", name, n);
            fwrite(h.data(), sizeof(float), n, f);
        };
        put("attn_post_norm", kp.xn, D);
        put("ffn_moe_logits", kp.logits, NE);
        put("shared_expert_gate", kp.sgl, 1);
        put("ffn_gate", kp.shgu, FF);
        put("ffn_up", kp.shgu + FF, FF);
        put("ffn_shexp", kp.shd, D);
        std::vector<float> g(NU*FF), u(NU*FF), eg(NU*2*FF);
        CUDA_CHECK(cudaMemcpy(eg.data(), kp.egu, eg.size()*sizeof(float), cudaMemcpyDeviceToHost));
        for (int e = 0; e < NU; e++) for (int j = 0; j < FF; j++) { g[e*FF + j] = eg[e*2*FF + j]; u[e*FF + j] = eg[e*2*FF + FF + j]; }
        fprintf(f, "ffn_moe_gate\t%d\n", NU*FF); fwrite(g.data(), sizeof(float), NU*FF, f);
        fprintf(f, "ffn_moe_up\t%d\n", NU*FF);   fwrite(u.data(), sizeof(float), NU*FF, f);
        put("ffn_moe_down", kp.dbg, NU*D);
        put("ffn_moe_out", kp.dbg + NU*D, D);
        put("ffn_shexp_gated", kp.dbg + (NU+1)*D, D);
        put("l_out", args.x_out, D);
        fclose(f);
    }
}
