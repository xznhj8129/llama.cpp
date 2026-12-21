#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mmvq.cuh"
#include "convert.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_TQ1_0:   return vec_dot_tq1_0_q8_1;
        case GGML_TYPE_TQ2_0:   return vec_dot_tq2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ1_0:   return VDR_TQ1_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ2_0:   return VDR_TQ2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

// Maxwell (sm_5x) multi-column Q6_K kernel: packed 16-bit XMAD lanes for 8 columns,
// activation bytes widened with PRMT, VABSDIFF4 for activation/weight sums.
static __device__ __forceinline__ int mmvq_mx_get_int_b2(const char * p) {
    const uint16_t * x16 = (const uint16_t *) p;
    return int(x16[0]) | (int(x16[1]) << 16);
}

static __device__ __forceinline__ int mmvq_mx_dot_pair_u16(unsigned pw, unsigned pa, int acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
    asm("{\n\t"
        ".reg .u16 w0, w1, a0, a1;\n\t"
        "mov.b32 {w0, w1}, %1;\n\t"
        "mov.b32 {a0, a1}, %2;\n\t"
        "mad.wide.u16 %0, w0, a0, %0;\n\t"
        "mad.wide.u16 %0, w1, a1, %0;\n\t"
        "}" : "+r"(acc) : "r"(pw), "r"(pa));
#else
    GGML_UNUSED_VARS(pw, pa);
#endif
    return acc;
}

static __device__ __forceinline__ int mmvq_mx_dot_pair_s16(unsigned pw, unsigned pa, int acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
    asm("{\n\t"
        ".reg .s16 w0, w1, a0, a1;\n\t"
        "mov.b32 {w0, w1}, %1;\n\t"
        "mov.b32 {a0, a1}, %2;\n\t"
        "mad.wide.s16 %0, w0, a0, %0;\n\t"
        "mad.wide.s16 %0, w1, a1, %0;\n\t"
        "}" : "+r"(acc) : "r"(pw), "r"(pa));
#else
    GGML_UNUSED_VARS(pw, pa);
#endif
    return acc;
}

static __device__ __forceinline__ unsigned mmvq_mx_sx2(unsigned w, unsigned sel) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
    unsigned r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(w), "r"(0u), "r"(sel));
    return r;
#else
    GGML_UNUSED_VARS(w, sel);
    return 0;
#endif
}

static __device__ __forceinline__ unsigned mmvq_mx_sum_bytes4(unsigned a, unsigned acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
    unsigned d;
    unsigned z = 0;
    asm("vabsdiff4.u32.u32.u32.add %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(z), "r"(acc));
    return d;
#else
    GGML_UNUSED_VARS(a, acc);
    return 0;
#endif
}

template <int C, int R>
__launch_bounds__(32, 1)
static __global__ void mul_mat_vec_q_q6k_maxwell_multi(
        const void * __restrict__ vx, const void * __restrict__ vy, void * __restrict__ dst,
        const ggml_type type_dst, const uint32_t nbk, const uint32_t nrows_x, const uint32_t nrows_dst,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint3 sample_ratio,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
    const block_q6_K * w = (const block_q6_K *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const uint32_t sample_y    = sample_dst;
    const uint32_t channel_y   = channel_dst;
    const size_t x_off = (size_t) sample_x * stride_sample_x + (size_t) channel_x * stride_channel_x;
    const size_t y_off = (size_t) sample_y * stride_sample_y + (size_t) channel_y * stride_channel_y;
    const size_t d_off = (size_t) sample_dst * stride_sample_dst + (size_t) channel_dst * stride_channel_dst;

    const int lane = threadIdx.x;
    const int half = lane >> 4;
    const int t    = lane & 15;
    const int iqs  = 2 * t;
    const int row0 = blockIdx.x * R;
    const int odd  = lane & 1;

    constexpr int QI6K_MX = QK_K / 8;
    const int bq8_off = 2 * 2 * (iqs / (QI6K_MX/2)) + (iqs % (QI6K_MX/2)) / (QI6K_MX/4);
    const int scale_off = (QI6K_MX/4) * (iqs / (QI6K_MX/2)) + (iqs % (QI6K_MX/2)) / (QI6K_MX/8);
    const int vh_shift = 2 * ((iqs % (QI6K_MX/2)) / (QI6K_MX/4));
    const int qh_base = (QI6K_MX/4) * (iqs / (QI6K_MX/2)) + iqs % (QI6K_MX/4);
    const int qs_word = iqs % (QK8_1 / 4);

    const int ql_off = 4 * iqs;
    const int qh_off = 128 + 4 * qh_base;
    const int sc_off = 192 + scale_off + 4 * odd;
    const int u_off  = 4 + 4 * qs_word;

    const char * wb[R];
    int rvalid[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        uint32_t rr = (uint32_t) row0 + r;
        int rv = rr < nrows_x;
        rvalid[r] = rv && rr < nrows_dst;
        if (!rv) rr = nrows_x - 1;
        wb[r] = (const char *) (w + x_off + (size_t) rr * stride_row_x) + half * (int) sizeof(block_q6_K);
    }
    const char * yb[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        yb[c] = (const char *) (y + y_off + (size_t) c * stride_col_y + half * 8 + bq8_off);
    }

    float accf[R][C];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < C; ++c) accf[r][c] = 0.0f;

    for (int kb = half; kb < (int) nbk; kb += 2) {
        unsigned pw[R][8];
        float dsc[R];
        int B0[R], B1[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const char * p = wb[r];
            const int vl0 = mmvq_mx_get_int_b2(p + ql_off + 0);
            const int vl1 = mmvq_mx_get_int_b2(p + ql_off + 4);
            const int vh0 = mmvq_mx_get_int_b2(p + qh_off + 0) >> vh_shift;
            const int vh1 = mmvq_mx_get_int_b2(p + qh_off + 4) >> vh_shift;
            const int scx = (signed char) p[sc_off];
            const float d = __half2float(*(const __half *) (p + 208));
            const float scf = __int_as_float(0x4B400000 + scx) - 12582912.0f;
            dsc[r] = d * scf;
            int wk[4];
            wk[0] = (vl0 & 0x0F0F0F0F) | ((vh0 << 4) & 0x30303030);
            wk[1] = (vl1 & 0x0F0F0F0F) | ((vh1 << 4) & 0x30303030);
            wk[2] = ((vl0 >> 4) & 0x0F0F0F0F) | (vh0 & 0x30303030);
            wk[3] = ((vl1 >> 4) & 0x0F0F0F0F) | (vh1 & 0x30303030);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                pw[r][2*k+0] = __byte_perm((unsigned) wk[k], 0u, 0x4140);
                pw[r][2*k+1] = __byte_perm((unsigned) wk[k], 0u, 0x4342);
            }
            unsigned sc0 = mmvq_mx_sum_bytes4((unsigned) wk[0], 0u);
            sc0 = mmvq_mx_sum_bytes4((unsigned) wk[1], sc0);
            unsigned sc1 = mmvq_mx_sum_bytes4((unsigned) wk[2], 0u);
            sc1 = mmvq_mx_sum_bytes4((unsigned) wk[3], sc1);
            B0[r] = -(int) (sc0 << 7);
            B1[r] = -(int) (sc1 << 7);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) wb[r] += 2 * (int) sizeof(block_q6_K);

#pragma unroll
        for (int c = 0; c < C; ++c) {
            const char * q0 = yb[c];
            const char * q1 = q0 + 72;
            const unsigned u00 = (unsigned) *(const int *) (q0 + u_off + 0) ^ 0x80808080u;
            const unsigned u01 = (unsigned) *(const int *) (q0 + u_off + 4) ^ 0x80808080u;
            const unsigned u10 = (unsigned) *(const int *) (q1 + u_off + 0) ^ 0x80808080u;
            const unsigned u11 = (unsigned) *(const int *) (q1 + u_off + 4) ^ 0x80808080u;
            const float d8 = __low2float(*(const __half2 *) (yb[c] + odd * 72));
            unsigned Sa0 = mmvq_mx_sum_bytes4(u00, 0u);
            Sa0 = mmvq_mx_sum_bytes4(u01, Sa0);
            unsigned Sa1 = mmvq_mx_sum_bytes4(u10, 0u);
            Sa1 = mmvq_mx_sum_bytes4(u11, Sa1);
            const int A0 = 32768 - (int) (Sa0 << 5);
            const int A1 = 32768 - (int) (Sa1 << 5);
            const unsigned pa00_0 = __byte_perm(u00, 0u, 0x4140);
            const unsigned pa00_1 = __byte_perm(u00, 0u, 0x4342);
            const unsigned pa01_0 = __byte_perm(u01, 0u, 0x4140);
            const unsigned pa01_1 = __byte_perm(u01, 0u, 0x4342);
            const unsigned pa10_0 = __byte_perm(u10, 0u, 0x4140);
            const unsigned pa10_1 = __byte_perm(u10, 0u, 0x4342);
            const unsigned pa11_0 = __byte_perm(u11, 0u, 0x4140);
            const unsigned pa11_1 = __byte_perm(u11, 0u, 0x4342);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int d0 = 0;
                d0 = mmvq_mx_dot_pair_u16(pw[r][0], pa00_0, d0);
                d0 = mmvq_mx_dot_pair_u16(pw[r][1], pa00_1, d0);
                d0 = mmvq_mx_dot_pair_u16(pw[r][2], pa01_0, d0);
                d0 = mmvq_mx_dot_pair_u16(pw[r][3], pa01_1, d0);
                int d1 = 0;
                d1 = mmvq_mx_dot_pair_u16(pw[r][4], pa10_0, d1);
                d1 = mmvq_mx_dot_pair_u16(pw[r][5], pa10_1, d1);
                d1 = mmvq_mx_dot_pair_u16(pw[r][6], pa11_0, d1);
                d1 = mmvq_mx_dot_pair_u16(pw[r][7], pa11_1, d1);
                const int s0 = d0 + A0 + B0[r];
                const int s1 = d1 + A1 + B1[r];
                const int send = odd ? s0 : s1;
                const int recv = __shfl_xor_sync(0xffffffffu, send, 1);
                const int tot = (odd ? s1 : s0) + recv;
                const float f = __int_as_float(0x4B400000 + tot) - 12582912.0f;
                accf[r][c] += dsc[r] * d8 * f;
            }
        }
#pragma unroll
        for (int c = 0; c < C; ++c) yb[c] += 2 * 8 * (int) sizeof(block_q8_1);
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (!rvalid[r]) continue;
        const uint32_t rr = (uint32_t) row0 + r;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            float v = accf[r][c];
            v += __shfl_down_sync(0xffffffffu, v, 16);
            v += __shfl_down_sync(0xffffffffu, v, 8);
            v += __shfl_down_sync(0xffffffffu, v, 4);
            v += __shfl_down_sync(0xffffffffu, v, 2);
            v += __shfl_down_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                const size_t idx = d_off + (size_t) c * stride_col_dst + rr;
                switch (type_dst) {
                    case GGML_TYPE_F32:
                        ((float *) dst)[idx] = v;
                        break;
                    case GGML_TYPE_BF16:
                        ((nv_bfloat16 *) dst)[idx] = ggml_cuda_cast<nv_bfloat16>(v);
                        break;
                    default:
                        __trap();
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx, vy, dst, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        stride_sample_x, stride_sample_y, stride_sample_dst);
    __trap();
#endif
}

template <int C>
static void mul_mat_vec_q_q6k_maxwell_multi_launch_one(
        const void * vx, const void * vy, void * dst, ggml_type type_dst,
        uint32_t nbk, uint32_t nrows_x, uint32_t nrows_dst,
        uint32_t stride_row_x, uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint3 & channel_ratio, const uint3 & sample_ratio,
        uint32_t stride_channel_x, uint32_t stride_channel_y, uint32_t stride_channel_dst,
        uint32_t stride_sample_x, uint32_t stride_sample_y, uint32_t stride_sample_dst,
        int nchannels_dst, int nsamples_dst, cudaStream_t stream) {
    constexpr int R = 2;
    const dim3 grid((nrows_x + R - 1) / R, nchannels_dst, nsamples_dst);
    const dim3 block(32, 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q_q6k_maxwell_multi<C, R>, lp,
        vx, vy, dst, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        stride_sample_x, stride_sample_y, stride_sample_dst);
}

static void mul_mat_vec_q_q6k_maxwell_multi_launch(
        const void * vx, const void * vy, void * dst, ggml_type type_dst,
        uint32_t ncols_x, uint32_t nrows_x, uint32_t nrows_dst,
        uint32_t stride_row_x, uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint3 & channel_ratio, const uint3 & sample_ratio,
        uint32_t stride_channel_x, uint32_t stride_channel_y, uint32_t stride_channel_dst,
        uint32_t stride_sample_x, uint32_t stride_sample_y, uint32_t stride_sample_dst,
        int nchannels_dst, int nsamples_dst, int ncols_dst, cudaStream_t stream) {
    if (ncols_dst <= 0) {
        return;
    }
    const uint32_t nbk = ncols_x / QK_K;
    int col0 = 0;
    while (col0 < ncols_dst) {
        const int rem = ncols_dst - col0;
        const int C = rem > 8 ? 8 : rem;
        const void * yv = (const void *) ((const block_q8_1 *) vy + (size_t) col0 * stride_col_y);
        void * dv = type_dst == GGML_TYPE_F32
            ? (void *) ((float *) dst + (size_t) col0 * stride_col_dst)
            : (void *) ((nv_bfloat16 *) dst + (size_t) col0 * stride_col_dst);
        switch (C) {
            case 1: mul_mat_vec_q_q6k_maxwell_multi_launch_one<1>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 2: mul_mat_vec_q_q6k_maxwell_multi_launch_one<2>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 3: mul_mat_vec_q_q6k_maxwell_multi_launch_one<3>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 4: mul_mat_vec_q_q6k_maxwell_multi_launch_one<4>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 5: mul_mat_vec_q_q6k_maxwell_multi_launch_one<5>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 6: mul_mat_vec_q_q6k_maxwell_multi_launch_one<6>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 7: mul_mat_vec_q_q6k_maxwell_multi_launch_one<7>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 8: mul_mat_vec_q_q6k_maxwell_multi_launch_one<8>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            default: GGML_ABORT("fatal error");
        }
        col0 += C;
    }
}

// Maxwell (sm_5x) multi-column Q4_K kernel: XMAD 16-bit halves, PRMT activation pack, VABSDIFF4 sums, 1 warp x 2 rows.
template <int C, int R>
__launch_bounds__(32, 1)
static __global__ void mul_mat_vec_q_q4k_maxwell_multi(
        const void * __restrict__ vx, const void * __restrict__ vy, void * __restrict__ dst,
        const ggml_type type_dst, const uint32_t nbk, const uint32_t nrows_x, const uint32_t nrows_dst,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint3 sample_ratio,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
    const block_q4_K * w = (const block_q4_K *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const uint32_t sample_y    = sample_dst;
    const uint32_t channel_y   = channel_dst;
    const size_t x_off = (size_t) sample_x * stride_sample_x + (size_t) channel_x * stride_channel_x;
    const size_t y_off = (size_t) sample_y * stride_sample_y + (size_t) channel_y * stride_channel_y;
    const size_t d_off = (size_t) sample_dst * stride_sample_dst + (size_t) channel_dst * stride_channel_dst;

    const int lane = threadIdx.x;
    const int half = lane >> 4;
    const int t    = lane & 15;
    const int row0 = blockIdx.x * R;

    const int j = t >> 2;
    const int jm = j & 1;
    const int bq8_off = 2 * j;
    const int scale_off = 4 + 2 * jm;
    const unsigned hi = (unsigned) -(int) (j >= 2);
    const int qs_off = 16 + 32 * j + 4 * (t & 3);
    const int u_off  = 4 + 4 * (t & 3);

    const char * wb[R];
    int rvalid[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        uint32_t rr = (uint32_t) row0 + r;
        int rv = rr < nrows_x;
        rvalid[r] = rv && rr < nrows_dst;
        if (!rv) rr = nrows_x - 1;
        wb[r] = (const char *) (w + x_off + (size_t) rr * stride_row_x) + half * (int) sizeof(block_q4_K);
    }
    const char * yb[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        yb[c] = (const char *) (y + y_off + (size_t) c * stride_col_y + half * 8 + bq8_off);
    }

    float accf[R][C];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < C; ++c) accf[r][c] = 0.0f;

    for (int kb = half; kb < (int) nbk; kb += 2) {
        unsigned pw[R][8];
        int Bw[R][2];
        float scf[R][2], mf[R][2], df[R], dmn[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const char * p = wb[r];
            const int v0 = mmvq_mx_get_int_b2(p + qs_off);
            const int v1 = mmvq_mx_get_int_b2(p + qs_off + 16);
            int wk[4];
            wk[0] = v0 & 0x0F0F0F0F;
            wk[1] = v1 & 0x0F0F0F0F;
            wk[2] = (v0 >> 4) & 0x0F0F0F0F;
            wk[3] = (v1 >> 4) & 0x0F0F0F0F;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                pw[r][2*k+0] = __byte_perm((unsigned) wk[k], 0u, 0x4140);
                pw[r][2*k+1] = __byte_perm((unsigned) wk[k], 0u, 0x4342);
            }
            unsigned sw0 = mmvq_mx_sum_bytes4((unsigned) wk[0], 0u);
            sw0 = mmvq_mx_sum_bytes4((unsigned) wk[1], sw0);
            unsigned sw1 = mmvq_mx_sum_bytes4((unsigned) wk[2], 0u);
            sw1 = mmvq_mx_sum_bytes4((unsigned) wk[3], sw1);
            Bw[r][0] = -(int) (sw0 << 7);
            Bw[r][1] = -(int) (sw1 << 7);
            const uint32_t s0 = *(const uint16_t *) (p + scale_off);
            const uint32_t s2 = *(const uint16_t *) (p + scale_off + 4);
            const uint32_t s4 = *(const uint16_t *) (p + scale_off + 8);
            const uint32_t aux0 = ((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi);
            const uint32_t aux1 = ((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi);
            scf[r][0] = (float) (int) (aux0 & 0xFF);
            scf[r][1] = (float) (int) ((aux0 >> 8) & 0xFF);
            mf[r][0]  = (float) (int) (aux1 & 0xFF);
            mf[r][1]  = (float) (int) ((aux1 >> 8) & 0xFF);
            const float2 dm = __half22float2(*(const __half2 *) p);
            df[r]  = dm.x;
            dmn[r] = dm.y;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) wb[r] += 2 * (int) sizeof(block_q4_K);

#pragma unroll
        for (int c = 0; c < C; ++c) {
            const char * q0 = yb[c];
            const char * q1 = q0 + (int) sizeof(block_q8_1);
            const unsigned u00 = (unsigned) mmvq_mx_get_int_b2(q0 + u_off) ^ 0x80808080u;
            const unsigned u01 = (unsigned) mmvq_mx_get_int_b2(q0 + u_off + 16) ^ 0x80808080u;
            const unsigned u10 = (unsigned) mmvq_mx_get_int_b2(q1 + u_off) ^ 0x80808080u;
            const unsigned u11 = (unsigned) mmvq_mx_get_int_b2(q1 + u_off + 16) ^ 0x80808080u;
            const float d80 = __low2float(*(const __half2 *) q0);
            const float d81 = __low2float(*(const __half2 *) q1);
            unsigned Sa0 = mmvq_mx_sum_bytes4(u00, 0u);
            Sa0 = mmvq_mx_sum_bytes4(u01, Sa0);
            unsigned Sa1 = mmvq_mx_sum_bytes4(u10, 0u);
            Sa1 = mmvq_mx_sum_bytes4(u11, Sa1);
            const int usum0 = (int) Sa0 - 1024;
            const int usum1 = (int) Sa1 - 1024;
            const float uf0 = __int_as_float(0x4B400000 + usum0) - 12582912.0f;
            const float uf1 = __int_as_float(0x4B400000 + usum1) - 12582912.0f;
            const unsigned pa00_0 = __byte_perm(u00, 0u, 0x4140);
            const unsigned pa00_1 = __byte_perm(u00, 0u, 0x4342);
            const unsigned pa01_0 = __byte_perm(u01, 0u, 0x4140);
            const unsigned pa01_1 = __byte_perm(u01, 0u, 0x4342);
            const unsigned pa10_0 = __byte_perm(u10, 0u, 0x4140);
            const unsigned pa10_1 = __byte_perm(u10, 0u, 0x4342);
            const unsigned pa11_0 = __byte_perm(u11, 0u, 0x4140);
            const unsigned pa11_1 = __byte_perm(u11, 0u, 0x4342);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int d0 = 0;
                d0 = mmvq_mx_dot_pair_u16(pw[r][0], pa00_0, d0);
                d0 = mmvq_mx_dot_pair_u16(pw[r][1], pa00_1, d0);
                d0 = mmvq_mx_dot_pair_u16(pw[r][2], pa01_0, d0);
                d0 = mmvq_mx_dot_pair_u16(pw[r][3], pa01_1, d0);
                int d1 = 0;
                d1 = mmvq_mx_dot_pair_u16(pw[r][4], pa10_0, d1);
                d1 = mmvq_mx_dot_pair_u16(pw[r][5], pa10_1, d1);
                d1 = mmvq_mx_dot_pair_u16(pw[r][6], pa11_0, d1);
                d1 = mmvq_mx_dot_pair_u16(pw[r][7], pa11_1, d1);
                const int s0i = d0 + Bw[r][0];
                const int s1i = d1 + Bw[r][1];
                const float f0 = __int_as_float(0x4B400000 + s0i) - 12582912.0f;
                const float f1 = __int_as_float(0x4B400000 + s1i) - 12582912.0f;
                const float sd = d80 * scf[r][0] * f0 + d81 * scf[r][1] * f1;
                const float sm = d80 * mf[r][0] * uf0 + d81 * mf[r][1] * uf1;
                accf[r][c] += df[r] * sd - dmn[r] * sm;
            }
        }
#pragma unroll
        for (int c = 0; c < C; ++c) yb[c] += 2 * 8 * (int) sizeof(block_q8_1);
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (!rvalid[r]) continue;
        const uint32_t rr = (uint32_t) row0 + r;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            float v = accf[r][c];
            v += __shfl_down_sync(0xffffffffu, v, 16);
            v += __shfl_down_sync(0xffffffffu, v, 8);
            v += __shfl_down_sync(0xffffffffu, v, 4);
            v += __shfl_down_sync(0xffffffffu, v, 2);
            v += __shfl_down_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                const size_t idx = d_off + (size_t) c * stride_col_dst + rr;
                switch (type_dst) {
                    case GGML_TYPE_F32:
                        ((float *) dst)[idx] = v;
                        break;
                    case GGML_TYPE_BF16:
                        ((nv_bfloat16 *) dst)[idx] = ggml_cuda_cast<nv_bfloat16>(v);
                        break;
                    default:
                        __trap();
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx, vy, dst, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        stride_sample_x, stride_sample_y, stride_sample_dst);
    __trap();
#endif
}

template <int C>
static void mul_mat_vec_q_q4k_maxwell_multi_launch_one(
        const void * vx, const void * vy, void * dst, ggml_type type_dst,
        uint32_t nbk, uint32_t nrows_x, uint32_t nrows_dst,
        uint32_t stride_row_x, uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint3 & channel_ratio, const uint3 & sample_ratio,
        uint32_t stride_channel_x, uint32_t stride_channel_y, uint32_t stride_channel_dst,
        uint32_t stride_sample_x, uint32_t stride_sample_y, uint32_t stride_sample_dst,
        int nchannels_dst, int nsamples_dst, cudaStream_t stream) {
    constexpr int R = 2;
    const dim3 grid((nrows_x + R - 1) / R, nchannels_dst, nsamples_dst);
    const dim3 block(32, 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q_q4k_maxwell_multi<C, R>, lp,
        vx, vy, dst, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        stride_sample_x, stride_sample_y, stride_sample_dst);
}

static void mul_mat_vec_q_q4k_maxwell_multi_launch(
        const void * vx, const void * vy, void * dst, ggml_type type_dst,
        uint32_t ncols_x, uint32_t nrows_x, uint32_t nrows_dst,
        uint32_t stride_row_x, uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint3 & channel_ratio, const uint3 & sample_ratio,
        uint32_t stride_channel_x, uint32_t stride_channel_y, uint32_t stride_channel_dst,
        uint32_t stride_sample_x, uint32_t stride_sample_y, uint32_t stride_sample_dst,
        int nchannels_dst, int nsamples_dst, int ncols_dst, cudaStream_t stream) {
    if (ncols_dst <= 0) {
        return;
    }
    const uint32_t nbk = ncols_x / QK_K;
    int col0 = 0;
    while (col0 < ncols_dst) {
        const int rem = ncols_dst - col0;
        const int C = rem > 8 ? 8 : rem;
        const void * yv = (const void *) ((const block_q8_1 *) vy + (size_t) col0 * stride_col_y);
        void * dv = type_dst == GGML_TYPE_F32
            ? (void *) ((float *) dst + (size_t) col0 * stride_col_dst)
            : (void *) ((nv_bfloat16 *) dst + (size_t) col0 * stride_col_dst);
        switch (C) {
            case 1: mul_mat_vec_q_q4k_maxwell_multi_launch_one<1>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 2: mul_mat_vec_q_q4k_maxwell_multi_launch_one<2>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 3: mul_mat_vec_q_q4k_maxwell_multi_launch_one<3>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 4: mul_mat_vec_q_q4k_maxwell_multi_launch_one<4>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 5: mul_mat_vec_q_q4k_maxwell_multi_launch_one<5>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 6: mul_mat_vec_q_q4k_maxwell_multi_launch_one<6>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 7: mul_mat_vec_q_q4k_maxwell_multi_launch_one<7>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 8: mul_mat_vec_q_q4k_maxwell_multi_launch_one<8>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            default: GGML_ABORT("fatal error");
        }
        col0 += C;
    }
}

// Maxwell (sm_5x) multi-column Q5_K kernel: same 4-bit path as Q4_K with the qh high bit merged into the 5-bit weight.
template <int C, int R>
__launch_bounds__(32, 1)
static __global__ void mul_mat_vec_q_q5k_maxwell_multi(
        const void * __restrict__ vx, const void * __restrict__ vy, void * __restrict__ dst,
        const ggml_type type_dst, const uint32_t nbk, const uint32_t nrows_x, const uint32_t nrows_dst,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint3 sample_ratio,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
    const block_q5_K * w = (const block_q5_K *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const uint32_t sample_y    = sample_dst;
    const uint32_t channel_y   = channel_dst;
    const size_t x_off = (size_t) sample_x * stride_sample_x + (size_t) channel_x * stride_channel_x;
    const size_t y_off = (size_t) sample_y * stride_sample_y + (size_t) channel_y * stride_channel_y;
    const size_t d_off = (size_t) sample_dst * stride_sample_dst + (size_t) channel_dst * stride_channel_dst;

    const int lane = threadIdx.x;
    const int half = lane >> 4;
    const int t    = lane & 15;
    const int row0 = blockIdx.x * R;

    const int j = t >> 2;
    const int jm = j & 1;
    const int bq8_off = 2 * j;
    const int scale_off = 4 + 2 * jm;
    const unsigned hi = (unsigned) -(int) (j >= 2);
    const int qs_off = 48 + 32 * j + 4 * (t & 3);
    const int qh_off = 16 + 4 * (t & 3);
    const int u_off  = 4 + 4 * (t & 3);

    const char * wb[R];
    int rvalid[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        uint32_t rr = (uint32_t) row0 + r;
        int rv = rr < nrows_x;
        rvalid[r] = rv && rr < nrows_dst;
        if (!rv) rr = nrows_x - 1;
        wb[r] = (const char *) (w + x_off + (size_t) rr * stride_row_x) + half * (int) sizeof(block_q5_K);
    }
    const char * yb[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        yb[c] = (const char *) (y + y_off + (size_t) c * stride_col_y + half * 8 + bq8_off);
    }

    float accf[R][C];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < C; ++c) accf[r][c] = 0.0f;

    for (int kb = half; kb < (int) nbk; kb += 2) {
        unsigned pw[R][8];
        int Bw[R][2];
        float scf[R][2], mf[R][2], df[R], dmn[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const char * p = wb[r];
            const int v0 = mmvq_mx_get_int_b2(p + qs_off);
            const int v1 = mmvq_mx_get_int_b2(p + qs_off + 16);
            const unsigned h0 = (unsigned) mmvq_mx_get_int_b2(p + qh_off) >> bq8_off;
            const unsigned h1 = (unsigned) mmvq_mx_get_int_b2(p + qh_off + 16) >> bq8_off;
            int wk[4];
            wk[0] = (v0 & 0x0F0F0F0F) | (int) ((h0 << 4) & 0x10101010u);
            wk[1] = (v1 & 0x0F0F0F0F) | (int) ((h1 << 4) & 0x10101010u);
            wk[2] = ((v0 >> 4) & 0x0F0F0F0F) | (int) ((h0 << 3) & 0x10101010u);
            wk[3] = ((v1 >> 4) & 0x0F0F0F0F) | (int) ((h1 << 3) & 0x10101010u);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                pw[r][2*k+0] = __byte_perm((unsigned) wk[k], 0u, 0x4140);
                pw[r][2*k+1] = __byte_perm((unsigned) wk[k], 0u, 0x4342);
            }
            unsigned sw0 = mmvq_mx_sum_bytes4((unsigned) wk[0], 0u);
            sw0 = mmvq_mx_sum_bytes4((unsigned) wk[1], sw0);
            unsigned sw1 = mmvq_mx_sum_bytes4((unsigned) wk[2], 0u);
            sw1 = mmvq_mx_sum_bytes4((unsigned) wk[3], sw1);
            Bw[r][0] = -(int) (sw0 << 7);
            Bw[r][1] = -(int) (sw1 << 7);
            const uint32_t s0 = *(const uint16_t *) (p + scale_off);
            const uint32_t s2 = *(const uint16_t *) (p + scale_off + 4);
            const uint32_t s4 = *(const uint16_t *) (p + scale_off + 8);
            const uint32_t aux0 = ((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi);
            const uint32_t aux1 = ((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi);
            scf[r][0] = (float) (int) (aux0 & 0xFF);
            scf[r][1] = (float) (int) ((aux0 >> 8) & 0xFF);
            mf[r][0]  = (float) (int) (aux1 & 0xFF);
            mf[r][1]  = (float) (int) ((aux1 >> 8) & 0xFF);
            const float2 dm = __half22float2(*(const __half2 *) p);
            df[r]  = dm.x;
            dmn[r] = dm.y;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) wb[r] += 2 * (int) sizeof(block_q5_K);

#pragma unroll
        for (int c = 0; c < C; ++c) {
            const char * q0 = yb[c];
            const char * q1 = q0 + (int) sizeof(block_q8_1);
            const unsigned u00 = (unsigned) mmvq_mx_get_int_b2(q0 + u_off) ^ 0x80808080u;
            const unsigned u01 = (unsigned) mmvq_mx_get_int_b2(q0 + u_off + 16) ^ 0x80808080u;
            const unsigned u10 = (unsigned) mmvq_mx_get_int_b2(q1 + u_off) ^ 0x80808080u;
            const unsigned u11 = (unsigned) mmvq_mx_get_int_b2(q1 + u_off + 16) ^ 0x80808080u;
            const float d80 = __low2float(*(const __half2 *) q0);
            const float d81 = __low2float(*(const __half2 *) q1);
            unsigned Sa0 = mmvq_mx_sum_bytes4(u00, 0u);
            Sa0 = mmvq_mx_sum_bytes4(u01, Sa0);
            unsigned Sa1 = mmvq_mx_sum_bytes4(u10, 0u);
            Sa1 = mmvq_mx_sum_bytes4(u11, Sa1);
            const int usum0 = (int) Sa0 - 1024;
            const int usum1 = (int) Sa1 - 1024;
            const float uf0 = __int_as_float(0x4B400000 + usum0) - 12582912.0f;
            const float uf1 = __int_as_float(0x4B400000 + usum1) - 12582912.0f;
            const unsigned pa00_0 = __byte_perm(u00, 0u, 0x4140);
            const unsigned pa00_1 = __byte_perm(u00, 0u, 0x4342);
            const unsigned pa01_0 = __byte_perm(u01, 0u, 0x4140);
            const unsigned pa01_1 = __byte_perm(u01, 0u, 0x4342);
            const unsigned pa10_0 = __byte_perm(u10, 0u, 0x4140);
            const unsigned pa10_1 = __byte_perm(u10, 0u, 0x4342);
            const unsigned pa11_0 = __byte_perm(u11, 0u, 0x4140);
            const unsigned pa11_1 = __byte_perm(u11, 0u, 0x4342);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int d0 = 0;
                d0 = mmvq_mx_dot_pair_u16(pw[r][0], pa00_0, d0);
                d0 = mmvq_mx_dot_pair_u16(pw[r][1], pa00_1, d0);
                d0 = mmvq_mx_dot_pair_u16(pw[r][2], pa01_0, d0);
                d0 = mmvq_mx_dot_pair_u16(pw[r][3], pa01_1, d0);
                int d1 = 0;
                d1 = mmvq_mx_dot_pair_u16(pw[r][4], pa10_0, d1);
                d1 = mmvq_mx_dot_pair_u16(pw[r][5], pa10_1, d1);
                d1 = mmvq_mx_dot_pair_u16(pw[r][6], pa11_0, d1);
                d1 = mmvq_mx_dot_pair_u16(pw[r][7], pa11_1, d1);
                const int s0i = d0 + Bw[r][0];
                const int s1i = d1 + Bw[r][1];
                const float f0 = __int_as_float(0x4B400000 + s0i) - 12582912.0f;
                const float f1 = __int_as_float(0x4B400000 + s1i) - 12582912.0f;
                const float sd = d80 * (f0 * scf[r][0]) + d81 * (f1 * scf[r][1]);
                const float sm = d80 * (uf0 * mf[r][0]) + d81 * (uf1 * mf[r][1]);
                accf[r][c] += df[r] * sd - dmn[r] * sm;
            }
        }
#pragma unroll
        for (int c = 0; c < C; ++c) yb[c] += 2 * 8 * (int) sizeof(block_q8_1);
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (!rvalid[r]) continue;
        const uint32_t rr = (uint32_t) row0 + r;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            float v = accf[r][c];
            v += __shfl_down_sync(0xffffffffu, v, 16);
            v += __shfl_down_sync(0xffffffffu, v, 8);
            v += __shfl_down_sync(0xffffffffu, v, 4);
            v += __shfl_down_sync(0xffffffffu, v, 2);
            v += __shfl_down_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                const size_t idx = d_off + (size_t) c * stride_col_dst + rr;
                switch (type_dst) {
                    case GGML_TYPE_F32:
                        ((float *) dst)[idx] = v;
                        break;
                    case GGML_TYPE_BF16:
                        ((nv_bfloat16 *) dst)[idx] = ggml_cuda_cast<nv_bfloat16>(v);
                        break;
                    default:
                        __trap();
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx, vy, dst, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        stride_sample_x, stride_sample_y, stride_sample_dst);
    __trap();
#endif
}

template <int C>
static void mul_mat_vec_q_q5k_maxwell_multi_launch_one(
        const void * vx, const void * vy, void * dst, ggml_type type_dst,
        uint32_t nbk, uint32_t nrows_x, uint32_t nrows_dst,
        uint32_t stride_row_x, uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint3 & channel_ratio, const uint3 & sample_ratio,
        uint32_t stride_channel_x, uint32_t stride_channel_y, uint32_t stride_channel_dst,
        uint32_t stride_sample_x, uint32_t stride_sample_y, uint32_t stride_sample_dst,
        int nchannels_dst, int nsamples_dst, cudaStream_t stream) {
    constexpr int R = 2;
    const dim3 grid((nrows_x + R - 1) / R, nchannels_dst, nsamples_dst);
    const dim3 block(32, 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q_q5k_maxwell_multi<C, R>, lp,
        vx, vy, dst, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        stride_sample_x, stride_sample_y, stride_sample_dst);
}

static void mul_mat_vec_q_q5k_maxwell_multi_launch(
        const void * vx, const void * vy, void * dst, ggml_type type_dst,
        uint32_t ncols_x, uint32_t nrows_x, uint32_t nrows_dst,
        uint32_t stride_row_x, uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint3 & channel_ratio, const uint3 & sample_ratio,
        uint32_t stride_channel_x, uint32_t stride_channel_y, uint32_t stride_channel_dst,
        uint32_t stride_sample_x, uint32_t stride_sample_y, uint32_t stride_sample_dst,
        int nchannels_dst, int nsamples_dst, int ncols_dst, cudaStream_t stream) {
    if (ncols_dst <= 0) {
        return;
    }
    const uint32_t nbk = ncols_x / QK_K;
    int col0 = 0;
    while (col0 < ncols_dst) {
        const int rem = ncols_dst - col0;
        const int C = rem > 8 ? 8 : rem;
        const void * yv = (const void *) ((const block_q8_1 *) vy + (size_t) col0 * stride_col_y);
        void * dv = type_dst == GGML_TYPE_F32
            ? (void *) ((float *) dst + (size_t) col0 * stride_col_dst)
            : (void *) ((nv_bfloat16 *) dst + (size_t) col0 * stride_col_dst);
        switch (C) {
            case 1: mul_mat_vec_q_q5k_maxwell_multi_launch_one<1>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 2: mul_mat_vec_q_q5k_maxwell_multi_launch_one<2>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 3: mul_mat_vec_q_q5k_maxwell_multi_launch_one<3>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 4: mul_mat_vec_q_q5k_maxwell_multi_launch_one<4>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 5: mul_mat_vec_q_q5k_maxwell_multi_launch_one<5>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 6: mul_mat_vec_q_q5k_maxwell_multi_launch_one<6>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 7: mul_mat_vec_q_q5k_maxwell_multi_launch_one<7>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 8: mul_mat_vec_q_q5k_maxwell_multi_launch_one<8>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            default: GGML_ABORT("fatal error");
        }
        col0 += C;
    }
}

// Maxwell (sm_5x) multi-column Q8_0 kernel: direct loads, 4 lanes per Q8_0 block, signed bytes
// sign-extended with PRMT, XMAD 16-bit pairs, 1 warp x 2 rows.
template <int C, int R>
__launch_bounds__(32, 1)
static __global__ void mul_mat_vec_q_q80_maxwell_multi(
        const void * __restrict__ vx, const void * __restrict__ vy, void * __restrict__ dst,
        const ggml_type type_dst, const uint32_t nbk, const uint32_t nrows_x, const uint32_t nrows_dst,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint3 sample_ratio,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
    const block_q8_0 * w = (const block_q8_0 *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const size_t x_off = (size_t) sample_x * stride_sample_x + (size_t) channel_x * stride_channel_x;
    const size_t y_off = (size_t) sample_dst * stride_sample_y + (size_t) channel_dst * stride_channel_y;
    const size_t d_off = (size_t) sample_dst * stride_sample_dst + (size_t) channel_dst * stride_channel_dst;

    const int lane = threadIdx.x;
    const int sub  = lane >> 2;
    const int t    = lane & 3;
    const int qo   = 2 + 8 * t;
    const int row0 = blockIdx.x * R;
    const int sub_ok = sub < (int) nbk ? sub : 0;

    const char * wrow[R];
    int rvalid[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        uint32_t rr = (uint32_t) row0 + r;
        int rv = rr < nrows_x;
        rvalid[r] = rv && rr < nrows_dst;
        if (!rv) rr = nrows_x - 1;
        wrow[r] = (const char *) (w + x_off + (size_t) rr * stride_row_x + (size_t) sub_ok);
    }
    const char * yb[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        yb[c] = (const char *) (y + y_off + (size_t) c * stride_col_y + sub_ok);
    }

    float accf[R][C];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < C; ++c) accf[r][c] = 0.0f;

    for (int kb = sub; kb < (int) nbk; kb += 8) {
        unsigned pw0[R], pw1[R], pw2[R], pw3[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const char * p = wrow[r] + qo;
            const uint16_t w0 = __ldg((const uint16_t *) (p + 0));
            const uint16_t w1 = __ldg((const uint16_t *) (p + 2));
            const uint16_t w2 = __ldg((const uint16_t *) (p + 4));
            const uint16_t w3 = __ldg((const uint16_t *) (p + 6));
            pw0[r] = mmvq_mx_sx2(w0, 0x9180u);
            pw1[r] = mmvq_mx_sx2(w1, 0x9180u);
            pw2[r] = mmvq_mx_sx2(w2, 0x9180u);
            pw3[r] = mmvq_mx_sx2(w3, 0x9180u);
            dw[r] = ggml_cuda_maxwell_half_bits_to_float(__ldg((const uint16_t *) wrow[r]));
        }
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const char * p = yb[c];
            const float da = ggml_cuda_maxwell_half_bits_to_float(__ldg((const uint16_t *) p));
            const uint32_t u0 = __ldg((const uint32_t *) (p + 4 + 8 * t));
            const uint32_t u1 = __ldg((const uint32_t *) (p + 8 + 8 * t));
            const unsigned pa0 = mmvq_mx_sx2(u0, 0x9180u);
            const unsigned pa1 = mmvq_mx_sx2(u0, 0xB3A2u);
            const unsigned pa2 = mmvq_mx_sx2(u1, 0x9180u);
            const unsigned pa3 = mmvq_mx_sx2(u1, 0xB3A2u);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int sumi = 0;
                sumi = mmvq_mx_dot_pair_s16(pw0[r], pa0, sumi);
                sumi = mmvq_mx_dot_pair_s16(pw1[r], pa1, sumi);
                sumi = mmvq_mx_dot_pair_s16(pw2[r], pa2, sumi);
                sumi = mmvq_mx_dot_pair_s16(pw3[r], pa3, sumi);
                const float f = __int_as_float(0x4B400000 + sumi) - 12582912.0f;
                accf[r][c] += dw[r] * da * f;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) wrow[r] += 8 * (int) sizeof(block_q8_0);
#pragma unroll
        for (int c = 0; c < C; ++c) yb[c] += 8 * (int) sizeof(block_q8_1);
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (!rvalid[r]) continue;
        const uint32_t rr = (uint32_t) row0 + r;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            float v = accf[r][c];
            v += __shfl_down_sync(0xffffffffu, v, 16);
            v += __shfl_down_sync(0xffffffffu, v, 8);
            v += __shfl_down_sync(0xffffffffu, v, 4);
            v += __shfl_down_sync(0xffffffffu, v, 2);
            v += __shfl_down_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                const size_t idx = d_off + (size_t) c * stride_col_dst + rr;
                switch (type_dst) {
                    case GGML_TYPE_F32:
                        ((float *) dst)[idx] = v;
                        break;
                    case GGML_TYPE_BF16:
                        ((nv_bfloat16 *) dst)[idx] = ggml_cuda_cast<nv_bfloat16>(v);
                        break;
                    default:
                        __trap();
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx, vy, dst, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        stride_sample_x, stride_sample_y, stride_sample_dst);
    __trap();
#endif
}

template <int C>
static void mul_mat_vec_q_q80_maxwell_multi_launch_one(
        const void * vx, const void * vy, void * dst, ggml_type type_dst,
        uint32_t nbk, uint32_t nrows_x, uint32_t nrows_dst,
        uint32_t stride_row_x, uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint3 & channel_ratio, const uint3 & sample_ratio,
        uint32_t stride_channel_x, uint32_t stride_channel_y, uint32_t stride_channel_dst,
        uint32_t stride_sample_x, uint32_t stride_sample_y, uint32_t stride_sample_dst,
        int nchannels_dst, int nsamples_dst, cudaStream_t stream) {
    constexpr int R = 2;
    const dim3 grid((nrows_x + R - 1) / R, nchannels_dst, nsamples_dst);
    const dim3 block(32, 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q_q80_maxwell_multi<C, R>, lp,
        vx, vy, dst, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        stride_sample_x, stride_sample_y, stride_sample_dst);
}

static void mul_mat_vec_q_q80_maxwell_multi_launch(
        const void * vx, const void * vy, void * dst, ggml_type type_dst,
        uint32_t ncols_x, uint32_t nrows_x, uint32_t nrows_dst,
        uint32_t stride_row_x, uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint3 & channel_ratio, const uint3 & sample_ratio,
        uint32_t stride_channel_x, uint32_t stride_channel_y, uint32_t stride_channel_dst,
        uint32_t stride_sample_x, uint32_t stride_sample_y, uint32_t stride_sample_dst,
        int nchannels_dst, int nsamples_dst, int ncols_dst, cudaStream_t stream) {
    if (ncols_dst <= 0) {
        return;
    }
    const uint32_t nbk = ncols_x / QK8_0;
    int col0 = 0;
    while (col0 < ncols_dst) {
        const int rem = ncols_dst - col0;
        const int C = rem > 8 ? 8 : rem;
        const void * yv = (const void *) ((const block_q8_1 *) vy + (size_t) col0 * stride_col_y);
        void * dv = type_dst == GGML_TYPE_F32
            ? (void *) ((float *) dst + (size_t) col0 * stride_col_dst)
            : (void *) ((nv_bfloat16 *) dst + (size_t) col0 * stride_col_dst);
        switch (C) {
            case 1: mul_mat_vec_q_q80_maxwell_multi_launch_one<1>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 2: mul_mat_vec_q_q80_maxwell_multi_launch_one<2>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 3: mul_mat_vec_q_q80_maxwell_multi_launch_one<3>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 4: mul_mat_vec_q_q80_maxwell_multi_launch_one<4>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 5: mul_mat_vec_q_q80_maxwell_multi_launch_one<5>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 6: mul_mat_vec_q_q80_maxwell_multi_launch_one<6>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 7: mul_mat_vec_q_q80_maxwell_multi_launch_one<7>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            case 8: mul_mat_vec_q_q80_maxwell_multi_launch_one<8>(vx, yv, dv, type_dst, nbk, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, sample_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_dst, nsamples_dst, stream); break;
            default: GGML_ABORT("fatal error");
        }
        col0 += C;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA3_5, // RDNA3.5 and RDNA4_M: default parameters
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN,
    MMVQ_PARAMETERS_MAXWELL  // sm_5x (no __dp4a), tuned on a Quadro M4000, 2026-11-01
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA3_5;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
    return MMVQ_PARAMETERS_MAXWELL;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA3_5;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_PASCAL) {
        return MMVQ_PARAMETERS_MAXWELL;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// sm_52: the IQ3_S MoE kernel takes up to MMVQ_MAX_BATCH_SIZE tokens, one warp per token.
static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_sm52(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ3_S:   return MMVQ_MAX_BATCH_SIZE;
        default:                return get_mmvq_mmid_max_batch_pascal_older(type);
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        if (cc == 520) {
            return get_mmvq_mmid_max_batch_sm52(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        switch (type) { // tuned on Radeon RX 6600M (gfx1032)
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_PASCAL) {
        // Maxwell multi-column Q6_K kernel shares one weight block across up to 8 columns; two chunks up to 16 columns.
        // Above 16 columns cuBLAS is faster (32 columns measured 117.6 vs 157.2 t/s).
        // With cached FP32 weights cuBLAS wins earlier: 8 columns 120 vs 81 t/s, 16 columns 120 vs 143 t/s.
        if (type == GGML_TYPE_Q6_K) {
            static const int n_max = getenv("GGML_CUDA_Q6K_MMVQ_MAX") ? atoi(getenv("GGML_CUDA_Q6K_MMVQ_MAX")) : 12;
            return ne11 <= n_max;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ == 520
    return get_mmvq_mmid_max_batch_sm52(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

#ifndef GGML_CUDA_MMVQ_MAXWELL_NWARPS
#define GGML_CUDA_MMVQ_MAXWELL_NWARPS 1   // warps per block, single token (generic = 4)
#endif
#ifndef GGML_CUDA_MMVQ_MAXWELL_RPB
#define GGML_CUDA_MMVQ_MAXWELL_RPB 4      // rows per block, single token (generic = 1)
#endif

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_MAXWELL) {
        // NVFP4 measured 2.6% slower with the Maxwell layout (580 -> 595 us), so it keeps the generic one.
        return ncols_dst == 1 && type != GGML_TYPE_NVFP4 ? GGML_CUDA_MMVQ_MAXWELL_NWARPS : calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC, small_k, halve_iters);
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_TQ1_0:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_MAXWELL) {
        return ncols_dst == 1 && !small_k && type != GGML_TYPE_NVFP4 ? GGML_CUDA_MMVQ_MAXWELL_RPB : calc_rows_per_block(type, ncols_dst, MMVQ_PARAMETERS_GENERIC, small_k, nwarps);
    }
    if (table_id == MMVQ_PARAMETERS_RDNA2) {
        switch (ncols_dst) { // tuned on Radeon RX 6600M (gfx1032)
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                if (table_id == MMVQ_PARAMETERS_TURING && (type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0)) {
                    return 4;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

// The type of dst is a runtime value: as a template parameter it would double the number of compiled kernels.
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst = dst_ptr; // of type type_dst

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    sample_dst = blockIdx.z;
    if (ncols_dst == 1 && ids) {
        const int32_t id = shared_expert ? 0 : ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
                const int64_t i_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x;
                switch (type_dst) {
                    case GGML_TYPE_F32:
                        ((float *) dst)[i_dst] = 0.0f;
                        break;
                    case GGML_TYPE_BF16:
                        ((nv_bfloat16 *) dst)[i_dst] = ggml_cuda_cast<nv_bfloat16>(0.0f);
                        break;
                    default:
                        __trap(); // the host code allows F32 and BF16 results only
                }
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
            if (use_bias) {
                // an F32 bias, or a BF16 one of a BF16 result
                if (fusion.x_bias_type == GGML_TYPE_BF16) {
                    const nv_bfloat16 * x_bias_bf16 = (const nv_bfloat16 *) fusion.x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = ggml_cuda_cast<float>(x_bias_bf16[j * stride_col_dst + threadIdx.x]);
                    }
                } else {
                    x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                    }
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion && !small_k) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    // With several rows per block (small_k), it is faster to read the gate weights in a separate loop
    if constexpr (has_fusion && small_k) {
        if (use_gate) {
            for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk/QK8_1);
                const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    const int64_t offset_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result, dst_row0 is of the type of dst
    const auto write_back = [&](auto * dst_row0) {
        typedef std::remove_pointer_t<decltype(dst_row0)> dst_t;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                        }
                    }
                }

                tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                    }
                }

                if (threadIdx.x == uint32_t(i) && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_dst)) {
                    float result = tmp[j][i];
                    if constexpr (has_fusion) {
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            result *= x_scales;
                        }
                        result += x_biases[j];
                        if (use_gate) {
                            float gate_value = tmp_gate[j][i];
                            if constexpr (type == GGML_TYPE_NVFP4) {
                                gate_value *= gate_scales;
                            }
                            gate_value += gate_biases[j];
                            switch (active_glu) {
                                case GGML_GLU_OP_SWIGLU:
                                    result *= ggml_cuda_op_silu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_GEGLU:
                                    result *= ggml_cuda_op_gelu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_SWIGLU_OAI:
                                    result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                    break;
                                case GGML_GLU_OP_SWIGLU_CLAMP:
                                    result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                    break;
                                default:
                                    result = result * gate_value;
                                    break;
                            }
                        }
                    }
                    dst_row0[j*stride_col_dst + i] = ggml_cuda_cast<dst_t>(result);
                }
            }
        }
    };
    switch (type_dst) {
        case GGML_TYPE_F32:
            write_back((float *) dst + offset_dst);
            break;
        case GGML_TYPE_BF16:
            write_back((nv_bfloat16 *) dst + offset_dst);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// One-token Q6_K kernel for Maxwell (sm_5x). Two 256-weight blocks go through shared memory with
// coalesced 32-bit global loads, then VMAD byte selects and a vabsdiff4 activation sum per group.
// Same per-lane block assignment as the generic kernel, so float accumulation order is identical.
template <int rows_per_block>
__launch_bounds__(32, 1)
static __global__ void mul_mat_vec_q_q6k_maxwell(
        const void * vx_ptr, const void * vy_ptr, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const uint3 sample_ratio, const uint32_t stride_sample_x,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
    const int lane = threadIdx.x;
    const int t = lane & 15;
    const int half = lane >> 4;
    const int row0 = rows_per_block * blockIdx.x;
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t sample_dst = blockIdx.z;
    const uint32_t channel_x = fastdiv(channel_dst, channel_ratio);
    const uint32_t sample_x = fastdiv(sample_dst, sample_ratio);
    const int blocks_per_row_x = (int) (ncols_x / QK_K);
    const int kbx_offset = (int) (sample_x * stride_sample_x + channel_x * stride_channel_x + (uint32_t) row0 * stride_row_x);
    const int iqs = 2 * t;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int o_qh = 128 + 4 * (8 * (iqs / 16) + iqs % 8);
    const int o_u = 4 + 4 * (iqs % 8);
    __shared__ uint32_t smem[rows_per_block][106];
    const char * prow[rows_per_block];
#pragma unroll
    for (int r = 0; r < rows_per_block; ++r) {
        prow[r] = (const char *) vx_ptr + (size_t) (kbx_offset + r * (int) stride_row_x) * sizeof(block_q6_K);
    }
    const block_q8_1 * y = ((const block_q8_1 *) vy_ptr) + sample_dst * stride_sample_y + channel_dst * stride_channel_y;
    const char * yq = (const char *) (y + half * 8 + bq8_offset);
    float tmp[rows_per_block] = { 0.0f };
    for (int kbx = 0; kbx < blocks_per_row_x; kbx += 2) {
        int uu[2][2];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const block_q8_1 * yb = (const block_q8_1 *) (yq + i * 72);
            d8[i] = ggml_cuda_maxwell_half_bits_to_float((uint16_t) (__ldg((const uint32_t *) yb) & 0xFFFF));
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uu[i][j] = __ldg((const int *) ((const char *) yb + o_u + 4 * j));
            }
        }
        int usum[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            usum[i] = ggml_cuda_maxwell_sum_signed_bytes8(uu[i][0], uu[i][1]);
        }
#pragma unroll
        for (int r = 0; r < rows_per_block; ++r) {
            const uint32_t * src = (const uint32_t *) prow[r];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int w = lane + 32 * k;
                if (w < 105) {
                    // Block 1 starts at byte 210 (2 mod 4); one word shift puts it on odd shared banks.
                    const int wi = w + (w > 51 ? 1 : 0);
                    smem[r][wi] = __ldg(src + w);
                }
            }
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < rows_per_block; ++r) {
            const char * base = (const char *) smem[r] + (half ? 214 : 0);
            int vl[2], vh[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint16_t * ql16 = (const uint16_t *) (base + 8 * t + 4 * j);
                vl[j] = int(ql16[0]) | (int(ql16[1]) << 16);
                const uint16_t * qh16 = (const uint16_t *) (base + o_qh + 4 * j);
                vh[j] = (int(qh16[0]) | (int(qh16[1]) << 16)) >> vh_shift;
            }
            const int8_t * sc = (const int8_t *) (base + 192 + scale_offset);
            float sumf = 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                int sumi = 0;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int vil = (vl[j] >> (4 * i)) & 0x0F0F0F0F;
                    const int vih = ((vh[j] >> (4 * i)) << 4) & 0x30303030;
                    sumi += ggml_cuda_maxwell_vmad4_u8s8(vil | vih, uu[i][j]);
                }
                sumi -= 32 * usum[i];
                sumf += d8[i] * (sumi * sc[4 * i]);
            }
            const uint16_t dh = *(const uint16_t *) (base + (half ? 208 : 212));
            tmp[r] += ggml_cuda_maxwell_half_bits_to_float(dh) * sumf;
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < rows_per_block; ++r) {
            prow[r] += 420;
        }
        yq += 16 * (int) sizeof(block_q8_1);
    }
#pragma unroll
    for (int r = 0; r < rows_per_block; ++r) {
        tmp[r] = r == 0 ? warp_reduce_sum<32, true>(tmp[r]) : warp_reduce_sum<32>(tmp[r]);
        if (lane == r && (uint32_t) (row0 + r) < nrows_dst) {
            const int64_t offset_dst = (int64_t) sample_dst * stride_sample_dst + (int64_t) channel_dst * stride_channel_dst + row0 + r;
            if (type_dst == GGML_TYPE_F32) {
                ((float *) dst_ptr)[offset_dst] = tmp[r];
            } else {
                ((nv_bfloat16 *) dst_ptr)[offset_dst] = ggml_cuda_cast<nv_bfloat16>(tmp[r]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vy_ptr, dst_ptr, type_dst, ncols_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x,
        stride_sample_y, stride_sample_dst);
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
}

// One-token Q4_K/Q5_K kernel for Maxwell (sm_5x), same shared staging as Q6_K.
template <int is_q5, int rows_per_block>
__launch_bounds__(32, 1)
static __global__ void mul_mat_vec_q_q45k_maxwell(
        const void * vx_ptr, const void * vy_ptr, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const uint3 sample_ratio, const uint32_t stride_sample_x,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
    constexpr int BS = is_q5 ? sizeof(block_q5_K) : sizeof(block_q4_K);
    constexpr int WORDS = 2 * BS / 4;
    constexpr int B1W = BS / 4;
    const int lane = threadIdx.x;
    const int t = lane & 15;
    const int half = lane >> 4;
    const int row0 = rows_per_block * blockIdx.x;
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t sample_dst = blockIdx.z;
    const uint32_t channel_x = fastdiv(channel_dst, channel_ratio);
    const uint32_t sample_x = fastdiv(sample_dst, sample_ratio);
    const int blocks_per_row_x = (int) (ncols_x / QK_K);
    const int kbx_offset = (int) (sample_x * stride_sample_x + channel_x * stride_channel_x + (uint32_t) row0 * stride_row_x);
    const int bq8_offset = 2 * (t / 4);
    const int j = t / 4;
    const int jm = j & 1;
    const int scale_off = 4 + 2 * jm;
    const int qs_off = (is_q5 ? 48 : 16) + 32 * (t / 4) + 4 * (t % 4);
    const int qh_off = 16 + 4 * (t % 4);
    const int o_u = 4 + 4 * (t % 4);
    constexpr int SW = (WORDS + 4) & ~3;
    __shared__ __align__(16) uint32_t smem[rows_per_block][SW];
    const size_t rsb = (size_t) stride_row_x * BS;
    const char * pbase = (const char *) vx_ptr + (size_t) kbx_offset * BS;
    const block_q8_1 * y = ((const block_q8_1 *) vy_ptr) + sample_dst * stride_sample_y + channel_dst * stride_channel_y;
    const char * yq = (const char *) (y + half * 8 + bq8_offset);
    float tmp[rows_per_block] = { 0.0f };
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    for (int kbx = 0; kbx < blocks_per_row_x; kbx += 2) {
        int uu[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const block_q8_1 * yb = (const block_q8_1 *) (yq + i * (int) sizeof(block_q8_1));
            d8[i] = ggml_cuda_maxwell_half_bits_to_float((uint16_t) (__ldg((const uint32_t *) yb) & 0xFFFF));
            const char * qs = (const char *) yb + o_u;
            uu[2 * i + 0] = __ldg((const int *) qs);
            uu[2 * i + 1] = __ldg((const int *) (qs + 16));
        }
        const int usum[2] = {
            ggml_cuda_maxwell_sum_signed_bytes8(uu[0], uu[1]),
            ggml_cuda_maxwell_sum_signed_bytes8(uu[2], uu[3]),
        };
#pragma unroll
        for (int r = 0; r < rows_per_block; ++r) {
            const uint32_t * src = (const uint32_t *) (pbase + (size_t) r * rsb);
            if constexpr (is_q5 == 0) {
                // Q4_K blocks are 36 words: 64-bit coalesced loads per row, block 1 at word 36.
                const uint2 v0 = __ldg((const uint2 *) src + lane);
                smem[r][2 * lane] = v0.x;
                smem[r][2 * lane + 1] = v0.y;
                if (lane < 4) {
                    const uint2 v1 = __ldg((const uint2 *) src + 32 + lane);
                    smem[r][64 + 2 * lane] = v1.x;
                    smem[r][65 + 2 * lane] = v1.y;
                }
            } else {
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    const int w = lane + 32 * k;
                    if (w < WORDS) {
                        const int wi = w + (w >= B1W ? 1 : 0);
                        smem[r][wi] = __ldg(src + w);
                    }
                }
            }
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < rows_per_block; ++r) {
            const char * base = (const char *) smem[r] + (half ? (is_q5 ? (B1W + 1) * 4 : B1W * 4) : 0);
            const int v0 = *(const int *) (base + qs_off);
            const int v1 = *(const int *) (base + qs_off + 16);
            int h0 = 0, h1 = 0;
            if constexpr (is_q5 != 0) {
                h0 = (*(const int *) (base + qh_off)) >> bq8_offset;
                h1 = (*(const int *) (base + qh_off + 16)) >> bq8_offset;
            }
            const uint32_t s0 = *(const uint16_t *) (base + scale_off);
            const uint32_t s2 = *(const uint16_t *) (base + scale_off + 4);
            const uint32_t s4 = *(const uint16_t *) (base + scale_off + 8);
            const uint32_t aux0 = ((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi);
            const uint32_t aux1 = ((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi);
            float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                int dot1;
                if constexpr (is_q5 != 0) {
                    const int vl0i = (v0 >> (4 * i)) & 0x0F0F0F0F;
                    const int vl1i = (v1 >> (4 * i)) & 0x0F0F0F0F;
                    const int vh0i = ((h0 >> i) << 4) & 0x10101010;
                    const int vh1i = ((h1 >> i) << 4) & 0x10101010;
                    dot1 = ggml_cuda_maxwell_vmad4_u8s8(vl0i | vh0i, uu[2 * i + 0]) +
                           ggml_cuda_maxwell_vmad4_u8s8(vl1i | vh1i, uu[2 * i + 1]);
                } else {
                    const int v0i = (v0 >> (4 * i)) & 0x0F0F0F0F;
                    const int v1i = (v1 >> (4 * i)) & 0x0F0F0F0F;
                    dot1 = ggml_cuda_maxwell_vmad4_u8s8(v0i, uu[2 * i + 0]) +
                           ggml_cuda_maxwell_vmad4_u8s8(v1i, uu[2 * i + 1]);
                }
                const int sci = (i == 0) ? int(aux0 & 0xFF) : int(aux0 >> 8);
                const int mi  = (i == 0) ? int(aux1 & 0xFF) : int(aux1 >> 8);
                sumf_d += d8[i] * (dot1 * sci);
                sumf_m += d8[i] * (usum[i] * mi);
            }
            const float2 dmf = __half22float2(*(const ggml_half2 *) base);
            tmp[r] += dmf.x * sumf_d - dmf.y * sumf_m;
        }
        __syncwarp();
        pbase += 2 * BS;
        yq += 16 * (int) sizeof(block_q8_1);
    }
#pragma unroll
    for (int r = 0; r < rows_per_block; ++r) {
        tmp[r] = r == 0 ? warp_reduce_sum<32, true>(tmp[r]) : warp_reduce_sum<32>(tmp[r]);
        if (lane == r && (uint32_t) (row0 + r) < nrows_dst) {
            const int64_t offset_dst = (int64_t) sample_dst * stride_sample_dst + (int64_t) channel_dst * stride_channel_dst + row0 + r;
            if (type_dst == GGML_TYPE_F32) {
                ((float *) dst_ptr)[offset_dst] = tmp[r];
            } else {
                ((nv_bfloat16 *) dst_ptr)[offset_dst] = ggml_cuda_cast<nv_bfloat16>(tmp[r]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vy_ptr, dst_ptr, type_dst, ncols_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x,
        stride_sample_y, stride_sample_dst);
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
}

// One-token Q8_0 kernel for Maxwell (sm_5x): direct loads, 4 lanes per Q8_0 block, signed bytes
// sign-extended with PRMT, XMAD 16-bit products. Matches the generic kernel's per-lane block assignment.
template <int rows_per_block>
__launch_bounds__(32, 1)
static __global__ void mul_mat_vec_q_q80_maxwell(
        const void * vx_ptr, const void * vy_ptr, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_x, const uint32_t nrows_dst,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const uint3 sample_ratio, const uint32_t stride_sample_x,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
    const int lane = threadIdx.x;
    const int sub = lane >> 2;
    const int t   = lane & 3;
    const int qo  = 2 + 8 * t;
    const int row0 = rows_per_block * blockIdx.x;
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t sample_dst = blockIdx.z;
    const uint32_t channel_x = fastdiv(channel_dst, channel_ratio);
    const uint32_t sample_x = fastdiv(sample_dst, sample_ratio);
    const size_t x_off = (size_t) sample_x * stride_sample_x + (size_t) channel_x * stride_channel_x;
    const size_t y_off = (size_t) sample_dst * stride_sample_y + (size_t) channel_dst * stride_channel_y;
    const int nblocks = (int) (ncols_x / QK8_0);
    const int sub_ok = sub < nblocks ? sub : 0;

    const char * wrow[rows_per_block];
    int rvalid[rows_per_block];
#pragma unroll
    for (int r = 0; r < rows_per_block; ++r) {
        uint32_t rr = (uint32_t) row0 + r;
        int rv = rr < nrows_x;
        rvalid[r] = rv && rr < nrows_dst;
        if (!rv) rr = nrows_x - 1;
        wrow[r] = (const char *) vx_ptr + (x_off + (size_t) rr * stride_row_x + (size_t) sub_ok) * sizeof(block_q8_0);
    }
    const char * yptr = (const char *) (((const block_q8_1 *) vy_ptr) + y_off + sub_ok);
    float accf[rows_per_block] = { 0.0f };

    for (int kb = sub; kb < nblocks; kb += 8) {
        const float da = ggml_cuda_maxwell_half_bits_to_float(__ldg((const uint16_t *) yptr));
        const uint32_t u0 = __ldg((const uint32_t *) (yptr + 4 + 8 * t));
        const uint32_t u1 = __ldg((const uint32_t *) (yptr + 8 + 8 * t));
        const unsigned pa0 = mmvq_mx_sx2(u0, 0x9180u);
        const unsigned pa1 = mmvq_mx_sx2(u0, 0xB3A2u);
        const unsigned pa2 = mmvq_mx_sx2(u1, 0x9180u);
        const unsigned pa3 = mmvq_mx_sx2(u1, 0xB3A2u);
#pragma unroll
        for (int r = 0; r < rows_per_block; ++r) {
            const char * p = wrow[r] + qo;
            const uint16_t w0 = __ldg((const uint16_t *) (p + 0));
            const uint16_t w1 = __ldg((const uint16_t *) (p + 2));
            const uint16_t w2 = __ldg((const uint16_t *) (p + 4));
            const uint16_t w3 = __ldg((const uint16_t *) (p + 6));
            const unsigned pw0 = mmvq_mx_sx2(w0, 0x9180u);
            const unsigned pw1 = mmvq_mx_sx2(w1, 0x9180u);
            const unsigned pw2 = mmvq_mx_sx2(w2, 0x9180u);
            const unsigned pw3 = mmvq_mx_sx2(w3, 0x9180u);
            int sumi = 0;
            sumi = mmvq_mx_dot_pair_s16(pw0, pa0, sumi);
            sumi = mmvq_mx_dot_pair_s16(pw1, pa1, sumi);
            sumi = mmvq_mx_dot_pair_s16(pw2, pa2, sumi);
            sumi = mmvq_mx_dot_pair_s16(pw3, pa3, sumi);
            const float dw = ggml_cuda_maxwell_half_bits_to_float(__ldg((const uint16_t *) wrow[r]));
            const float f = __int_as_float(0x4B400000 + sumi) - 12582912.0f;
            accf[r] += dw * da * f;
        }
#pragma unroll
        for (int r = 0; r < rows_per_block; ++r) wrow[r] += 8 * (int) sizeof(block_q8_0);
        yptr += 8 * (int) sizeof(block_q8_1);
    }

#pragma unroll
    for (int r = 0; r < rows_per_block; ++r) {
        accf[r] = r == 0 ? warp_reduce_sum<32, true>(accf[r]) : warp_reduce_sum<32>(accf[r]);
        if (rvalid[r] && lane == r) {
            const int64_t offset_dst = (int64_t) sample_dst * stride_sample_dst + (int64_t) channel_dst * stride_channel_dst + row0 + r;
            if (type_dst == GGML_TYPE_F32) {
                ((float *) dst_ptr)[offset_dst] = accf[r];
            } else {
                ((nv_bfloat16 *) dst_ptr)[offset_dst] = ggml_cuda_cast<nv_bfloat16>(accf[r]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vy_ptr, dst_ptr, type_dst, ncols_x, nrows_x, nrows_dst, stride_row_x, stride_col_y,
        stride_col_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio,
        stride_sample_x, stride_sample_y, stride_sample_dst);
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
}

// IQ3_S sign masks for one packed signs byte: low word for the first grid word (bits 0..3), high word for the second (bits 4..7).
static __device__ const unsigned long long iq3s_sign_masks[256] = {
    0x0000000000000000ULL, 0x00000000000000ffULL, 0x000000000000ff00ULL, 0x000000000000ffffULL,
    0x0000000000ff0000ULL, 0x0000000000ff00ffULL, 0x0000000000ffff00ULL, 0x0000000000ffffffULL,
    0x00000000ff000000ULL, 0x00000000ff0000ffULL, 0x00000000ff00ff00ULL, 0x00000000ff00ffffULL,
    0x00000000ffff0000ULL, 0x00000000ffff00ffULL, 0x00000000ffffff00ULL, 0x00000000ffffffffULL,
    0x000000ff00000000ULL, 0x000000ff000000ffULL, 0x000000ff0000ff00ULL, 0x000000ff0000ffffULL,
    0x000000ff00ff0000ULL, 0x000000ff00ff00ffULL, 0x000000ff00ffff00ULL, 0x000000ff00ffffffULL,
    0x000000ffff000000ULL, 0x000000ffff0000ffULL, 0x000000ffff00ff00ULL, 0x000000ffff00ffffULL,
    0x000000ffffff0000ULL, 0x000000ffffff00ffULL, 0x000000ffffffff00ULL, 0x000000ffffffffffULL,
    0x0000ff0000000000ULL, 0x0000ff00000000ffULL, 0x0000ff000000ff00ULL, 0x0000ff000000ffffULL,
    0x0000ff0000ff0000ULL, 0x0000ff0000ff00ffULL, 0x0000ff0000ffff00ULL, 0x0000ff0000ffffffULL,
    0x0000ff00ff000000ULL, 0x0000ff00ff0000ffULL, 0x0000ff00ff00ff00ULL, 0x0000ff00ff00ffffULL,
    0x0000ff00ffff0000ULL, 0x0000ff00ffff00ffULL, 0x0000ff00ffffff00ULL, 0x0000ff00ffffffffULL,
    0x0000ffff00000000ULL, 0x0000ffff000000ffULL, 0x0000ffff0000ff00ULL, 0x0000ffff0000ffffULL,
    0x0000ffff00ff0000ULL, 0x0000ffff00ff00ffULL, 0x0000ffff00ffff00ULL, 0x0000ffff00ffffffULL,
    0x0000ffffff000000ULL, 0x0000ffffff0000ffULL, 0x0000ffffff00ff00ULL, 0x0000ffffff00ffffULL,
    0x0000ffffffff0000ULL, 0x0000ffffffff00ffULL, 0x0000ffffffffff00ULL, 0x0000ffffffffffffULL,
    0x00ff000000000000ULL, 0x00ff0000000000ffULL, 0x00ff00000000ff00ULL, 0x00ff00000000ffffULL,
    0x00ff000000ff0000ULL, 0x00ff000000ff00ffULL, 0x00ff000000ffff00ULL, 0x00ff000000ffffffULL,
    0x00ff0000ff000000ULL, 0x00ff0000ff0000ffULL, 0x00ff0000ff00ff00ULL, 0x00ff0000ff00ffffULL,
    0x00ff0000ffff0000ULL, 0x00ff0000ffff00ffULL, 0x00ff0000ffffff00ULL, 0x00ff0000ffffffffULL,
    0x00ff00ff00000000ULL, 0x00ff00ff000000ffULL, 0x00ff00ff0000ff00ULL, 0x00ff00ff0000ffffULL,
    0x00ff00ff00ff0000ULL, 0x00ff00ff00ff00ffULL, 0x00ff00ff00ffff00ULL, 0x00ff00ff00ffffffULL,
    0x00ff00ffff000000ULL, 0x00ff00ffff0000ffULL, 0x00ff00ffff00ff00ULL, 0x00ff00ffff00ffffULL,
    0x00ff00ffffff0000ULL, 0x00ff00ffffff00ffULL, 0x00ff00ffffffff00ULL, 0x00ff00ffffffffffULL,
    0x00ffff0000000000ULL, 0x00ffff00000000ffULL, 0x00ffff000000ff00ULL, 0x00ffff000000ffffULL,
    0x00ffff0000ff0000ULL, 0x00ffff0000ff00ffULL, 0x00ffff0000ffff00ULL, 0x00ffff0000ffffffULL,
    0x00ffff00ff000000ULL, 0x00ffff00ff0000ffULL, 0x00ffff00ff00ff00ULL, 0x00ffff00ff00ffffULL,
    0x00ffff00ffff0000ULL, 0x00ffff00ffff00ffULL, 0x00ffff00ffffff00ULL, 0x00ffff00ffffffffULL,
    0x00ffffff00000000ULL, 0x00ffffff000000ffULL, 0x00ffffff0000ff00ULL, 0x00ffffff0000ffffULL,
    0x00ffffff00ff0000ULL, 0x00ffffff00ff00ffULL, 0x00ffffff00ffff00ULL, 0x00ffffff00ffffffULL,
    0x00ffffffff000000ULL, 0x00ffffffff0000ffULL, 0x00ffffffff00ff00ULL, 0x00ffffffff00ffffULL,
    0x00ffffffffff0000ULL, 0x00ffffffffff00ffULL, 0x00ffffffffffff00ULL, 0x00ffffffffffffffULL,
    0xff00000000000000ULL, 0xff000000000000ffULL, 0xff0000000000ff00ULL, 0xff0000000000ffffULL,
    0xff00000000ff0000ULL, 0xff00000000ff00ffULL, 0xff00000000ffff00ULL, 0xff00000000ffffffULL,
    0xff000000ff000000ULL, 0xff000000ff0000ffULL, 0xff000000ff00ff00ULL, 0xff000000ff00ffffULL,
    0xff000000ffff0000ULL, 0xff000000ffff00ffULL, 0xff000000ffffff00ULL, 0xff000000ffffffffULL,
    0xff0000ff00000000ULL, 0xff0000ff000000ffULL, 0xff0000ff0000ff00ULL, 0xff0000ff0000ffffULL,
    0xff0000ff00ff0000ULL, 0xff0000ff00ff00ffULL, 0xff0000ff00ffff00ULL, 0xff0000ff00ffffffULL,
    0xff0000ffff000000ULL, 0xff0000ffff0000ffULL, 0xff0000ffff00ff00ULL, 0xff0000ffff00ffffULL,
    0xff0000ffffff0000ULL, 0xff0000ffffff00ffULL, 0xff0000ffffffff00ULL, 0xff0000ffffffffffULL,
    0xff00ff0000000000ULL, 0xff00ff00000000ffULL, 0xff00ff000000ff00ULL, 0xff00ff000000ffffULL,
    0xff00ff0000ff0000ULL, 0xff00ff0000ff00ffULL, 0xff00ff0000ffff00ULL, 0xff00ff0000ffffffULL,
    0xff00ff00ff000000ULL, 0xff00ff00ff0000ffULL, 0xff00ff00ff00ff00ULL, 0xff00ff00ff00ffffULL,
    0xff00ff00ffff0000ULL, 0xff00ff00ffff00ffULL, 0xff00ff00ffffff00ULL, 0xff00ff00ffffffffULL,
    0xff00ffff00000000ULL, 0xff00ffff000000ffULL, 0xff00ffff0000ff00ULL, 0xff00ffff0000ffffULL,
    0xff00ffff00ff0000ULL, 0xff00ffff00ff00ffULL, 0xff00ffff00ffff00ULL, 0xff00ffff00ffffffULL,
    0xff00ffffff000000ULL, 0xff00ffffff0000ffULL, 0xff00ffffff00ff00ULL, 0xff00ffffff00ffffULL,
    0xff00ffffffff0000ULL, 0xff00ffffffff00ffULL, 0xff00ffffffffff00ULL, 0xff00ffffffffffffULL,
    0xffff000000000000ULL, 0xffff0000000000ffULL, 0xffff00000000ff00ULL, 0xffff00000000ffffULL,
    0xffff000000ff0000ULL, 0xffff000000ff00ffULL, 0xffff000000ffff00ULL, 0xffff000000ffffffULL,
    0xffff0000ff000000ULL, 0xffff0000ff0000ffULL, 0xffff0000ff00ff00ULL, 0xffff0000ff00ffffULL,
    0xffff0000ffff0000ULL, 0xffff0000ffff00ffULL, 0xffff0000ffffff00ULL, 0xffff0000ffffffffULL,
    0xffff00ff00000000ULL, 0xffff00ff000000ffULL, 0xffff00ff0000ff00ULL, 0xffff00ff0000ffffULL,
    0xffff00ff00ff0000ULL, 0xffff00ff00ff00ffULL, 0xffff00ff00ffff00ULL, 0xffff00ff00ffffffULL,
    0xffff00ffff000000ULL, 0xffff00ffff0000ffULL, 0xffff00ffff00ff00ULL, 0xffff00ffff00ffffULL,
    0xffff00ffffff0000ULL, 0xffff00ffffff00ffULL, 0xffff00ffffffff00ULL, 0xffff00ffffffffffULL,
    0xffffff0000000000ULL, 0xffffff00000000ffULL, 0xffffff000000ff00ULL, 0xffffff000000ffffULL,
    0xffffff0000ff0000ULL, 0xffffff0000ff00ffULL, 0xffffff0000ffff00ULL, 0xffffff0000ffffffULL,
    0xffffff00ff000000ULL, 0xffffff00ff0000ffULL, 0xffffff00ff00ff00ULL, 0xffffff00ff00ffffULL,
    0xffffff00ffff0000ULL, 0xffffff00ffff00ffULL, 0xffffff00ffffff00ULL, 0xffffff00ffffffffULL,
    0xffffffff00000000ULL, 0xffffffff000000ffULL, 0xffffffff0000ff00ULL, 0xffffffff0000ffffULL,
    0xffffffff00ff0000ULL, 0xffffffff00ff00ffULL, 0xffffffff00ffff00ULL, 0xffffffff00ffffffULL,
    0xffffffffff000000ULL, 0xffffffffff0000ffULL, 0xffffffffff00ff00ULL, 0xffffffffff00ffffULL,
    0xffffffffffff0000ULL, 0xffffffffffff00ffULL, 0xffffffffffffff00ULL, 0xffffffffffffffffULL,
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
template <int NROWS>
static __device__ __forceinline__ void mmvq_iq3s_chunk_maxwell(
        const char * wb, const int row_step, const int k, const char * yb, float * tmp) {
    const unsigned yds = __ldg((const unsigned *) yb);
    const float dy = ggml_cuda_maxwell_half_bits_to_float((uint16_t) (yds & 0xFFFFu));
    unsigned a01[8], a23[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned u = __ldg((const unsigned *) (yb + 4 + 4 * j));
        a01[j] = mmvq_mx_sx2(u, 0x9180u);
        a23[j] = mmvq_mx_sx2(u, 0xB3A2u);
    }

    const int qs_off = 2 + 8 * k;
    const int qh_off = 66 + k;
    const int sg_off = 74 + 4 * k;
    const int sc_off = 106 + (k >> 1);
    const int sc_shift = 4 * (k & 1);
#pragma unroll
    for (int r = 0; r < NROWS; ++r) {
        const char * p = wb + r * row_step;
        const unsigned short * q16 = (const unsigned short *) (p + qs_off);
        const unsigned qw0 = (unsigned) __ldg(q16 + 0) | ((unsigned) __ldg(q16 + 1) << 16);
        const unsigned qw1 = (unsigned) __ldg(q16 + 2) | ((unsigned) __ldg(q16 + 3) << 16);
        const int qh = (int) __ldg((const unsigned char *) (p + qh_off));
        const unsigned short * s16 = (const unsigned short *) (p + sg_off);
        const unsigned signs = (unsigned) __ldg(s16 + 0) | ((unsigned) __ldg(s16 + 1) << 16);
        const int sc = (int) __ldg((const unsigned char *) (p + sc_off));
        const float dw = ggml_cuda_maxwell_half_bits_to_float((uint16_t) __ldg((const unsigned short *) p));
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned qs_pair = ((j & 2) ? qw1 : qw0) >> ((j & 1) ? 16 : 0);
            const unsigned sb = (signs >> (8 * j)) & 0xFFu;
            const unsigned long long sm = iq3s_sign_masks[sb];
            const unsigned ml = (unsigned) sm;
            const unsigned mh = (unsigned) (sm >> 32);
            const unsigned gidx0 = (qs_pair & 0xFFu) | (((unsigned) qh >> (2 * j)) & 1u) << 8;
            const unsigned gidx1 = ((qs_pair >> 8) & 0xFFu) | (((unsigned) qh >> (2 * j + 1)) & 1u) << 8;
            const unsigned gp0 = __ldg((const unsigned *) (iq3s_grid + gidx0));
            const unsigned gp1 = __ldg((const unsigned *) (iq3s_grid + gidx1));
            const unsigned g0 = (gp0 ^ ml) + (ml & 0x01010101u);
            const unsigned g1 = (gp1 ^ mh) + (mh & 0x01010101u);
            sumi = mmvq_mx_dot_pair_s16(mmvq_mx_sx2((int) g0, 0x9180), a01[2 * j + 0], sumi);
            sumi = mmvq_mx_dot_pair_s16(mmvq_mx_sx2((int) g0, 0xB3A2), a23[2 * j + 0], sumi);
            sumi = mmvq_mx_dot_pair_s16(mmvq_mx_sx2((int) g1, 0x9180), a01[2 * j + 1], sumi);
            sumi = mmvq_mx_dot_pair_s16(mmvq_mx_sx2((int) g1, 0xB3A2), a23[2 * j + 1], sumi);
        }
        sumi *= 1 + 2 * ((sc >> sc_shift) & 0x0F);
        tmp[r] += (dw * dy) * sumi;
    }
}

template <int NROWS>
static __device__ __forceinline__ void mmvq_iq3s_compute_rows_maxwell(
        const int lane, const char * wbase, const int row_step, const char * ybase, const int nchunks, float * tmp) {
    constexpr int row_groups = 4 / NROWS;
    constexpr int lanes_per_group = 32 / row_groups;
    const int group = lane / lanes_per_group;
    const int local = lane % lanes_per_group;
    const char * wg = wbase + group * NROWS * row_step;
    for (int c = local; c < nchunks; c += lanes_per_group) {
        const int kbx = c >> 3;
        const int k = c & 7;
        const char * wb = wg + kbx * (int) sizeof(block_iq3_s);
        const char * yb = ybase + (kbx * 8 + k) * (int) sizeof(block_q8_1);
        mmvq_iq3s_chunk_maxwell<NROWS>(wb, row_step, k, yb, tmp + group * NROWS);
    }
}

template <int NROWS>
static __device__ __forceinline__ void mmvq_iq3s_reduce_rows_maxwell(float * tmp) {
    constexpr int width = (4 / NROWS) == 1 ? 32 : (4 / NROWS) == 2 ? 16 : 8;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        tmp[r] = warp_reduce_sum<width>(tmp[r]);
    }
}
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL

// One-token IQ3_S kernel for Maxwell (sm_5x): 4 rows per warp, activation chunks decoded once per
// chunk and shared across rows, sign masks and grid table through read-only cache.
template <bool has_ids, int rows_per_block, int NROWS>
__launch_bounds__(32, 1)
static __global__ void mul_mat_vec_q_iq3s_maxwell(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x,
        const uint32_t stride_row_x, const uint3 channel_ratio,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint3 sample_ratio, const uint32_t stride_sample_x, const uint32_t stride_sample_y,
        const uint32_t stride_sample_dst, const uint3 nchannels_y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
    const int lane = (int) threadIdx.x;
    const int row0 = rows_per_block * (int) blockIdx.x;
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t sample_dst = blockIdx.z;
    const uint32_t sample_x = fastdiv(sample_dst, sample_ratio);
    uint32_t channel_x;
    uint32_t channel_y;
    if constexpr (has_ids) {
        const int32_t id = ids_ptr[channel_dst];
        if (id < 0) {
            const int64_t off = (int64_t) sample_dst * stride_sample_dst + (int64_t) channel_dst * stride_channel_dst + row0 + lane;
            if (lane < rows_per_block) {
                if (type_dst == GGML_TYPE_F32) {
                    ((float *) dst_ptr)[off] = 0.0f;
                } else {
                    ((nv_bfloat16 *) dst_ptr)[off] = ggml_cuda_cast<nv_bfloat16>(0.0f);
                }
            }
            return;
        }
        channel_x = (uint32_t) id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }
    const block_q8_1 * y = ((const block_q8_1 *) vy_ptr) +
        (size_t) sample_dst * stride_sample_y + (size_t) channel_y * stride_channel_y;
    const char * wbase = (const char *) vx_ptr +
        ((size_t) sample_x * stride_sample_x + (size_t) channel_x * stride_channel_x +
         (size_t) row0 * stride_row_x) * sizeof(block_iq3_s);
    const int row_step = (int) (stride_row_x * sizeof(block_iq3_s));
    const int nchunks = (int) (ncols_x / QK_K) * 8;
    float tmp[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    mmvq_iq3s_compute_rows_maxwell<NROWS>(lane, wbase, row_step, (const char *) y, nchunks, tmp);
    mmvq_iq3s_reduce_rows_maxwell<NROWS>(tmp);
    const int64_t dst_base = (int64_t) sample_dst * stride_sample_dst + (int64_t) channel_dst * stride_channel_dst + row0;
    if constexpr (NROWS == 4) {
        if (lane < rows_per_block) {
            if (type_dst == GGML_TYPE_F32) {
                ((float *) dst_ptr)[dst_base + lane] = tmp[lane];
            } else {
                ((nv_bfloat16 *) dst_ptr)[dst_base + lane] = ggml_cuda_cast<nv_bfloat16>(tmp[lane]);
            }
        }
    } else if constexpr (NROWS == 2) {
        const int group = lane >> 4;
        const int local = lane & 15;
        if (local < 2) {
            const int r = group * 2 + local;
            if (type_dst == GGML_TYPE_F32) {
                ((float *) dst_ptr)[dst_base + r] = tmp[r];
            } else {
                ((nv_bfloat16 *) dst_ptr)[dst_base + r] = ggml_cuda_cast<nv_bfloat16>(tmp[r]);
            }
        }
    } else {
        const int group = lane >> 3;
        const int local = lane & 7;
        if (local == 0) {
            if (type_dst == GGML_TYPE_F32) {
                ((float *) dst_ptr)[dst_base + group] = tmp[group];
            } else {
                ((nv_bfloat16 *) dst_ptr)[dst_base + group] = ggml_cuda_cast<nv_bfloat16>(tmp[group]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vy_ptr, ids_ptr, dst_ptr, type_dst, ncols_x, stride_row_x, channel_ratio,
        stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x, stride_sample_y,
        stride_sample_dst, nchannels_y);
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
}

static void mul_mat_vec_q_iq3s_maxwell_launch(
        const void * vx, const void * vy, const int32_t * ids, void * dst, const ggml_type type_dst,
        const uint32_t ncols_x, const uint32_t stride_row_x, const uint3 & channel_ratio,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint3 & sample_ratio, const uint32_t stride_sample_x, const uint32_t stride_sample_y,
        const uint32_t stride_sample_dst, const uint3 & nchannels_y, const bool has_ids,
        const ggml_cuda_kernel_launch_params & launch_params) {
    const int nchunks = (int) (ncols_x / QK_K) * 8;
    const auto run = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, dst, type_dst, ncols_x, stride_row_x,
            channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
            sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_y);
    };
    if (has_ids) {
        if (nchunks >= 32) {
            run(mul_mat_vec_q_iq3s_maxwell<true, 4, 4>);
        } else if (nchunks >= 16) {
            run(mul_mat_vec_q_iq3s_maxwell<true, 4, 2>);
        } else {
            run(mul_mat_vec_q_iq3s_maxwell<true, 4, 1>);
        }
    } else {
        if (nchunks >= 32) {
            run(mul_mat_vec_q_iq3s_maxwell<false, 4, 4>);
        } else if (nchunks >= 16) {
            run(mul_mat_vec_q_iq3s_maxwell<false, 4, 2>);
        } else {
            run(mul_mat_vec_q_iq3s_maxwell<false, 4, 1>);
        }
    }
}

// Multi-token MUL_MAT_ID IQ3_S kernel for Maxwell (sm_5x): one warp per token, 4 rows per warp.
template <int NROWS>
__launch_bounds__(MMVQ_MAX_BATCH_SIZE * 32, 1)
static __global__ void mul_mat_vec_q_iq3s_moe_maxwell(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_x,
        const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const uint32_t ncols_dst, const uint32_t ids_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
    constexpr int rows_per_block = 4;
    const int lane = (int) threadIdx.x;
    const uint32_t token_idx = threadIdx.y;
    if (token_idx >= ncols_dst) {
        return;
    }
    const int row0 = rows_per_block * (int) blockIdx.x;
    const uint32_t channel_dst = blockIdx.y;
    const int32_t id = ids_ptr[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        if (lane < rows_per_block && (uint32_t) (row0 + lane) < nrows_x) {
            const int64_t off = (int64_t) channel_dst * stride_channel_dst + (int64_t) token_idx * stride_col_dst + row0 + lane;
            if (type_dst == GGML_TYPE_F32) {
                ((float *) dst_ptr)[off] = 0.0f;
            } else {
                ((nv_bfloat16 *) dst_ptr)[off] = ggml_cuda_cast<nv_bfloat16>(0.0f);
            }
        }
        return;
    }
    const uint32_t channel_x = (uint32_t) id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);
    const block_q8_1 * y = ((const block_q8_1 *) vy_ptr) +
        (size_t) channel_y * stride_channel_y + (size_t) token_idx * stride_col_y;
    const char * wbase = (const char *) vx_ptr +
        ((size_t) channel_x * stride_channel_x + (size_t) row0 * stride_row_x) * sizeof(block_iq3_s);
    const int row_step = (int) (stride_row_x * sizeof(block_iq3_s));
    const int nchunks = (int) (ncols_x / QK_K) * 8;
    float tmp[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    mmvq_iq3s_compute_rows_maxwell<NROWS>(lane, wbase, row_step, (const char *) y, nchunks, tmp);
    mmvq_iq3s_reduce_rows_maxwell<NROWS>(tmp);
    const int64_t dst_base = (int64_t) channel_dst * stride_channel_dst + (int64_t) token_idx * stride_col_dst + row0;
    if constexpr (NROWS == 4) {
        if (lane < rows_per_block && (uint32_t) (row0 + lane) < nrows_x) {
            if (type_dst == GGML_TYPE_F32) {
                ((float *) dst_ptr)[dst_base + lane] = tmp[lane];
            } else {
                ((nv_bfloat16 *) dst_ptr)[dst_base + lane] = ggml_cuda_cast<nv_bfloat16>(tmp[lane]);
            }
        }
    } else if constexpr (NROWS == 2) {
        const int group = lane >> 4;
        const int local = lane & 15;
        if (local < 2) {
            const int r = group * 2 + local;
            if ((uint32_t) (row0 + r) < nrows_x) {
                if (type_dst == GGML_TYPE_F32) {
                    ((float *) dst_ptr)[dst_base + r] = tmp[r];
                } else {
                    ((nv_bfloat16 *) dst_ptr)[dst_base + r] = ggml_cuda_cast<nv_bfloat16>(tmp[r]);
                }
            }
        }
    } else {
        const int group = lane >> 3;
        const int local = lane & 7;
        if (local == 0 && (uint32_t) (row0 + group) < nrows_x) {
            if (type_dst == GGML_TYPE_F32) {
                ((float *) dst_ptr)[dst_base + group] = tmp[group];
            } else {
                ((nv_bfloat16 *) dst_ptr)[dst_base + group] = ggml_cuda_cast<nv_bfloat16>(tmp[group]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vy_ptr, ids_ptr, dst_ptr, type_dst, ncols_x, nrows_x, nchannels_y, stride_row_x,
        stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride);
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_PASCAL
}

static void mul_mat_vec_q_iq3s_moe_maxwell_launch(
        const void * vx, const void * vy, const int32_t * ids, void * dst, const ggml_type type_dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 & nchannels_y,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride, const int warp_size, const int nchannels_dst,
        cudaStream_t stream) {
    constexpr int rows_per_block = 4;
    const dim3 block_nums((nrows_x + rows_per_block - 1) / rows_per_block, nchannels_dst);
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
    const int nchunks = (int) (ncols_x / QK_K) * 8;
    const auto run = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, dst, type_dst, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride);
    };
    if (nchunks >= 32) {
        run(mul_mat_vec_q_iq3s_moe_maxwell<4>);
    } else if (nchunks >= 16) {
        run(mul_mat_vec_q_iq3s_moe_maxwell<2>);
    } else {
        run(mul_mat_vec_q_iq3s_moe_maxwell<1>);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
// This kernel has few compiled configurations, so the type of dst is a template parameter.
template <ggml_type type, int c_rows_per_block, bool has_fusion, ggml_type type_dst>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        ggml_cuda_float_type_t<type_dst> * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    dst_t         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (dst_t *) fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(0.0f);
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(result);
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

static bool mmvq_has_fusion(const ggml_cuda_mm_fusion_args_device & fusion) {
    return fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
           fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = mmvq_has_fusion(fusion);

    const auto launch = [&](auto kernel, auto * dst_d) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst_d, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    };

    switch (type_dst) {
        case GGML_TYPE_F32:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_F32>, (float *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_F32>, (float *) dst);
            }
            break;
        case GGML_TYPE_BF16:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE ||
        (table_id == MMVQ_PARAMETERS_MAXWELL && type == GGML_TYPE_Q6_K && ncols_dst <= 16));

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x <= nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    if (has_ids && ncols_dst > 1) {
        if constexpr (type == GGML_TYPE_IQ3_S) {
            if (table_id == MMVQ_PARAMETERS_MAXWELL && warp_size == 32 &&
                (type_dst == GGML_TYPE_F32 || type_dst == GGML_TYPE_BF16) &&
                !mmvq_has_fusion(fusion) && fusion.shared_up == nullptr &&
                ncols_dst <= MMVQ_MAX_BATCH_SIZE &&
                (ncols_x % QK_K) == 0 && ncols_x >= QK_K &&
                (nrows_x % 4) == 0 && nrows_x == nrows_dst &&
                (((uintptr_t) vx) & 1) == 0 && (((uintptr_t) vy) & 3) == 0) {
                mul_mat_vec_q_iq3s_moe_maxwell_launch(
                    vx, vy, ids, dst, type_dst, ncols_x, nrows_x, nchannels_y_fd,
                    stride_row_x, stride_col_y, stride_col_dst,
                    stride_channel_x, stride_channel_y, stride_channel_dst,
                    ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
                return;
            }
        }
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    const bool has_fusion = mmvq_has_fusion(fusion);
    GGML_ASSERT((ncols_dst == 1 || !has_fusion) && "fusion only supported for ncols_dst=1");

    // Avoid compiling a second GB10 kernel for types whose block width does not change.
    static constexpr bool can_halve_iters =
        calc_nwarps(type, 1, MMVQ_PARAMETERS_GB10, false, true) != calc_nwarps(type, 1, MMVQ_PARAMETERS_GB10);
    const bool small_k     = ncols_dst == 1 && should_use_small_k(1);
    const bool halve_iters = ncols_dst == 1 && can_halve_iters && !small_k && should_halve_iters();

    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb    = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const bool shared_expert = ncols_dst == 1 && fusion.shared_up != nullptr;
    const dim3 block_nums((int64_t(nrows_x) + rpb - 1) / rpb, nchannels_dst + shared_expert, nsamples_dst);
    const dim3 block_dims(warp_size, nwarps);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);

    const auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
    };

    if (ncols_dst == 1) {
        if constexpr (type == GGML_TYPE_Q6_K) {
            if (table_id == MMVQ_PARAMETERS_MAXWELL && !small_k && !halve_iters &&
                warp_size == 32 && ids == nullptr &&
                (type_dst == GGML_TYPE_F32 || type_dst == GGML_TYPE_BF16) &&
                fusion.gate == nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
                fusion.x_scale == nullptr && fusion.gate_scale == nullptr && fusion.shared_up == nullptr &&
                nwarps == 1 && rpb == 4 &&
                (ncols_x % QK_K) == 0 && ((ncols_x / QK_K) % 2) == 0 && ncols_x >= 2 * QK_K &&
                (nrows_x % 4) == 0 && nrows_dst == nrows_x &&
                (stride_row_x % 2) == 0 &&
                (nchannels_dst == 1 || (stride_channel_x % 2) == 0) &&
                (nsamples_dst == 1 || (stride_sample_x % 2) == 0) &&
                (((uintptr_t) vx) & 3) == 0) {
                ggml_cuda_kernel_launch(mul_mat_vec_q_q6k_maxwell<4>, launch_params,
                    vx, vy, dst, type_dst, ncols_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                return;
            }
        }
        if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
            if (table_id == MMVQ_PARAMETERS_MAXWELL && !small_k && !halve_iters &&
                warp_size == 32 && ids == nullptr &&
                (type_dst == GGML_TYPE_F32 || type_dst == GGML_TYPE_BF16) &&
                fusion.gate == nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
                fusion.x_scale == nullptr && fusion.gate_scale == nullptr && fusion.shared_up == nullptr &&
                nwarps == 1 && rpb == 4 &&
                (ncols_x % QK_K) == 0 && ((ncols_x / QK_K) % 2) == 0 && ncols_x >= 2 * QK_K &&
                (nrows_x % 4) == 0 && nrows_dst == nrows_x &&
                (((uintptr_t) vx) & 3) == 0) {
                ggml_cuda_kernel_launch(mul_mat_vec_q_q45k_maxwell<type == GGML_TYPE_Q5_K ? 1 : 0, 4>, launch_params,
                    vx, vy, dst, type_dst, ncols_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                return;
            }
        }
        if constexpr (type == GGML_TYPE_Q8_0) {
            static const bool q80_maxwell_enabled = getenv("GGML_CUDA_Q8_0_MAXWELL") != nullptr;
            if (q80_maxwell_enabled && table_id == MMVQ_PARAMETERS_MAXWELL && !small_k && !halve_iters &&
                warp_size == 32 && ids == nullptr &&
                (type_dst == GGML_TYPE_F32 || type_dst == GGML_TYPE_BF16) &&
                fusion.gate == nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
                fusion.x_scale == nullptr && fusion.gate_scale == nullptr && fusion.shared_up == nullptr &&
                nwarps == 1 && rpb == 4 &&
                (ncols_x % (4 * QK8_0)) == 0 && ncols_x >= 4 * QK8_0 &&
                (stride_row_x % 4) == 0 &&
                (nchannels_dst == 1 || (stride_channel_x % 4) == 0) &&
                (nsamples_dst == 1 || (stride_sample_x % 4) == 0) &&
                (((uintptr_t) vx) & 7) == 0 && (((uintptr_t) vy) & 3) == 0) {
                ggml_cuda_kernel_launch(mul_mat_vec_q_q80_maxwell<4>, launch_params,
                    vx, vy, dst, type_dst, ncols_x, nrows_x, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                return;
            }
        }
        if constexpr (type == GGML_TYPE_IQ3_S) {
            if (table_id == MMVQ_PARAMETERS_MAXWELL && !small_k && !halve_iters &&
                warp_size == 32 && (type_dst == GGML_TYPE_F32 || type_dst == GGML_TYPE_BF16) &&
                fusion.gate == nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
                fusion.x_scale == nullptr && fusion.gate_scale == nullptr && fusion.shared_up == nullptr &&
                nwarps == 1 && rpb == 4 &&
                (ncols_x % QK_K) == 0 && ncols_x >= QK_K &&
                (nrows_x % 4) == 0 && nrows_dst == nrows_x &&
                (((uintptr_t) vx) & 1) == 0 && (((uintptr_t) vy) & 3) == 0) {
                mul_mat_vec_q_iq3s_maxwell_launch(
                    vx, vy, ids, dst, type_dst, ncols_x, stride_row_x,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, nchannels_y_fd,
                    has_ids, launch_params);
                return;
            }
        }
        const auto launch_single = [&](auto fusion_tag) {
            constexpr bool fused = decltype(fusion_tag)::value;
            if (small_k) {
                launch(mul_mat_vec_q<type, 1, fused, true>);
            } else if (halve_iters) {
                launch(mul_mat_vec_q<type, 1, fused, false, can_halve_iters>);
            } else {
                launch(mul_mat_vec_q<type, 1, fused>);
            }
        };
        if (has_fusion) {
            launch_single(std::true_type{});
        } else {
            launch_single(std::false_type{});
        }
        return;
    }

    if (table_id == MMVQ_PARAMETERS_MAXWELL && type == GGML_TYPE_Q6_K && !has_ids &&
            ncols_dst >= 2 && ncols_dst <= 16 &&
            fusion.gate == nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
            fusion.x_scale == nullptr && fusion.gate_scale == nullptr && fusion.shared_up == nullptr) {
        mul_mat_vec_q_q6k_maxwell_multi_launch(
            vx, vy, dst, type_dst, ncols_x, nrows_x, nrows_dst,
            stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio_fd, sample_ratio_fd,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            stride_sample_x, stride_sample_y, stride_sample_dst,
            nchannels_dst, nsamples_dst, ncols_dst, stream);
        return;
    }

    // 2 and 4 columns: +8 %, +9 %. 8 columns: -4 %, so the stock kernel keeps them.
    if (table_id == MMVQ_PARAMETERS_MAXWELL && type == GGML_TYPE_Q4_K && !has_ids &&
            ncols_dst >= 2 && ncols_dst <= 4 && (ncols_x % QK_K) == 0 &&
            (type_dst == GGML_TYPE_F32 || type_dst == GGML_TYPE_BF16) &&
            fusion.gate == nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
            fusion.x_scale == nullptr && fusion.gate_scale == nullptr && fusion.shared_up == nullptr &&
            (((uintptr_t) vx) & 3) == 0 && (((uintptr_t) vy) & 3) == 0) {
        mul_mat_vec_q_q4k_maxwell_multi_launch(
            vx, vy, dst, type_dst, ncols_x, nrows_x, nrows_dst,
            stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio_fd, sample_ratio_fd,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            stride_sample_x, stride_sample_y, stride_sample_dst,
            nchannels_dst, nsamples_dst, ncols_dst, stream);
        return;
    }

    // Q5_K: 2..4 columns only, wider batches stay on the stock kernel until measured.
    if (table_id == MMVQ_PARAMETERS_MAXWELL && type == GGML_TYPE_Q5_K && !has_ids &&
            ncols_dst >= 2 && ncols_dst <= 4 && (ncols_x % QK_K) == 0 &&
            (type_dst == GGML_TYPE_F32 || type_dst == GGML_TYPE_BF16) &&
            fusion.gate == nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
            fusion.x_scale == nullptr && fusion.gate_scale == nullptr && fusion.shared_up == nullptr &&
            (((uintptr_t) vx) & 3) == 0 && (((uintptr_t) vy) & 3) == 0) {
        mul_mat_vec_q_q5k_maxwell_multi_launch(
            vx, vy, dst, type_dst, ncols_x, nrows_x, nrows_dst,
            stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio_fd, sample_ratio_fd,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            stride_sample_x, stride_sample_y, stride_sample_dst,
            nchannels_dst, nsamples_dst, ncols_dst, stream);
        return;
    }

    static const bool q80_maxwell_multi_enabled = getenv("GGML_CUDA_Q8_0_MAXWELL") != nullptr;
    if (q80_maxwell_multi_enabled && table_id == MMVQ_PARAMETERS_MAXWELL && type == GGML_TYPE_Q8_0 && !has_ids &&
            ncols_dst >= 2 && ncols_dst <= 8 &&
            (ncols_x % (4 * QK8_0)) == 0 && ncols_x >= 4 * QK8_0 &&
            (stride_row_x % 4) == 0 &&
            (nchannels_dst == 1 || (stride_channel_x % 4) == 0) &&
            (nsamples_dst == 1 || (stride_sample_x % 4) == 0) &&
            (type_dst == GGML_TYPE_F32 || type_dst == GGML_TYPE_BF16) &&
            fusion.gate == nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
            fusion.x_scale == nullptr && fusion.gate_scale == nullptr && fusion.shared_up == nullptr &&
            (((uintptr_t) vx) & 7) == 0 && (((uintptr_t) vy) & 3) == 0) {
        mul_mat_vec_q_q80_maxwell_multi_launch(
            vx, vy, dst, type_dst, ncols_x, nrows_x, nrows_dst,
            stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio_fd, sample_ratio_fd,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            stride_sample_x, stride_sample_y, stride_sample_dst,
            nchannels_dst, nsamples_dst, ncols_dst, stream);
        return;
    }

    switch (ncols_dst) {
        case 2: launch(mul_mat_vec_q<type, 2, false>); break;
        case 3: launch(mul_mat_vec_q<type, 3, false>); break;
        case 4: launch(mul_mat_vec_q<type, 4, false>); break;
        case 5: launch(mul_mat_vec_q<type, 5, false>); break;
        case 6: launch(mul_mat_vec_q<type, 6, false>); break;
        case 7: launch(mul_mat_vec_q<type, 7, false>); break;
        case 8: launch(mul_mat_vec_q<type, 8, false>); break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    void          *  dst_d =                           dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == dst->type && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            // F32, or BF16 for a BF16 result without ids and gate (e.g. the residual of MUL_MAT + ADD)
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32 ||
                (fusion->x_bias->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16 && !ids && !fusion->gate));
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias      = fusion->x_bias->data;
            fusion_local.x_bias_type = fusion->x_bias->type;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    // [TAG_CONVERT_SCRATCH] the producer of src1 may have written the q8_1 rows already
    const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    if (src1_q8_1_d == nullptr) {
        src1_q8_1.alloc(ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1);
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        src1_q8_1_d = src1_q8_1.get();
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_d, ids_d, fusion_local, dst_d, dst->type, ne00,
        ne01,              ncols_dst,     ne0, s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, GGML_TYPE_F32, ne00, row_diff, src1_ncols, row_diff, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
