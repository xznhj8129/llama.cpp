#include "strassen_sgemm.h"
#include "strassen_coeff.h"
#include <cstdio>
#include <cstdlib>
#include <algorithm>

#ifndef STRASSEN_CHECK
#define STRASSEN_CHECK(x) do { cublasStatus_t _s = (x); if (_s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cublas error %d at %s:%d\n", (int) _s, __FILE__, __LINE__); abort(); } } while (0)
#endif

// Leading-dimension padding for the batched cuBLAS calls.  With 32 float pad the
// batched NN/NT kernels run at ~2.9-3.0 T multiply-add/s on the M6000 instead
// of ~2.1-2.5 T with unpadded strides.
static constexpr int PAD = 32;


// ---------------------------------------------------------------- kernels

// Source A row-major M x K (row stride lda), halves m x k.
// Writes the 7 Winograd A operands as column-major m x k matrices (opA=N layout)
// with leading dimension lda_out and batch stride stride_out.
__global__ void k_prep_a_rowmajor(const float * __restrict__ A, int lda,
                                  int m, int k,
                                  float * __restrict__ out, int lda_out, size_t stride_out) {
    __shared__ float sm[4][32][33];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int r0 = blockIdx.y * 32;
    const int c0 = blockIdx.x * 32;
    for (int rr = ty; rr < 32; rr += 16) {
        const int r = r0 + rr;
        const int c = c0 + tx;
        if (r < m && c < k) {
            const float * p11 = A;
            const float * p12 = A + k;
            const float * p21 = A + (size_t) m * lda;
            const float * p22 = p21 + k;
            const size_t off = (size_t) r * lda + c;
            sm[0][rr][tx] = p11[off];
            sm[1][rr][tx] = p12[off];
            sm[2][rr][tx] = p21[off];
            sm[3][rr][tx] = p22[off];
        }
    }
    __syncthreads();
    for (int cc = ty; cc < 32; cc += 16) {
        const int r = r0 + tx;
        const int c = c0 + cc;
        if (r < m && c < k) {
            const float a00 = sm[0][tx][cc];
            const float a01 = sm[1][tx][cc];
            const float a10 = sm[2][tx][cc];
            const float a11 = sm[3][tx][cc];
            const size_t o = (size_t) c * lda_out + r;
            out[(size_t) 0 * stride_out + o] = a00;
            out[(size_t) 1 * stride_out + o] = a01;
            out[(size_t) 2 * stride_out + o] = a00 + a01 - a10 - a11;
            out[(size_t) 3 * stride_out + o] = a11;
            out[(size_t) 4 * stride_out + o] = a10 + a11;
            out[(size_t) 5 * stride_out + o] = -a00 + a10 + a11;
            out[(size_t) 6 * stride_out + o] = a00 - a10;
        }
    }
}

// Source A column-major M x K (element (r,c) at c*lda + r; the cached transposed F32 weights use lda = M).
// Writes the same 7 Winograd A operands as k_prep_a_rowmajor. Threads read along r so loads are coalesced.
__global__ void k_prep_a_colmajor_src(const float * __restrict__ A, int lda,
                                      int m, int k,
                                      float * __restrict__ out, int lda_out, size_t stride_out) {
    __shared__ float sm[4][32][33];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int r0 = blockIdx.y * 32;
    const int c0 = blockIdx.x * 32;
    for (int cc = ty; cc < 32; cc += 16) {
        const int r = r0 + tx;
        const int c = c0 + cc;
        if (r < m && c < k) {
            const float * p11 = A + (size_t) c * lda + r;
            const float * p12 = p11 + (size_t) k * lda;
            const float * p21 = p11 + m;
            const float * p22 = p12 + m;
            sm[0][tx][cc] = *p11;
            sm[1][tx][cc] = *p12;
            sm[2][tx][cc] = *p21;
            sm[3][tx][cc] = *p22;
        }
    }
    __syncthreads();
    for (int cc = ty; cc < 32; cc += 16) {
        const int r = r0 + tx;
        const int c = c0 + cc;
        if (r < m && c < k) {
            const float a00 = sm[0][tx][cc];
            const float a01 = sm[1][tx][cc];
            const float a10 = sm[2][tx][cc];
            const float a11 = sm[3][tx][cc];
            const size_t o = (size_t) c * lda_out + r;
            out[(size_t) 0 * stride_out + o] = a00;
            out[(size_t) 1 * stride_out + o] = a01;
            out[(size_t) 2 * stride_out + o] = a00 + a01 - a10 - a11;
            out[(size_t) 3 * stride_out + o] = a11;
            out[(size_t) 4 * stride_out + o] = a10 + a11;
            out[(size_t) 5 * stride_out + o] = -a00 + a10 + a11;
            out[(size_t) 6 * stride_out + o] = a00 - a10;
        }
    }
}

// Source is an array of outer_count column-major M1 x K1 matrices (ld_src,
// stride_src) already in opA=N layout. Splits each into halves m2 x k2 and
// writes 7 Winograd operands per source matrix (49 total) into out.
__global__ void k_prep_a_colmajor(const float * __restrict__ src, int ld_src, size_t stride_src,
                                  float * __restrict__ out, int m2, int k2,
                                  int lda_out, size_t stride_out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= m2 || c >= k2) return;
    const int outer = blockIdx.z;
    const float * s = src + (size_t) outer * stride_src;
    const size_t o00 = (size_t) c * ld_src + r;
    const float a00 = s[o00];
    const float a01 = s[o00 + (size_t) k2 * ld_src];
    const float a10 = s[o00 + m2];
    const float a11 = s[o00 + m2 + (size_t) k2 * ld_src];
    const size_t o = (size_t) c * lda_out + r;
    const int b0 = outer * 7;
    out[(size_t) (b0 + 0) * stride_out + o] = a00;
    out[(size_t) (b0 + 1) * stride_out + o] = a01;
    out[(size_t) (b0 + 2) * stride_out + o] = a00 + a01 - a10 - a11;
    out[(size_t) (b0 + 3) * stride_out + o] = a11;
    out[(size_t) (b0 + 4) * stride_out + o] = a10 + a11;
    out[(size_t) (b0 + 5) * stride_out + o] = -a00 + a10 + a11;
    out[(size_t) (b0 + 6) * stride_out + o] = a00 - a10;
}

// Source B column-major K x N (ldb), halves k x n. One-level 7 B operands in
// opB=N layout (column-major k x n, ldb_out, stride_out).
__global__ void k_prep_b_1level(const float * __restrict__ B, int ldb, int k, int n,
                                float * __restrict__ out, int ldb_out, size_t stride_out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= k || j >= n) return;
    const size_t o00 = (size_t) j * ldb + i;
    const float b00 = B[o00];
    const float b01 = B[o00 + (size_t) n * ldb];
    const float b10 = B[o00 + k];
    const float b11 = B[o00 + k + (size_t) n * ldb];
    const size_t o = (size_t) j * ldb_out + i;
    out[(size_t) 0 * stride_out + o] = b00;
    out[(size_t) 1 * stride_out + o] = b10;
    out[(size_t) 2 * stride_out + o] = b11;
    out[(size_t) 3 * stride_out + o] = b00 - b01 - b10 + b11;
    out[(size_t) 4 * stride_out + o] = b01 - b00;
    out[(size_t) 5 * stride_out + o] = b00 - b01 + b11;
    out[(size_t) 6 * stride_out + o] = b11 - b01;
}

// Two-level B operands: 49 batches from the 4x4 grid of base blocks of size k4 x n4.
__global__ void k_prep_b_2level(const float * __restrict__ B, int ldb, int k4, int n4,
                                float * __restrict__ out, int ldb_out, size_t stride_out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= k4 || c >= n4) return;
    float base[16];
#pragma unroll
    for (int R = 0; R < 4; ++R) {
#pragma unroll
        for (int C = 0; C < 4; ++C) {
            base[R * 4 + C] = B[(size_t) (R * k4 + r) + (size_t) (C * n4 + c) * ldb];
        }
    }
    const size_t o = (size_t) c * ldb_out + r;
#pragma unroll 1
    for (int b = 0; b < 49; ++b) {
        float s = 0.0f;
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            const signed char cc = COEF_B2[b][q];
            if (cc == 1) s += base[q];
            else if (cc == -1) s -= base[q];
        }
        out[(size_t) b * stride_out + o] = s;
    }
}

// Combines 7 P blocks (column-major m x n, leading dim ldcP, batch stride strideP)
// into the 4 quadrants of C (column-major M x N, ldc).
__global__ void k_combine1(const float * __restrict__ P, int ldcP, size_t strideP,
                           float * __restrict__ C, int ldc, int m, int n) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= m || c >= n) return;
    const size_t idx = (size_t) c * ldcP + r;
    const float p1 = P[idx];
    const float p2 = P[idx + 1 * strideP];
    const float p3 = P[idx + 2 * strideP];
    const float p4 = P[idx + 3 * strideP];
    const float p5 = P[idx + 4 * strideP];
    const float p6 = P[idx + 5 * strideP];
    const float p7 = P[idx + 6 * strideP];
    const float u1 = p1 + p2;
    const float u2 = p1 + p6;
    const float u3 = u2 + p7;
    const float u4 = u2 + p5;
    const float u5 = u4 + p3;
    const float u6 = u3 - p4;
    const float u7 = u3 + p5;
    const size_t co = (size_t) c * ldc + r;
    C[co]                                = u1;
    C[co + (size_t) n * ldc]             = u5;
    C[co + m]                            = u6;
    C[co + (size_t) n * ldc + m]         = u7;
}

// Two-level combine: reads the 49 sub-P blocks for one sub-quadrant QS and writes
// the four top-level C quadrants. Sparse Winograd output coefficients are compile-time.
template<int QS>
__global__ void k_combine2(const float * __restrict__ P, int ldp, size_t strideP,
                           float * __restrict__ C, int ldc, int m4, int n4) {
    constexpr int OUT_N[4] = {2, 4, 4, 4};
    constexpr int OUT_IDX[4][4] = {
        {0, 1, 0, 0},
        {0, 2, 4, 5},
        {0, 3, 5, 6},
        {0, 4, 5, 6},
    };
    constexpr int OUT_SGN[4][4] = {
        { 1, 1, 1, 1},
        { 1, 1, 1, 1},
        { 1,-1, 1, 1},
        { 1, 1, 1, 1},
    };
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= m4 || c >= n4) return;
    const size_t idx = (size_t) c * ldp + r;
    float top[7];
#pragma unroll
    for (int i = 0; i < 7; ++i) {
        float s = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (q < OUT_N[QS]) {
                const int j = OUT_IDX[QS][q];
                const float v = P[(size_t) (i * 7 + j) * strideP + idx];
                s += (float) OUT_SGN[QS][q] * v;
            }
        }
        top[i] = s;
    }
    const int qsr = QS >> 1, qsc = QS & 1;
#pragma unroll
    for (int qf = 0; qf < 4; ++qf) {
        float v = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (q < OUT_N[qf]) {
                v += (float) OUT_SGN[qf][q] * top[OUT_IDX[qf][q]];
            }
        }
        const int row0 = (((qf >> 1) << 1) + qsr) * m4;
        const int col0 = (((qf & 1) << 1) + qsc) * n4;
        C[(size_t) (col0 + c) * ldc + (row0 + r)] = v;
    }
}

// ---------------------------------------------------------------- helpers

static inline int effective_levels(int M, int N, int K, int levels) {
    int lv = levels;
    while (lv > 0) {
        const int d = 1 << lv;
        if ((M % d) || (N % d) || (K % d)) { --lv; continue; }
        if (std::min(M, std::min(N, K)) / d < 64) { --lv; continue; }
        break;
    }
    return lv;
}

static inline int prep_levels(int M, int K, int levels) {
    int lv = levels;
    while (lv > 0) {
        const int d = 1 << lv;
        if ((M % d) || (K % d)) { --lv; continue; }
        if (std::min(M, K) / d < 64) { --lv; continue; }
        break;
    }
    return lv;
}

static inline size_t a1_stride(int M, int K) {
    return (size_t) (M / 2 + PAD) * (K / 2);
}
static inline size_t a2_stride(int M, int K) {
    return (size_t) (M / 4 + PAD) * (K / 4);
}
static inline size_t b1_stride(int K, int N) {
    return (size_t) (K / 2 + PAD) * (N / 2);
}
static inline size_t b2_stride(int K, int N) {
    return (size_t) (K / 4 + PAD) * (N / 4);
}
static inline size_t p1_stride(int M, int N) {
    return (size_t) (M / 2 + PAD) * (N / 2);
}
static inline size_t p2_stride(int M, int N) {
    return (size_t) (M / 4 + PAD) * (N / 4);
}

static inline void launch_prep_a_rowmajor(const float * A, int lda, float * out,
                                          int M, int K, cudaStream_t stream, bool a_colmajor = false) {
    const int m = M / 2, k = K / 2;
    dim3 blk(32, 16);
    dim3 grd((k + 31) / 32, (m + 31) / 32);
    const int lda_out = m + PAD;
    const size_t stride = (size_t) lda_out * k;
    if (a_colmajor) {
        k_prep_a_colmajor_src<<<grd, blk, 0, stream>>>(A, lda, m, k, out, lda_out, stride);
    } else {
        k_prep_a_rowmajor<<<grd, blk, 0, stream>>>(A, lda, m, k, out, lda_out, stride);
    }
}

static inline void launch_prep_a_colmajor(const float * src, int ld_src, size_t stride_src,
                                          float * out, int M, int K, cudaStream_t stream) {
    const int m2 = M / 4, k2 = K / 4;
    dim3 blk(32, 8);
    dim3 grd((m2 + 31) / 32, (k2 + 7) / 8, 7);
    const int lda_out = m2 + PAD;
    const size_t stride = (size_t) lda_out * k2;
    k_prep_a_colmajor<<<grd, blk, 0, stream>>>(src, ld_src, stride_src, out, m2, k2,
                                               lda_out, stride);
}

static inline void launch_prep_b1(const float * B, int ldb, float * out,
                                  int K, int N, cudaStream_t stream) {
    const int k = K / 2, n = N / 2;
    dim3 blk(32, 8);
    dim3 grd((k + 31) / 32, (n + 7) / 8);
    const int ldb_out = k + PAD;
    const size_t stride = (size_t) ldb_out * n;
    k_prep_b_1level<<<grd, blk, 0, stream>>>(B, ldb, k, n, out, ldb_out, stride);
}

static inline void launch_prep_b2(const float * B, int ldb, float * out,
                                  int K, int N, cudaStream_t stream) {
    const int k4 = K / 4, n4 = N / 4;
    dim3 blk(32, 8);
    dim3 grd((k4 + 31) / 32, (n4 + 7) / 8);
    const int ldb_out = k4 + PAD;
    const size_t stride = (size_t) ldb_out * n4;
    k_prep_b_2level<<<grd, blk, 0, stream>>>(B, ldb, k4, n4, out, ldb_out, stride);
}

static inline void launch_combine1(const float * P, float * C, int ldc,
                                   int M, int N, cudaStream_t stream) {
    const int m = M / 2, n = N / 2;
    const int ldcP = m + PAD;
    const size_t stride = (size_t) ldcP * n;
    dim3 blk(32, 8);
    dim3 grd((m + 31) / 32, (n + 7) / 8);
    k_combine1<<<grd, blk, 0, stream>>>(P, ldcP, stride, C, ldc, m, n);
}

static inline void launch_combine2(const float * P, float * C, int ldc,
                                   int M, int N, cudaStream_t stream) {
    const int m4 = M / 4, n4 = N / 4;
    const int ldp = m4 + PAD;
    const size_t stride = (size_t) ldp * n4;
    dim3 blk(32, 8);
    dim3 grd((m4 + 31) / 32, (n4 + 7) / 8);
    k_combine2<0><<<grd, blk, 0, stream>>>(P, ldp, stride, C, ldc, m4, n4);
    k_combine2<1><<<grd, blk, 0, stream>>>(P, ldp, stride, C, ldc, m4, n4);
    k_combine2<2><<<grd, blk, 0, stream>>>(P, ldp, stride, C, ldc, m4, n4);
    k_combine2<3><<<grd, blk, 0, stream>>>(P, ldp, stride, C, ldc, m4, n4);
}

// ---------------------------------------------------------------- public API

size_t strassen_a_floats(int M, int K, int levels) {
    const int pl = prep_levels(M, K, levels);
    if (pl == 0) return 0;
    const size_t a1 = 7 * a1_stride(M, K);
    if (pl == 1) return a1;
    return 49 * a2_stride(M, K) + a1;
}

size_t strassen_scratch_floats(int M, int N, int K, int levels, bool a_cached) {
    const int rl = effective_levels(M, N, K, levels);
    if (rl == 0) return 0;
    if (rl == 1) {
        size_t f = 7 * b1_stride(K, N) + 7 * p1_stride(M, N);
        if (!a_cached) f += 7 * a1_stride(M, K);
        return f;
    }
    size_t f = 49 * b2_stride(K, N) + 49 * p2_stride(M, N);
    if (!a_cached) f += 49 * a2_stride(M, K) + 7 * a1_stride(M, K);
    return f;
}

void strassen_prepare_a(cublasHandle_t, cudaStream_t stream,
                        const float * A, int lda, int M, int K, int levels,
                        float * cache, bool a_colmajor) {
    const int pl = prep_levels(M, K, levels);
    if (pl == 0) return;
    if (pl == 1) {
        launch_prep_a_rowmajor(A, lda, cache, M, K, stream, a_colmajor);
        return;
    }
    const size_t a1s = a1_stride(M, K);
    float * a7 = cache + 49 * a2_stride(M, K);
    launch_prep_a_rowmajor(A, lda, a7, M, K, stream, a_colmajor);
    launch_prep_a_colmajor(a7, M / 2 + PAD, a1s, cache, M, K, stream);
}

void strassen_sgemm(cublasHandle_t handle, cudaStream_t stream,
                    int M, int N, int K,
                    const float * A, int lda,
                    const float * B, int ldb,
                    float * C, int ldc,
                    float * scratch, int levels, const float * cache, bool a_colmajor) {
    const int rl = effective_levels(M, N, K, levels);
    const float alpha = 1.0f, beta = 0.0f;
    if (rl == 0) {
        STRASSEN_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K,
            &alpha, A, lda, B, ldb, &beta, C, ldc));
        return;
    }

    const int pl = prep_levels(M, K, levels);
    const float * a7_cache = nullptr;
    const float * a49_cache = nullptr;
    if (cache) {
        if (pl == 2) {
            a49_cache = cache;
            a7_cache = cache + 49 * a2_stride(M, K);
        } else if (pl == 1) {
            a7_cache = cache;
        }
    }

    float * sp = scratch;

    if (rl == 1) {
        const int m = M / 2, n = N / 2, k = K / 2;
        const size_t a1s = a1_stride(M, K);
        const size_t b1s = b1_stride(K, N);
        const size_t p1s = p1_stride(M, N);
        const float * aops;
        if (a7_cache) {
            aops = a7_cache;
        } else {
            float * a7 = sp; sp += 7 * a1s;
            launch_prep_a_rowmajor(A, lda, a7, M, K, stream, a_colmajor);
            aops = a7;
        }
        float * bops = sp; sp += 7 * b1s;
        float * pops = sp; sp += 7 * p1s;
        launch_prep_b1(B, ldb, bops, K, N, stream);
        STRASSEN_CHECK(cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N,
            m, n, k, &alpha, aops, m + PAD, a1s, bops, k + PAD, b1s,
            &beta, pops, m + PAD, p1s, 7));
        launch_combine1(pops, C, ldc, M, N, stream);
        return;
    }

    // rl == 2
    const int m4 = M / 4, n4 = N / 4, k4 = K / 4;
    const size_t a2s = a2_stride(M, K);
    const size_t b2s = b2_stride(K, N);
    const size_t p2s = p2_stride(M, N);
    const float * aops;
    if (a49_cache) {
        aops = a49_cache;
    } else {
        float * a7 = sp; sp += 7 * a1_stride(M, K);
        float * a49 = sp; sp += 49 * a2s;
        launch_prep_a_rowmajor(A, lda, a7, M, K, stream, a_colmajor);
        launch_prep_a_colmajor(a7, M / 2 + PAD, a1_stride(M, K), a49, M, K, stream);
        aops = a49;
    }
    float * bops = sp; sp += 49 * b2s;
    float * pops = sp; sp += 49 * p2s;
    launch_prep_b2(B, ldb, bops, K, N, stream);
    STRASSEN_CHECK(cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N,
        m4, n4, k4, &alpha, aops, m4 + PAD, a2s, bops, k4 + PAD, b2s,
        &beta, pops, m4 + PAD, p2s, 49));
    launch_combine2(pops, C, ldc, M, N, stream);
}
