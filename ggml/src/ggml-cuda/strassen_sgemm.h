// Strassen-Winograd FP32 GEMM over cuBLAS sgemm for Maxwell/Pascal.
// Layout matches llama.cpp's mul_mat cuBLAS call:
//   A is stored row-major M x K (column-major K x M, lda >= K), op(A) = T
//   B is stored column-major K x N (ldb >= K), op(B) = N
//   C is stored column-major M x N (ldc >= M)
//   C = A^T_colmajor * B, i.e. math C[m,n] = sum_k A[m,k] * B[k,n].
#pragma once
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstddef>

struct StrassenA {
    float * d = nullptr;
    size_t cap = 0; // floats
};

// Memory needed for cached A block sums (extra copy of weights = 1.0x M*K for 1 level,
// 2.75x M*K for 2 levels). Returns 0 for levels == 0.
size_t strassen_a_floats(int M, int K, int levels);

// Prepare cached A sums for a fixed weight matrix. Run once per weight, then call
// strassen_sgemm_cached for every batch. The matrix must not change afterwards.
void strassen_prepare_a(cublasHandle_t handle, cudaStream_t stream,
                        const float * A, int lda, int M, int K, int levels,
                        float * cache, bool a_colmajor = false);

// Scratch memory for one call (does not include the A cache).
size_t strassen_scratch_floats(int M, int N, int K, int levels, bool a_cached);

// Compute C = A * B with `levels` levels of Strassen-Winograd.
// If cache != nullptr it must hold the result of strassen_prepare_a for this A/lda/M/K.
// If cache == nullptr, the A sums are recomputed into scratch on every call.
// a_colmajor=true means A is stored column-major M x K (element (r,c) at c*lda+r, as
// produced by the cached transposed F32 weight path in mm.cu) instead of row-major M x K.
void strassen_sgemm(cublasHandle_t handle, cudaStream_t stream,
                    int M, int N, int K,
                    const float * A, int lda,
                    const float * B, int ldb,
                    float * C, int ldc,
                    float * scratch, int levels, const float * cache, bool a_colmajor = false);
