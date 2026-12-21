#include "common-arch.cuh"
#include "common-context.cuh"
#include "mm.cuh"
#include "convert.cuh"
#include "dequantize.cuh"
#include "fp8.cuh"
#include "fusion.cuh"
#include "fwht.cuh"
#include "getrows.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "strassen_sgemm.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>

struct ggml_cuda_f32_weight_cache_entry {
    void * dst;
    const void * src;
    size_t src_bytes;
    int device;
    ggml_type type;
    int64_t ne[4];
    size_t nb[4];
    bool transposed;
    int64_t lda;
};

struct ggml_cuda_f32_weight_cache_use {
    const float * ptr = nullptr;
    bool transposed = false;
    int64_t lda = 0;
};

struct ggml_cuda_strassen_a_entry {
    float * a_cache;
    const void * src;
    size_t src_bytes;
    int device;
    int64_t ne0;
    int64_t ne1;
};
static std::mutex g_strassen_a_mutex;
static std::unordered_map<const void *, ggml_cuda_strassen_a_entry> g_strassen_a_cache;
static size_t g_strassen_a_bytes = 0;
#ifndef GGML_CUDA_STRASSEN_A_RESERVE_MB
#define GGML_CUDA_STRASSEN_A_RESERVE_MB 1024
#endif
#ifndef GGML_CUDA_STRASSEN_A_MAX_MB
#define GGML_CUDA_STRASSEN_A_MAX_MB 4096
#endif

static std::mutex g_f32_weight_cache_mutex;
static std::unordered_map<const void *, ggml_cuda_f32_weight_cache_entry> g_f32_weight_cache;

#if defined(__CUDA_ARCH__) || defined(__CUDACC__)
// Dequantize Q6_K rows directly into a column-major (transposed) F32 weight layout with padded leading dimension.
// One CTA handles 32 output rows x 256 K values, staging the dequantized tile in shared memory for coalesced stores.
template <typename dst_t>
static __global__ void k_dequant_q6_K_transpose(
        const void * __restrict__ vx, dst_t * __restrict__ dst,
        const int64_t M, const int64_t K, const int64_t lda, const int64_t row_stride_blocks) {
    __shared__ dst_t tile[32][257];

    const int64_t m0 = (int64_t) blockIdx.x * 32;
    const int64_t kb = blockIdx.y;
    const int tid = threadIdx.x;
    const int grp = tid >> 6;   // 4 groups of 64 threads, one Q6_K block per group
    const int t64 = tid & 63;

#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int row = it * 4 + grp;
        if (m0 + row < M) {
            dequantize_q6_K<dst_t>(vx, (m0 + row) * row_stride_blocks + kb, &tile[row][0], t64);
        }
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int k = warp; k < QK_K; k += 8) {
        if (m0 + lane < M) {
            dst[(kb * QK_K + k) * lda + (m0 + lane)] = tile[lane][k];
        }
    }
    GGML_UNUSED(K);
}
#endif

#ifndef GGML_CUDA_F32_CACHE_LD_PAD
#define GGML_CUDA_F32_CACHE_LD_PAD 0
#endif

void ggml_cuda_f32_weight_cache_invalidate(const void * base, size_t size) {
    if (base == nullptr || size == 0) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(g_strassen_a_mutex);
        if (!g_strassen_a_cache.empty()) {
            const char * lo = (const char *) base;
            const char * hi = lo + size;
            for (auto it = g_strassen_a_cache.begin(); it != g_strassen_a_cache.end(); ) {
                const char * src = (const char *) it->second.src;
                const char * src_hi = src + it->second.src_bytes;
                if (src < hi && src_hi > lo) {
                    g_strassen_a_bytes -= strassen_a_floats((int) it->second.ne0, (int) it->second.ne1, 1) * sizeof(float);
                    CUDA_CHECK(cudaFree(it->second.a_cache));
                    it = g_strassen_a_cache.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }
    std::lock_guard<std::mutex> lock(g_f32_weight_cache_mutex);
    if (g_f32_weight_cache.empty()) {
        return;
    }
    const char * lo = (const char *) base;
    const char * hi = lo + size;
    int prev_device = -1;
    for (auto it = g_f32_weight_cache.begin(); it != g_f32_weight_cache.end(); ) {
        const char * src = (const char *) it->second.src;
        const char * src_hi = src + it->second.src_bytes;
        if (src < hi && src_hi > lo) {
            if (prev_device < 0) {
                CUDA_CHECK(cudaGetDevice(&prev_device));
            }
            CUDA_CHECK(cudaSetDevice(it->second.device));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaFree(it->second.dst));
            it = g_f32_weight_cache.erase(it);
        } else {
            ++it;
        }
    }
    if (prev_device >= 0) {
        CUDA_CHECK(cudaSetDevice(prev_device));
    }
}

// The cache must leave VRAM for the K/V cache, compute buffers and the pool: without a reserve a large model fills the card and aborts.
static bool ggml_cuda_f32_weight_cache_has_room(size_t need) {
    constexpr size_t reserve = 2048ull * 1024 * 1024;
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    return free_b >= need + reserve;
}

static ggml_cuda_f32_weight_cache_use ggml_cuda_f32_weight_cache_get(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, to_fp32_cuda_t convert_func, cudaStream_t stream,
        bool allow_transposed) {
    ggml_cuda_f32_weight_cache_use use;
    if (convert_func == nullptr) {
        return use;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc >= GGML_CUDA_CC_PASCAL) {
        return use;
    }
    if (src0->buffer == nullptr ||
            ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            src0->view_src != nullptr || !ggml_is_contiguously_allocated(src0)) {
        return use;
    }

    const bool can_transpose = allow_transposed && src0->type == GGML_TYPE_Q6_K &&
        src0->ne[0] % QK_K == 0 && src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src0->nb[0] == ggml_type_size(src0->type);

    std::lock_guard<std::mutex> lock(g_f32_weight_cache_mutex);
    auto it = g_f32_weight_cache.find(src0->data);
    if (it != g_f32_weight_cache.end()) {
        const ggml_cuda_f32_weight_cache_entry & e = it->second;
        bool match = e.device == ctx.device && e.type == src0->type;
        for (int i = 0; i < 4 && match; ++i) {
            match = e.ne[i] == src0->ne[i] && e.nb[i] == src0->nb[i];
        }
        if (match) {
            if (e.transposed && !allow_transposed) {
                return use;
            }
            use.ptr = (const float *) e.dst;
            use.transposed = e.transposed;
            use.lda = e.lda;
            return use;
        }
        CUDA_CHECK(cudaSetDevice(e.device));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(e.dst));
        g_f32_weight_cache.erase(it);
        CUDA_CHECK(cudaSetDevice(ctx.device));
    }

    const size_t src_bytes = ggml_nbytes(src0);
    void * dst = nullptr;
    ggml_cuda_f32_weight_cache_entry e;
    e.dst = nullptr;
    e.src = src0->data;
    e.src_bytes = src_bytes;
    e.device = ctx.device;
    e.type = src0->type;
    for (int i = 0; i < 4; ++i) {
        e.ne[i] = src0->ne[i];
        e.nb[i] = src0->nb[i];
    }
    e.transposed = can_transpose;
    e.lda = 0;
    if (can_transpose) {
        const int64_t M = src0->ne[1];
        const int64_t K = src0->ne[0];
        const int64_t row_stride_blocks = (int64_t) (src0->nb[1] / ggml_type_size(src0->type));
        const int64_t lda = M + GGML_CUDA_F32_CACHE_LD_PAD;
        const size_t dst_bytes = (size_t) K * (size_t) lda * sizeof(float);
        if (!ggml_cuda_f32_weight_cache_has_room(dst_bytes)) {
            return use;
        }
        if (cudaMalloc(&dst, dst_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return use;
        }
        const dim3 grid((unsigned int) ((M + 31) / 32), (unsigned int) (K / QK_K));
        k_dequant_q6_K_transpose<float><<<grid, 256, 0, stream>>>(
            src0->data, (float *) dst, M, K, lda, row_stride_blocks);
        e.lda = lda;
    } else {
        const size_t dst_bytes = (size_t) ggml_nelements(src0) * sizeof(float);
        if (!ggml_cuda_f32_weight_cache_has_room(dst_bytes)) {
            return use;
        }
        if (cudaMalloc(&dst, dst_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return use;
        }
        convert_func(src0->data, (float *) dst, ggml_nelements(src0), stream);
    }
    e.dst = dst;
    g_f32_weight_cache.emplace(src0->data, e);
    use.ptr = (const float *) dst;
    use.transposed = e.transposed;
    use.lda = e.lda;
    return use;
}

// Strassen-Winograd FP32 GEMM over batched cuBLAS sgemm, tuned on Maxwell sm_52.
// To extend to Pascal (sm_60, sm_61), add 600/610 here after measuring there.
static bool ggml_cuda_strassen_eligible(int cc) {
    // Opt-in: +1 % prompt speed for 4 GiB of VRAM, which can make a run with many sequences fail.
    static const bool enabled = getenv("GGML_CUDA_STRASSEN") != nullptr;
    if (!enabled) {
        return false;
    }
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= 520 && cc < GGML_CUDA_CC_PASCAL;
}

// Cached Winograd A operands for immutable weights (7 padded operands, 1-level Strassen).
// Only allocated when the card has room after the FP32 weight cache, leaving a safety margin.
static const float * ggml_cuda_strassen_a_get(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
        const float * A, int lda, int M, int K, bool a_colmajor, cudaStream_t stream) {
    if (strassen_a_floats(M, K, 1) == 0) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_strassen_a_mutex);
    auto it = g_strassen_a_cache.find(src0->data);
    if (it != g_strassen_a_cache.end()) {
        const ggml_cuda_strassen_a_entry & e = it->second;
        if (e.device == ctx.device && e.ne0 == K && e.ne1 == M) {
            return e.a_cache;
        }
        return nullptr;
    }
    const size_t need = strassen_a_floats(M, K, 1) * sizeof(float);
    static const size_t max_bytes = []() {
        const char * env = getenv("GGML_CUDA_STRASSEN_A_MB");
        return (size_t) (env ? atoi(env) : GGML_CUDA_STRASSEN_A_MAX_MB) * 1024 * 1024;
    }();
    if (g_strassen_a_bytes + need > max_bytes) {
        return nullptr;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    const size_t reserve = (size_t) GGML_CUDA_STRASSEN_A_RESERVE_MB * 1024 * 1024;
    if (free_b < need + reserve) {
        return nullptr;
    }
    float * buf = nullptr;
    if (cudaMalloc(&buf, need) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    strassen_prepare_a(nullptr, stream, A, lda, M, K, 1, buf, a_colmajor);
    ggml_cuda_strassen_a_entry e;
    e.a_cache = buf;
    e.src = src0->data;
    e.src_bytes = ggml_nbytes(src0);
    e.device = ctx.device;
    e.ne0 = K;
    e.ne1 = M;
    g_strassen_a_cache.emplace(src0->data, e);
    g_strassen_a_bytes += need;
    return buf;
}

// Single reusable Strassen scratch buffer (avoids ggml pool fragmentation from varying shape sizes).
static std::mutex g_strassen_scratch_mutex;
static float * g_strassen_scratch_ptr = nullptr;
static size_t g_strassen_scratch_cap = 0;
static float * ggml_cuda_strassen_scratch(size_t n) {
    std::lock_guard<std::mutex> lock(g_strassen_scratch_mutex);
    if (n > g_strassen_scratch_cap) {
        if (g_strassen_scratch_ptr != nullptr) {
            cudaFree(g_strassen_scratch_ptr);
            g_strassen_scratch_ptr = nullptr;
            g_strassen_scratch_cap = 0;
            (void) cudaGetLastError();
        }
        float * buf = nullptr;
        if (cudaMalloc(&buf, n * sizeof(float)) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        g_strassen_scratch_ptr = buf;
        g_strassen_scratch_cap = n;
    }
    return g_strassen_scratch_ptr;
}

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

// the output type of the cuBLAS GEMM for a compute type: F32 or the compute type (the BF16 GEMM writes a BF16 dst directly)
static ggml_type ggml_cuda_cublas_preferred_type(const ggml_type compute_type, const ggml_type type_dst, const int cc) {
    switch (compute_type) {
        case GGML_TYPE_F16:
            return cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc) ? GGML_TYPE_F32 : GGML_TYPE_F16;
        case GGML_TYPE_BF16:
            return type_dst == GGML_TYPE_BF16 || GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || GGML_CUDA_CC_IS_CDNA(cc) ?
                GGML_TYPE_BF16 : GGML_TYPE_F32;
        default:
            return GGML_TYPE_F32;
    }
}

// Maxwell sm_52: opt-in F16 inputs with F32 accumulate/output for dense quantized mul_mat.
static bool ggml_cuda_dense_f16_maxwell_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_DENSE_F16_MAXWELL");
        return env != nullptr && atoi(env) != 0;
    }();
    return enabled;
}

// returns true if the GEMM applied the weight scale of dst
template<ggml_type compute_type>
static bool ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    // the GEMM writes F32 or the compute type, see ggml_cuda_cublas_preferred_type
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == compute_type);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / ggml_type_size(dst->type);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    bool src0_transposed = false;
    int64_t src0_lda = 0;
    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        bool src0_cached = false;
        if constexpr (std::is_same_v<cuda_t, float>) {
            const ggml_cuda_f32_weight_cache_use cached = ggml_cuda_f32_weight_cache_get(
                ctx, src0, traits::convert(src0->type), main_stream, ne12 == 1 && ne13 == 1);
            if (cached.ptr != nullptr) {
                src0_ptr = cached.ptr;
                src0_cached = true;
                src0_transposed = cached.transposed;
                src0_lda = cached.lda;
                const size_t src0_bs = ggml_blck_size(src0->type);
                s01 *= src0_bs;
                s02 *= src0_bs;
                s03 *= src0_bs;
            }
        }
        if (!src0_cached) {
            src0_alloc.alloc(ggml_nelements(src0));

            if (ggml_is_contiguously_allocated(src0)) {
                const auto convert_func = traits::convert(src0->type);
                GGML_ASSERT(convert_func != nullptr);
                convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
                const size_t src0_bs = ggml_blck_size(src0->type);
                s01 *= src0_bs;
                s02 *= src0_bs;
                s03 *= src0_bs;
            } else {
                const auto convert_func = traits::convert_nc(src0->type);
                GGML_ASSERT(convert_func != nullptr);
                convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
                s01 = ne00;
                s02 = ne01*s01;
                s03 = ne02*s02;
                is_src0_cont_2 = true;
            }
            src0_ptr = src0_alloc.get();
        }
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    char * dst_ptr = (char *) dst->data;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    if (dst->type == GGML_TYPE_F32) {
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    }

    const cublasGemmAlgo_t gemm_algo =
        compute_type == GGML_TYPE_F16 && ggml_cuda_dense_f16_maxwell_enabled() &&
        ggml_cuda_info().devices[ctx.device].cc == 520 ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;

    bool scale_alpha = false;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // a per-tensor weight scale is passed as alpha in device memory if the GEMM takes F32 scalars
    // NVIDIA only: the HIP and MUSA headers do not map the pointer mode, and it is not tested there
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    ggml_cuda_pool_alloc<float> beta_dev(ctx.pool());
    if (scale != nullptr && ggml_nelements(scale) == 1 && cu_compute_type == CUBLAS_COMPUTE_32F) {
        GGML_ASSERT(scale->type == GGML_TYPE_F32);
        beta_dev.alloc(1);
        CUDA_CHECK(cudaMemsetAsync(beta_dev.get(), 0, sizeof(float), main_stream));
        alpha = scale->data;
        beta  = beta_dev.get();
        CUBLAS_CHECK(cublasSetPointerMode(cublas_h, CUBLAS_POINTER_MODE_DEVICE));
        scale_alpha = true;
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    const cublasOperation_t op_a = src0_transposed ? CUBLAS_OP_N : CUBLAS_OP_T;
    const int64_t lda_a = src0_transposed ? src0_lda : s01;
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        bool strassen_done = false;
        const int cc_dev = ggml_cuda_info().devices[ctx.device].cc;
        if (!scale_alpha && ggml_cuda_strassen_eligible(cc_dev) &&
                ne01 >= 512 && ne01 <= 16384 && ne11 >= 256 && ne10 >= 512 && ne10 <= 16384) {
            const int M = (int) ne01, N = (int) ne11, K = (int) ne10;
            static const int strassen_levels = getenv("GGML_CUDA_STRASSEN_LEVELS") ? atoi(getenv("GGML_CUDA_STRASSEN_LEVELS")) : 1;
            const int lv = strassen_levels >= 2 ? 2 : 1;
            const float * Aptr = reinterpret_cast<const float *>(src0_ptr);
            const bool a_col = src0_transposed;
            const int a_lda = (int) lda_a;
            const float * a_cache = nullptr;
            if (lv == 1 && strassen_scratch_floats(M, N, K, 1, false) > 0) {
                a_cache = ggml_cuda_strassen_a_get(ctx, src0, Aptr, a_lda, M, K, a_col, main_stream);
            }
            // 1-level Strassen is only used when the Winograd A operands are cached; uncached A prep
            // (reading the weights and writing 7 operands every call) is slower than classic cublas NN on Maxwell.
            const size_t scratch_n = strassen_scratch_floats(M, N, K, lv, a_cache != nullptr);
            if ((lv == 1 ? a_cache != nullptr : scratch_n > 0) &&
                    scratch_n > 0 && scratch_n <= (size_t) 400 * 1024 * 1024 / sizeof(float)) {
                float * scratch = ggml_cuda_strassen_scratch(scratch_n);
                if (scratch != nullptr) {
                    strassen_sgemm(cublas_h, main_stream, M, N, K,
                            Aptr, a_lda,
                            reinterpret_cast<const float *>(src1_ptr), (int) s11,
                            (float *) dst_ptr, (int) ldc,
                            scratch, lv, a_cache, a_col);
                    strassen_done = true;
                }
            }
        }
        if (!strassen_done) {
            CUBLAS_CHECK(
                cublasSgemm(cublas_h, op_a, CUBLAS_OP_N,
                        ne01, ne11, ne10,
                        (const float *) alpha, (const float *) src0_ptr, lda_a,
                                               (const float *) src1_ptr, s11,
                        (const float *) beta,  (float       *)  dst_ptr, ldc));
        }
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, op_a, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, lda_a,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    gemm_algo));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, op_a, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, lda_a, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                gemm_algo));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, op_a, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, lda_a,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                ne23,
                cu_compute_type,
                gemm_algo));
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (scale_alpha) {
        CUBLAS_CHECK(cublasSetPointerMode(cublas_h, CUBLAS_POINTER_MODE_HOST));
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return scale_alpha;
}

// For a matmul route that writes another type than dst: run the route on a temporary tensor of that type, then convert the result into dst.
template <typename mul_mat_t>
static void ggml_cuda_mul_mat_via_type(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_type type, const mul_mat_t & mul_mat) {
    GGML_ASSERT(type != dst->type && ggml_is_contiguous(dst));

    ggml_cuda_pool_alloc<char> dst_alloc(ctx.pool(), ggml_row_size(type, ggml_nelements(dst)));
    ggml_tensor dst_tmp = *dst;
    dst_tmp.type  = type;
    dst_tmp.data  = dst_alloc.get();
    dst_tmp.nb[0] = ggml_type_size(type);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        dst_tmp.nb[i] = dst_tmp.nb[i - 1]*dst_tmp.ne[i - 1];
    }

    mul_mat(&dst_tmp);
    switch (dst->type) {
        case GGML_TYPE_F32:
            ggml_get_to_fp32_cuda(type)(dst_tmp.data, (float *) dst->data, ggml_nelements(dst), ctx.stream());
            break;
        case GGML_TYPE_BF16:
            ggml_get_to_bf16_cuda(type)(dst_tmp.data, (nv_bfloat16 *) dst->data, ggml_nelements(dst), ctx.stream());
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// returns true if the GEMM applied the weight scale of dst
static bool ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec prec = ggml_prec_get_acc(dst);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type) || ggml_needs_scale(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        if (ggml_cuda_info().devices[ctx.device].prefer_fp32_acc) {
            compute_type = GGML_TYPE_BF16;
        }
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    const ggml_prec prec_src1 = ggml_prec_get_src(dst, 1);
    const bool dense_f16_maxwell = ggml_cuda_dense_f16_maxwell_enabled() && cc == 520 &&
        ggml_is_quantized(src0->type) && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
        prec != GGML_PREC_F32 && prec_src1 != GGML_PREC_F32 && prec_src1 != GGML_PREC_BF16 &&
        (ggml_is_contiguously_allocated(src0)
            ? ggml_get_to_fp16_cuda(src0->type) != nullptr
            : ggml_get_to_fp16_nc_cuda(src0->type) != nullptr) &&
        (src1->type == GGML_TYPE_F16 ||
            (ggml_is_contiguously_allocated(src1)
                ? ggml_get_to_fp16_cuda(src1->type) != nullptr
                : ggml_get_to_fp16_nc_cuda(src1->type) != nullptr));
    if (dense_f16_maxwell) {
        compute_type = GGML_TYPE_F16;
    }

    // if the GEMM writes another type than dst, it writes a temporary tensor that is then converted into dst;
    // the temporary tensor takes this function again so that the F32 GEMM below is chunked for it as well
    ggml_type type_cublas = ggml_cuda_cublas_preferred_type(compute_type, dst->type, cc);
    if (dense_f16_maxwell) {
        type_cublas = GGML_TYPE_F32;
    }
    if (type_cublas != dst->type) {
        bool scale_applied = false;
        ggml_cuda_mul_mat_via_type(ctx, dst, type_cublas, [&](ggml_tensor * dst_cublas) {
            scale_applied = ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst_cublas);
        });
        return scale_applied;
    }

    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            bool scale_applied = false;
            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                const bool scale_applied_chunk = ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
                GGML_ASSERT(i01 == 0 || scale_applied_chunk == scale_applied);
                scale_applied = scale_applied_chunk;
            }
            return scale_applied;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
        case GGML_TYPE_BF16:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
        case GGML_TYPE_F16:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
        default:
            GGML_ABORT("fatal error");
    }
}

// Fused Q6_K x FP32 outer-product kernel for Maxwell (sm_52). Decodes each packed
// Q6_K block once into shared memory and multiplies it with all token columns.
// 64 output rows x 32 token columns per block, 128 threads, 4x4 register tile,
// 32 K values per step, decoded weights (8 KiB) and activations (4 KiB) double buffered.
template <int COLS>
__global__ __launch_bounds__(128) void ggml_cuda_q6k_fp32_kernel(
        const block_q6_K * __restrict__ W, const float * __restrict__ A, float * __restrict__ D,
        int M, int K, int N, int ldd) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    constexpr int Q = COLS / 32;

    __shared__ __align__(16) float sW[2][32][64];
    __shared__ __align__(16) float sA[2][32][COLS];

    const int tid = threadIdx.x;
    const int row0 = blockIdx.x * 64;
    const int col0 = blockIdx.y * COLS;
    const int nb = K >> 8;
    const int ksteps = K >> 5;

    const int l = tid & 7;
    const int lg = tid >> 3;
    const int tr = tid >> 3;
    const int tc = tid & 7;

    const uint8_t * rbase[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int rl = lg + 16*p;
        rbase[p] = (const uint8_t *)(W + (size_t)(row0 + rl)*nb);
    }

    constexpr int KPL = COLS / 4;
    constexpr int NW = KPL / 4;
    const int acol = tid & (COLS - 1);
    const int aw = tid / COLS;

    struct Pref {
        uint32_t ql[4], qh[4];
        int scale[4];
        uint16_t d6[4];
        float4 av[NW];
    };

    auto load_u4 = [](const uint8_t * p) -> uint32_t {
        return (uint32_t)*(const uint16_t *)p | ((uint32_t)*(const uint16_t *)(p + 2) << 16);
    };

    auto prefetch = [&](int ks, Pref & P) {
        const int ib = ks >> 3;
        const int kk = ks & 7;
        const int ip = kk >> 2;
        const int sub = kk & 3;
        const int ql_off = (ip << 6) + ((sub & 1) << 5);
        const int qh_off = 128 + (ip << 5);
        const int sc_idx = (ip << 3) + (sub << 1) + (l >= 4 ? 1 : 0);
        const size_t blk_off = (size_t)ib * 210;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint8_t * blk = rbase[p] + blk_off;
            P.ql[p] = load_u4(blk + 4*l + ql_off);
            P.qh[p] = load_u4(blk + 4*l + qh_off);
            P.scale[p] = *(const int8_t *)(blk + 192 + sc_idx);
            P.d6[p] = *(const uint16_t *)(blk + 208);
        }
        const bool valid = (col0 + acol) < N;
        if (valid) {
            const float * ap = A + (size_t)(col0 + acol)*K + ks*32 + aw*KPL;
            #pragma unroll
            for (int w = 0; w < NW; ++w) P.av[w] = *(const float4 *)(ap + 4*w);
        } else {
            #pragma unroll
            for (int w = 0; w < NW; ++w) P.av[w] = make_float4(0,0,0,0);
        }
    };

    auto store_step = [&](Pref & P, int ks, int buf) {
        const int kk = ks & 7;
        const int sub = kk & 3;
        const int k_local = 4*l;
        const int sh = 4 - 2*sub;
        const uint32_t qsh = (sub & 2) ? 4u : 0u;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t qlw = P.ql[p];
            const uint32_t qhw = P.qh[p];
            const float sd = (float)P.scale[p] * __half2float(__ushort_as_half(P.d6[p]));
            const uint32_t nib = (qlw >> qsh) & 0x0F0F0F0Fu;
            uint32_t hi = (sh >= 0) ? (qhw << sh) : (qhw >> (-sh));
            hi &= 0x30303030u;
            const uint32_t cent = ((nib | hi) + 0x60606060u) ^ 0x80808080u;
            const int rsw = (lg + 16*p) ^ (4*l);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = (int)(signed char)(cent >> (8*j));
                sW[buf][k_local + j][rsw] = (float)c * sd;
            }
        }
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            sA[buf][aw*KPL + 4*w + 0][acol] = P.av[w].x;
            sA[buf][aw*KPL + 4*w + 1][acol] = P.av[w].y;
            sA[buf][aw*KPL + 4*w + 2][acol] = P.av[w].z;
            sA[buf][aw*KPL + 4*w + 3][acol] = P.av[w].w;
        }
    };

    float acc[4][Q*4];
    #pragma unroll
    for (int u = 0; u < 4; ++u)
        #pragma unroll
        for (int v = 0; v < Q*4; ++v) acc[u][v] = 0.0f;

    {
        Pref P0;
        prefetch(0, P0);
        asm volatile("" ::: "memory");
        store_step(P0, 0, 0);
    }
    __syncthreads();

    for (int ks = 0; ks < ksteps; ++ks) {
        const int cur = ks & 1;
        Pref Pn;
        if (ks + 1 < ksteps) prefetch(ks + 1, Pn);
        asm volatile("" ::: "memory");
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float4 wv = *(const float4 *)&sW[cur][k][4*(tr ^ (k >> 2))];
            #pragma unroll
            for (int q = 0; q < Q; ++q) {
                const float4 av = *(const float4 *)&sA[cur][k][32*q + 4*tc];
                acc[0][q*4+0] = fmaf(wv.x, av.x, acc[0][q*4+0]);
                acc[0][q*4+1] = fmaf(wv.x, av.y, acc[0][q*4+1]);
                acc[0][q*4+2] = fmaf(wv.x, av.z, acc[0][q*4+2]);
                acc[0][q*4+3] = fmaf(wv.x, av.w, acc[0][q*4+3]);
                acc[1][q*4+0] = fmaf(wv.y, av.x, acc[1][q*4+0]);
                acc[1][q*4+1] = fmaf(wv.y, av.y, acc[1][q*4+1]);
                acc[1][q*4+2] = fmaf(wv.y, av.z, acc[1][q*4+2]);
                acc[1][q*4+3] = fmaf(wv.y, av.w, acc[1][q*4+3]);
                acc[2][q*4+0] = fmaf(wv.z, av.x, acc[2][q*4+0]);
                acc[2][q*4+1] = fmaf(wv.z, av.y, acc[2][q*4+1]);
                acc[2][q*4+2] = fmaf(wv.z, av.z, acc[2][q*4+2]);
                acc[2][q*4+3] = fmaf(wv.z, av.w, acc[2][q*4+3]);
                acc[3][q*4+0] = fmaf(wv.w, av.x, acc[3][q*4+0]);
                acc[3][q*4+1] = fmaf(wv.w, av.y, acc[3][q*4+1]);
                acc[3][q*4+2] = fmaf(wv.w, av.z, acc[3][q*4+2]);
                acc[3][q*4+3] = fmaf(wv.w, av.w, acc[3][q*4+3]);
            }
        }
        if (ks + 1 < ksteps) store_step(Pn, ks + 1, cur ^ 1);
        __syncthreads();
    }

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int row = row0 + 4*tr + u;
        if (row < M) {
            #pragma unroll
            for (int q = 0; q < Q; ++q) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int col = col0 + 32*q + 4*tc + v;
                    if (col < N) D[(size_t)col*ldd + row] = acc[u][q*4+v];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, A, D, M, K, N, ldd);
    NO_DEVICE_CODE;
#endif
}

static bool ggml_cuda_mul_mat_q6k_fp32_maxwell(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    // Measured on sm_52 only; extend to cc < GGML_CUDA_CC_VOLTA to cover Pascal (sm_60/sm_61).
    if (cc != 520) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q6_K || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    if (K % 256 != 0 || M % 64 != 0 || src1->ne[0] != K || dst->ne[0] != M || dst->ne[1] != N) {
        return false;
    }
    static const int n_max = getenv("GGML_CUDA_Q6K_FP32_MAX") ? atoi(getenv("GGML_CUDA_Q6K_FP32_MAX")) : 64;
    if (N < 17 || N > n_max) {
        return false;
    }
    // Weights that fit in the FP32 cache are faster through cuBLAS. This kernel is for the weights that do not fit.
    if (ggml_cuda_f32_weight_cache_get(ctx, src0, ggml_get_to_fp32_cuda(src0->type), ctx.stream(), true).ptr != nullptr) {
        return false;
    }
    const dim3 grid((unsigned)(M/64), (unsigned)((N + 31)/32));
    ggml_cuda_q6k_fp32_kernel<32><<<grid, 128, 0, ctx.stream()>>>(
        (const block_q6_K *) src0->data, (const float *) src1->data, (float *) dst->data,
        (int) M, (int) K, (int) N, (int) M);
    return true;
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue, cuBLASLt fp8 fold or cuBLAS alpha),
// so the caller can skip the separate ggml_cuda_op_mul_mat_scale pass
static bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return false;
    }

    // mmvq and mmq can fold the weight scale (src[2]) into their epilogue for NVFP4 per-tensor scales, few-row mmq for F8_E4M3
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        (src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_F8_E4M3) && ggml_nelements(ggml_get_src_scale(dst, 0)) == 1;
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    // MMVQ, MMQ and MMVF (BF16 and FP8 weights) also read a BF16 src1, MMF only an F32 src1
    if (bad_padding_clear || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
            (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    // from a per-type number of src1 columns up to 24, few-row MMQ is faster than MMVF (F8_E4M3), MMVQ and MMQ
    const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc);

    if (!use_mmq_few && ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, ne11, /*mul_mat_id =*/ false, ne12*ne13)) {
        // The custom vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    // A transposed vector can still use MMVF (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1, src0->type, dst->type, cc, warp_size, /*ne11 =*/ 1, /*mul_mat_id =*/ false)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return false;
    }
    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        if (dst->type != GGML_TYPE_F32) {
            // MMF writes only F32
            ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F32, [&](ggml_tensor * dst_f32) {
                ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst_f32);
            });
            return false;
        }
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    if (!use_mmq_few && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst, fold ? &fusion : nullptr);
        return fold;
    }
    if (use_mmq_few) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 && ggml_prec_get_acc(dst) != GGML_PREC_F32) {
        const ggml_tensor * w_scale      = ggml_get_src_scale(dst, 0);
        const ggml_tensor * weight_scale = w_scale && ggml_nelements(w_scale) == 1 ? w_scale : nullptr;
        if (ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst, weight_scale)) {
            return weight_scale != nullptr;
        }
    }
    if (ggml_cuda_mul_mat_q6k_fp32_maxwell(ctx, src0, src1, dst)) {
        return false;
    }
    return ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return true;
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, dst->ne[2], /*mul_mat_id =*/ true)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq_few(src0, src1, dst->src[2], dst, cc)) {
        return false;
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Maxwell sm_52: the MUL_MAT_ID fallback runs one cuBLAS GEMM per active expert. Unpack each expert weight
// slice to FP16 with the existing dequantize kernels and run the experts of a padded-token bucket in one
// cublasGemmBatchedEx call. A and B are FP16, accumulation and output FP32; the pointer arrays and the
// alpha/beta scalars live in device memory (host pointer arrays fault on sm_52).
static constexpr size_t  GGML_CUDA_MOE_BATCHED_MAX_BYTES = 256ull * 1024 * 1024;
static constexpr int64_t GGML_CUDA_MOE_BATCHED_PAD       = 64;

static size_t ggml_cuda_moe_batched_max_bytes() {
    static const size_t max_bytes = [] {
        const char * env = getenv("GGML_CUDA_MOE_BATCHED_MB");
        const int mb = env != nullptr ? atoi(env) : 0;
        return mb > 0 ? (size_t) mb * 1024 * 1024 : GGML_CUDA_MOE_BATCHED_MAX_BYTES;
    }();
    return max_bytes;
}

static size_t ggml_cuda_moe_batched_align(size_t n) {
    return (n + 15) & ~(size_t) 15;
}

struct ggml_cuda_moe_batched_layout {
    size_t w_off;
    size_t x_off;
    size_t y_off;
    size_t p_off;
    size_t total;
};

static ggml_cuda_moe_batched_layout ggml_cuda_moe_batched_layout_make(int64_t cn, int64_t P, int64_t M, int64_t K) {
    ggml_cuda_moe_batched_layout l;
    const size_t w = ggml_cuda_moe_batched_align((size_t) cn * (size_t) M * (size_t) K * sizeof(half));
    const size_t x = ggml_cuda_moe_batched_align((size_t) cn * (size_t) P * (size_t) K * sizeof(half));
    const size_t y = ggml_cuda_moe_batched_align((size_t) cn * (size_t) P * (size_t) M * sizeof(float));
    l.w_off = 0;
    l.x_off = w;
    l.y_off = l.x_off + x;
    l.p_off = l.y_off + y;
    l.total = l.p_off + (size_t) cn * 3 * sizeof(void *);
    return l;
}

struct ggml_cuda_moe_batched_chunk {
    int64_t pad_n;
    int64_t first; // first entry of the flat expert/meta lists
    int32_t count;
    int32_t max_n;
};

struct ggml_cuda_moe_batched_plan {
    bool active = false;
    int64_t M = 0;
    int64_t K = 0;
    std::vector<int32_t> meta;       // (sorted row offset, row count) per chunk slot
    std::vector<int64_t> experts;    // expert index per chunk slot
    std::vector<ggml_cuda_moe_batched_chunk> chunks;
    std::vector<int32_t> sorted_to_slot; // destination slot of each sorted row
    std::vector<int32_t> zero_slots;     // destination slots of skipped ids (-1)
    int64_t dst_slot_stride = 0;         // in elements of dst->type
    size_t scratch_bytes = 0;
};

static bool ggml_cuda_mul_mat_id_moe_batched_ok(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
        int cc, int64_t n_tokens, int64_t n_expert_used, int64_t ne_get_rows, int64_t ne_sorted,
        ggml_type type_src1_sorted) {
    if (cc != 520) {
        return false;
    }
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_MOE_BATCHED");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled) {
        return false;
    }
    if (n_tokens <= MMVQ_MAX_BATCH_SIZE) {
        return false;
    }
    if (ggml_prec_get_acc(dst) == GGML_PREC_F32) {
        return false;
    }
    const ggml_prec prec_src1 = ggml_prec_get_src(dst, 1);
    if (prec_src1 == GGML_PREC_F32 || prec_src1 == GGML_PREC_BF16) {
        return false;
    }
    if (!ggml_is_quantized(src0->type) || ggml_get_to_fp16_cuda(src0->type) == nullptr) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16) {
        return false;
    }
    if (type_src1_sorted != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[3] != 1) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    if (K <= 0 || M <= 0 || src0->ne[2] <= 0) {
        return false;
    }
    if (K % 4 != 0) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) || src0->nb[1] != ggml_row_size(src0->type, K)) {
        return false;
    }
    if (src0->nb[2] % ggml_type_size(src0->type) != 0) {
        return false;
    }
    if (ne_sorted <= 0 || ne_sorted > INT32_MAX || ne_get_rows > INT32_MAX) {
        return false;
    }
    if (M > INT32_MAX || K > INT32_MAX) {
        return false;
    }
    // The fused gather reads rows through nb11 like get_rows_cuda and the direct scatter writes rows at
    // slot*nb1 like the final get_rows_cuda; both need aligned, contiguous rows.
    if (src1->nb[0] != ggml_type_size(src1->type)) {
        return false;
    }
    const size_t src1_align = src1->type == GGML_TYPE_F32 ? 16 : 8;
    if (src1->nb[1] % src1_align != 0 || reinterpret_cast<uintptr_t>(src1->data) % src1_align != 0) {
        return false;
    }
    if (dst->nb[0] != ggml_type_size(dst->type)) {
        return false;
    }
    if (dst->nb[1] % ggml_type_size(dst->type) != 0) {
        return false;
    }
    if (dst->nb[2] != (size_t) n_expert_used * dst->nb[1]) {
        return false;
    }
    return true;
}

static ggml_cuda_moe_batched_plan ggml_cuda_moe_batched_plan_make(
        const ggml_tensor * src0, const std::vector<int32_t> & tokens_per_expert, int64_t ne_sorted,
        const std::vector<int32_t> & ids_from_sorted_host, int64_t n_expert_used, int64_t ne_get_rows,
        int64_t dst_slot_stride) {
    ggml_cuda_moe_batched_plan plan;
    const int64_t M = src0->ne[1];
    const int64_t K = src0->ne[0];
    const int64_t n_experts = src0->ne[2];

    std::vector<int64_t> offs(n_experts + 1, 0);
    for (int64_t e = 0; e < n_experts; ++e) {
        offs[e + 1] = offs[e] + tokens_per_expert[e];
    }
    GGML_ASSERT(offs[n_experts] == ne_sorted);
    if (ne_sorted <= 0) {
        return plan;
    }

    std::map<int64_t, std::vector<int64_t>> buckets;
    for (int64_t e = 0; e < n_experts; ++e) {
        const int64_t n = tokens_per_expert[e];
        if (n <= 0) {
            continue;
        }
        const int64_t P = ((n + GGML_CUDA_MOE_BATCHED_PAD - 1) / GGML_CUDA_MOE_BATCHED_PAD) * GGML_CUDA_MOE_BATCHED_PAD;
        if (P > INT32_MAX) {
            return plan;
        }
        buckets[P].push_back(e);
    }

    plan.M = M;
    plan.K = K;
    const size_t max_bytes = ggml_cuda_moe_batched_max_bytes();
    for (const auto & kv : buckets) {
        const int64_t P = kv.first;
        const std::vector<int64_t> & es = kv.second;
        const size_t per_expert = (size_t) M * (size_t) K * sizeof(half) +
            (size_t) P * (size_t) K * sizeof(half) +
            (size_t) P * (size_t) M * sizeof(float) + 3 * sizeof(void *);
        const size_t cap_sz = max_bytes / per_expert;
        if (cap_sz == 0) {
            return plan;
        }
        int64_t cap = (int64_t) std::min<size_t>(cap_sz, es.size());
        while (cap > 1 && ggml_cuda_moe_batched_layout_make(cap, P, M, K).total > max_bytes) {
            --cap;
        }
        if (ggml_cuda_moe_batched_layout_make(cap, P, M, K).total > max_bytes) {
            return plan;
        }
        for (size_t s0 = 0; s0 < es.size(); s0 += (size_t) cap) {
            const int64_t cn = (int64_t) std::min<size_t>((size_t) cap, es.size() - s0);
            ggml_cuda_moe_batched_chunk ch;
            ch.pad_n = P;
            ch.first = (int64_t) plan.experts.size();
            ch.count = (int32_t) cn;
            ch.max_n = 0;
            for (int64_t i = 0; i < cn; ++i) {
                const int64_t e = es[s0 + (size_t) i];
                plan.experts.push_back(e);
                plan.meta.push_back((int32_t) offs[e]);
                plan.meta.push_back(tokens_per_expert[e]);
                ch.max_n = std::max(ch.max_n, tokens_per_expert[e]);
            }
            plan.scratch_bytes = std::max(plan.scratch_bytes, ggml_cuda_moe_batched_layout_make(cn, P, M, K).total);
            plan.chunks.push_back(ch);
        }
    }
    if (plan.chunks.empty()) {
        return plan;
    }

    plan.dst_slot_stride = dst_slot_stride;
    plan.sorted_to_slot.assign((size_t) ne_sorted, -1);
    for (int64_t slot = 0; slot < ne_get_rows; ++slot) {
        const int32_t s = ids_from_sorted_host[slot];
        if (s < ne_sorted) {
            GGML_ASSERT(s >= 0 && plan.sorted_to_slot[s] == -1);
            plan.sorted_to_slot[s] = (int32_t) slot;
        } else {
            plan.zero_slots.push_back((int32_t) slot);
        }
    }
    for (int64_t s = 0; s < ne_sorted; ++s) {
        GGML_ASSERT(plan.sorted_to_slot[s] >= 0);
    }
    plan.active = true;
    return plan;
}

static __global__ void ggml_cuda_moe_batched_ptrs_kernel(
        const void * a, const void * b, void * c,
        size_t sa, size_t sb, size_t sc, int n,
        const void ** pa, const void ** pb, void ** pc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        pa[i] = (const char *) a + (size_t) i * sa;
        pb[i] = (const char *) b + (size_t) i * sb;
        pc[i] = (char *) c + (size_t) i * sc;
    }
}

// blockIdx.x = expert slot of the chunk, blockIdx.y = row stripe; gathers the expert's n rows from src1
// through ids_sorted, converts them to F16, and zeroes the padded rows.
template <bool SRC_BF16>
static __global__ void ggml_cuda_moe_batched_pad_kernel(
        const void * __restrict__ src, const int32_t * __restrict__ ids_sorted,
        const int32_t * __restrict__ meta, int64_t P, int64_t K, size_t src_row_stride,
        half * __restrict__ dst) {
    const int i = blockIdx.x;
    const int32_t s0 = meta[2 * i];
    const int32_t n  = meta[2 * i + 1];
    const int64_t v4 = K / 4;
    const char * sbase = (const char *) src;
    half * d = dst + (int64_t) i * P * K;
    const int64_t ny = gridDim.y;
    for (int64_t r = (int64_t) blockIdx.y * 4; r < P; r += ny * 4) {
        const char * sr[4];
        uint2 * dr[4];
        bool in[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int64_t rq = r + q;
            in[q] = rq < (int64_t) n;
            sr[q] = in[q] ? sbase + (size_t) ids_sorted[s0 + rq] * src_row_stride : nullptr;
            dr[q] = reinterpret_cast<uint2 *>(d + rq * K);
        }
        for (int64_t j = threadIdx.x; j < v4; j += blockDim.x) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                half2 h0, h1;
                if (in[q]) {
                    if constexpr (SRC_BF16) {
                        const uint2 v = reinterpret_cast<const uint2 *>(sr[q])[j];
                        h0 = __floats2half2_rn(
                            __uint_as_float((v.x & 0xffffu) << 16),
                            __uint_as_float(v.x & 0xffff0000u));
                        h1 = __floats2half2_rn(
                            __uint_as_float((v.y & 0xffffu) << 16),
                            __uint_as_float(v.y & 0xffff0000u));
                    } else {
                        const float4 v = reinterpret_cast<const float4 *>(sr[q])[j];
                        h0 = __floats2half2_rn(v.x, v.y);
                        h1 = __floats2half2_rn(v.z, v.w);
                    }
                } else {
                    h0 = __floats2half2_rn(0.0f, 0.0f);
                    h1 = __floats2half2_rn(0.0f, 0.0f);
                }
                uint32_t b0, b1;
                memcpy(&b0, &h0, sizeof(b0));
                memcpy(&b1, &h1, sizeof(b1));
                dr[q][j] = make_uint2(b0, b1);
            }
        }
    }
}

// blockIdx.x = expert slot of the chunk, blockIdx.y = row stripe; copies the first n rows of the padded
// FP32 product straight to the destination rows through sorted_to_slot (converts for a BF16 dst).
template <typename dst_t, bool VEC4>
static __global__ void ggml_cuda_moe_batched_scatter_kernel(
        const float * __restrict__ src, const int32_t * __restrict__ meta,
        const int32_t * __restrict__ sorted_to_slot, int64_t P, int64_t M,
        int64_t dst_slot_stride, dst_t * __restrict__ dst) {
    const int i = blockIdx.x;
    const int32_t s0 = meta[2 * i];
    const int32_t n  = meta[2 * i + 1];
    const float * sp = src + (int64_t) i * P * M;
    const int64_t ny = gridDim.y;
    int64_t r = blockIdx.y;
    for (; r + ny < (int64_t) n; r += 2 * ny) {
        const int64_t r1 = r + ny;
        const int32_t slot0 = sorted_to_slot[s0 + r];
        const int32_t slot1 = sorted_to_slot[s0 + r1];
        const float * sp0 = sp + r * M;
        const float * sp1 = sp + r1 * M;
        dst_t * d0 = dst + (int64_t) slot0 * dst_slot_stride;
        dst_t * d1 = dst + (int64_t) slot1 * dst_slot_stride;
        if constexpr (VEC4) {
            const float4 * s40 = reinterpret_cast<const float4 *>(sp0);
            const float4 * s41 = reinterpret_cast<const float4 *>(sp1);
            float4 * d40 = reinterpret_cast<float4 *>(d0);
            float4 * d41 = reinterpret_cast<float4 *>(d1);
            const int64_t m4 = M / 4;
            for (int64_t j = threadIdx.x; j < m4; j += blockDim.x) {
                const float4 a0 = s40[j];
                const float4 a1 = s41[j];
                d40[j] = a0;
                d41[j] = a1;
            }
        } else {
            for (int64_t j = threadIdx.x; j < M; j += blockDim.x) {
                const float v0 = sp0[j];
                const float v1 = sp1[j];
                d0[j] = ggml_cuda_cast<dst_t>(v0);
                d1[j] = ggml_cuda_cast<dst_t>(v1);
            }
        }
    }
    if (r < (int64_t) n) {
        const int32_t slot = sorted_to_slot[s0 + r];
        dst_t * drow = dst + (int64_t) slot * dst_slot_stride;
        const float * srow = sp + r * M;
        if constexpr (VEC4) {
            const float4 * s4 = reinterpret_cast<const float4 *>(srow);
            float4 * d4 = reinterpret_cast<float4 *>(drow);
            const int64_t m4 = M / 4;
            for (int64_t j = threadIdx.x; j < m4; j += blockDim.x) {
                d4[j] = s4[j];
            }
        } else {
            for (int64_t j = threadIdx.x; j < M; j += blockDim.x) {
                drow[j] = ggml_cuda_cast<dst_t>(srow[j]);
            }
        }
    }
}

template <typename dst_t>
static __global__ void ggml_cuda_moe_batched_zero_slots_kernel(
        const int32_t * __restrict__ slots, int64_t dst_slot_stride, int64_t M, dst_t * __restrict__ dst) {
    const int32_t slot = slots[blockIdx.x];
    dst_t * drow = dst + (int64_t) slot * dst_slot_stride;
    const dst_t zero = ggml_cuda_cast<dst_t>(0.0f);
    for (int64_t j = threadIdx.x; j < M; j += blockDim.x) {
        drow[j] = zero;
    }
}

static void ggml_cuda_mul_mat_id_moe_batched_run(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const int32_t * ids_to_sorted, const int32_t * meta_dev,
        const int32_t * sorted_to_slot_dev, const int32_t * zero_slots_dev, int64_t zero_count,
        float * ab_dev, const ggml_cuda_moe_batched_plan & plan, cudaStream_t stream) {
    const int64_t M = plan.M;
    const int64_t K = plan.K;
    const int64_t nb02 = (int64_t) src0->nb[2];
    const auto to_fp16 = ggml_get_to_fp16_cuda(src0->type);
    GGML_ASSERT(to_fp16 != nullptr);

    const int64_t target_blocks = (int64_t) std::max(1, ggml_cuda_info().devices[ctx.device].nsm) * 16;
    const int64_t v4 = K / 4;
    const unsigned pad_tpb = (unsigned) std::min<int64_t>(256, std::max<int64_t>(32, ((v4 + 31) / 32) * 32));
    const bool src_bf16 = src1->type == GGML_TYPE_BF16;
    const bool scatter_vec = dst->type == GGML_TYPE_F32 && M % 4 == 0 &&
        reinterpret_cast<uintptr_t>(dst->data) % 16 == 0 && dst->nb[1] % 16 == 0;
    const unsigned scatter_tpb = scatter_vec ?
        (unsigned) std::min<int64_t>(256, std::max<int64_t>(32, (((M / 4) + 31) / 32) * 32)) : 256;

    ggml_cuda_pool_alloc<char> scratch(ctx.pool(), plan.scratch_bytes);
    cublasHandle_t cublas_h = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetPointerMode(cublas_h, CUBLAS_POINTER_MODE_DEVICE));

    for (const ggml_cuda_moe_batched_chunk & ch : plan.chunks) {
        const int64_t P  = ch.pad_n;
        const int64_t cn = ch.count;
        const ggml_cuda_moe_batched_layout l = ggml_cuda_moe_batched_layout_make(cn, P, M, K);
        char * base = scratch.ptr;
        half * w = reinterpret_cast<half *>(base + l.w_off);
        half * x = reinterpret_cast<half *>(base + l.x_off);
        float * y = reinterpret_cast<float *>(base + l.y_off);
        void ** ptrs = reinterpret_cast<void **>(base + l.p_off);
        const void ** dA = (const void **) ptrs;
        const void ** dB = (const void **) (ptrs + cn);
        void ** dC = ptrs + 2 * cn;
        for (int64_t i = 0; i < cn; ++i) {
            const int64_t e = plan.experts[ch.first + i];
            const void * wsrc = (const char *) src0->data + e * nb02;
            to_fp16(wsrc, w + i * M * K, M * K, stream);
        }
        const int32_t * meta = meta_dev + 2 * ch.first;
        int64_t pad_gy = (target_blocks + cn - 1) / cn;
        const int64_t pad_gy_max = std::max<int64_t>(1, P / 4);
        pad_gy = std::min(pad_gy, pad_gy_max);
        if (pad_gy < 1) pad_gy = 1;
        if (pad_gy > 65535) pad_gy = 65535;
        const dim3 pgrid((unsigned) cn, (unsigned) pad_gy);
        if (!src_bf16) {
            ggml_cuda_moe_batched_pad_kernel<false><<<pgrid, pad_tpb, 0, stream>>>(
                src1->data, ids_to_sorted, meta, P, K, src1->nb[1], x);
        } else {
            ggml_cuda_moe_batched_pad_kernel<true><<<pgrid, pad_tpb, 0, stream>>>(
                src1->data, ids_to_sorted, meta, P, K, src1->nb[1], x);
        }
        const unsigned pblocks = (unsigned) ((cn + 255) / 256);
        ggml_cuda_moe_batched_ptrs_kernel<<<pblocks, 256, 0, stream>>>(
            (const void *) w, (const void *) x, (void *) y,
            (size_t) M * (size_t) K * sizeof(half),
            (size_t) P * (size_t) K * sizeof(half),
            (size_t) P * (size_t) M * sizeof(float),
            (int) cn, dA, dB, dC);
        CUDA_CHECK(cudaGetLastError());
        CUBLAS_CHECK(cublasGemmBatchedEx(
            cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
            (int) M, (int) P, (int) K,
            ab_dev, dA, CUDA_R_16F, (int) K,
            dB, CUDA_R_16F, (int) K,
            ab_dev + 1, dC, CUDA_R_32F, (int) M,
            (int) cn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        int64_t scatter_gy = (target_blocks + cn - 1) / cn;
        scatter_gy = std::min<int64_t>(scatter_gy, std::max<int64_t>(1, ch.max_n));
        if (scatter_gy < 1) scatter_gy = 1;
        if (scatter_gy > 65535) scatter_gy = 65535;
        const dim3 sgrid((unsigned) cn, (unsigned) scatter_gy);
        if (dst->type == GGML_TYPE_F32) {
            if (scatter_vec) {
                ggml_cuda_moe_batched_scatter_kernel<float, true><<<sgrid, scatter_tpb, 0, stream>>>(
                    y, meta, sorted_to_slot_dev, P, M, plan.dst_slot_stride, (float *) dst->data);
            } else {
                ggml_cuda_moe_batched_scatter_kernel<float, false><<<sgrid, scatter_tpb, 0, stream>>>(
                    y, meta, sorted_to_slot_dev, P, M, plan.dst_slot_stride, (float *) dst->data);
            }
        } else {
            ggml_cuda_moe_batched_scatter_kernel<nv_bfloat16, false><<<sgrid, scatter_tpb, 0, stream>>>(
                y, meta, sorted_to_slot_dev, P, M, plan.dst_slot_stride, (nv_bfloat16 *) dst->data);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    if (zero_count > 0) {
        if (dst->type == GGML_TYPE_F32) {
            ggml_cuda_moe_batched_zero_slots_kernel<float><<<(unsigned) zero_count, 256, 0, stream>>>(
                zero_slots_dev, plan.dst_slot_stride, M, (float *) dst->data);
        } else {
            ggml_cuda_moe_batched_zero_slots_kernel<nv_bfloat16><<<(unsigned) zero_count, 256, 0, stream>>>(
                zero_slots_dev, plan.dst_slot_stride, M, (nv_bfloat16 *) dst->data);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    CUBLAS_CHECK(cublasSetPointerMode(cublas_h, CUBLAS_POINTER_MODE_HOST));
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue fold)
static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // mmvq and mmq can fold the per-expert weight scale (src[3]) into their epilogue for NVFP4
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        src0->type == GGML_TYPE_NVFP4 && ggml_nelements(ggml_get_src_scale(dst, 0)) == src0->ne[2] &&
        ggml_is_contiguous(ggml_get_src_scale(dst, 0));
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if ((src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16)) {
        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ
        const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, ids, dst, cc);

        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst, fold ? &fusion : nullptr);
                    return fold;
                }
            } else if (ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, ne2, /*mul_mat_id =*/ true)) {
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return false;
            }
        }

        if (use_mmq_few) {
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, ids, dst);
            return false;
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst, scale_fold ? &fusion : nullptr);
            return scale_fold;
        }

        if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            if (dst->type != GGML_TYPE_F32) {
                // MMF writes only F32
                ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F32, [&](ggml_tensor * dst_f32) {
                    ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst_f32);
                });
                return false;
            }
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return false;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows, -1);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted;
    // one more row than slots, the zero row of the skipped slots (id -1)
    ggml_cuda_pool_alloc<char>  dst_sorted;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_cuda_moe_batched_plan moe_plan;
    ggml_cuda_pool_alloc<int32_t> moe_meta_dev;
    ggml_cuda_pool_alloc<int32_t> moe_sorted_to_slot_dev;
    ggml_cuda_pool_alloc<int32_t> moe_zero_slots_dev;
    ggml_cuda_pool_alloc<float> moe_ab_dev;
#endif
    bool moe_batched_done = false;

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= -1 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    // TODO: removing the break here was done to make duplicate IDs work but this caused a ~10% performance regression, better solution needed.
                    // break;
                }
            }
        }
    }
    // the skipped slots have no sorted row, they take the zero row after the sorted rows
    const int64_t ne_sorted = ids_to_sorted_host.size();
    GGML_ASSERT(ne_sorted <= ne_get_rows);
    ids_to_sorted_host.resize(ne_get_rows);
    for (int32_t & id : ids_from_sorted_host) {
        if (id < 0) {
            id = ne_sorted;
        }
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (ggml_cuda_mul_mat_id_moe_batched_ok(src0, src1, dst, cc, ne12, n_expert_used, ne_get_rows,
            ne_sorted, type_src1_sorted)) {
        const int64_t dst_slot_stride = (int64_t) (dst->nb[1] / ggml_type_size(dst->type));
        moe_plan = ggml_cuda_moe_batched_plan_make(src0, tokens_per_expert, ne_sorted,
            ids_from_sorted_host, n_expert_used, ne_get_rows, dst_slot_stride);
        if (moe_plan.active) {
            moe_meta_dev.alloc(ctx.pool(), moe_plan.meta.size());
            CUDA_CHECK(cudaMemcpyAsync(moe_meta_dev.ptr, moe_plan.meta.data(),
                moe_plan.meta.size()*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            moe_sorted_to_slot_dev.alloc(ctx.pool(), moe_plan.sorted_to_slot.size());
            CUDA_CHECK(cudaMemcpyAsync(moe_sorted_to_slot_dev.ptr, moe_plan.sorted_to_slot.data(),
                moe_plan.sorted_to_slot.size()*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            if (!moe_plan.zero_slots.empty()) {
                moe_zero_slots_dev.alloc(ctx.pool(), moe_plan.zero_slots.size());
                CUDA_CHECK(cudaMemcpyAsync(moe_zero_slots_dev.ptr, moe_plan.zero_slots.data(),
                    moe_plan.zero_slots.size()*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            }
            moe_ab_dev.alloc(ctx.pool(), 2);
            static const float moe_ab_host[2] = { 1.0f, 0.0f };
            CUDA_CHECK(cudaMemcpyAsync(moe_ab_dev.ptr, moe_ab_host, 2*sizeof(float), cudaMemcpyHostToDevice, stream));
        }
    }
#endif

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (moe_plan.active) {
        ggml_cuda_mul_mat_id_moe_batched_run(ctx, src0, src1, dst, ids_to_sorted,
            moe_meta_dev.ptr, moe_sorted_to_slot_dev.ptr, moe_zero_slots_dev.ptr,
            (int64_t) moe_plan.zero_slots.size(), moe_ab_dev.ptr, moe_plan, stream);
        moe_batched_done = true;
    } else
#endif
    {
        src1_sorted.alloc(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
        dst_sorted.alloc(ctx.pool(), (ne2*n_expert_used + 1)*ne0*ts_dst_sorted);
        if (ne_sorted < ne_get_rows) {
            CUDA_CHECK(cudaMemsetAsync(dst_sorted.ptr + ne_sorted*ne0*ts_dst_sorted, 0, ne0*ts_dst_sorted, stream));
        }
        // only the slots that are not skipped have a sorted row
        if (ne_sorted > 0) {
            get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
                ne10, nb11, nb12, nb13,
                ne_sorted, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
                ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
            CUDA_CHECK(cudaGetLastError());
        }
        char * src1_data_cur = (char *) src1_sorted.ptr;
        char *  dst_data_cur = (char *)  dst_sorted.ptr;
        for (int64_t i02 = 0; i02 < ne02; ++i02) {
            if (tokens_per_expert[i02] == 0) {
                continue;
            }

            ggml_tensor src0_slice = *src0;
            src0_slice.ne[2]    = 1;
            src0_slice.nb[3]    = src0_slice.nb[2];
            src0_slice.op       = GGML_OP_VIEW;
            src0_slice.view_src = dst->src[0]; // non-const pointer to src0
            src0_slice.data     = (char *) src0->data + i02*nb02;

            ggml_tensor src1_slice;
            memset(&src1_slice, 0, sizeof(src1_slice));
            src1_slice.buffer = src1->buffer;
            src1_slice.type   = type_src1_sorted;
            src1_slice.ne[0]  = ne10;
            src1_slice.ne[1]  = tokens_per_expert[i02];
            src1_slice.ne[2]  = 1;
            src1_slice.ne[3]  = 1;
            src1_slice.nb[0]  = ts_src1_sorted;
            src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
            src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
            src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
            src1_slice.data   = src1_data_cur;

            ggml_tensor dst_slice;
            memset(&dst_slice, 0, sizeof(dst_slice));
            memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
            dst_slice.op     = GGML_OP_MUL_MAT; // ggml_prec_get_acc/ggml_prec_get_src check the op
            dst_slice.buffer = dst->buffer;
            dst_slice.type   = type_dst_sorted;
            dst_slice.ne[0]  = ne0;
            dst_slice.ne[1]  = tokens_per_expert[i02];
            dst_slice.ne[2]  = 1;
            dst_slice.ne[3]  = 1;
            dst_slice.nb[0]  = ts_dst_sorted;
            dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
            dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
            dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
            dst_slice.data   = dst_data_cur;

            ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
            CUDA_CHECK(cudaGetLastError());

            src1_data_cur += src1_slice.nb[2];
            dst_data_cur  +=  dst_slice.nb[2];
        }
    }

    if (!moe_batched_done) {
        get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
            ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
            ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
            nb1, nb2, nb3, stream);
    }
    return false;
}

// epilogue for a scaled MUL_MAT/MUL_MAT_ID (weight scale in src[2] dense / src[3] id)
#define CUDA_MUL_MAT_SCALE_BLOCK_SIZE 256
template <ggml_type type_dst>
static __global__ void mul_mat_scale_dense(ggml_cuda_float_type_t<type_dst> * dst, const float * scale,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t sne0, int64_t sne1, int64_t sne2, int64_t sne3,
        size_t snb0, size_t snb1, size_t snb2, size_t snb3) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2*ne3) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = (i / (ne0*ne1)) % ne2;
    const int64_t i3 = i / (ne0*ne1*ne2);
    const size_t si = (i0 % sne0)*snb0 + (i1 % sne1)*snb1 + (i2 % sne2)*snb2 + (i3 % sne3)*snb3;
    dst[i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[i]) * *(const float *) ((const char *) scale + si));
}

// strides are in bytes; channel_stride is zero for per-expert scalar scales
template <ggml_type type_dst>
static __global__ void mul_mat_scale_id(ggml_cuda_float_type_t<type_dst> * dst, const float * scale, const int32_t * ids,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ids_s0, int64_t ids_s1,
        size_t channel_stride, size_t expert_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = i / (ne0*ne1);
    const int64_t expert = ids[i1*ids_s0 + i2*ids_s1];
    if (expert < 0) {
        return;
    }
    dst[i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[i]) * *(const float *) ((const char *) scale + i0*channel_stride + expert*expert_stride));
}

template <ggml_type type_dst>
static void ggml_cuda_op_mul_mat_scale_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const bool is_id = dst->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    GGML_ASSERT(scale != NULL && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));

    dst_t       * dst_d   = (dst_t       *) dst->data;
    const float * scale_d = (const float *) scale->data;
    cudaStream_t  stream  = ctx.stream();

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];

    // per-expert scale is indexed through ids (scalar [n_expert] or 2D per-channel [n_out, n_expert]);
    // per-tensor / dense scale is a plain broadcast, for MUL_MAT_ID it also goes through ids to leave the skipped slots (id -1) at zero
    const bool per_channel_expert = is_id && scale->ne[0] == ne0 && scale->ne[1] == dst->src[0]->ne[2];
    const bool per_expert = is_id && (ggml_nelements(scale) == dst->src[0]->ne[2] || per_channel_expert);

    if (is_id) {
        const ggml_tensor * ids = dst->src[2];
        const int64_t total  = ne0*ne1*ne2;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_id<type_dst><<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, (const int32_t *) ids->data, ne0, ne1, ne2,
            ids->nb[0]/sizeof(int32_t), ids->nb[1]/sizeof(int32_t),
            per_channel_expert ? scale->nb[0] : 0, per_channel_expert ? scale->nb[1] : per_expert ? scale->nb[0] : 0);
    } else {
        const int64_t total  = ne0*ne1*ne2*ne3;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_dense<type_dst><<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, ne0, ne1, ne2, ne3,
            scale->ne[0], scale->ne[1], scale->ne[2], scale->ne[3],
            scale->nb[0], scale->nb[1], scale->nb[2], scale->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_op_mul_mat_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_mul_mat_scale_impl<GGML_TYPE_F32>(ctx, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_mul_mat_scale_impl<GGML_TYPE_BF16>(ctx, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_op_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool scale_folded = dst->op == GGML_OP_MUL_MAT_ID ?
        ggml_cuda_mul_mat_id(ctx, dst) : ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
    if (ggml_get_src_scale(dst, 0) != nullptr && !scale_folded) {
        ggml_cuda_op_mul_mat_scale(ctx, dst);
    }
}
