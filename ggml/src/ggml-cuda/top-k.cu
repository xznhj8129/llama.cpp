#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

#if !defined(GGML_USE_HIP)

// Partial selection for small k, obtaining the k largest elements without a full sort.
// CUDA only: __shfl_xor_sync below takes cub's 3-argument form, but the HIP vendor header
// (ggml-cuda/vendors/hip.h) maps it to a 4-argument macro, so this fails to compile under
// GGML_USE_HIP.  The kernels also assume a 32-lane warp throughout (CUDA_TOP_K_WARPS,
// threadIdx.x & 31 / >> 5, e*32), which does not hold on AMD's 64-lane wavefronts even once
// the call compiles.  HIP keeps using upstream's own fallback (top_k_radix_cuda above, or the
// full sort) unconditionally -- see the #if !defined(GGML_USE_HIP) guard around this block.
//
// Comparisons use the same monotonic uint32 mapping cub uses, not float, and break ties toward
// the smaller index (cub's radix sort is stable, so the original order -- ascending index -- is
// preserved).  That reproduces the radix sort's ordering down to signed zeros and NaNs, so the
// replacement is bit-identical.
#define CUDA_TOP_K_BLOCK      256
#define CUDA_TOP_K_WARPS      (CUDA_TOP_K_BLOCK/32)
#define CUDA_TOP_K_MAX_K      16
#define CUDA_TOP_K_MAX_BLOCKS 128
#define CUDA_TOP_K_MIN_NCOLS  4096
#define CUDA_TOP_K_MAX_ELEMS  16
// Candidates held by one lane during the in-block merge (= ceil(WARPS*MAX_K / 32))
#define CUDA_TOP_K_MERGE      ((CUDA_TOP_K_WARPS*CUDA_TOP_K_MAX_K + 31)/32)

// Map a float to an order-preserving unsigned integer.  This is the mapping cub's radix sort uses
// internally, so signed zeros and NaNs order the same way.
static __device__ __forceinline__ uint32_t top_k_key(const float v) {
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Pack the key into the high 32 bits and ~idx into the low 32.  A plain unsigned comparison then
// yields "key descending, index ascending" -- the same order as cub's stable radix sort -- and
// every comparison branch disappears.  For idx >= 0 the top bit of ~idx is always set, so a
// packed value of 0 can only mean "no candidate".
// Measured 2x faster than shuffling two 32-bit values and comparing with branches
// (stage 1: 22.5 -> 11.3 us).
static __device__ __forceinline__ uint64_t top_k_pack(const uint32_t k32, const int i32) {
    return ((uint64_t) k32 << 32) | (uint32_t) ~(uint32_t) i32;
}

// Broadcast the warp maximum to every lane.  Avoiding __syncthreads is the point: doing the same
// thing with a block-wide tree reduction makes the k rounds of barriers the bottleneck
// (70.9 us against 20.6 us at k = 10).
static __device__ __forceinline__ void top_k_warp_max(uint64_t & p) {
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        const uint64_t o = __shfl_xor_sync(0xffffffffu, p, s);
        p = o > p ? o : p;
    }
}

// Stage 1: each warp produces the top k of its own share, and warp 0 merges them within the block.
// The share stays in registers, so the k rounds never re-read memory.
template <int ELEMS>
static __global__ void __launch_bounds__(CUDA_TOP_K_BLOCK)
    k_top_k_stage1(const float * __restrict__ x, uint64_t * __restrict__ out,
                   const int ncols, const int k) {
    __shared__ uint64_t sp[CUDA_TOP_K_WARPS*CUDA_TOP_K_MAX_K];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    const float * row   = x + (int64_t) blockIdx.y*ncols;
    const int     wbase = blockIdx.x*(CUDA_TOP_K_BLOCK*ELEMS) + warp*(32*ELEMS);

    uint64_t p[ELEMS];
#pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        const int i = wbase + e*32 + lane;
        p[e] = i < ncols ? top_k_pack(top_k_key(row[i]), i) : 0ull;
    }

    for (int r = 0; r < k; ++r) {
        uint64_t b = 0;
#pragma unroll
        for (int e = 0; e < ELEMS; ++e) { b = p[e] > b ? p[e] : b; }
        top_k_warp_max(b);
        if (lane == 0) {
            sp[warp*k + r] = b;
        }
        // Remove the selected element from this lane's share (indices are unique within a row, so
        // at most one matches)
#pragma unroll
        for (int e = 0; e < ELEMS; ++e) { if (p[e] == b) { p[e] = 0ull; } }
    }
    __syncthreads();

    if (warp != 0) {
        return;
    }
    const int M = CUDA_TOP_K_WARPS*k;
    uint64_t c[CUDA_TOP_K_MERGE];
#pragma unroll
    for (int e = 0; e < CUDA_TOP_K_MERGE; ++e) {
        const int i = e*32 + lane;
        c[e] = i < M ? sp[i] : 0ull;
    }
    uint64_t * o = out + ((int64_t) blockIdx.y*gridDim.x + blockIdx.x)*k;
    for (int r = 0; r < k; ++r) {
        uint64_t b = 0;
#pragma unroll
        for (int e = 0; e < CUDA_TOP_K_MERGE; ++e) { b = c[e] > b ? c[e] : b; }
        top_k_warp_max(b);
        if (lane == 0) {
            o[r] = b;
        }
#pragma unroll
        for (int e = 0; e < CUDA_TOP_K_MERGE; ++e) { if (c[e] == b) { c[e] = 0ull; } }
    }
}

// Stage 2: reduce stage 1's candidates (blocks x k of them) to the final top k.
// The candidates have distinct indices within a row, since stage 1's blocks partition the row.
template <int ELEMS>
static __global__ void __launch_bounds__(CUDA_TOP_K_BLOCK)
    k_top_k_stage2(const uint64_t * __restrict__ in, int * __restrict__ dst,
                   const int ncand, const int k) {
    __shared__ uint64_t sp[CUDA_TOP_K_WARPS*CUDA_TOP_K_MAX_K];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    const uint64_t * cp = in + (int64_t) blockIdx.y*ncand;

    uint64_t p[ELEMS];
#pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        const int i = warp*(32*ELEMS) + e*32 + lane;
        p[e] = i < ncand ? cp[i] : 0ull;
    }

    for (int r = 0; r < k; ++r) {
        uint64_t b = 0;
#pragma unroll
        for (int e = 0; e < ELEMS; ++e) { b = p[e] > b ? p[e] : b; }
        top_k_warp_max(b);
        if (lane == 0) {
            sp[warp*k + r] = b;
        }
#pragma unroll
        for (int e = 0; e < ELEMS; ++e) { if (p[e] == b) { p[e] = 0ull; } }
    }
    __syncthreads();

    if (warp != 0) {
        return;
    }
    const int M = CUDA_TOP_K_WARPS*k;
    uint64_t c[CUDA_TOP_K_MERGE];
#pragma unroll
    for (int e = 0; e < CUDA_TOP_K_MERGE; ++e) {
        const int i = e*32 + lane;
        c[e] = i < M ? sp[i] : 0ull;
    }
    int * out = dst + (int64_t) blockIdx.y*k;
    for (int r = 0; r < k; ++r) {
        uint64_t b = 0;
#pragma unroll
        for (int e = 0; e < CUDA_TOP_K_MERGE; ++e) { b = c[e] > b ? c[e] : b; }
        top_k_warp_max(b);
        if (lane == 0) {
            out[r] = (int) ~(uint32_t) b;
        }
#pragma unroll
        for (int e = 0; e < CUDA_TOP_K_MERGE; ++e) { if (c[e] == b) { c[e] = 0ull; } }
    }
}

// Radix select for large k.  The full segmented sort the CUB path falls back to is wasted work
// when only k of ncols indices are wanted: at ncols = 40544, k = 2051 it costs 133 us against
// the 162 KB the row actually occupies.
//
// Elements are compared as the 64-bit pack (ordered_key << 32) | ~idx, so a plain unsigned
// descending order reproduces the stable sort's "key descending, index ascending" exactly, and
// every pack in a row is distinct.  The k-th largest pack is therefore resolved to a single
// element and no tie handling is left over.
//
// The output is index-ascending, not value-descending like the sort this replaces.  Consumers that
// gather in top_k order see a different permutation, so the env var is the precondition: a gather
// built on ascending indices is reproducible, an atomic-order one is not.
#define CUDA_TOP_K_SEL_BITS   8
#define CUDA_TOP_K_SEL_BINS   (1 << CUDA_TOP_K_SEL_BITS)
#define CUDA_TOP_K_SEL_BLOCK  CUDA_TOP_K_SEL_BINS
#define CUDA_TOP_K_SEL_MAXBPR 64

struct top_k_sel_state {
    uint64_t prefix;
    uint64_t mask;
    int      rank;
};

static __device__ __forceinline__ uint64_t top_k_sel_pack(const float v, const int i) {
    const uint32_t b = __float_as_uint(v);
    const uint32_t k = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return ((uint64_t) k << 32) | (uint32_t) ~(uint32_t) i;
}

static __global__ void k_top_k_sel_init(top_k_sel_state * states, const int nrows, const int k,
                                        const uint64_t prefix0, const uint64_t mask0) {
    const int row = blockIdx.x*blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = { prefix0, mask0, k };
    }
}

static __global__ void __launch_bounds__(CUDA_TOP_K_SEL_BLOCK)
    k_top_k_sel_hist(const float * __restrict__ x, const top_k_sel_state * __restrict__ states,
                     int * __restrict__ hist, const int ncols, const int bpr, const int shift) {
    __shared__ int h[CUDA_TOP_K_SEL_BINS];

    const int row = blockIdx.x / bpr;
    const int rb  = blockIdx.x % bpr;
    const int tid = threadIdx.x;

    h[tid] = 0;
    __syncthreads();

    const top_k_sel_state st  = states[row];
    const float *         src = x + (int64_t) row*ncols;

    for (int col = rb*CUDA_TOP_K_SEL_BLOCK + tid; col < ncols; col += bpr*CUDA_TOP_K_SEL_BLOCK) {
        const uint64_t p = top_k_sel_pack(src[col], col);
        if ((p & st.mask) == st.prefix) {
            atomicAdd(&h[(int) ((p >> shift) & (CUDA_TOP_K_SEL_BINS - 1))], 1);
        }
    }
    __syncthreads();

    hist[((int64_t) row*bpr + rb)*CUDA_TOP_K_SEL_BINS + tid] = h[tid];
}

static __global__ void __launch_bounds__(CUDA_TOP_K_SEL_BLOCK)
    k_top_k_sel_scan(const int * __restrict__ hist, top_k_sel_state * __restrict__ states,
                     const int bpr, const int shift) {
    __shared__ int h[CUDA_TOP_K_SEL_BINS];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    int c = 0;
    for (int rb = 0; rb < bpr; ++rb) {
        c += hist[((int64_t) row*bpr + rb)*CUDA_TOP_K_SEL_BINS + tid];
    }
    h[tid] = c;
    __syncthreads();

    // inclusive suffix sum: h[b] becomes the population of every bin at or above b
    for (int s = 1; s < CUDA_TOP_K_SEL_BINS; s <<= 1) {
        const int up = tid + s < CUDA_TOP_K_SEL_BINS ? h[tid + s] : 0;
        __syncthreads();
        h[tid] += up;
        __syncthreads();
    }

    const int rank = states[row].rank;
    __syncthreads();

    // the winning bin is the lowest whose suffix still reaches rank
    if (h[tid] >= rank && (tid + 1 == CUDA_TOP_K_SEL_BINS || h[tid + 1] < rank)) {
        top_k_sel_state st = states[row];
        st.rank    = rank - (tid + 1 == CUDA_TOP_K_SEL_BINS ? 0 : h[tid + 1]);
        st.prefix |= (uint64_t) (uint32_t) tid << shift;
        st.mask   |= (uint64_t) (CUDA_TOP_K_SEL_BINS - 1) << shift;
        states[row] = st;
    }
}

static __global__ void __launch_bounds__(CUDA_TOP_K_SEL_BLOCK)
    k_top_k_sel_count(const float * __restrict__ x, const top_k_sel_state * __restrict__ states,
                      int * __restrict__ cnt, const int ncols, const int chunk, const int bpr) {
    __shared__ int s[CUDA_TOP_K_SEL_BLOCK];

    const int row = blockIdx.x / bpr;
    const int cb  = blockIdx.x % bpr;
    const int tid = threadIdx.x;

    const uint64_t cut = states[row].prefix;
    const float *  src = x + (int64_t) row*ncols;
    const int      beg = cb*chunk;
    const int      end = min(beg + chunk, ncols);

    int c = 0;
    for (int col = beg + tid; col < end; col += CUDA_TOP_K_SEL_BLOCK) {
        c += top_k_sel_pack(src[col], col) >= cut;
    }
    s[tid] = c;
    __syncthreads();

    for (int o = CUDA_TOP_K_SEL_BLOCK/2; o > 0; o >>= 1) {
        if (tid < o) {
            s[tid] += s[tid + o];
        }
        __syncthreads();
    }
    if (tid == 0) {
        cnt[(int64_t) row*bpr + cb] = s[0];
    }
}

static __global__ void __launch_bounds__(CUDA_TOP_K_SEL_MAXBPR)
    k_top_k_sel_base(int * __restrict__ cnt, const int bpr) {
    __shared__ int s[CUDA_TOP_K_SEL_MAXBPR];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int own = tid < bpr ? cnt[(int64_t) row*bpr + tid] : 0;

    s[tid] = own;
    __syncthreads();
    for (int o = 1; o < CUDA_TOP_K_SEL_MAXBPR; o <<= 1) {
        const int v = tid >= o ? s[tid - o] : 0;
        __syncthreads();
        s[tid] += v;
        __syncthreads();
    }
    if (tid < bpr) {
        cnt[(int64_t) row*bpr + tid] = s[tid] - own;
    }
}

// Chunks are contiguous and each one writes at its own scanned base, so the k indices come out in
// ascending order whatever the block schedule is.
static __global__ void __launch_bounds__(CUDA_TOP_K_SEL_BLOCK)
    k_top_k_sel_write(const float * __restrict__ x, int * __restrict__ dst,
                      const top_k_sel_state * __restrict__ states, const int * __restrict__ base,
                      const int ncols, const int k, const int chunk, const int bpr) {
    __shared__ int s[CUDA_TOP_K_SEL_BLOCK];

    const int row = blockIdx.x / bpr;
    const int cb  = blockIdx.x % bpr;
    const int tid = threadIdx.x;

    const uint64_t cut = states[row].prefix;
    const float *  src = x + (int64_t) row*ncols;
    int *          out = dst + (int64_t) row*k;
    const int      beg = cb*chunk;
    const int      end = min(beg + chunk, ncols);

    int run = base[(int64_t) row*bpr + cb];

    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int c0 = beg; c0 < end; c0 += CUDA_TOP_K_SEL_BLOCK) {
        const int      col = c0 + tid;
        const bool     f   = col < end && top_k_sel_pack(src[col], col) >= cut;
        const uint32_t m   = __ballot_sync(0xffffffffu, f);

        if (lane == 0) {
            s[warp] = __popc(m);
        }
        __syncthreads();

        int wbase = 0;
        for (int w = 0; w < warp; ++w) {
            wbase += s[w];
        }
        if (f) {
            out[run + wbase + __popc(m & ((1u << lane) - 1))] = col;
        }

        int total = 0;
        for (int w = 0; w < CUDA_TOP_K_SEL_BLOCK/32; ++w) {
            total += s[w];
        }
        __syncthreads();
        run += total;
    }
}

static bool top_k_select_cuda(ggml_cuda_pool & pool, const float * src, int * dst,
                              const int ncols, const int nrows, const int k, cudaStream_t stream) {
    static const bool enabled = getenv("GGML_CUDA_TOP_K_SELECT") != nullptr &&
                                std::atoi(getenv("GGML_CUDA_TOP_K_SELECT"));
    if (!enabled || k < 1 || k >= ncols || ncols < CUDA_TOP_K_MIN_NCOLS || nrows < 1) {
        return false;
    }

    // ~idx is constant in every byte above the highest index bit, so those rounds are settled up front
    uint64_t prefix0 = 0;
    uint64_t mask0   = 0;
    for (int shift = 0; shift < 32; shift += CUDA_TOP_K_SEL_BITS) {
        if (((uint32_t) (ncols - 1) >> shift) != 0) {
            continue;
        }
        prefix0 |= (uint64_t) (CUDA_TOP_K_SEL_BINS - 1) << shift;
        mask0   |= (uint64_t) (CUDA_TOP_K_SEL_BINS - 1) << shift;
    }

    const int bpr = std::min((ncols + CUDA_TOP_K_SEL_BLOCK - 1) / CUDA_TOP_K_SEL_BLOCK,
                             CUDA_TOP_K_SEL_MAXBPR);

    ggml_cuda_pool_alloc<top_k_sel_state> states_alloc(pool, nrows);
    ggml_cuda_pool_alloc<int>             hist_alloc(pool, (size_t) nrows*bpr*CUDA_TOP_K_SEL_BINS);

    top_k_sel_state * states = states_alloc.get();
    int *             hist   = hist_alloc.get();

    k_top_k_sel_init<<<(nrows + 255)/256, 256, 0, stream>>>(states, nrows, k, prefix0, mask0);

    const dim3 grid(bpr*nrows);
    for (int shift = 64 - CUDA_TOP_K_SEL_BITS; shift >= 0; shift -= CUDA_TOP_K_SEL_BITS) {
        if (((mask0 >> shift) & (CUDA_TOP_K_SEL_BINS - 1)) == CUDA_TOP_K_SEL_BINS - 1) {
            continue;
        }
        k_top_k_sel_hist<<<grid, CUDA_TOP_K_SEL_BLOCK, 0, stream>>>(src, states, hist, ncols, bpr, shift);
        k_top_k_sel_scan<<<nrows, CUDA_TOP_K_SEL_BLOCK, 0, stream>>>(hist, states, bpr, shift);
    }
    const int chunk = (ncols + bpr - 1) / bpr;
    int * cnt = hist;   // the histogram buffer is free once the passes are done

    k_top_k_sel_count<<<grid, CUDA_TOP_K_SEL_BLOCK, 0, stream>>>(src, states, cnt, ncols, chunk, bpr);
    k_top_k_sel_base<<<nrows, CUDA_TOP_K_SEL_MAXBPR, 0, stream>>>(cnt, bpr);
    k_top_k_sel_write<<<grid, CUDA_TOP_K_SEL_BLOCK, 0, stream>>>(src, dst, states, cnt, ncols, k, chunk, bpr);

    return true;
}

static bool top_k_partial_cuda(ggml_cuda_pool & pool, const float * src, int * dst,
                               const int ncols, const int nrows, const int k, cudaStream_t stream) {
    static const bool disable = getenv("GGML_CUDA_DISABLE_TOP_K_PARTIAL") != nullptr &&
                                std::atoi(getenv("GGML_CUDA_DISABLE_TOP_K_PARTIAL"));
    if (disable || k < 1 || k > CUDA_TOP_K_MAX_K || ncols < CUDA_TOP_K_MIN_NCOLS || nrows < 1) {
        return false;
    }

    // Give each thread a larger share to keep the block count down: candidates = blocks x k, so
    // too many blocks makes stage 2 expensive
    int elems = 1;
    while (elems < CUDA_TOP_K_MAX_ELEMS &&
           (int64_t) ncols > (int64_t) CUDA_TOP_K_BLOCK*elems*CUDA_TOP_K_MAX_BLOCKS) {
        elems *= 2;
    }
    if ((int64_t) ncols > (int64_t) CUDA_TOP_K_BLOCK*elems*CUDA_TOP_K_MAX_BLOCKS) {
        return false;   // leave anything larger to the existing sort
    }

    const int stripe = CUDA_TOP_K_BLOCK*elems;
    const int nb     = (ncols + stripe - 1) / stripe;
    const int ncand  = nb*k;

    int elems2 = 1;
    while (elems2 < CUDA_TOP_K_MAX_ELEMS && ncand > CUDA_TOP_K_BLOCK*elems2) {
        elems2 *= 2;
    }
    if (ncand > CUDA_TOP_K_BLOCK*elems2) {
        return false;
    }

    ggml_cuda_pool_alloc<uint64_t> cand_alloc(pool, (size_t) ncand*nrows);

    const dim3 g1(nb, nrows, 1);
    const dim3 g2(1,  nrows, 1);

#define CUDA_TOP_K_LAUNCH1(E)                                                                    \
    case E: k_top_k_stage1<E><<<g1, CUDA_TOP_K_BLOCK, 0, stream>>>(                              \
                src, cand_alloc.get(), ncols, k); break
    switch (elems) {
        CUDA_TOP_K_LAUNCH1(1);
        CUDA_TOP_K_LAUNCH1(2);
        CUDA_TOP_K_LAUNCH1(4);
        CUDA_TOP_K_LAUNCH1(8);
        CUDA_TOP_K_LAUNCH1(16);
        default: return false;
    }
#undef CUDA_TOP_K_LAUNCH1

#define CUDA_TOP_K_LAUNCH2(E)                                                                    \
    case E: k_top_k_stage2<E><<<g2, CUDA_TOP_K_BLOCK, 0, stream>>>(                              \
                cand_alloc.get(), dst, ncand, k); break
    switch (elems2) {
        CUDA_TOP_K_LAUNCH2(1);
        CUDA_TOP_K_LAUNCH2(2);
        CUDA_TOP_K_LAUNCH2(4);
        CUDA_TOP_K_LAUNCH2(8);
        CUDA_TOP_K_LAUNCH2(16);
        default: return false;
    }
#undef CUDA_TOP_K_LAUNCH2

    return true;
}

#endif // !defined(GGML_USE_HIP)


void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

#if !defined(GGML_USE_HIP) && !defined(CUB_TOP_K_AVAILABLE)
    // Without cub::DeviceTopK, CUDA builds otherwise fall through to "full sort, take the
    // first k" below.  This guard runs before that, so the 172 us -> low tens of us
    // (n = 151936, k = 10) measurement is CUDA-only; HIP builds never take this path (see
    // the #if !defined(GGML_USE_HIP) around top_k_partial_cuda's definition above for why)
    // and keep using upstream's own fallback (radix top-k above ncols = 1024, full sort at
    // or under it).
    if (ncols <= INT_MAX && nrows <= INT_MAX && k <= INT_MAX &&
        top_k_partial_cuda(pool, src0_d, dst_d, (int) ncols, (int) nrows, (int) k, stream)) {
        return;
    }
    if (ncols <= INT_MAX && nrows <= INT_MAX && k <= INT_MAX &&
        top_k_select_cuda(pool, src0_d, dst_d, (int) ncols, (int) nrows, (int) k, stream)) {
        return;
    }
#endif  // !defined(GGML_USE_HIP) && !defined(CUB_TOP_K_AVAILABLE)

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
