#pragma once

#include "common.cuh"

// Single-token matvec for NVIDIA GPUs without dp4a (sm_60), with fp16x2 math.
// Returns false if the case is not supported; the caller then uses stock MMVQ. On by default; GGML_CUDA_P60_MMVQ=0 disables it.
bool ggml_cuda_mmvq_p60(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion);

// Fused RMS norm * weight for 2048-wide rows that also fills the mmvq-p60 activation cache for its output.
// Returns false (and does nothing) if not applicable. GGML_CUDA_P60_FUSE_NORM=0 disables it.
bool ggml_cuda_p60_rms_norm_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * rms_norm, ggml_tensor * mul_tensor);

// Fused swiglu (silu(gate) * up) that also fills the mmvq-p60 activation cache for its output (the ffn_down input).
// Returns false (and does nothing) if not applicable. GGML_CUDA_P60_FUSE_GLU=0 disables it.
bool ggml_cuda_p60_swiglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Fused [add0 ->] add1 -> RMS norm -> mul for 2048-wide rows: stores add1 (the residual stream) and the normalized
// output; add0 (may be null) must be used only by add1. Returns false if not applicable. GGML_CUDA_P60_FUSE_ADD=0 disables it.
bool ggml_cuda_p60_add_rms_norm_mul(ggml_backend_cuda_context & ctx, ggml_tensor * add0, ggml_tensor * add1,
    const ggml_tensor * rms_norm, ggml_tensor * mul_tensor);
