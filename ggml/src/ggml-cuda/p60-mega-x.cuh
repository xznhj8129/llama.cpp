#pragma once

#include "common.cuh"
#include "p60-mega.cuh"

// Exact persistent kernels for generation steps (GGML_CUDA_P60_MEGAX=1 with GGML_CUDA_P60_EXACT=1, see p60-mega-x.cu):
// 1..6 tokens, every token bit-identical to the stock single-token kernels.
void ggml_cuda_p60_mega_moe_x(ggml_backend_cuda_context & ctx, const ggml_cuda_p60_mega_moe_args & args, int n_tokens);
