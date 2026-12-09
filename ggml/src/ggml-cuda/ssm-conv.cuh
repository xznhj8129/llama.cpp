#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// ssm_conv + silu with the conv-state gather, concat and update copies folded in; ctx.p60_conv_state holds the plan
void ggml_cuda_p60_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_tensor * ssm_conv, ggml_tensor * silu_dst);
