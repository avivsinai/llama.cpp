#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// fused [SCALE ->] [SIGMOID -> SCALE ->] DSV4_HC_POST -> RMS_NORM -> MUL (+ optional Q8_1 cache fill)
bool ggml_cuda_dsv4_hc_post_rms_norm_mul_eligible(const ggml_tensor * post_dst, const ggml_tensor * rms_node,
        const ggml_tensor * mul_node, const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out);
void ggml_cuda_op_dsv4_hc_post_rms_norm_mul(ggml_backend_cuda_context & ctx, ggml_tensor * post_dst,
        const ggml_tensor * rms_node, ggml_tensor * mul_node,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// fused shexp gate+sigmoid+mul+add + [SCALE ->] SIGMOID -> SCALE -> DSV4_HC_POST -> RMS_NORM -> MUL (+ optional Q8_1 cache fill)
bool ggml_cuda_dsv4_hc_post_rms_norm_mul_shexp_eligible(
        const ggml_tensor * w_gate, const ggml_tensor * cur,
        const ggml_tensor * moe_out, const ggml_tensor * shexp,
        const ggml_tensor * post_dst, const ggml_tensor * rms_node,
        const ggml_tensor * mul_node, const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out);
void ggml_cuda_op_dsv4_hc_post_rms_norm_mul_shexp(ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_gate, const ggml_tensor * cur,
        const ggml_tensor * moe_out, const ggml_tensor * shexp,
        ggml_tensor * post_dst, const ggml_tensor * rms_node, ggml_tensor * mul_node,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);
