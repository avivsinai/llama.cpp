#pragma once

#include "common.cuh"
#include "vecdotq.cuh"
#include "unary.cuh"

// Maxwell sm_52 optimized MoE (MUL_MAT_ID) kernels for Q4_K, Q5_K, and Q6_K.
//
// Design principles:
// 1. Hoist Q8_1 activation loads, sm52_unpack_s8x4 PRMT unpacks (uy0..uy3), and
//    7-IADD dot2 sums ONCE across all c_rows_per_warp rows AND across {up, gate}
//    when fused (eliminating 2x-4x redundant y loads, PRMTs, and dp4a(0x01010101)).
// 2. For Q4_K (144B, %16==0) and Q5_K (176B, %16==0), dm(4B) + scales(12B) sit at
//    offset 0..15 (16B-aligned!) -> load all 16B in ONE LDG.E.CI.128 (uint4 __ldg)
//    instead of 3x LDG.U16 + 1x LDG.32; qs & qh are already 16B-aligned in stock AoS.
// 3. For Q6_K (210B, 2B-aligned), use in-place 4-row Planar Q6_K (4 * nb * 210 B,
//    %16==0 for even nb) with 100% coalesced 64-bit uint2 LDG.E.CI.64 loads and
//    compile-time sub-row offsets across all 4 rows of the group; AoS fallback uses
//    explicit uint16_t __ldg so loads stay in Maxwell's RO/Texture L1 cache.
// 4. Handle ncols_dst == 1 with 4 warps/CTA (128 threads/CTA = full occupancy) and
//    ncols_dst == 2..8 with blockDim = (32, ncols_dst).

static inline int get_sm52_moe_opt_mode() {
    static const int mode = []() {
        const char * v = getenv("GGML_CUDA_SM52_MOE_OPT");
        if (!v || v[0] == '\0') return 1;
        return atoi(v);
    }();
    return mode;
}

static inline int get_sm52_moe_iq4xs_mode() {
    static const int mode = []() {
        const char * v = getenv("GGML_CUDA_SM52_MOE_IQ4XS");
        if (!v || v[0] == '\0') return 1;
        return atoi(v);
    }();
    return mode;
}

static __device__ __forceinline__ uint32_t sm52_ldg_u32_b2(const void * ptr, int int_idx) {
    const uint16_t * p = ((const uint16_t *) ptr) + (int_idx << 1);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    const uint32_t lo = (uint32_t) __ldg(p + 0);
    const uint32_t hi = (uint32_t) __ldg(p + 1);
#else
    const uint32_t lo = (uint32_t) p[0];
    const uint32_t hi = (uint32_t) p[1];
#endif
    return lo | (hi << 16);
}

static __device__ __forceinline__ float sm52_apply_glu_epilogue(
        float result, float gate_value, const ggml_cuda_mm_fusion_args_device & fusion,
        uint32_t bias_idx) {
    if (fusion.x_bias) {
        result += ((const float *) fusion.x_bias)[bias_idx];
    }
    if (fusion.gate) {
        if (fusion.gate_bias) {
            gate_value += ((const float *) fusion.gate_bias)[bias_idx];
        }
        switch (fusion.glu_op) {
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
                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, fusion.glu_limit);
                break;
            default:
                result = result * gate_value;
                break;
        }
    }
    return result;
}

// Hoisted AoS Q8_0 shared-expert (SH9 9th-route) fused gate+up+GLU helper for Maxwell sm_52.
// Shares Q8_1 activation loads + sm52_unpack_s8x4 PRMT unpacks across {up, gate} x c_rows_per_warp.
template <int c_rows_per_warp>
static __device__ __forceinline__ void sm52_run_shared_q8_0_glu(
        const void * __restrict__ vy,
        const ggml_cuda_mm_fusion_args_device & fusion,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_col_y,
        const uint32_t row0, const uint32_t token_idx) {
    const int nb_q8 = (int) (ncols_x / QK8_0);
    const block_q8_0 * x_base = ((const block_q8_0 *) fusion.shared_up)   + (size_t) row0 * nb_q8;
    const block_q8_0 * g_base = ((const block_q8_0 *) fusion.shared_gate) + (size_t) row0 * nb_q8;
    const block_q8_1 * y_base = ((const block_q8_1 *) vy)                 + (size_t) token_idx * stride_col_y;
    float * dst_row = fusion.shared_dst + (size_t) token_idx * fusion.shared_stride_col_dst + row0;

    // 4 lanes per block_q8_0 (8 blocks per warp iter), each lane computes 8 int8s = 2 uint32_t.
    const int blk0   = (int) (threadIdx.x >> 2);
    const int sub    = (int) (threadIdx.x & 3);
    const int q8_off = sub << 1;

    float tmp[c_rows_per_warp]      = {0.0f};
    float tmp_gate[c_rows_per_warp] = {0.0f};
    const bool full_tile = (row0 + c_rows_per_warp <= nrows_x);

    for (int blk = blk0; blk < nb_q8; blk += 8) {
        const block_q8_1 * by = y_base + blk;
        const uint32_t * qy   = ((const uint32_t *) by->qs) + q8_off;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
        const uint32_t u0 = __ldg(qy + 0);
        const uint32_t u1 = __ldg(qy + 1);
        const float d8    = __low2float(__ldg(&by->ds));
#else
        const uint32_t u0 = qy[0];
        const uint32_t u1 = qy[1];
        const float d8    = __low2float(by->ds);
#endif
        const sm52_u4_unpacked uy0 = sm52_unpack_s8x4(u0);
        const sm52_u4_unpacked uy1 = sm52_unpack_s8x4(u1);

#pragma unroll
        for (int i = 0; i < c_rows_per_warp; ++i) {
            if (full_tile || row0 + i < nrows_x) {
                const block_q8_0 * bx = x_base + (size_t) i * nb_q8 + blk;
                const block_q8_0 * bg = g_base + (size_t) i * nb_q8 + blk;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                const float dx = __half2float(__ldg(&bx->d));
                const float dg = __half2float(__ldg(&bg->d));
#else
                const float dx = __half2float(bx->d);
                const float dg = __half2float(bg->d);
#endif
                const uint32_t x0 = sm52_ldg_u32_b2(bx->qs, q8_off + 0);
                const uint32_t x1 = sm52_ldg_u32_b2(bx->qs, q8_off + 1);
                int sx = sm52_dp4a_prepacked(x0, uy0, 0);
                sx     = sm52_dp4a_prepacked(x1, uy1, sx);
                tmp[i] += (dx * d8) * (float) sx;

                const uint32_t g0 = sm52_ldg_u32_b2(bg->qs, q8_off + 0);
                const uint32_t g1 = sm52_ldg_u32_b2(bg->qs, q8_off + 1);
                int sg = sm52_dp4a_prepacked(g0, uy0, 0);
                sg     = sm52_dp4a_prepacked(g1, uy1, sg);
                tmp_gate[i] += (dg * d8) * (float) sg;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < c_rows_per_warp; ++i) {
        tmp[i]      = warp_reduce_sum<32>(tmp[i]);
        tmp_gate[i] = warp_reduce_sum<32>(tmp_gate[i]);
        if (threadIdx.x == 0 && row0 + i < nrows_x) {
            dst_row[i] = sm52_apply_glu_epilogue(tmp[i], tmp_gate[i], fusion, 0u);
        }
    }
}

// Bit-exact Q4_K dot product using pre-unpacked Q8_1 activations (uy0..uy3) and hoisted d8_dot2.
// Keeps fused Q4_K at 56 regs (<=64 Maxwell 2x occupancy tier; uint4 hdr pushes fused Q4_K to 68 regs).
static __device__ __forceinline__ float sm52_q4k_dot_prepacked(
        const block_q4_K * __restrict__ bq4_K,
        int bq8_offset, int ir, int jm, uint32_t hi,
        const sm52_u4_unpacked & uy0, const sm52_u4_unpacked & uy1,
        const sm52_u4_unpacked & uy2, const sm52_u4_unpacked & uy3,
        float d8_0, float d8_1, float d8_dot2_0, float d8_dot2_1) {
    const uint32_t * q4 = (const uint32_t *) (bq4_K->qs + 16 * bq8_offset + 4 * ir);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    const uint32_t v0 = __ldg(&q4[0]);
    const uint32_t v1 = __ldg(&q4[4]);
    const uint16_t * scales = (const uint16_t *) bq4_K->scales;
    const uint32_t s0 = __ldg(&scales[jm + 0]);
    const uint32_t s2 = __ldg(&scales[jm + 2]);
    const uint32_t s4 = __ldg(&scales[jm + 4]);
    const float2 dm4f = __half22float2(__ldg(&bq4_K->dm));
#else
    const uint32_t v0 = q4[0];
    const uint32_t v1 = q4[4];
    const uint16_t * scales = (const uint16_t *) bq4_K->scales;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const float2 dm4f = __half22float2(bq4_K->dm);
#endif

    const uint32_t aux0 = (((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    const uint32_t aux1 = (((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
    const int sc0 = (int) (aux0 & 0xffu);
    const int sc1 = (int) ((aux0 >> 8) & 0xffu);
    const int m0  = (int) (aux1 & 0xffu);
    const int m1  = (int) ((aux1 >> 8) & 0xffu);

    const int dot1_0 = sm52_dp4a_prepacked(v0 & 0x0F0F0F0Fu, uy0,
                       sm52_dp4a_prepacked(v1 & 0x0F0F0F0Fu, uy1, 0));
    const int dot1_1 = sm52_dp4a_prepacked((v0 >> 4) & 0x0F0F0F0Fu, uy2,
                       sm52_dp4a_prepacked((v1 >> 4) & 0x0F0F0F0Fu, uy3, 0));

    const float sumf_d = d8_0 * (float) (dot1_0 * sc0) + d8_1 * (float) (dot1_1 * sc1);
    const float sumf_m = d8_dot2_0 * (float) m0 + d8_dot2_1 * (float) m1;
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

// Bit-exact Q5_K dot product using 128-bit __ldg header (dm + scales), pre-unpacked Q8_1, and hoisted d8_dot2.
static __device__ __forceinline__ float sm52_q5k_dot_prepacked(
        const block_q5_K * __restrict__ bq5_K,
        int bq8_offset, int ir, int jm, uint32_t hi,
        const sm52_u4_unpacked & uy0, const sm52_u4_unpacked & uy1,
        const sm52_u4_unpacked & uy2, const sm52_u4_unpacked & uy3,
        float d8_0, float d8_1, float d8_dot2_0, float d8_dot2_1) {
    const uint32_t * ql = (const uint32_t *) (bq5_K->qs + 16 * bq8_offset + 4 * ir);
    const uint32_t * qh = (const uint32_t *) (bq5_K->qh + 4 * ir);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    const uint4 hdr    = __ldg((const uint4 *) bq5_K);
    const uint32_t vl0 = __ldg(&ql[0]);
    const uint32_t vl1 = __ldg(&ql[4]);
    const uint32_t vh0 = __ldg(&qh[0]) >> bq8_offset;
    const uint32_t vh1 = __ldg(&qh[4]) >> bq8_offset;
#else
    const uint4 hdr    = *((const uint4 *) bq5_K);
    const uint32_t vl0 = ql[0];
    const uint32_t vl1 = ql[4];
    const uint32_t vh0 = qh[0] >> bq8_offset;
    const uint32_t vh1 = qh[4] >> bq8_offset;
#endif
    const int sh = jm << 4;
    const uint32_t s0 = (hdr.y >> sh) & 0xFFFFu;
    const uint32_t s2 = (hdr.z >> sh) & 0xFFFFu;
    const uint32_t s4 = (hdr.w >> sh) & 0xFFFFu;
    half2 dm_h2;
    memcpy(&dm_h2, &hdr.x, sizeof(half2));
    const float2 dm5f = __half22float2(dm_h2);

    const uint32_t aux0 = (((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    const uint32_t aux1 = (((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
    const int sc0 = (int) (aux0 & 0xffu);
    const int sc1 = (int) ((aux0 >> 8) & 0xffu);
    const int m0  = (int) (aux1 & 0xffu);
    const int m1  = (int) ((aux1 >> 8) & 0xffu);

    const uint32_t v0_lo = (vl0 & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x10101010u);
    const uint32_t v1_lo = (vl1 & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x10101010u);
    const uint32_t v0_hi = ((vl0 >> 4) & 0x0F0F0F0Fu) | ((vh0 << 3) & 0x10101010u);
    const uint32_t v1_hi = ((vl1 >> 4) & 0x0F0F0F0Fu) | ((vh1 << 3) & 0x10101010u);

    const int dot1_0 = sm52_dp4a_prepacked(v0_lo, uy0,
                       sm52_dp4a_prepacked(v1_lo, uy1, 0));
    const int dot1_1 = sm52_dp4a_prepacked(v0_hi, uy2,
                       sm52_dp4a_prepacked(v1_hi, uy3, 0));

    const float sumf_d = d8_0 * (float) (dot1_0 * sc0) + d8_1 * (float) (dot1_1 * sc1);
    const float sumf_m = d8_dot2_0 * (float) m0 + d8_dot2_1 * (float) m1;
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

// Bit-exact AoS Q6_K fallback dot product using explicit __ldg (LDG.E.CI.U16).
static __device__ __forceinline__ float sm52_q6k_dot_aos_prepacked(
        const block_q6_K * __restrict__ bq6_K,
        int kqs, int qh_idx, int vh_shift, int scale_offset,
        const sm52_u4_unpacked & uy0, const sm52_u4_unpacked & uy1,
        const sm52_u4_unpacked & uy2, const sm52_u4_unpacked & uy3,
        float d8_0, float d8_1) {
    const uint32_t vl0 = sm52_ldg_u32_b2(bq6_K->ql, kqs + 0);
    const uint32_t vl1 = sm52_ldg_u32_b2(bq6_K->ql, kqs + 1);
    const uint32_t vh0 = sm52_ldg_u32_b2(bq6_K->qh, qh_idx + 0) >> vh_shift;
    const uint32_t vh1 = sm52_ldg_u32_b2(bq6_K->qh, qh_idx + 1) >> vh_shift;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    const int sc0 = (int) __ldg(bq6_K->scales + scale_offset + 0);
    const int sc1 = (int) __ldg(bq6_K->scales + scale_offset + 4);
    const float d = __half2float(__ldg(&bq6_K->d));
#else
    const int sc0 = (int) bq6_K->scales[scale_offset + 0];
    const int sc1 = (int) bq6_K->scales[scale_offset + 4];
    const float d = __half2float(bq6_K->d);
#endif
    const uint32_t q00 = (((vl0 & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u;
    const uint32_t q01 = (((vl1 & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u;
    const uint32_t q10 = ((((vl0 >> 4) & 0x0F0F0F0Fu) | (vh0 & 0x30303030u)) + 0x60606060u) ^ 0x80808080u;
    const uint32_t q11 = ((((vl1 >> 4) & 0x0F0F0F0Fu) | (vh1 & 0x30303030u)) + 0x60606060u) ^ 0x80808080u;

    int s0 = sm52_dp4a_prepacked(q00, uy0, 0);
    s0     = sm52_dp4a_prepacked(q01, uy1, s0);
    int s1 = sm52_dp4a_prepacked(q10, uy2, 0);
    s1     = sm52_dp4a_prepacked(q11, uy3, s1);
    return d * (d8_0 * (float) (s0 * sc0) + d8_1 * (float) (s1 * sc1));
}

// Bit-exact 4-row Planar Q6_K dot product with coalesced uint2 LDG.E.CI.64 loads.
static __device__ __forceinline__ float sm52_q6k_dot_planar4_prepacked(
        const uint2 * __restrict__ p_ql, const uint2 * __restrict__ p_qh,
        const int8_t * __restrict__ p_sc, const half * __restrict__ p_d,
        int vh_shift,
        const sm52_u4_unpacked & uy0, const sm52_u4_unpacked & uy1,
        const sm52_u4_unpacked & uy2, const sm52_u4_unpacked & uy3,
        float d8_0, float d8_1) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    const uint2 vl = __ldg(p_ql);
    const uint2 vh = __ldg(p_qh);
    const int sc0 = (int) __ldg(p_sc + 0);
    const int sc1 = (int) __ldg(p_sc + 4);
    const float d = __half2float(__ldg(p_d));
#else
    const uint2 vl = *p_ql;
    const uint2 vh = *p_qh;
    const int sc0 = (int) p_sc[0];
    const int sc1 = (int) p_sc[4];
    const float d = __half2float(*p_d);
#endif
    const uint32_t vh0 = vh.x >> vh_shift;
    const uint32_t vh1 = vh.y >> vh_shift;
    const uint32_t q00 = (((vl.x & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u;
    const uint32_t q01 = (((vl.y & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u;
    const uint32_t q10 = ((((vl.x >> 4) & 0x0F0F0F0Fu) | (vh0 & 0x30303030u)) + 0x60606060u) ^ 0x80808080u;
    const uint32_t q11 = ((((vl.y >> 4) & 0x0F0F0F0Fu) | (vh1 & 0x30303030u)) + 0x60606060u) ^ 0x80808080u;

    int s0 = sm52_dp4a_prepacked(q00, uy0, 0);
    s0     = sm52_dp4a_prepacked(q01, uy1, s0);
    int s1 = sm52_dp4a_prepacked(q10, uy2, 0);
    s1     = sm52_dp4a_prepacked(q11, uy3, s1);
    return d * (d8_0 * (float) (s0 * sc0) + d8_1 * (float) (s1 * sc1));
}

// Hoisted Q4_K / Q5_K MoE kernel for Maxwell sm_52.
template <ggml_type type, int c_rows_per_warp, bool has_fusion, bool c_n1_mode, int c_nb_exact = 0>
__launch_bounds__(c_n1_mode ? 128 : 256, c_n1_mode ? 4 : 2)
static __global__ void mul_mat_vec_q45_k_sm52_moe(
        const void * __restrict__ vx, const void * __restrict__ vy,
        const int32_t * __restrict__ ids, const ggml_cuda_mm_fusion_args_device fusion,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    static_assert(type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K, "Q4_K or Q5_K only");

    const uint32_t token_idx   = c_n1_mode ? 0u : threadIdx.y;
    const uint32_t row0        = c_n1_mode
                               ? (blockIdx.x * 4u + threadIdx.y) * c_rows_per_warp
                               : blockIdx.x * c_rows_per_warp;
    if (row0 >= nrows_x || (!c_n1_mode && token_idx >= ncols_dst)) {
        return;
    }

    if constexpr (has_fusion && type == GGML_TYPE_Q4_K) {
        if (fusion.shared_up != nullptr && blockIdx.y == gridDim.y - 1) {
            sm52_run_shared_q8_0_glu<c_rows_per_warp>(vy, fusion, ncols_x, nrows_x, stride_col_y, row0, token_idx);
            return;
        }
    }

    const uint32_t channel_dst = blockIdx.y;
    const int32_t id = ids[channel_dst + token_idx * ids_stride];
    float * dst_row = dst + channel_dst * stride_channel_dst + token_idx * stride_col_dst + row0;
    if (id < 0) {
        if (threadIdx.x < c_rows_per_warp && row0 + threadIdx.x < nrows_x) {
            dst_row[threadIdx.x] = 0.0f;
        }
        return;
    }

    const uint32_t channel_x = (uint32_t) id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);
    const uint32_t rstride   = (c_nb_exact > 0) ? (uint32_t) c_nb_exact : stride_row_x;

    using block_t = typename std::conditional<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>::type;
    const block_t * x_base = ((const block_t *) vx) + (size_t) channel_x * stride_channel_x + (size_t) row0 * rstride;
    const block_t * g_base = (has_fusion && fusion.gate)
                           ? (((const block_t *) fusion.gate) + (size_t) channel_x * stride_channel_x + (size_t) row0 * rstride)
                           : nullptr;
    const block_q8_1 * y_base = ((const block_q8_1 *) vy) + (size_t) channel_y * stride_channel_y + (size_t) token_idx * stride_col_y;

    const int nb         = (c_nb_exact > 0) ? c_nb_exact : (int) (ncols_x / QK_K);
    const int kbx0       = threadIdx.x >> 4;        // 0 or 1
    const int tid16      = threadIdx.x & 15;        // 0..15
    const int bq8_offset = 2 * (tid16 >> 2);        // 0, 2, 4, 6
    const int ir         = tid16 & 3;               // 0..3
    const int j          = bq8_offset >> 1;         // 0..3
    const int jm         = j & 1;
    const uint32_t hi    = (uint32_t) -(int32_t) (j >= 2);

    float tmp[c_rows_per_warp] = {0.0f};
    float tmp_gate[c_rows_per_warp] = {0.0f};

    auto run_k_iter = [&](int kbx, bool full_tile) {
        const block_q8_1 * bq8_0 = y_base + kbx * (QK_K / QK8_1) + bq8_offset;
        const block_q8_1 * bq8_1 = bq8_0 + 1;
        const uint32_t * q8_0 = (const uint32_t *) bq8_0->qs + ir;
        const uint32_t * q8_1 = (const uint32_t *) bq8_1->qs + ir;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
        const uint32_t u0 = __ldg(&q8_0[0]);
        const uint32_t u1 = __ldg(&q8_0[4]);
        const uint32_t u2 = __ldg(&q8_1[0]);
        const uint32_t u3 = __ldg(&q8_1[4]);
        const float d8_0  = __low2float(__ldg(&bq8_0->ds));
        const float d8_1  = __low2float(__ldg(&bq8_1->ds));
#else
        const uint32_t u0 = q8_0[0];
        const uint32_t u1 = q8_0[4];
        const uint32_t u2 = q8_1[0];
        const uint32_t u3 = q8_1[4];
        const float d8_0  = __low2float(bq8_0->ds);
        const float d8_1  = __low2float(bq8_1->ds);
#endif
        const sm52_u4_unpacked uy0 = sm52_unpack_s8x4(u0);
        const sm52_u4_unpacked uy1 = sm52_unpack_s8x4(u1);
        const sm52_u4_unpacked uy2 = sm52_unpack_s8x4(u2);
        const sm52_u4_unpacked uy3 = sm52_unpack_s8x4(u3);

        const int dot2_0 = (int) (uy0.b0 + uy0.b1 + uy0.b2 + uy0.b3) + (int) (uy1.b0 + uy1.b1 + uy1.b2 + uy1.b3);
        const int dot2_1 = (int) (uy2.b0 + uy2.b1 + uy2.b2 + uy2.b3) + (int) (uy3.b0 + uy3.b1 + uy3.b2 + uy3.b3);
        const float d8_dot2_0 = d8_0 * (float) dot2_0;
        const float d8_dot2_1 = d8_1 * (float) dot2_1;

        const block_t * xk = x_base + kbx;
        const block_t * gk = (has_fusion && g_base) ? (g_base + kbx) : nullptr;
#pragma unroll
        for (int i = 0; i < c_rows_per_warp; ++i) {
            if (full_tile || row0 + i < nrows_x) {
                if constexpr (type == GGML_TYPE_Q4_K) {
                    tmp[i] += sm52_q4k_dot_prepacked(xk + i * rstride,
                        bq8_offset, ir, jm, hi, uy0, uy1, uy2, uy3, d8_0, d8_1, d8_dot2_0, d8_dot2_1);
                    if constexpr (has_fusion) {
                        if (gk) {
                            tmp_gate[i] += sm52_q4k_dot_prepacked(gk + i * rstride,
                                bq8_offset, ir, jm, hi, uy0, uy1, uy2, uy3, d8_0, d8_1, d8_dot2_0, d8_dot2_1);
                        }
                    }
                } else {
                    tmp[i] += sm52_q5k_dot_prepacked(xk + i * rstride,
                        bq8_offset, ir, jm, hi, uy0, uy1, uy2, uy3, d8_0, d8_1, d8_dot2_0, d8_dot2_1);
                    if constexpr (has_fusion) {
                        if (gk) {
                            tmp_gate[i] += sm52_q5k_dot_prepacked(gk + i * rstride,
                                bq8_offset, ir, jm, hi, uy0, uy1, uy2, uy3, d8_0, d8_1, d8_dot2_0, d8_dot2_1);
                        }
                    }
                }
            }
        }
    };

    const bool full_tile = (row0 + c_rows_per_warp <= nrows_x);
    if constexpr (c_nb_exact == 2) {
        if (full_tile) {
            run_k_iter(kbx0, true);
        } else {
            run_k_iter(kbx0, false);
        }
    } else {
        if (full_tile) {
            for (int kbx = kbx0; kbx < nb; kbx += 2) {
                run_k_iter(kbx, true);
            }
        } else {
            for (int kbx = kbx0; kbx < nb; kbx += 2) {
                run_k_iter(kbx, false);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < c_rows_per_warp; ++i) {
        tmp[i] = warp_reduce_sum<32>(tmp[i]);
        if constexpr (has_fusion) {
            if (g_base) {
                tmp_gate[i] = warp_reduce_sum<32>(tmp_gate[i]);
            }
        }
        if (threadIdx.x == 0 && row0 + i < nrows_x) {
            float res = tmp[i];
            if constexpr (has_fusion) {
                const uint32_t bias_idx = channel_x * stride_channel_dst + row0 + i;
                res = sm52_apply_glu_epilogue(res, tmp_gate[i], fusion, bias_idx);
            }
            dst_row[i] = res;
        }
    }
    GGML_UNUSED_VARS(tmp_gate);
}

// Hoisted Q6_K MoE kernel for Maxwell sm_52 (4-row Planar Q6_K or __ldg AoS fallback).
template <int c_rows_per_warp, bool c_planar4, bool c_n1_mode, int c_nb_exact = 0>
__launch_bounds__(c_n1_mode ? 128 : 256, c_n1_mode ? 4 : 2)
static __global__ void mul_mat_vec_q6_k_sm52_moe(
        const void * __restrict__ vx, const void * __restrict__ vy,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    static_assert(!c_planar4 || c_rows_per_warp == 4, "c_planar4 aligns 1 warp to 1 4-row group");
    const uint32_t token_idx = c_n1_mode ? 0u : threadIdx.y;
    const uint32_t row0      = c_n1_mode
                             ? (blockIdx.x * 4u + threadIdx.y) * c_rows_per_warp
                             : blockIdx.x * c_rows_per_warp;
    if (row0 >= nrows_x || (!c_n1_mode && token_idx >= ncols_dst)) {
        return;
    }

    const uint32_t channel_dst = blockIdx.y;
    const int32_t id = ids[channel_dst + token_idx * ids_stride];
    float * dst_row = dst + channel_dst * stride_channel_dst + token_idx * stride_col_dst + row0;
    if (id < 0) {
        if (threadIdx.x < c_rows_per_warp && row0 + threadIdx.x < nrows_x) {
            dst_row[threadIdx.x] = 0.0f;
        }
        return;
    }

    const uint32_t channel_x = (uint32_t) id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const int nb           = (c_nb_exact > 0) ? c_nb_exact : (int) (ncols_x / QK_K);
    const int kbx0         = threadIdx.x >> 4;   // 0 or 1
    const int lane16       = threadIdx.x & 15;   // 0..15
    const int kqs          = lane16 << 1;        // 0, 2, ..., 30
    const int half128      = kqs >> 4;
    const int rem16        = kqs & 15;
    const int bq8_offset   = 4 * half128 + (rem16 >> 3);
    const int scale_offset = 8 * half128 + (rem16 >> 2);
    const int vh_shift     = 2 * (rem16 >> 3);
    const int qh_idx       = 8 * half128 + (rem16 & 7);
    const int qh_u2_idx    = 4 * half128 + ((rem16 & 7) >> 1);
    const int iqs8         = kqs & 7;

    const block_q8_1 * y_base = ((const block_q8_1 *) vy) + (size_t) channel_y * stride_channel_y + (size_t) token_idx * stride_col_y;

    float tmp[c_rows_per_warp] = {0.0f};

    auto run_k_iter = [&](int kbx, bool full_tile) {
        const block_q8_1 * by = y_base + kbx * (QK_K / QK8_1);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
        const uint32_t u00 = __ldg((const uint32_t *) by[bq8_offset + 0].qs + iqs8 + 0);
        const uint32_t u01 = __ldg((const uint32_t *) by[bq8_offset + 0].qs + iqs8 + 1);
        const uint32_t u10 = __ldg((const uint32_t *) by[bq8_offset + 2].qs + iqs8 + 0);
        const uint32_t u11 = __ldg((const uint32_t *) by[bq8_offset + 2].qs + iqs8 + 1);
        const float d8_0   = __low2float(__ldg(&by[bq8_offset + 0].ds));
        const float d8_1   = __low2float(__ldg(&by[bq8_offset + 2].ds));
#else
        const uint32_t u00 = (uint32_t) get_int_b4(by[bq8_offset + 0].qs, iqs8 + 0);
        const uint32_t u01 = (uint32_t) get_int_b4(by[bq8_offset + 0].qs, iqs8 + 1);
        const uint32_t u10 = (uint32_t) get_int_b4(by[bq8_offset + 2].qs, iqs8 + 0);
        const uint32_t u11 = (uint32_t) get_int_b4(by[bq8_offset + 2].qs, iqs8 + 1);
        const float d8_0   = __low2float(by[bq8_offset + 0].ds);
        const float d8_1   = __low2float(by[bq8_offset + 2].ds);
#endif
        const sm52_u4_unpacked uy0 = sm52_unpack_s8x4(u00);
        const sm52_u4_unpacked uy1 = sm52_unpack_s8x4(u01);
        const sm52_u4_unpacked uy2 = sm52_unpack_s8x4(u10);
        const sm52_u4_unpacked uy3 = sm52_unpack_s8x4(u11);

        if constexpr (c_planar4) {
            const size_t exp_bytes = (size_t) stride_channel_x * sizeof(block_q6_K);
            const size_t grp_bytes = (size_t) 4 * nb * sizeof(block_q6_K);
            const uint8_t * grp = ((const uint8_t *) vx) + (size_t) channel_x * exp_bytes + (size_t) (row0 >> 2) * grp_bytes;
            const int ql_step = nb * 16; // uint2 per row
            const int qh_step = nb * 8;  // uint2 per row
            const int sc_step = nb * 16; // int8  per row
            const int d_step  = nb;      // half  per row
            const uint2  * p_ql0 = ((const uint2  *) grp) + kbx * 16 + lane16;
            const uint2  * p_qh0 = ((const uint2  *) (grp + (size_t) 4 * nb * 128)) + kbx * 8 + qh_u2_idx;
            const int8_t * p_sc0 = ((const int8_t *) (grp + (size_t) 4 * nb * 192)) + kbx * 16 + scale_offset;
            const half   * p_d0  = ((const half   *) (grp + (size_t) 4 * nb * 208)) + kbx;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                tmp[i] += sm52_q6k_dot_planar4_prepacked(
                    p_ql0 + i * ql_step, p_qh0 + i * qh_step,
                    p_sc0 + i * sc_step, p_d0  + i * d_step,
                    vh_shift, uy0, uy1, uy2, uy3, d8_0, d8_1);
            }
        } else {
            const uint32_t rstride = (c_nb_exact > 0) ? (uint32_t) c_nb_exact : stride_row_x;
            const block_q6_K * xk = ((const block_q6_K *) vx) + (size_t) channel_x * stride_channel_x + (size_t) row0 * rstride + kbx;
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                if (full_tile || row0 + i < nrows_x) {
                    tmp[i] += sm52_q6k_dot_aos_prepacked(
                        xk + i * rstride,
                        kqs, qh_idx, vh_shift, scale_offset,
                        uy0, uy1, uy2, uy3, d8_0, d8_1);
                }
            }
        }
    };

    const bool full_tile = c_planar4 ? true : (row0 + c_rows_per_warp <= nrows_x);
    if constexpr (c_nb_exact == 2) {
        if (full_tile) {
            run_k_iter(kbx0, true);
        } else {
            run_k_iter(kbx0, false);
        }
    } else {
        if (full_tile) {
            for (int kbx = kbx0; kbx < nb; kbx += 2) {
                run_k_iter(kbx, true);
            }
        } else {
            for (int kbx = kbx0; kbx < nb; kbx += 2) {
                run_k_iter(kbx, false);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < c_rows_per_warp; ++i) {
        tmp[i] = warp_reduce_sum<32>(tmp[i]);
        if (threadIdx.x == 0 && (c_planar4 || row0 + i < nrows_x)) {
            dst_row[i] = tmp[i];
        }
    }
}

// Bit-exact IQ4_XS 8-nibble LUT + prepacked Q8_1 dot-accumulate for Maxwell sm_52.
// Fuses the final even/odd byte-gather PRMTs with int8->int16 sign-extension PRMTs
// (eliminates 2 PRMTs per 8 nibbles and avoids holding tmp0/tmp1 live together).
static __device__ __forceinline__ int sm52_iq4xs_prepacked_dot_add(
        uint32_t aux_q4, const sm52_u4_unpacked & uy0, const sm52_u4_unpacked & uy1, int sumi) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500 && __CUDA_ARCH__ < GGML_CUDA_CC_DP4A
    const uint32_t * table32 = (const uint32_t *) kvalues_iq4nl;
    const uint32_t sel = 0x32103210u | ((aux_q4 & 0x88888888u) >> 1);
    {
        const uint32_t low  = __byte_perm(table32[0], table32[1], aux_q4);
        const uint32_t high = __byte_perm(table32[2], table32[3], aux_q4);
        const uint32_t tmp0 = __byte_perm(low, high, sel);
        uint32_t e01, o01;
        asm("prmt.b32 %0, %1, 0, 0xa280;" : "=r"(e01) : "r"(tmp0));
        asm("prmt.b32 %0, %1, 0, 0xb391;" : "=r"(o01) : "r"(tmp0));
        int16_t e0, e1, o0, o1;
        asm("mov.b32 {%0, %1}, %2;" : "=h"(e0), "=h"(e1) : "r"(e01));
        asm("mov.b32 {%0, %1}, %2;" : "=h"(o0), "=h"(o1) : "r"(o01));
        asm("mad.wide.s16 %0, %1, %2, %0;" : "+r"(sumi) : "h"(e0), "h"(uy0.b0));
        asm("mad.wide.s16 %0, %1, %2, %0;" : "+r"(sumi) : "h"(e1), "h"(uy0.b1));
        asm("mad.wide.s16 %0, %1, %2, %0;" : "+r"(sumi) : "h"(o0), "h"(uy1.b0));
        asm("mad.wide.s16 %0, %1, %2, %0;" : "+r"(sumi) : "h"(o1), "h"(uy1.b1));
    }
    {
        const uint32_t low  = __byte_perm(table32[0], table32[1], aux_q4 >> 16);
        const uint32_t high = __byte_perm(table32[2], table32[3], aux_q4 >> 16);
        const uint32_t tmp1 = __byte_perm(low, high, sel >> 16);
        uint32_t e23, o23;
        asm("prmt.b32 %0, %1, 0, 0xa280;" : "=r"(e23) : "r"(tmp1));
        asm("prmt.b32 %0, %1, 0, 0xb391;" : "=r"(o23) : "r"(tmp1));
        int16_t e2, e3, o2, o3;
        asm("mov.b32 {%0, %1}, %2;" : "=h"(e2), "=h"(e3) : "r"(e23));
        asm("mov.b32 {%0, %1}, %2;" : "=h"(o2), "=h"(o3) : "r"(o23));
        asm("mad.wide.s16 %0, %1, %2, %0;" : "+r"(sumi) : "h"(e2), "h"(uy0.b2));
        asm("mad.wide.s16 %0, %1, %2, %0;" : "+r"(sumi) : "h"(e3), "h"(uy0.b3));
        asm("mad.wide.s16 %0, %1, %2, %0;" : "+r"(sumi) : "h"(o2), "h"(uy1.b2));
        asm("mad.wide.s16 %0, %1, %2, %0;" : "+r"(sumi) : "h"(o3), "h"(uy1.b3));
    }
    return sumi;
#else
    const int2 v = get_int_from_table_16((int) aux_q4, kvalues_iq4nl);
    sumi = sm52_dp4a_prepacked((uint32_t) v.x, uy0, sumi);
    sumi = sm52_dp4a_prepacked((uint32_t) v.y, uy1, sumi);
    return sumi;
#endif
}

// Single 8-byte __ldg header load for block_iq4_xs (d + scales_h + scales_l[4]).
static __device__ __forceinline__ void sm52_iq4xs_load_hdr(
        const block_iq4_xs * __restrict__ bq4, int sub, float & d_out, int & ls_m32_out) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    const uint2 hdr = __ldg((const uint2 *) bq4);
#else
    const uint2 hdr = *((const uint2 *) bq4);
#endif
    const uint16_t d_u16 = (uint16_t) (hdr.x & 0xFFFFu);
    half dh;
    memcpy(&dh, &d_u16, sizeof(half));
    d_out = __half2float(dh);
    const uint32_t sc_lo = (hdr.y >> (sub << 2)) & 0x0Fu;
    const uint32_t sc_hi = ((hdr.x >> (16 + (sub << 1))) & 0x03u) << 4;
    ls_m32_out = (int) (sc_lo | sc_hi) - 32;
}

// Hoisted IQ4_XS MoE kernel for Maxwell sm_52 (0-bit-diff vs vec_dot_iq4_xs_q8_1).
// Outer j=0..3 loop shares Q8_1 loads + PRMT unpacks across {up, gate} x c_rows_per_warp
// while keeping register pressure <= 64.
template <int c_rows_per_warp, bool has_fusion, bool c_n1_mode>
__launch_bounds__(c_n1_mode ? 128 : 256, c_n1_mode ? 4 : 2)
static __global__ void mul_mat_vec_iq4_xs_sm52_moe(
        const void * __restrict__ vx, const void * __restrict__ vy,
        const int32_t * __restrict__ ids, const ggml_cuda_mm_fusion_args_device fusion,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    const uint32_t token_idx = c_n1_mode ? 0u : threadIdx.y;
    const uint32_t row0      = c_n1_mode
                             ? (blockIdx.x * 4u + threadIdx.y) * c_rows_per_warp
                             : blockIdx.x * c_rows_per_warp;
    if (row0 >= nrows_x || (!c_n1_mode && token_idx >= ncols_dst)) {
        return;
    }

    if constexpr (has_fusion) {
        if (fusion.shared_up != nullptr && blockIdx.y == gridDim.y - 1) {
            sm52_run_shared_q8_0_glu<c_rows_per_warp>(vy, fusion, ncols_x, nrows_x, stride_col_y, row0, token_idx);
            return;
        }
    }

    const uint32_t channel_dst = blockIdx.y;
    const int32_t id = ids[channel_dst + token_idx * ids_stride];
    float * dst_row = dst + (size_t) channel_dst * stride_channel_dst + (size_t) token_idx * stride_col_dst + row0;
    if (id < 0) {
        if (threadIdx.x < c_rows_per_warp && row0 + threadIdx.x < nrows_x) {
            dst_row[threadIdx.x] = 0.0f;
        }
        return;
    }

    const uint32_t channel_x = (uint32_t) id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_iq4_xs * x_base = ((const block_iq4_xs *) vx) + (size_t) channel_x * stride_channel_x + (size_t) row0 * stride_row_x;
    const block_iq4_xs * g_base = (has_fusion && fusion.gate)
                                ? (((const block_iq4_xs *) fusion.gate) + (size_t) channel_x * stride_channel_x + (size_t) row0 * stride_row_x)
                                : nullptr;
    const block_q8_1 * y_base = ((const block_q8_1 *) vy) + (size_t) channel_y * stride_channel_y + (size_t) token_idx * stride_col_y;

    const int nb   = (int) (ncols_x / QK_K);
    const int kbx0 = (int) (threadIdx.x >> 3); // 0..3 (4 blocks per warp iter)
    const int sub  = (int) (threadIdx.x & 7);  // 0..7 (32-elem sub-block = 1 block_q8_1)
    const int iqs  = sub << 2;                 // 0, 4, ..., 28 uint32_t offset in qs[128]

    float tmp[c_rows_per_warp]      = {0.0f};
    float tmp_gate[c_rows_per_warp] = {0.0f};
    const bool full_tile = (row0 + c_rows_per_warp <= nrows_x);

    for (int kbx = kbx0; kbx < nb; kbx += 4) {
        const block_q8_1 * by = y_base + kbx * (QK_K / QK8_1) + sub;
        const uint32_t * q8   = (const uint32_t *) by->qs;
        int sumi_up[c_rows_per_warp]   = {0};
        int sumi_gate[c_rows_per_warp] = {0};

        const block_iq4_xs * xk = x_base + kbx;
        const block_iq4_xs * gk = (has_fusion && g_base) ? (g_base + kbx) : nullptr;

#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
            const uint32_t u0 = __ldg(q8 + j + 0);
            const uint32_t u1 = __ldg(q8 + j + 4);
#else
            const uint32_t u0 = q8[j + 0];
            const uint32_t u1 = q8[j + 4];
#endif
            const sm52_u4_unpacked uy0 = sm52_unpack_s8x4(u0);
            const sm52_u4_unpacked uy1 = sm52_unpack_s8x4(u1);

#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                if (full_tile || row0 + i < nrows_x) {
                    const uint32_t * q4_up = (const uint32_t *) (xk + (size_t) i * stride_row_x)->qs;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                    const uint32_t aux_up = __ldg(q4_up + iqs + j);
#else
                    const uint32_t aux_up = q4_up[iqs + j];
#endif
                    sumi_up[i] = sm52_iq4xs_prepacked_dot_add(aux_up, uy0, uy1, sumi_up[i]);
                    if constexpr (has_fusion) {
                        if (gk) {
                            const uint32_t * q4_gt = (const uint32_t *) (gk + (size_t) i * stride_row_x)->qs;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                            const uint32_t aux_gt = __ldg(q4_gt + iqs + j);
#else
                            const uint32_t aux_gt = q4_gt[iqs + j];
#endif
                            sumi_gate[i] = sm52_iq4xs_prepacked_dot_add(aux_gt, uy0, uy1, sumi_gate[i]);
                        }
                    }
                }
            }
        }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
        const float d8 = __low2float(__ldg(&by->ds));
#else
        const float d8 = __low2float(by->ds);
#endif
#pragma unroll
        for (int i = 0; i < c_rows_per_warp; ++i) {
            if (full_tile || row0 + i < nrows_x) {
                float d_up;
                int ls_up;
                sm52_iq4xs_load_hdr(xk + (size_t) i * stride_row_x, sub, d_up, ls_up);
                tmp[i] += (d_up * d8) * (float) (sumi_up[i] * ls_up);
                if constexpr (has_fusion) {
                    if (gk) {
                        float d_gt;
                        int ls_gt;
                        sm52_iq4xs_load_hdr(gk + (size_t) i * stride_row_x, sub, d_gt, ls_gt);
                        tmp_gate[i] += (d_gt * d8) * (float) (sumi_gate[i] * ls_gt);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < c_rows_per_warp; ++i) {
        tmp[i] = warp_reduce_sum<32>(tmp[i]);
        if constexpr (has_fusion) {
            if (g_base) {
                tmp_gate[i] = warp_reduce_sum<32>(tmp_gate[i]);
            }
        }
        if (threadIdx.x == 0 && row0 + i < nrows_x) {
            float res = tmp[i];
            if constexpr (has_fusion) {
                const uint32_t bias_idx = channel_x * stride_channel_dst + row0 + i;
                res = sm52_apply_glu_epilogue(res, tmp_gate[i], fusion, bias_idx);
            }
            dst_row[i] = res;
        }
    }
    GGML_UNUSED_VARS(tmp_gate);
}
