#pragma once

#include "common.cuh"
#include "vecdotq.cuh"
#include "sm52-moe.cuh"

// Maxwell sm_52 Bitonic-Sorted L1/L2 Co-Scheduled MoE (MUL_MAT_ID) kernels (r23 Track 2).
//
// Real Qwen4-35B-A3B prompts under SAM+MTP exhibit 29.7% duplicate expert routing
// at n=3 (16.86/24 unique) and 37.7% at n=6 (29.90/48 unique).
//
// Rather than serializing colliding tokens inside one warp (which inflates
// registers above 64 and causes tail-wave load imbalance across groups of
// unequal size), this pipeline:
// 1. Sorts the N_slots = ncols_dst * nchannels_dst <= 64 (expert_id, tok, ch)
//    tuples by expert_id in a single 32-thread warp (~2 us, cached from
//    ffn_gate+up to ffn_down so it runs ONCE per MoE layer).
// 2. Launches the exact r22-grade Q4_K / Q5_K / Q6_K MoE kernels (same 48-64
//    regs, STACK:0, LOCAL:0, zero tail imbalance, 0-bit-diff math!) reading
//    from sorted_slots[blockIdx.y * ncols_dst + threadIdx.y], co-locating
//    colliding experts into the SAME CTA (24 KB RO/Tex L1 cache) and adjacent
//    CTAs (3 MB L2 cache).

static inline int get_sm52_moe_grouped_mode() {
    static const int mode = []() {
        const char * v = getenv("GGML_CUDA_SM52_MOE_GROUPED");
        if (!v || v[0] == '\0') return 1;
        return atoi(v);
    }();
    return mode;
}

static constexpr int SM52_MOE_SORT_MAX_SLOTS = 64;
static constexpr int SM52_MOE_SORT_BUF_ELEMS = 2 * SM52_MOE_SORT_MAX_SLOTS + 4;

// Single-warp (32-thread) bitonic sort of up to 64 (expert_id, tok, ch) tuples.
// Key encoding: (exp_key << 16) | (tok << 8) | ch, where exp_key = 0xFFFF for id < 0.
static __global__ void sm52_moe_sort_ids_kernel(
        const int32_t * __restrict__ ids,
        const uint32_t ncols_dst, const uint32_t nchannels_dst, const uint32_t ids_stride,
        uint32_t * __restrict__ sorted_slots) {
    const uint32_t tid = threadIdx.x;
    const uint32_t n_slots = ncols_dst * nchannels_dst;

    auto load_key = [&](uint32_t idx) -> uint32_t {
        if (idx >= n_slots) {
            return 0xFFFFFFFFu;
        }
        const uint32_t tok = idx / nchannels_dst;
        const uint32_t ch  = idx - tok * nchannels_dst;
        const int32_t id   = ids[ch + tok * ids_stride];
        const uint32_t ek  = (id < 0) ? 0xFFFFu : (uint32_t) id;
        return (ek << 16) | (tok << 8) | ch;
    };

    if (n_slots <= 32u) {
        // 32-element register-only warp bitonic sort (15 shuffles, zero SMEM!).
        uint32_t k = load_key(tid);
#pragma unroll
        for (int size = 2; size <= 32; size <<= 1) {
            const bool dir = ((tid & (uint32_t) size) == 0u);
#pragma unroll
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, k, stride);
                const bool is_lo = ((tid & (uint32_t) stride) == 0u);
                const bool take_min = (is_lo == dir);
                k = take_min ? (k < other ? k : other) : (k > other ? k : other);
            }
        }
        if (tid < n_slots) {
            sorted_slots[tid] = k;
        }
        // Emit compact unique-expert group table right after sorted_slots:
        // sorted_slots[SM52_MOE_SORT_MAX_SLOTS] = n_groups
        // sorted_slots[SM52_MOE_SORT_MAX_SLOTS + 1 + g] = (e0 << 16) | e1
        const uint32_t prev_k = __shfl_up_sync(0xFFFFFFFFu, k, 1);
        const bool is_start = (tid < n_slots) && (tid == 0u || (k >> 16) != (prev_k >> 16));
        const uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_start);
        if (is_start) {
            const uint32_t g = (uint32_t) __popc(smask & ((1u << tid) - 1u));
            const uint32_t hi_mask = (tid < 31u) ? (smask & (~0u << (tid + 1u))) : 0u;
            const uint32_t e1 = hi_mask ? (uint32_t) (__ffs(hi_mask) - 1) : n_slots;
            sorted_slots[SM52_MOE_SORT_MAX_SLOTS + 1u + g] = (tid << 16) | e1;
        }
        if (tid == 0u) {
            sorted_slots[SM52_MOE_SORT_MAX_SLOTS] = (uint32_t) __popc(smask);
        }
    } else {
        // 64-element SMEM bitonic sort (21 stages across 32 threads).
        __shared__ uint32_t s[64];
        s[tid]      = load_key(tid);
        s[tid + 32] = load_key(tid + 32u);
        __syncwarp();

#pragma unroll
        for (int size = 2; size <= 64; size <<= 1) {
#pragma unroll
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                // Map tid (0..31) to the 32 disjoint compare-swap pairs (i, i ^ stride) with (i & stride) == 0.
                const uint32_t hi = (tid & ~((uint32_t) stride - 1u)) << 1;
                const uint32_t lo = tid & ((uint32_t) stride - 1u);
                const uint32_t i  = hi | lo;
                const uint32_t j  = i | (uint32_t) stride;
                const uint32_t a  = s[i];
                const uint32_t b  = s[j];
                const bool asc    = ((i & (uint32_t) size) == 0u);
                if ((a > b) == asc) {
                    s[i] = b;
                    s[j] = a;
                }
                __syncwarp();
            }
        }
        if (tid < n_slots) {
            sorted_slots[tid] = s[tid];
        }
        if (tid + 32u < n_slots) {
            sorted_slots[tid + 32u] = s[tid + 32u];
        }
        const bool is_start_lo = (tid == 0u) || ((s[tid] >> 16) != (s[tid - 1u] >> 16));
        const bool is_start_hi = (tid + 32u < n_slots) && ((s[tid + 32u] >> 16) != (s[tid + 31u] >> 16));
        const uint32_t smask_lo = __ballot_sync(0xFFFFFFFFu, is_start_lo);
        const uint32_t smask_hi = __ballot_sync(0xFFFFFFFFu, is_start_hi);
        const uint32_t ng_lo = (uint32_t) __popc(smask_lo);
        const uint32_t ng_hi = (uint32_t) __popc(smask_hi);
        if (is_start_lo) {
            const uint32_t g = (uint32_t) __popc(smask_lo & ((1u << tid) - 1u));
            const uint32_t hi_in_lo = (tid < 31u) ? (smask_lo & (~0u << (tid + 1u))) : 0u;
            const uint32_t e1 = hi_in_lo ? (uint32_t) (__ffs(hi_in_lo) - 1)
                : (smask_hi ? (32u + (uint32_t) (__ffs(smask_hi) - 1)) : n_slots);
            sorted_slots[SM52_MOE_SORT_MAX_SLOTS + 1u + g] = (tid << 16) | e1;
        }
        if (is_start_hi) {
            const uint32_t g = ng_lo + (uint32_t) __popc(smask_hi & ((1u << tid) - 1u));
            const uint32_t hi_in_hi = (tid < 31u) ? (smask_hi & (~0u << (tid + 1u))) : 0u;
            const uint32_t e1 = hi_in_hi ? (32u + (uint32_t) (__ffs(hi_in_hi) - 1)) : n_slots;
            sorted_slots[SM52_MOE_SORT_MAX_SLOTS + 1u + g] = ((tid + 32u) << 16) | e1;
        }
        if (tid == 0u) {
            sorted_slots[SM52_MOE_SORT_MAX_SLOTS] = ng_lo + ng_hi;
        }
    }
}

// Co-scheduled Q4_K / Q5_K MoE kernel (identical compute & regs to r22 sm52-moe.cuh, 0-bit-diff!).
template <ggml_type type, int c_rows_per_warp, bool has_fusion, int c_nb_exact = 0>
__launch_bounds__(256, 2)
static __global__ void mul_mat_vec_q45_k_sm52_moe_sorted(
        const void * __restrict__ vx, const void * __restrict__ vy,
        const uint32_t * __restrict__ sorted_slots,
        const ggml_cuda_mm_fusion_args_device fusion,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst) {
    static_assert(type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K, "Q4_K or Q5_K only");

    const uint32_t row0 = blockIdx.x * c_rows_per_warp;
    if (row0 >= nrows_x || threadIdx.y >= ncols_dst) {
        return;
    }

    if constexpr (has_fusion && type == GGML_TYPE_Q4_K) {
        if (fusion.shared_up != nullptr && blockIdx.y == gridDim.y - 1) {
            sm52_run_shared_q8_0_glu<c_rows_per_warp>(vy, fusion, ncols_x, nrows_x, stride_col_y, row0, threadIdx.y);
            return;
        }
    }

    const uint32_t slot = sorted_slots[blockIdx.y * ncols_dst + threadIdx.y];
    const uint32_t exp_u = slot >> 16;
    const uint32_t token_idx = (slot >> 8) & 0xFFu;
    const uint32_t channel_dst = slot & 0xFFu;

    float * dst_row = dst + (size_t) channel_dst * stride_channel_dst + (size_t) token_idx * stride_col_dst + row0;
    if (exp_u == 0xFFFFu) {
        if (threadIdx.x < c_rows_per_warp && row0 + threadIdx.x < nrows_x) {
            dst_row[threadIdx.x] = 0.0f;
        }
        return;
    }

    const uint32_t channel_x = exp_u;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);
    const uint32_t rstride   = (c_nb_exact > 0) ? (uint32_t) c_nb_exact : stride_row_x;

    using block_t = typename std::conditional<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>::type;
    const block_t * x_base = ((const block_t *) vx) + (size_t) channel_x * stride_channel_x + (size_t) row0 * rstride;
    const block_t * g_base = (has_fusion && fusion.gate)
                           ? (((const block_t *) fusion.gate) + (size_t) channel_x * stride_channel_x + (size_t) row0 * rstride)
                           : nullptr;
    const block_q8_1 * y_base = ((const block_q8_1 *) vy) + (size_t) channel_y * stride_channel_y + (size_t) token_idx * stride_col_y;

    const int nb         = (c_nb_exact > 0) ? c_nb_exact : (int) (ncols_x / QK_K);
    const int kbx0       = (int) (threadIdx.x >> 4);
    const int tid16      = (int) (threadIdx.x & 15);
    const int bq8_offset = 2 * (tid16 >> 2);
    const int ir         = tid16 & 3;
    const int j          = bq8_offset >> 1;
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
        if (full_tile) run_k_iter(kbx0, true);
        else           run_k_iter(kbx0, false);
    } else {
        if (full_tile) {
            for (int kbx = kbx0; kbx < nb; kbx += 2) run_k_iter(kbx, true);
        } else {
            for (int kbx = kbx0; kbx < nb; kbx += 2) run_k_iter(kbx, false);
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

// Co-scheduled Q6_K MoE kernel (identical compute & regs to r22 sm52-moe.cuh, 0-bit-diff!).
template <int c_rows_per_warp, bool c_planar4, int c_nb_exact = 0>
__launch_bounds__(256, 2)
static __global__ void mul_mat_vec_q6_k_sm52_moe_sorted(
        const void * __restrict__ vx, const void * __restrict__ vy,
        const uint32_t * __restrict__ sorted_slots,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst) {
    static_assert(!c_planar4 || c_rows_per_warp == 4, "c_planar4 aligns 1 warp to 1 4-row group");
    const uint32_t row0 = blockIdx.x * c_rows_per_warp;
    if (row0 >= nrows_x || threadIdx.y >= ncols_dst) {
        return;
    }

    const uint32_t slot = sorted_slots[blockIdx.y * ncols_dst + threadIdx.y];
    const uint32_t exp_u = slot >> 16;
    const uint32_t token_idx = (slot >> 8) & 0xFFu;
    const uint32_t channel_dst = slot & 0xFFu;

    float * dst_row = dst + (size_t) channel_dst * stride_channel_dst + (size_t) token_idx * stride_col_dst + row0;
    if (exp_u == 0xFFFFu) {
        if (threadIdx.x < c_rows_per_warp && row0 + threadIdx.x < nrows_x) {
            dst_row[threadIdx.x] = 0.0f;
        }
        return;
    }

    const uint32_t channel_x = exp_u;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const int nb           = (c_nb_exact > 0) ? c_nb_exact : (int) (ncols_x / QK_K);
    const int kbx0         = (int) (threadIdx.x >> 4);
    const int lane16       = (int) (threadIdx.x & 15);
    const int kqs          = lane16 << 1;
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
            const int ql_step = nb * 16;
            const int qh_step = nb * 8;
            const int sc_step = nb * 16;
            const int d_step  = nb;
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
        if (full_tile) run_k_iter(kbx0, true);
        else           run_k_iter(kbx0, false);
    } else {
        if (full_tile) {
            for (int kbx = kbx0; kbx < nb; kbx += 2) run_k_iter(kbx, true);
        } else {
            for (int kbx = kbx0; kbx < nb; kbx += 2) run_k_iter(kbx, false);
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

// Co-scheduled IQ4_XS MoE kernel (identical compute & regs to mul_mat_vec_iq4_xs_sm52_moe, 0-bit-diff!).
template <int c_rows_per_warp, bool has_fusion>
__launch_bounds__(256, 2)
static __global__ void mul_mat_vec_iq4_xs_sm52_moe_sorted(
        const void * __restrict__ vx, const void * __restrict__ vy,
        const uint32_t * __restrict__ sorted_slots,
        const ggml_cuda_mm_fusion_args_device fusion,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst) {
    const uint32_t row0 = blockIdx.x * c_rows_per_warp;
    if (row0 >= nrows_x || threadIdx.y >= ncols_dst) {
        return;
    }

    if constexpr (has_fusion) {
        if (fusion.shared_up != nullptr && blockIdx.y == gridDim.y - 1) {
            sm52_run_shared_q8_0_glu<c_rows_per_warp>(vy, fusion, ncols_x, nrows_x, stride_col_y, row0, threadIdx.y);
            return;
        }
    }

    const uint32_t slot = sorted_slots[blockIdx.y * ncols_dst + threadIdx.y];
    const uint32_t exp_u = slot >> 16;
    const uint32_t token_idx = (slot >> 8) & 0xFFu;
    const uint32_t channel_dst = slot & 0xFFu;

    float * dst_row = dst + (size_t) channel_dst * stride_channel_dst + (size_t) token_idx * stride_col_dst + row0;
    if (exp_u == 0xFFFFu) {
        if (threadIdx.x < c_rows_per_warp && row0 + threadIdx.x < nrows_x) {
            dst_row[threadIdx.x] = 0.0f;
        }
        return;
    }

    const uint32_t channel_x = exp_u;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_iq4_xs * x_base = ((const block_iq4_xs *) vx) + (size_t) channel_x * stride_channel_x + (size_t) row0 * stride_row_x;
    const block_iq4_xs * g_base = (has_fusion && fusion.gate)
                                ? (((const block_iq4_xs *) fusion.gate) + (size_t) channel_x * stride_channel_x + (size_t) row0 * stride_row_x)
                                : nullptr;
    const block_q8_1 * y_base = ((const block_q8_1 *) vy) + (size_t) channel_y * stride_channel_y + (size_t) token_idx * stride_col_y;

    const int nb   = (int) (ncols_x / QK_K);
    const int kbx0 = (int) (threadIdx.x >> 3);
    const int sub  = (int) (threadIdx.x & 7);
    const int iqs  = sub << 2;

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
