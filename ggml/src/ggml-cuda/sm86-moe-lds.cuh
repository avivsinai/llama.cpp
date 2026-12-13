#pragma once

#include "common.cuh"
#include "vecdotq.cuh"
#include "sm52-moe-grouped.cuh"

// Volta+/sm_86 compact grouped MoE kernels with SMEM activation staging (LDS_NT=4)
// and split weight-load hoisting across up to 4 tokens sharing the same expert.
// Consumes the compact unique-expert group table emitted by sm52_moe_sort_ids_kernel:
//   sorted_slots[0 .. n_slots-1]                  = (exp_u << 16) | (tok << 8) | ch
//   sorted_slots[SM52_MOE_SORT_MAX_SLOTS]         = n_groups
//   sorted_slots[SM52_MOE_SORT_MAX_SLOTS + 1 + g] = (e0 << 16) | e1
// 100% CUDA-graph safe (fixed gridDim.y = n_slots with O(1) early exit for g >= n_groups),
// zero graph topology changes, and 0-bit-diff to vecdotq.cuh.

static inline bool ggml_cuda_sm86_moe_grouped_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("GGML_CUDA_SM86_MOE_GROUPED");
        return v && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return enabled;
}

template <ggml_type type>
struct sm86_moe_lds_split;

template <>
struct sm86_moe_lds_split<GGML_TYPE_Q4_K> {
    static constexpr int qk  = QK_K;
    static constexpr int qi  = QI4_K;
    static constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;
    static constexpr int ipb = qi / vdr;

    struct W {
        int      v[2];
        uint16_t aux[2];
        half2    dm;
    };

    static __device__ __forceinline__ W load(const void * __restrict__ vbq, const int kbx, const int iqs) {
        const block_q4_K * bq4_K = (const block_q4_K *) vbq + kbx;
        W r;
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        const int * q4 = (const int *) (bq4_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = q4[0];
        r.v[1] = q4[4];

        const uint16_t * scales = (const uint16_t *) bq4_K->scales;
        const int j  = bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm + 0];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
        r.aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq4_K->dm;
        return r;
    }

    static __device__ __forceinline__ float apply(const W & r, const block_q8_1 * __restrict__ bq8_1, const int iqs) {
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        int   u[2 * QR4_K];
        float d8[QR4_K];
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int * q8 = (const int *) bq8i->qs + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t * sc = (const uint8_t *) r.aux;
        const uint8_t * m  = sc + 2;
        return vec_dot_q4_K_q8_1_impl_vmmq(r.v, u, sc, m, r.dm, d8);
    }
};

template <>
struct sm86_moe_lds_split<GGML_TYPE_Q5_K> {
    static constexpr int qk  = QK_K;
    static constexpr int qi  = QI5_K;
    static constexpr int vdr = VDR_Q5_K_Q8_1_MMVQ;
    static constexpr int ipb = qi / vdr;

    struct W {
        int      vl[2];
        int      vh[2];
        uint16_t aux[2];
        half2    dm;
    };

    static __device__ __forceinline__ W load(const void * __restrict__ vbq, const int kbx, const int iqs) {
        const block_q5_K * bq5_K = (const block_q5_K *) vbq + kbx;
        W r;
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const int * ql = (const int *) (bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        const int * qh = (const int *) (bq5_K->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> bq8_offset;
        r.vh[1] = qh[4] >> bq8_offset;

        const uint16_t * scales = (const uint16_t *) bq5_K->scales;
        const int j  = bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm + 0];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
        r.aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq5_K->dm;
        return r;
    }

    static __device__ __forceinline__ float apply(const W & r, const block_q8_1 * __restrict__ bq8_1, const int iqs) {
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        int   u[2 * QR5_K];
        float d8[QR5_K];
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int * q8 = (const int *) bq8i->qs + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t * sc = (const uint8_t *) r.aux;
        const uint8_t * m  = sc + 2;
        return vec_dot_q5_K_q8_1_impl_vmmq(r.vl, r.vh, u, sc, m, r.dm, d8);
    }
};

template <>
struct sm86_moe_lds_split<GGML_TYPE_Q6_K> {
    static constexpr int qk  = QK_K;
    static constexpr int qi  = QI6_K;
    static constexpr int vdr = VDR_Q6_K_Q8_1_MMVQ;
    static constexpr int ipb = qi / vdr;

    struct W {
        int    vl[VDR_Q6_K_Q8_1_MMVQ];
        int    vh[VDR_Q6_K_Q8_1_MMVQ];
        int8_t sc[QR6_K];
        float  d;
    };

    static __device__ __forceinline__ W load(const void * __restrict__ vbq, const int kbx, const int iqs) {
        const block_q6_K * bq6_K = (const block_q6_K *) vbq + kbx;
        const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
        const int vh_shift     = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
        W r;
#pragma unroll
        for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
            r.vl[j] = get_int_b2(bq6_K->ql, iqs + j);
            r.vh[j] = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4) + j) >> vh_shift;
        }
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            r.sc[i] = bq6_K->scales[scale_offset + 4 * i];
        }
        r.d = bq6_K->d;
        return r;
    }

    static __device__ __forceinline__ float apply(const W & r, const block_q8_1 * __restrict__ bq8_1, const int iqs) {
        const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            const float d8 = __low2float(bq8_1[bq8_offset + 2 * i].ds);
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
                const int u = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1 + j);
                const int vil = (r.vl[j] >> (4 * i)) & 0x0F0F0F0F;
                const int vih = ((r.vh[j] >> (4 * i)) << 4) & 0x30303030;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < GGML_CUDA_CC_DP4A
                const uint32_t q6_raw = (uint32_t) (vil | vih);
                const int q6_s = (int) ((q6_raw + 0x60606060u) ^ 0x80808080u);
                sumi = ggml_cuda_dp4a(q6_s, u, sumi);
#else
                sumi = ggml_cuda_dp4a(vil | vih,  u, sumi);
                sumi = ggml_cuda_dp4a(0xE0E0E0E0, u, sumi);
#endif
            }
            sumf += d8 * (sumi * (int) r.sc[i]);
        }
        return r.d * sumf;
    }
};

template <>
struct sm86_moe_lds_split<GGML_TYPE_IQ4_XS> {
    static constexpr int qk  = QK_K;
    static constexpr int qi  = QI4_XS;
    static constexpr int vdr = VDR_IQ4_XS_Q8_1_MMVQ;
    static constexpr int ipb = qi / vdr;

    struct W {
        int2  v[4];
        int   ls;
        float dw;
    };

    static __device__ __forceinline__ W load(const void * __restrict__ vbq, const int kbx, const int iqs) {
        const block_iq4_xs * bq4 = (const block_iq4_xs *) vbq + kbx;
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
            r.v[j] = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        }
        r.ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(bq4->d);
        return r;
    }

    static __device__ __forceinline__ float apply(const W & r, const block_q8_1 * __restrict__ bq8_1, const int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
            const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
            sumi = ggml_cuda_dp4a(r.v[j].x, u0, sumi);
            sumi = ggml_cuda_dp4a(r.v[j].y, u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(bq8_1[iqs / 4].ds);
        return d * sumi;
    }
};

// Unfused grouped MoE down-projection kernel: 512 threads (16 warps), 64 rows/CTA (2 passes x 2 rows/warp),
// SMEM staging of up to 4 block_q8_1 activation rows, hoisted weight decode across grouped tokens.
template <ggml_type type>
__launch_bounds__(512, 2)
static __global__ void mul_mat_vec_q_moe_sm86_lds_down(
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        float * __restrict__ dst,
        const uint32_t ncols_x,
        const uint3    nchannels_y,
        const uint32_t nrows_x,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_col_dst,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst,
        const uint32_t * __restrict__ sorted_slots) {
    using S = sm86_moe_lds_split<type>;
    constexpr int NT     = 512;
    constexpr int kWarps = NT / 32;
    constexpr int LDS_NT = 4;
    constexpr int LDS_RB = 64;
    static_assert(sizeof(block_q8_1) == 36, "expected 36-byte block_q8_1");

    extern __shared__ int sh_raw[];

    ggml_cuda_pdl_sync();

    const uint32_t g  = blockIdx.y;
    const uint32_t ng = sorted_slots[SM52_MOE_SORT_MAX_SLOTS];
    if (g >= ng) {
        return;
    }
    const uint32_t span = sorted_slots[SM52_MOE_SORT_MAX_SLOTS + 1u + g];
    const uint32_t e0   = span >> 16;
    const uint32_t e1   = span & 0xFFFFu;
    if (e0 >= e1) {
        return;
    }

    const uint32_t exp_u = sorted_slots[e0] >> 16;
    const int tid  = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (exp_u == 0xFFFFu) {
        for (uint32_t e = e0; e < e1; ++e) {
            const uint32_t s   = sorted_slots[e];
            const uint32_t tok = (s >> 8) & 0xFFu;
            const uint32_t ch  = s & 0xFFu;
            const uint32_t r   = blockIdx.x * LDS_RB + (uint32_t) tid;
            if (tid < LDS_RB && r < nrows_x) {
                dst[ch * stride_channel_dst + tok * stride_col_dst + r] = 0.0f;
            }
        }
        return;
    }

    const int nb      = (int) (ncols_x / S::qk);
    const int hb      = (int) (ncols_x / QK8_1);
    const int hb_ints = hb * 9;
    const int n_items = nb * S::ipb;
    const block_q8_1 * sh = (const block_q8_1 *) sh_raw;
    const int kbx_ch = (int) (exp_u * stride_channel_x);

    for (uint32_t c0 = e0; c0 < e1; c0 += LDS_NT) {
        const uint32_t cn = (e1 - c0) < LDS_NT ? (e1 - c0) : LDS_NT;
        uint32_t dst_base[LDS_NT];
#pragma unroll
        for (uint32_t j = 0; j < LDS_NT; ++j) {
            if (j < cn) {
                const uint32_t s   = sorted_slots[c0 + j];
                const uint32_t tok = (s >> 8) & 0xFFu;
                const uint32_t ch  = s & 0xFFu;
                dst_base[j] = ch * stride_channel_dst + tok * stride_col_dst;
            }
        }

        __syncthreads();
        for (uint32_t j = 0; j < cn; ++j) {
            const uint32_t s   = sorted_slots[c0 + j];
            const uint32_t tok = (s >> 8) & 0xFFu;
            const uint32_t ch  = s & 0xFFu;
            const uint32_t cy  = fastmodulo(ch, nchannels_y);
            const int * src = (const int *) (((const block_q8_1 *) vy) + cy * stride_channel_y + tok * stride_col_y);
            int * dst_sh = sh_raw + (int) j * hb_ints;
            for (int i = tid; i < hb_ints; i += NT) {
                dst_sh[i] = src[i];
            }
        }
        __syncthreads();

        for (int p = 0; p < LDS_RB / (2 * kWarps); ++p) {
            const uint32_t r0 = blockIdx.x * LDS_RB + (uint32_t) (p * (2 * kWarps) + warp);
            const uint32_t r1 = r0 + kWarps;
            if (r0 >= nrows_x) {
                break;
            }
            const bool two = r1 < nrows_x;
            const int kbx_r0 = kbx_ch + (int) (r0 * stride_row_x);
            const int kbx_r1 = kbx_ch + (int) ((two ? r1 : r0) * stride_row_x);

            auto pass = [&](auto ntc_tag) {
                constexpr int NTC = decltype(ntc_tag)::value;
                float s0[NTC];
                float s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    s0[j] = 0.0f;
                    s1[j] = 0.0f;
                }
                for (int k = lane; k < n_items; k += 32) {
                    const int kbx = k / S::ipb;
                    const int iqs = S::vdr * (k % S::ipb);
                    const auto rw0 = S::load(vx, kbx_r0 + kbx, iqs);
                    const auto rw1 = S::load(vx, kbx_r1 + kbx, iqs);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const block_q8_1 * xk = sh + j * hb + kbx * (S::qk / QK8_1);
                        s0[j] += S::apply(rw0, xk, iqs);
                        s1[j] += S::apply(rw1, xk, iqs);
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_reduce_sum<32>(s0[j]);
                    const float b = warp_reduce_sum<32>(s1[j]);
                    if (lane == 0) {
                        dst[dst_base[j] + r0] = a;
                        if (two) {
                            dst[dst_base[j] + r1] = b;
                        }
                    }
                }
            };

            switch (cn) {
                case 1:  pass(std::integral_constant<int, 1>{}); break;
                case 2:  pass(std::integral_constant<int, 2>{}); break;
                case 3:  pass(std::integral_constant<int, 3>{}); break;
                default: pass(std::integral_constant<int, 4>{}); break;
            }
        }
    }
    ggml_cuda_pdl_lc();
}

// Fused gate+up+GLU grouped MoE kernel: 512 threads (16 warps), 32 output rows/CTA.
// Pass 0 computes 32 gate rows, Pass 1 computes 32 up rows (keeping gate and up live ranges disjoint
// so register count stays <=64 with 0 spill), then warp < cn applies GLU and writes coalesced stores.
template <ggml_type type>
__launch_bounds__(512, 2)
static __global__ void mul_mat_vec_q_moe_sm86_lds_gu(
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        const ggml_cuda_mm_fusion_args_device fusion,
        float * __restrict__ dst,
        const uint32_t ncols_x,
        const uint3    nchannels_y,
        const uint32_t nrows_x,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_col_dst,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst,
        const uint32_t * __restrict__ sorted_slots) {
    using S = sm86_moe_lds_split<type>;
    constexpr int NT     = 512;
    constexpr int kWarps = NT / 32;
    constexpr int LDS_NT = 4;
    static_assert(sizeof(block_q8_1) == 36, "expected 36-byte block_q8_1");

    __shared__ float res[LDS_NT][64];
    extern __shared__ int sx_raw[];

    ggml_cuda_pdl_sync();

    const uint32_t g  = blockIdx.y;
    const uint32_t ng = sorted_slots[SM52_MOE_SORT_MAX_SLOTS];
    if (g >= ng) {
        return;
    }
    const uint32_t span = sorted_slots[SM52_MOE_SORT_MAX_SLOTS + 1u + g];
    const uint32_t e0   = span >> 16;
    const uint32_t e1   = span & 0xFFFFu;
    if (e0 >= e1) {
        return;
    }

    const uint32_t exp_u = sorted_slots[e0] >> 16;
    const uint32_t r0    = blockIdx.x * 32u;
    const int tid  = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (exp_u == 0xFFFFu) {
        for (uint32_t e = e0; e < e1; ++e) {
            const uint32_t s   = sorted_slots[e];
            const uint32_t tok = (s >> 8) & 0xFFu;
            const uint32_t ch  = s & 0xFFu;
            if (tid < 32 && r0 + (uint32_t) tid < nrows_x) {
                dst[ch * stride_channel_dst + tok * stride_col_dst + r0 + (uint32_t) tid] = 0.0f;
            }
        }
        return;
    }

    const void  * vgate      = fusion.gate;
    const float * x_bias     = (const float *) fusion.x_bias;
    const float * gate_bias  = (const float *) fusion.gate_bias;
    const ggml_glu_op active_glu = fusion.glu_op;
    const float   glu_limit  = fusion.glu_limit;

    const int nb      = (int) (ncols_x / S::qk);
    const int xb      = (int) (ncols_x / QK8_1);
    const int xb_ints = xb * 9;
    const int n_items = nb * S::ipb;
    const block_q8_1 * sx = (const block_q8_1 *) sx_raw;
    const int kbx_ch = (int) (exp_u * stride_channel_x);

    for (uint32_t c0 = e0; c0 < e1; c0 += LDS_NT) {
        const uint32_t cn = (e1 - c0) < LDS_NT ? (e1 - c0) : LDS_NT;

        __syncthreads();
        for (uint32_t j = 0; j < cn; ++j) {
            const uint32_t s   = sorted_slots[c0 + j];
            const uint32_t tok = (s >> 8) & 0xFFu;
            const uint32_t ch  = s & 0xFFu;
            const uint32_t cy  = fastmodulo(ch, nchannels_y);
            const int * src = (const int *) (((const block_q8_1 *) vy) + cy * stride_channel_y + tok * stride_col_y);
            int * dst_sh = sx_raw + (int) j * xb_ints;
            for (int i = tid; i < xb_ints; i += NT) {
                dst_sh[i] = src[i];
            }
        }
        __syncthreads();

        // p == 0: 32 gate rows -> res[j][0..31]; p == 1: 32 up rows -> res[j][32..63].
        for (int p = 0; p < 2; ++p) {
            const void * wptr = (p == 0) ? vgate : vx;
            const uint32_t row_a = r0 + (uint32_t) warp;
            const uint32_t row_b = row_a + kWarps;
            const bool valid_a = row_a < nrows_x;
            const bool valid_b = row_b < nrows_x;
            if (!valid_a) {
                continue;
            }
            const int kbx_a = kbx_ch + (int) (row_a * stride_row_x);
            const int kbx_b = kbx_ch + (int) ((valid_b ? row_b : row_a) * stride_row_x);
            const int i0 = p * 32 + warp;
            const int i1 = i0 + kWarps;

            auto pass = [&](auto ntc_tag) {
                constexpr int NTC = decltype(ntc_tag)::value;
                float s0[NTC];
                float s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    s0[j] = 0.0f;
                    s1[j] = 0.0f;
                }
                for (int k = lane; k < n_items; k += 32) {
                    const int kbx = k / S::ipb;
                    const int iqs = S::vdr * (k % S::ipb);
                    const auto rw0 = S::load(wptr, kbx_a + kbx, iqs);
                    const auto rw1 = S::load(wptr, kbx_b + kbx, iqs);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const block_q8_1 * xk = sx + j * xb + kbx * (S::qk / QK8_1);
                        s0[j] += S::apply(rw0, xk, iqs);
                        s1[j] += S::apply(rw1, xk, iqs);
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_reduce_sum<32>(s0[j]);
                    const float b = warp_reduce_sum<32>(s1[j]);
                    if (lane == 0) {
                        res[j][i0] = a;
                        if (valid_b) {
                            res[j][i1] = b;
                        }
                    }
                }
            };

            switch (cn) {
                case 1:  pass(std::integral_constant<int, 1>{}); break;
                case 2:  pass(std::integral_constant<int, 2>{}); break;
                case 3:  pass(std::integral_constant<int, 3>{}); break;
                default: pass(std::integral_constant<int, 4>{}); break;
            }
        }

        __syncthreads();
        if ((uint32_t) warp < cn && r0 + (uint32_t) lane < nrows_x) {
            const uint32_t s   = sorted_slots[c0 + (uint32_t) warp];
            const uint32_t tok = (s >> 8) & 0xFFu;
            const uint32_t ch  = s & 0xFFu;
            const uint32_t row = r0 + (uint32_t) lane;

            float gate_value = res[warp][lane];
            float result     = res[warp][32 + lane];
            const uint32_t bias_idx = exp_u * stride_channel_dst + row;
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (gate_bias) {
                gate_value += gate_bias[bias_idx];
            }
            switch (active_glu) {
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
                    result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                    break;
                default:
                    result = result * gate_value;
                    break;
            }
            dst[ch * stride_channel_dst + tok * stride_col_dst + row] = result;
        }
    }
    ggml_cuda_pdl_lc();
}
