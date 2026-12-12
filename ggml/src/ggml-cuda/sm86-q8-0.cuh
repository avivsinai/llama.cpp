#pragma once

#include "common.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

// Native Ampere/Turing (sm_86+) 128-bit (int4) Planar Q8_0 __dp4a MMVQ kernels.
//
// Per-row in-place planar Q8_0 layout (ggml-cuda.cu, zero extra VRAM):
//   Row r (stride row_bytes = nb * 34, 16-byte aligned since nb = K/32 and K % 256 == 0):
//     [0,      nb*32): contiguous int8_t qs[K]  (16-byte aligned)
//     [nb*32,  nb*34): contiguous half   d[nb]  (16-byte aligned)
//
// Each lane loads 16 consecutive int8 weights (half a Q8_0 block) via a single
// 128-bit LDG.E.128 (int4), so one 32-lane warp streams 512 contiguous bytes
// (4 full 128B cache lines) per step with 4 hardware __dp4a instructions per
// load and 2x fewer scale loads / I2F conversions than stock AoS block_q8_0.

static __device__ __forceinline__ int4 sm86_q8_ldg_i4(const int4 * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    return __ldg(p);
#else
    return *p;
#endif
}

static __device__ __forceinline__ int sm86_q8_ldg_i32(const int * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    return __ldg(p);
#else
    return *p;
#endif
}

static __device__ __forceinline__ float sm86_q8_ldg_f16(const half * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    return __half2float(__ldg(p));
#else
    return __half2float(*p);
#endif
}

static __device__ __forceinline__ float sm86_q8_ldg_d8(const block_q8_1 * by) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    return __low2float(__ldg(&by->ds));
#else
    return __low2float(by->ds);
#endif
}

template <int c_ncols_dst, int c_nwarps, int c_rows_per_warp, bool c_unroll2 = false>
__launch_bounds__(c_nwarps * 32, 2)
static __global__ void mul_mat_vec_q8_0_sm86_planar_i4(
        const void * __restrict__ vx, const void * __restrict__ vy,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    const uint32_t row0 = (blockIdx.x * c_nwarps + threadIdx.y) * c_rows_per_warp;
    if (row0 >= nrows_x) {
        return;
    }

    const int nb = (int) (ncols_x / QK8_0);
    const size_t row_bytes = (size_t) nb * sizeof(block_q8_0);
    const size_t d_off = (size_t) nb * QK8_0;
    const int blk0 = (int) (threadIdx.x >> 1);       // 0..15 (16 Q8_0 blocks per warp step)
    const int qoff = (int) ((threadIdx.x & 1) << 2); // 0 or 4 (int32 offset inside block_q8_1::qs)

    const uint8_t * x_base = ((const uint8_t *) vx) + (size_t) row0 * row_bytes;
    const block_q8_1 * y_base = ((const block_q8_1 *) vy)
        + (size_t) blockIdx.z * stride_sample_y + (size_t) blockIdx.y * stride_channel_y;

    float tmp[c_ncols_dst][c_rows_per_warp] = {{0.0f}};

    if (row0 + c_rows_per_warp <= nrows_x) {
        const int4 * px[c_rows_per_warp];
        const half * pd[c_rows_per_warp];
#pragma unroll
        for (int i = 0; i < c_rows_per_warp; ++i) {
            const uint8_t * r = x_base + (size_t) i * row_bytes;
            px[i] = ((const int4 *) r) + threadIdx.x;
            pd[i] = ((const half *) (r + d_off)) + blk0;
        }
        if constexpr (c_unroll2 && c_rows_per_warp == 1 && c_ncols_dst <= 2) {
            int blk = blk0;
            for (; blk + 16 < nb; blk += 32) {
                const int4  qx0 = sm86_q8_ldg_i4(px[0]);
                const float dx0 = sm86_q8_ldg_f16(pd[0]);
                const int4  qx1 = sm86_q8_ldg_i4(px[0] + 32);
                const float dx1 = sm86_q8_ldg_f16(pd[0] + 16);
                px[0] += 64;
                pd[0] += 32;
#pragma unroll
                for (int j = 0; j < c_ncols_dst; ++j) {
                    const block_q8_1 * by0 = y_base + (size_t) j * stride_col_y + blk;
                    const int * py0 = ((const int *) by0->qs) + qoff;
                    int s0 = ggml_cuda_dp4a(qx0.x, sm86_q8_ldg_i32(py0 + 0), 0);
                    s0     = ggml_cuda_dp4a(qx0.y, sm86_q8_ldg_i32(py0 + 1), s0);
                    s0     = ggml_cuda_dp4a(qx0.z, sm86_q8_ldg_i32(py0 + 2), s0);
                    s0     = ggml_cuda_dp4a(qx0.w, sm86_q8_ldg_i32(py0 + 3), s0);
                    tmp[j][0] += (dx0 * sm86_q8_ldg_d8(by0)) * float(s0);

                    const block_q8_1 * by1 = by0 + 16;
                    const int * py1 = ((const int *) by1->qs) + qoff;
                    int s1 = ggml_cuda_dp4a(qx1.x, sm86_q8_ldg_i32(py1 + 0), 0);
                    s1     = ggml_cuda_dp4a(qx1.y, sm86_q8_ldg_i32(py1 + 1), s1);
                    s1     = ggml_cuda_dp4a(qx1.z, sm86_q8_ldg_i32(py1 + 2), s1);
                    s1     = ggml_cuda_dp4a(qx1.w, sm86_q8_ldg_i32(py1 + 3), s1);
                    tmp[j][0] += (dx1 * sm86_q8_ldg_d8(by1)) * float(s1);
                }
            }
            if (blk < nb) {
                const int4  qx0 = sm86_q8_ldg_i4(px[0]);
                const float dx0 = sm86_q8_ldg_f16(pd[0]);
#pragma unroll
                for (int j = 0; j < c_ncols_dst; ++j) {
                    const block_q8_1 * by0 = y_base + (size_t) j * stride_col_y + blk;
                    const int * py0 = ((const int *) by0->qs) + qoff;
                    int s0 = ggml_cuda_dp4a(qx0.x, sm86_q8_ldg_i32(py0 + 0), 0);
                    s0     = ggml_cuda_dp4a(qx0.y, sm86_q8_ldg_i32(py0 + 1), s0);
                    s0     = ggml_cuda_dp4a(qx0.z, sm86_q8_ldg_i32(py0 + 2), s0);
                    s0     = ggml_cuda_dp4a(qx0.w, sm86_q8_ldg_i32(py0 + 3), s0);
                    tmp[j][0] += (dx0 * sm86_q8_ldg_d8(by0)) * float(s0);
                }
            }
        } else {
            for (int blk = blk0; blk < nb; blk += 16) {
                int4  qx[c_rows_per_warp];
                float dx[c_rows_per_warp];
#pragma unroll
                for (int i = 0; i < c_rows_per_warp; ++i) {
                    qx[i] = sm86_q8_ldg_i4(px[i]);
                    dx[i] = sm86_q8_ldg_f16(pd[i]);
                    px[i] += 32;
                    pd[i] += 16;
                }
#pragma unroll
                for (int j = 0; j < c_ncols_dst; ++j) {
                    const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
                    const int * py = ((const int *) by->qs) + qoff;
                    const int uy0 = sm86_q8_ldg_i32(py + 0);
                    const int uy1 = sm86_q8_ldg_i32(py + 1);
                    const int uy2 = sm86_q8_ldg_i32(py + 2);
                    const int uy3 = sm86_q8_ldg_i32(py + 3);
                    const float d8 = sm86_q8_ldg_d8(by);
#pragma unroll
                    for (int i = 0; i < c_rows_per_warp; ++i) {
                        int s = ggml_cuda_dp4a(qx[i].x, uy0, 0);
                        s     = ggml_cuda_dp4a(qx[i].y, uy1, s);
                        s     = ggml_cuda_dp4a(qx[i].z, uy2, s);
                        s     = ggml_cuda_dp4a(qx[i].w, uy3, s);
                        tmp[j][i] += (dx[i] * d8) * float(s);
                    }
                }
            }
        }
    } else {
        for (int blk = blk0; blk < nb; blk += 16) {
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                if (row0 + i < nrows_x) {
                    const uint8_t * r = x_base + (size_t) i * row_bytes;
                    const int4 qx = sm86_q8_ldg_i4(((const int4 *) r) + blk * 2 + (threadIdx.x & 1));
                    const float dx = sm86_q8_ldg_f16(((const half *) (r + d_off)) + blk);
#pragma unroll
                    for (int j = 0; j < c_ncols_dst; ++j) {
                        const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
                        const int * py = ((const int *) by->qs) + qoff;
                        int s = ggml_cuda_dp4a(qx.x, sm86_q8_ldg_i32(py + 0), 0);
                        s     = ggml_cuda_dp4a(qx.y, sm86_q8_ldg_i32(py + 1), s);
                        s     = ggml_cuda_dp4a(qx.z, sm86_q8_ldg_i32(py + 2), s);
                        s     = ggml_cuda_dp4a(qx.w, sm86_q8_ldg_i32(py + 3), s);
                        tmp[j][i] += (dx * sm86_q8_ldg_d8(by)) * float(s);
                    }
                }
            }
        }
    }

    float * dst_base = dst + (size_t) blockIdx.z * stride_sample_dst + (size_t) blockIdx.y * stride_channel_dst + row0;
#pragma unroll
    for (int j = 0; j < c_ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < c_rows_per_warp; ++i) {
            tmp[j][i] = warp_reduce_sum<32>(tmp[j][i]);
            if (threadIdx.x == 0 && row0 + i < nrows_x) {
                dst_base[(size_t) j * stride_col_dst + i] = tmp[j][i];
            }
        }
    }
}

// Half-warp (16 lanes/row, 2 rows per warp) specialized kernel for K == 256 (nb == 8).
// Eliminates the 50% idle lanes of the 32-lane warp kernel on hc_attn_up/hc_ffn_up (256, 8192).
// Bit-for-bit identical reduction order to mul_mat_vec_q8_0_sm86_planar_i4.
template <int c_ncols_dst, int c_nwarps, int c_rows_per_hw>
__launch_bounds__(c_nwarps * 32, 2)
static __global__ void mul_mat_vec_q8_0_sm86_planar_i4_k256(
        const void * __restrict__ vx, const void * __restrict__ vy,
        float * __restrict__ dst,
        const uint32_t nrows_x,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    const int half_id = (int) (threadIdx.x >> 4); // 0 or 1
    const int lane16  = (int) (threadIdx.x & 15); // 0..15
    const uint32_t hw_idx = (blockIdx.x * c_nwarps + threadIdx.y) * 2u + (uint32_t) half_id;
    const uint32_t row0 = hw_idx * c_rows_per_hw;
    if (row0 >= nrows_x) {
        return;
    }

    constexpr size_t row_bytes = 8u * sizeof(block_q8_0); // 272 bytes (16B aligned)
    constexpr size_t d_off     = 256u;
    const int blk  = lane16 >> 1;      // 0..7
    const int qoff = (lane16 & 1) << 2; // 0 or 4

    const uint8_t * x_base = ((const uint8_t *) vx) + (size_t) row0 * row_bytes;
    const block_q8_1 * y_base = ((const block_q8_1 *) vy)
        + (size_t) blockIdx.z * stride_sample_y + (size_t) blockIdx.y * stride_channel_y;

    float tmp[c_ncols_dst][c_rows_per_hw];

    if (row0 + c_rows_per_hw <= nrows_x) {
        int4  qx[c_rows_per_hw];
        float dx[c_rows_per_hw];
#pragma unroll
        for (int i = 0; i < c_rows_per_hw; ++i) {
            const uint8_t * r = x_base + (size_t) i * row_bytes;
            qx[i] = sm86_q8_ldg_i4(((const int4 *) r) + lane16);
            dx[i] = sm86_q8_ldg_f16(((const half *) (r + d_off)) + blk);
        }
#pragma unroll
        for (int j = 0; j < c_ncols_dst; ++j) {
            const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
            const int * py = ((const int *) by->qs) + qoff;
            const int uy0 = sm86_q8_ldg_i32(py + 0);
            const int uy1 = sm86_q8_ldg_i32(py + 1);
            const int uy2 = sm86_q8_ldg_i32(py + 2);
            const int uy3 = sm86_q8_ldg_i32(py + 3);
            const float d8 = sm86_q8_ldg_d8(by);
#pragma unroll
            for (int i = 0; i < c_rows_per_hw; ++i) {
                int s = ggml_cuda_dp4a(qx[i].x, uy0, 0);
                s     = ggml_cuda_dp4a(qx[i].y, uy1, s);
                s     = ggml_cuda_dp4a(qx[i].z, uy2, s);
                s     = ggml_cuda_dp4a(qx[i].w, uy3, s);
                tmp[j][i] = (dx[i] * d8) * float(s);
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < c_ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < c_rows_per_hw; ++i) {
                tmp[j][i] = 0.0f;
            }
        }
#pragma unroll
        for (int i = 0; i < c_rows_per_hw; ++i) {
            if (row0 + i < nrows_x) {
                const uint8_t * r = x_base + (size_t) i * row_bytes;
                const int4  qx = sm86_q8_ldg_i4(((const int4 *) r) + lane16);
                const float dx = sm86_q8_ldg_f16(((const half *) (r + d_off)) + blk);
#pragma unroll
                for (int j = 0; j < c_ncols_dst; ++j) {
                    const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
                    const int * py = ((const int *) by->qs) + qoff;
                    int s = ggml_cuda_dp4a(qx.x, sm86_q8_ldg_i32(py + 0), 0);
                    s     = ggml_cuda_dp4a(qx.y, sm86_q8_ldg_i32(py + 1), s);
                    s     = ggml_cuda_dp4a(qx.z, sm86_q8_ldg_i32(py + 2), s);
                    s     = ggml_cuda_dp4a(qx.w, sm86_q8_ldg_i32(py + 3), s);
                    tmp[j][i] = (dx * sm86_q8_ldg_d8(by)) * float(s);
                }
            }
        }
    }

    float * dst_base = dst + (size_t) blockIdx.z * stride_sample_dst + (size_t) blockIdx.y * stride_channel_dst + row0;
#pragma unroll
    for (int j = 0; j < c_ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < c_rows_per_hw; ++i) {
            tmp[j][i] = warp_reduce_sum<16>(tmp[j][i]);
            if (lane16 == 0 && row0 + i < nrows_x) {
                dst_base[(size_t) j * stride_col_dst + i] = tmp[j][i];
            }
        }
    }
}

// Multi-warp K-split planar Q8_0 MMVQ (1 row per CTA, c_kwarps cooperating across K).
// Fixes severe SM under-occupancy on small/medium-N, large-K projections:
//   hc_*_down_inject (8192, 260), attn_k/v (2048, 512), ssm_beta_alpha (2048, 64),
//   ssm_out / attn_output (4096, 2048).
// Uses fixed-order __shared__ reduction across warps (100% deterministic, zero atomics).
template <int c_ncols_dst, int c_kwarps>
__launch_bounds__(c_kwarps * 32, 2)
static __global__ void mul_mat_vec_q8_0_sm86_planar_i4_ksplit(
        const void * __restrict__ vx, const void * __restrict__ vy,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    const uint32_t row = blockIdx.x;
    if (row >= nrows_x) {
        return;
    }

    const int nb = (int) (ncols_x / QK8_0);
    const size_t row_bytes = (size_t) nb * sizeof(block_q8_0);
    const size_t d_off = (size_t) nb * QK8_0;
    const int warp_id = (int) threadIdx.y;
    const int blk0 = warp_id * 16 + (int) (threadIdx.x >> 1);
    const int qoff = (int) ((threadIdx.x & 1) << 2);
    constexpr int stride_blk = 16 * c_kwarps;

    const uint8_t * r = ((const uint8_t *) vx) + (size_t) row * row_bytes;
    const int4 * px = ((const int4 *) r) + warp_id * 32 + threadIdx.x;
    const half * pd = ((const half *) (r + d_off)) + blk0;
    const block_q8_1 * y_base = ((const block_q8_1 *) vy)
        + (size_t) blockIdx.z * stride_sample_y + (size_t) blockIdx.y * stride_channel_y;

    float tmp[c_ncols_dst] = {0.0f};

    int blk = blk0;
    if constexpr (c_ncols_dst <= 2) {
        for (; blk + stride_blk < nb; blk += 2 * stride_blk) {
            const int4  qx0 = sm86_q8_ldg_i4(px);
            const float dx0 = sm86_q8_ldg_f16(pd);
            const int4  qx1 = sm86_q8_ldg_i4(px + 32 * c_kwarps);
            const float dx1 = sm86_q8_ldg_f16(pd + 16 * c_kwarps);
            px += 64 * c_kwarps;
            pd += 32 * c_kwarps;
#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const block_q8_1 * by0 = y_base + (size_t) j * stride_col_y + blk;
                const int * py0 = ((const int *) by0->qs) + qoff;
                int s0 = ggml_cuda_dp4a(qx0.x, sm86_q8_ldg_i32(py0 + 0), 0);
                s0     = ggml_cuda_dp4a(qx0.y, sm86_q8_ldg_i32(py0 + 1), s0);
                s0     = ggml_cuda_dp4a(qx0.z, sm86_q8_ldg_i32(py0 + 2), s0);
                s0     = ggml_cuda_dp4a(qx0.w, sm86_q8_ldg_i32(py0 + 3), s0);
                tmp[j] += (dx0 * sm86_q8_ldg_d8(by0)) * float(s0);

                const block_q8_1 * by1 = by0 + stride_blk;
                const int * py1 = ((const int *) by1->qs) + qoff;
                int s1 = ggml_cuda_dp4a(qx1.x, sm86_q8_ldg_i32(py1 + 0), 0);
                s1     = ggml_cuda_dp4a(qx1.y, sm86_q8_ldg_i32(py1 + 1), s1);
                s1     = ggml_cuda_dp4a(qx1.z, sm86_q8_ldg_i32(py1 + 2), s1);
                s1     = ggml_cuda_dp4a(qx1.w, sm86_q8_ldg_i32(py1 + 3), s1);
                tmp[j] += (dx1 * sm86_q8_ldg_d8(by1)) * float(s1);
            }
        }
    }
    for (; blk < nb; blk += stride_blk) {
        const int4  qx = sm86_q8_ldg_i4(px);
        const float dx = sm86_q8_ldg_f16(pd);
        px += 32 * c_kwarps;
        pd += 16 * c_kwarps;
#pragma unroll
        for (int j = 0; j < c_ncols_dst; ++j) {
            const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
            const int * py = ((const int *) by->qs) + qoff;
            int s = ggml_cuda_dp4a(qx.x, sm86_q8_ldg_i32(py + 0), 0);
            s     = ggml_cuda_dp4a(qx.y, sm86_q8_ldg_i32(py + 1), s);
            s     = ggml_cuda_dp4a(qx.z, sm86_q8_ldg_i32(py + 2), s);
            s     = ggml_cuda_dp4a(qx.w, sm86_q8_ldg_i32(py + 3), s);
            tmp[j] += (dx * sm86_q8_ldg_d8(by)) * float(s);
        }
    }

    __shared__ float smem[c_ncols_dst][c_kwarps];
#pragma unroll
    for (int j = 0; j < c_ncols_dst; ++j) {
        tmp[j] = warp_reduce_sum<32>(tmp[j]);
        if (threadIdx.x == 0) {
            smem[j][warp_id] = tmp[j];
        }
    }
    __syncthreads();

    if (warp_id == 0 && threadIdx.x < c_ncols_dst) {
        const int j = (int) threadIdx.x;
        float acc = smem[j][0];
#pragma unroll
        for (int w = 1; w < c_kwarps; ++w) {
            acc += smem[j][w];
        }
        float * dst_base = dst + (size_t) blockIdx.z * stride_sample_dst + (size_t) blockIdx.y * stride_channel_dst + row;
        dst_base[(size_t) j * stride_col_dst] = acc;
    }
}

template <int c_ncols_dst, int c_nwarps>
__launch_bounds__(c_nwarps * 32, 2)
static __global__ void mul_mat_vec_q8_0_sm86_planar_i4_fused(
        const void * __restrict__ vx, const void * __restrict__ vy,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    const uint32_t row = blockIdx.x * c_nwarps + threadIdx.y;
    if (row >= nrows_x) {
        return;
    }

    const int nb = (int) (ncols_x / QK8_0);
    const size_t row_bytes = (size_t) nb * sizeof(block_q8_0);
    const size_t d_off = (size_t) nb * QK8_0;
    const int blk0 = (int) (threadIdx.x >> 1);
    const int qoff = (int) ((threadIdx.x & 1) << 2);

    const uint8_t * r_up = ((const uint8_t *) vx) + (size_t) row * row_bytes;
    const int4 * px_up = ((const int4 *) r_up) + threadIdx.x;
    const half * pd_up = ((const half *) (r_up + d_off)) + blk0;

    const bool has_gate = fusion.gate != nullptr;
    const uint8_t * r_gate = has_gate ? (((const uint8_t *) fusion.gate) + (size_t) row * row_bytes) : nullptr;
    const int4 * px_gate = has_gate ? (((const int4 *) r_gate) + threadIdx.x) : nullptr;
    const half * pd_gate = has_gate ? (((const half *) (r_gate + d_off)) + blk0) : nullptr;

    const block_q8_1 * y_base = ((const block_q8_1 *) vy)
        + (size_t) blockIdx.z * stride_sample_y + (size_t) blockIdx.y * stride_channel_y;

    float tmp_up[c_ncols_dst]   = {0.0f};
    float tmp_gate[c_ncols_dst] = {0.0f};

    if (has_gate) {
        for (int blk = blk0; blk < nb; blk += 16) {
            const int4  qx_u = sm86_q8_ldg_i4(px_up);
            const float dx_u = sm86_q8_ldg_f16(pd_up);
            const int4  qx_g = sm86_q8_ldg_i4(px_gate);
            const float dx_g = sm86_q8_ldg_f16(pd_gate);
            px_up   += 32;
            pd_up   += 16;
            px_gate += 32;
            pd_gate += 16;

#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
                const int * py = ((const int *) by->qs) + qoff;
                const int uy0 = sm86_q8_ldg_i32(py + 0);
                const int uy1 = sm86_q8_ldg_i32(py + 1);
                const int uy2 = sm86_q8_ldg_i32(py + 2);
                const int uy3 = sm86_q8_ldg_i32(py + 3);
                const float d8 = sm86_q8_ldg_d8(by);

                int su = ggml_cuda_dp4a(qx_u.x, uy0, 0);
                su     = ggml_cuda_dp4a(qx_u.y, uy1, su);
                su     = ggml_cuda_dp4a(qx_u.z, uy2, su);
                su     = ggml_cuda_dp4a(qx_u.w, uy3, su);

                int sg = ggml_cuda_dp4a(qx_g.x, uy0, 0);
                sg     = ggml_cuda_dp4a(qx_g.y, uy1, sg);
                sg     = ggml_cuda_dp4a(qx_g.z, uy2, sg);
                sg     = ggml_cuda_dp4a(qx_g.w, uy3, sg);

                tmp_up[j]   += (dx_u * d8) * float(su);
                tmp_gate[j] += (dx_g * d8) * float(sg);
            }
        }
    } else {
        for (int blk = blk0; blk < nb; blk += 16) {
            const int4  qx_u = sm86_q8_ldg_i4(px_up);
            const float dx_u = sm86_q8_ldg_f16(pd_up);
            px_up += 32;
            pd_up += 16;

#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
                const int * py = ((const int *) by->qs) + qoff;
                int su = ggml_cuda_dp4a(qx_u.x, sm86_q8_ldg_i32(py + 0), 0);
                su     = ggml_cuda_dp4a(qx_u.y, sm86_q8_ldg_i32(py + 1), su);
                su     = ggml_cuda_dp4a(qx_u.z, sm86_q8_ldg_i32(py + 2), su);
                su     = ggml_cuda_dp4a(qx_u.w, sm86_q8_ldg_i32(py + 3), su);
                tmp_up[j] += (dx_u * sm86_q8_ldg_d8(by)) * float(su);
            }
        }
    }

    const size_t base_off = (size_t) blockIdx.z * stride_sample_dst + (size_t) blockIdx.y * stride_channel_dst + row;
    float * dst_base = dst + base_off;
    const float * x_bias = fusion.x_bias ? ((const float *) fusion.x_bias + base_off) : nullptr;
    const float * gate_bias = fusion.gate_bias ? ((const float *) fusion.gate_bias + base_off) : nullptr;

#pragma unroll
    for (int j = 0; j < c_ncols_dst; ++j) {
        float u = warp_reduce_sum<32>(tmp_up[j]);
        float g = has_gate ? warp_reduce_sum<32>(tmp_gate[j]) : 0.0f;
        if (threadIdx.x == 0) {
            const size_t col_off = (size_t) j * stride_col_dst;
            if (x_bias != nullptr) {
                u += x_bias[col_off];
            }
            if (has_gate) {
                if (gate_bias != nullptr) {
                    g += gate_bias[col_off];
                }
                u = ggml_cuda_op_glu_single(fusion.glu_op, g, u, fusion.glu_limit);
            }
            dst_base[col_off] = u;
        }
    }
}

// Multi-warp K-split fused gate+up planar Q8_0 MMVQ (e.g. ffn_gate_shexp + ffn_up_shexp (2048, 512)).
template <int c_ncols_dst, int c_kwarps>
__launch_bounds__(c_kwarps * 32, 2)
static __global__ void mul_mat_vec_q8_0_sm86_planar_i4_fused_ksplit(
        const void * __restrict__ vx, const void * __restrict__ vy,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    const uint32_t row = blockIdx.x;
    if (row >= nrows_x) {
        return;
    }

    const int nb = (int) (ncols_x / QK8_0);
    const size_t row_bytes = (size_t) nb * sizeof(block_q8_0);
    const size_t d_off = (size_t) nb * QK8_0;
    const int warp_id = (int) threadIdx.y;
    const int blk0 = warp_id * 16 + (int) (threadIdx.x >> 1);
    const int qoff = (int) ((threadIdx.x & 1) << 2);
    constexpr int stride_blk = 16 * c_kwarps;

    const uint8_t * r_up = ((const uint8_t *) vx) + (size_t) row * row_bytes;
    const int4 * px_up = ((const int4 *) r_up) + warp_id * 32 + threadIdx.x;
    const half * pd_up = ((const half *) (r_up + d_off)) + blk0;

    const bool has_gate = fusion.gate != nullptr;
    const uint8_t * r_gate = has_gate ? (((const uint8_t *) fusion.gate) + (size_t) row * row_bytes) : nullptr;
    const int4 * px_gate = has_gate ? (((const int4 *) r_gate) + warp_id * 32 + threadIdx.x) : nullptr;
    const half * pd_gate = has_gate ? (((const half *) (r_gate + d_off)) + blk0) : nullptr;

    const block_q8_1 * y_base = ((const block_q8_1 *) vy)
        + (size_t) blockIdx.z * stride_sample_y + (size_t) blockIdx.y * stride_channel_y;

    float tmp_up[c_ncols_dst]   = {0.0f};
    float tmp_gate[c_ncols_dst] = {0.0f};

    if (has_gate) {
        for (int blk = blk0; blk < nb; blk += stride_blk) {
            const int4  qx_u = sm86_q8_ldg_i4(px_up);
            const float dx_u = sm86_q8_ldg_f16(pd_up);
            const int4  qx_g = sm86_q8_ldg_i4(px_gate);
            const float dx_g = sm86_q8_ldg_f16(pd_gate);
            px_up   += 32 * c_kwarps;
            pd_up   += 16 * c_kwarps;
            px_gate += 32 * c_kwarps;
            pd_gate += 16 * c_kwarps;

#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
                const int * py = ((const int *) by->qs) + qoff;
                const int uy0 = sm86_q8_ldg_i32(py + 0);
                const int uy1 = sm86_q8_ldg_i32(py + 1);
                const int uy2 = sm86_q8_ldg_i32(py + 2);
                const int uy3 = sm86_q8_ldg_i32(py + 3);
                const float d8 = sm86_q8_ldg_d8(by);

                int su = ggml_cuda_dp4a(qx_u.x, uy0, 0);
                su     = ggml_cuda_dp4a(qx_u.y, uy1, su);
                su     = ggml_cuda_dp4a(qx_u.z, uy2, su);
                su     = ggml_cuda_dp4a(qx_u.w, uy3, su);

                int sg = ggml_cuda_dp4a(qx_g.x, uy0, 0);
                sg     = ggml_cuda_dp4a(qx_g.y, uy1, sg);
                sg     = ggml_cuda_dp4a(qx_g.z, uy2, sg);
                sg     = ggml_cuda_dp4a(qx_g.w, uy3, sg);

                tmp_up[j]   += (dx_u * d8) * float(su);
                tmp_gate[j] += (dx_g * d8) * float(sg);
            }
        }
    } else {
        for (int blk = blk0; blk < nb; blk += stride_blk) {
            const int4  qx_u = sm86_q8_ldg_i4(px_up);
            const float dx_u = sm86_q8_ldg_f16(pd_up);
            px_up += 32 * c_kwarps;
            pd_up += 16 * c_kwarps;

#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
                const int * py = ((const int *) by->qs) + qoff;
                int su = ggml_cuda_dp4a(qx_u.x, sm86_q8_ldg_i32(py + 0), 0);
                su     = ggml_cuda_dp4a(qx_u.y, sm86_q8_ldg_i32(py + 1), su);
                su     = ggml_cuda_dp4a(qx_u.z, sm86_q8_ldg_i32(py + 2), su);
                su     = ggml_cuda_dp4a(qx_u.w, sm86_q8_ldg_i32(py + 3), su);
                tmp_up[j] += (dx_u * sm86_q8_ldg_d8(by)) * float(su);
            }
        }
    }

    __shared__ float smem_u[c_ncols_dst][c_kwarps];
    __shared__ float smem_g[c_ncols_dst][c_kwarps];
#pragma unroll
    for (int j = 0; j < c_ncols_dst; ++j) {
        const float u = warp_reduce_sum<32>(tmp_up[j]);
        const float g = has_gate ? warp_reduce_sum<32>(tmp_gate[j]) : 0.0f;
        if (threadIdx.x == 0) {
            smem_u[j][warp_id] = u;
            if (has_gate) {
                smem_g[j][warp_id] = g;
            }
        }
    }
    __syncthreads();

    if (warp_id == 0 && threadIdx.x < c_ncols_dst) {
        const int j = (int) threadIdx.x;
        float u = smem_u[j][0];
        float g = has_gate ? smem_g[j][0] : 0.0f;
#pragma unroll
        for (int w = 1; w < c_kwarps; ++w) {
            u += smem_u[j][w];
            if (has_gate) {
                g += smem_g[j][w];
            }
        }
        const size_t base_off = (size_t) blockIdx.z * stride_sample_dst + (size_t) blockIdx.y * stride_channel_dst + row;
        float * dst_base = dst + base_off;
        const float * x_bias = fusion.x_bias ? ((const float *) fusion.x_bias + base_off) : nullptr;
        const float * gate_bias = fusion.gate_bias ? ((const float *) fusion.gate_bias + base_off) : nullptr;
        const size_t col_off = (size_t) j * stride_col_dst;
        if (x_bias != nullptr) {
            u += x_bias[col_off];
        }
        if (has_gate) {
            if (gate_bias != nullptr) {
                g += gate_bias[col_off];
            }
            u = ggml_cuda_op_glu_single(fusion.glu_op, g, u, fusion.glu_limit);
        }
        dst_base[col_off] = u;
    }
}

// Native sm_86+ 128-bit (int4) Planar Q8_0 MoE (MUL_MAT_ID) kernel for n=1..8 (unfused & fused gate+up+GLU).
// Works with per-row 3D in-place planar Q8_0 (zero extra VRAM) and optional bitonic-sorted sorted_slots for L1/L2 reuse.
template <int c_rpw, bool has_fusion, bool c_n1_mode>
static __global__ void __launch_bounds__(c_n1_mode ? 128 : 256, c_n1_mode ? 4 : 2)
mul_mat_vec_q8_0_sm86_planar_moe(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const uint32_t * __restrict__ sorted_slots) {
    uint32_t row0;
    uint32_t token_idx;
    uint32_t channel_dst;
    if constexpr (c_n1_mode) {
        row0        = (blockIdx.x * blockDim.y + threadIdx.y) * c_rpw;
        token_idx   = 0;
        channel_dst = blockIdx.y;
    } else {
        row0        = blockIdx.x * c_rpw;
        token_idx   = threadIdx.y;
        channel_dst = blockIdx.y;
        if (token_idx >= ncols_dst) {
            return;
        }
    }
    if (row0 >= nrows_x) {
        return;
    }

    ggml_cuda_pdl_sync();
    int32_t id;
    if constexpr (!c_n1_mode) {
        if (sorted_slots != nullptr) {
            const uint32_t slot  = sorted_slots[blockIdx.y * ncols_dst + threadIdx.y];
            const uint32_t exp_u = slot >> 16;
            token_idx   = (slot >> 8) & 0xFFu;
            channel_dst = slot & 0xFFu;
            id          = (exp_u == 0xFFFFu) ? -1 : (int32_t) exp_u;
        } else {
            id = ids[channel_dst + token_idx * ids_stride];
        }
    } else {
        id = ids[channel_dst + token_idx * ids_stride];
    }

    float * dst_row = dst + (size_t) channel_dst * stride_channel_dst + (size_t) token_idx * stride_col_dst + row0;
    if (id < 0) {
        if (threadIdx.x == 0) {
#pragma unroll
            for (int i = 0; i < c_rpw; ++i) {
                if (row0 + i < nrows_x) {
                    dst_row[i] = 0.0f;
                }
            }
        }
        return;
    }

    const int nb = (int) (ncols_x / QK8_0);
    const size_t row_bytes = (size_t) nb * sizeof(block_q8_0);
    const size_t d_off     = (size_t) nb * QK8_0;
    const size_t exp_bytes = (size_t) stride_channel_x * sizeof(block_q8_0);
    const int blk0 = (int) (threadIdx.x >> 1);
    const int qoff = (int) ((threadIdx.x & 1) << 2);

    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);
    const block_q8_1 * y_base = ((const block_q8_1 *) vy)
        + (size_t) channel_y * stride_channel_y + (size_t) token_idx * stride_col_y;

    const uint8_t * x_base = ((const uint8_t *) vx) + (size_t) id * exp_bytes + (size_t) row0 * row_bytes;
    const bool use_gate = has_fusion && fusion.gate != nullptr;
    const uint8_t * g_base = use_gate
        ? (((const uint8_t *) fusion.gate) + (size_t) id * exp_bytes + (size_t) row0 * row_bytes)
        : nullptr;

    float tmp[c_rpw]      = {0.0f};
    float tmp_gate[c_rpw] = {0.0f};

    if (row0 + c_rpw <= nrows_x) {
        const size_t row_i4 = row_bytes >> 4;
        const size_t row_h  = row_bytes >> 1;
        const int4 * px0 = ((const int4 *) x_base) + threadIdx.x;
        const half * pd0 = ((const half *) (x_base + d_off)) + blk0;
        const int4 * pgx0 = (has_fusion && use_gate) ? (((const int4 *) g_base) + threadIdx.x) : nullptr;
        const half * pgd0 = (has_fusion && use_gate) ? (((const half *) (g_base + d_off)) + blk0) : nullptr;

        for (int blk = blk0; blk < nb; blk += 16) {
            const block_q8_1 * by = y_base + blk;
            const int * py = ((const int *) by->qs) + qoff;
            const int uy0 = sm86_q8_ldg_i32(py + 0);
            const int uy1 = sm86_q8_ldg_i32(py + 1);
            const int uy2 = sm86_q8_ldg_i32(py + 2);
            const int uy3 = sm86_q8_ldg_i32(py + 3);
            const float d8 = sm86_q8_ldg_d8(by);

            int4  qx_arr[c_rpw];
            float dx_arr[c_rpw];
#pragma unroll
            for (int i = 0; i < c_rpw; ++i) {
                qx_arr[i] = sm86_q8_ldg_i4(px0 + (size_t) i * row_i4);
                dx_arr[i] = sm86_q8_ldg_f16(pd0 + (size_t) i * row_h);
            }
#pragma unroll
            for (int i = 0; i < c_rpw; ++i) {
                int s = ggml_cuda_dp4a(qx_arr[i].x, uy0, 0);
                s     = ggml_cuda_dp4a(qx_arr[i].y, uy1, s);
                s     = ggml_cuda_dp4a(qx_arr[i].z, uy2, s);
                s     = ggml_cuda_dp4a(qx_arr[i].w, uy3, s);
                tmp[i] += (dx_arr[i] * d8) * float(s);
            }
            if constexpr (has_fusion) {
                if (use_gate) {
                    int4  qg_arr[c_rpw];
                    float dg_arr[c_rpw];
#pragma unroll
                    for (int i = 0; i < c_rpw; ++i) {
                        qg_arr[i] = sm86_q8_ldg_i4(pgx0 + (size_t) i * row_i4);
                        dg_arr[i] = sm86_q8_ldg_f16(pgd0 + (size_t) i * row_h);
                    }
#pragma unroll
                    for (int i = 0; i < c_rpw; ++i) {
                        int sg = ggml_cuda_dp4a(qg_arr[i].x, uy0, 0);
                        sg     = ggml_cuda_dp4a(qg_arr[i].y, uy1, sg);
                        sg     = ggml_cuda_dp4a(qg_arr[i].z, uy2, sg);
                        sg     = ggml_cuda_dp4a(qg_arr[i].w, uy3, sg);
                        tmp_gate[i] += (dg_arr[i] * d8) * float(sg);
                    }
                    pgx0 += 32;
                    pgd0 += 16;
                }
            }
            px0 += 32;
            pd0 += 16;
        }
    } else {
        for (int blk = blk0; blk < nb; blk += 16) {
            const block_q8_1 * by = y_base + blk;
            const int * py = ((const int *) by->qs) + qoff;
            const int uy0 = sm86_q8_ldg_i32(py + 0);
            const int uy1 = sm86_q8_ldg_i32(py + 1);
            const int uy2 = sm86_q8_ldg_i32(py + 2);
            const int uy3 = sm86_q8_ldg_i32(py + 3);
            const float d8 = sm86_q8_ldg_d8(by);

#pragma unroll
            for (int i = 0; i < c_rpw; ++i) {
                if (row0 + i < nrows_x) {
                    const uint8_t * r = x_base + (size_t) i * row_bytes;
                    const int4  qx = sm86_q8_ldg_i4(((const int4 *) r) + blk * 2 + (threadIdx.x & 1));
                    const float dx = sm86_q8_ldg_f16(((const half *) (r + d_off)) + blk);
                    int s = ggml_cuda_dp4a(qx.x, uy0, 0);
                    s     = ggml_cuda_dp4a(qx.y, uy1, s);
                    s     = ggml_cuda_dp4a(qx.z, uy2, s);
                    s     = ggml_cuda_dp4a(qx.w, uy3, s);
                    tmp[i] += (dx * d8) * float(s);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            const uint8_t * rg = g_base + (size_t) i * row_bytes;
                            const int4  qg = sm86_q8_ldg_i4(((const int4 *) rg) + blk * 2 + (threadIdx.x & 1));
                            const float dg = sm86_q8_ldg_f16(((const half *) (rg + d_off)) + blk);
                            int sg = ggml_cuda_dp4a(qg.x, uy0, 0);
                            sg     = ggml_cuda_dp4a(qg.y, uy1, sg);
                            sg     = ggml_cuda_dp4a(qg.z, uy2, sg);
                            sg     = ggml_cuda_dp4a(qg.w, uy3, sg);
                            tmp_gate[i] += (dg * d8) * float(sg);
                        }
                    }
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

#pragma unroll
    for (int i = 0; i < c_rpw; ++i) {
        float u = warp_reduce_sum<32>(tmp[i]);
        float g = (has_fusion && use_gate) ? warp_reduce_sum<32>(tmp_gate[i]) : 0.0f;
        if (threadIdx.x == 0 && row0 + i < nrows_x) {
            if constexpr (has_fusion) {
                const size_t bias_idx = (size_t) id * stride_channel_dst + row0 + i;
                if (fusion.x_bias != nullptr) {
                    u += ((const float *) fusion.x_bias)[bias_idx];
                }
                if (use_gate) {
                    if (fusion.gate_bias != nullptr) {
                        g += ((const float *) fusion.gate_bias)[bias_idx];
                    }
                    u = ggml_cuda_op_glu_single(fusion.glu_op, g, u, fusion.glu_limit);
                }
            }
            dst_row[i] = u;
        }
    }
}
