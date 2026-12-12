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

template <int c_ncols_dst, int c_nwarps, int c_rows_per_warp>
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
    const int blk0 = (int) (threadIdx.x >> 1);      // 0..15 (16 Q8_0 blocks per warp step)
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
