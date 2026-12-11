#pragma once

#include "common.cuh"
#include "vecdotq.cuh"

// Maxwell sm_52 XU-pipe optimized Planar Q8_0 multi-token (n=2..8) kernel (r23 Track 1).
//
// 100% coalesced 8B/thread (256B contiguous LDG.64) outer-product kernel with
// rpw=4 uy sharing (cuts uy PRMTs by 4x vs r22 i2_stream for n=2..4 and 2x vs
// r22 i2_batch for n=5..8, with zero qy[] register arrays and STACK:0).
// Dispatched for n=4..8 on ne01 >= 256 matrices (cutting max Q8_0 kernel time
// -18.1% on pp6); tiny matrices (ne01 < 256) keep r22 i2_batch<n, 2, 2>.

static inline int get_sm52_q8_0_xu_mode() {
    static const int mode = []() {
        const char * v = getenv("GGML_CUDA_SM52_Q8_0_XU");
        if (!v || v[0] == '\0') return 1; // default ON
        return atoi(v);
    }();
    return mode;
}

static __device__ __forceinline__ uint32_t sm52_q8_ldg_u32(const uint32_t * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    return __ldg(p);
#else
    return *p;
#endif
}

static __device__ __forceinline__ uint2 sm52_q8_ldg_u2(const uint2 * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    return __ldg(p);
#else
    return *p;
#endif
}

static __device__ __forceinline__ float sm52_q8_ldg_f16(const half * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    return __half2float(__ldg(p));
#else
    return __half2float(*p);
#endif
}

static __device__ __forceinline__ float sm52_q8_ldg_d8(const block_q8_1 * by) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    return __low2float(__ldg(&by->ds));
#else
    return __low2float(by->ds);
#endif
}

template <int c_ncols_dst, int c_nwarps, int c_rows_per_warp>
__launch_bounds__(c_nwarps * 32, 2)
static __global__ void mul_mat_vec_q8_0_sm52_planar_i2_outer(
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
    const int blk0 = (int) (threadIdx.x >> 2);       // 0..7
    const int kqs  = (int) ((threadIdx.x & 3) << 1); // 0, 2, 4, 6

    const uint8_t * x_base = ((const uint8_t *) vx) + (size_t) row0 * row_bytes;
    const block_q8_1 * y_base = ((const block_q8_1 *) vy)
        + (size_t) blockIdx.z * stride_sample_y + (size_t) blockIdx.y * stride_channel_y;

    float tmp[c_ncols_dst][c_rows_per_warp] = {{0.0f}};

    if (row0 + c_rows_per_warp <= nrows_x) {
        const uint2 * px[c_rows_per_warp];
        const half  * pd[c_rows_per_warp];
#pragma unroll
        for (int i = 0; i < c_rows_per_warp; ++i) {
            const uint8_t * r = x_base + (size_t) i * row_bytes;
            px[i] = ((const uint2 *) r) + threadIdx.x;
            pd[i] = ((const half *) (r + d_off)) + blk0;
        }
        for (int blk = blk0; blk < nb; blk += 8) {
            uint2 qx[c_rows_per_warp];
            float dx[c_rows_per_warp];
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                qx[i] = sm52_q8_ldg_u2(px[i]);
                dx[i] = sm52_q8_ldg_f16(pd[i]);
                px[i] += 32;
                pd[i] += 8;
            }
            int sumi[c_ncols_dst][c_rows_per_warp];
            sm52_u4_unpacked ux[c_rows_per_warp];

#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) ux[i] = sm52_unpack_s8x4(qx[i].x);
#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
                const sm52_u4_unpacked uy = sm52_unpack_s8x4(sm52_q8_ldg_u32(((const uint32_t *) by->qs) + kqs + 0));
#pragma unroll
                for (int i = 0; i < c_rows_per_warp; ++i) sumi[j][i] = sm52_dp4a_unpacked(ux[i], uy, 0);
            }

#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) ux[i] = sm52_unpack_s8x4(qx[i].y);
#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
                const sm52_u4_unpacked uy = sm52_unpack_s8x4(sm52_q8_ldg_u32(((const uint32_t *) by->qs) + kqs + 1));
                const float d8 = sm52_q8_ldg_d8(by);
#pragma unroll
                for (int i = 0; i < c_rows_per_warp; ++i) {
                    const int s = sm52_dp4a_unpacked(ux[i], uy, sumi[j][i]);
                    tmp[j][i] += (dx[i] * d8) * float(s);
                }
            }
        }
    } else {
        for (int blk = blk0; blk < nb; blk += 8) {
            for (int i = 0; i < c_rows_per_warp; ++i) {
                if (row0 + i < nrows_x) {
                    const uint8_t * r = x_base + (size_t) i * row_bytes;
                    const uint32_t * px = ((const uint32_t *) r) + blk * 8 + kqs;
                    const float d = sm52_q8_ldg_f16(((const half *) (r + d_off)) + blk);
                    for (int j = 0; j < c_ncols_dst; ++j) {
                        const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
                        const uint32_t * py = ((const uint32_t *) by->qs) + kqs;
                        int s = sm52_dp4a_unpacked(sm52_unpack_s8x4(sm52_q8_ldg_u32(px + 0)), sm52_unpack_s8x4(sm52_q8_ldg_u32(py + 0)), 0);
                        s     = sm52_dp4a_unpacked(sm52_unpack_s8x4(sm52_q8_ldg_u32(px + 1)), sm52_unpack_s8x4(sm52_q8_ldg_u32(py + 1)), s);
                        tmp[j][i] += (d * sm52_q8_ldg_d8(by)) * float(s);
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
