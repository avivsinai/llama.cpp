#include "ggml.h"
#include "common.cuh"
#include "unary.cuh"
#include "mmvf.cuh"
#include "mmf.cuh"
#include "convert.cuh"

#include <cstdint>
#include <cstdlib>

static __device__ __forceinline__ float2 mmvf_load_fp8x2(const ggml_fp8_e4m3_t * x, const int col2) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return ggml_cuda_cast<float2>(reinterpret_cast<const __nv_fp8x2_e4m3 *>(x)[col2]);
#else
    return make_float2(ggml_cuda_cast<float>(x[2*col2]), ggml_cuda_cast<float>(x[2*col2 + 1]));
#endif
}

template <typename T, typename type_acc, int ncols_dst, int block_size, bool has_fusion = false, bool is_multi_token_id = false,
    typename T_y = float>
static __global__ void mul_mat_vec_f(
        const T * x_ptr, const T_y * y_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const int ncols2, const uint3 nchannels_y, const int stride_row, const int stride_col_y2, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride) {
    static_assert(std::is_same_v<T_y, float> || (std::is_same_v<T_y, nv_bfloat16> &&
        (std::is_same_v<T, nv_bfloat16> || std::is_same_v<T, ggml_fp8_e4m3_t>)), "a BF16 src1 needs BF16 or FP8 weights");
    using T_y2 = std::conditional_t<std::is_same_v<T_y, nv_bfloat16>, nv_bfloat162, float2>; // a pair of src1 values

    const T       * GGML_CUDA_RESTRICT x   = x_ptr;
    const T_y     * GGML_CUDA_RESTRICT y   = y_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;
    const int row         = blockIdx.x;
    // for MUL_MAT_ID - blockIdx.y = n_expert_used, blockIdx.z = ncols_dst (tokens)
    const int channel_dst = blockIdx.y;
    const int tid         = threadIdx.x;

    int token_idx;
    int channel_x;
    int channel_y;
    int sample_dst;

    ggml_cuda_pdl_sync();
    if constexpr (is_multi_token_id) {
        // Multi-token MUL_MAT_ID path, adding these in the normal path causes a perf regression for n_tokens=1 case
        token_idx  = blockIdx.z;
        channel_x  = ids[channel_dst + token_idx * ids_stride];
        channel_y  = fastmodulo(channel_dst, nchannels_y);
        sample_dst = 0;
    } else {
        token_idx  = ids ? blockIdx.z                                          : 0;
        channel_x  = ids ? ids[blockIdx.y + token_idx * ids_stride]            : fastdiv((uint32_t) channel_dst, channel_ratio);
        channel_y  = ids ? fastmodulo(blockIdx.y, nchannels_y)                 : channel_dst;
        sample_dst = ids ? 0                                                   : blockIdx.z;
    }

    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();

    x   += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    y   += int64_t(sample_y)  *stride_sample_y   + int64_t(channel_y)  *stride_channel_y;
    dst += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;
    if constexpr (is_multi_token_id) {
        y   += token_idx*stride_col_y2*2;
        dst += token_idx*stride_col_dst;
    }

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    ggml_glu_op glu_op = ggml_glu_op::GGML_GLU_OP_SWIGLU;
    float glu_limit = 0.0f;
    const T * gate_x = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;

    if constexpr (has_fusion) {
        use_gate = fusion.gate != nullptr;
        use_bias = fusion.x_bias != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr;
        if constexpr (std::is_same_v<T, ggml_fp8_e4m3_t>) {
            use_scale = fusion.x_scale != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
        }
        glu_op = fusion.glu_op;
        glu_limit = fusion.glu_limit;

        if (use_gate) {
            gate_x = static_cast<const T *>(fusion.gate);
        }
        if (use_bias) {
            x_bias = static_cast<const float *>(fusion.x_bias);
        }
        if (use_gate_bias) {
            gate_bias = static_cast<const float *>(fusion.gate_bias);
            use_gate_bias = use_gate;
        } else {
            use_gate_bias = false;
        }
        if (use_scale) {
            x_scale = static_cast<const float *>(fusion.x_scale);
        }
        if (use_gate_scale) {
            gate_scale = static_cast<const float *>(fusion.gate_scale);
        }
    }

    if (use_gate) {
        gate_x += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    }

    if constexpr (has_fusion) {
        const int channel_bias = ids ? channel_x : channel_dst;
        if (use_bias) {
            x_bias += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
        if (use_gate_bias) {
            gate_bias += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
    }

    extern __shared__ char data_mmv[];
    float * buf_iw = (float *) data_mmv;
    [[maybe_unused]] float * buf_iw_gate = nullptr;
    if constexpr (has_fusion) {
        buf_iw_gate = (float *) (data_mmv + warp_size*sizeof(float));
    }

    if (block_size > warp_size) {
        if (tid < warp_size) {
            buf_iw[tid] = 0.0f;
            if constexpr (has_fusion) {
                if (use_gate) {
                    buf_iw_gate[tid] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    float sumf[ncols_dst] = {0.0f};
    float sumf_gate[ncols_dst];
    if constexpr (has_fusion) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf_gate[j] = 0.0f;
        }
    }

    if (channel_x >= 0) {
        if constexpr (std::is_same_v<T, float>) {
            const float2 * y2 = (const float2 *) y;
            const float2 * x2 = (const float2 *) x;
            [[maybe_unused]] const float2 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const float2 *) gate_x;
                }
            }

            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = x2[col2];
                float2 tmpx_gate = make_float2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }

#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[j*stride_col_y2 + col2];
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
        } else if constexpr (std::is_same_v<T, half>) {
            const float2 * y2 = (const float2 *) y;
            const half2 * x2 = (const half2 *) x;
            [[maybe_unused]] const half2 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const half2 *) gate_x;
                }
            }

            if (std::is_same_v<type_acc, float>) {
                for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                    const float2 tmpx = __half22float2(x2[col2]);
                    float2 tmpx_gate = make_float2(0.0f, 0.0f);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmpx_gate = __half22float2(gate_x2[col2]);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const float2 tmpy = y2[j*stride_col_y2 + col2];
                        ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                        ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                        if constexpr (has_fusion) {
                            if (use_gate) {
                                ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                                ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                            }
                        }
                    }
                }
            } else {
#ifdef FP16_AVAILABLE
                half2 sumh2[ncols_dst] = {{0.0f, 0.0f}};
                half2 sumh2_gate[ncols_dst] = {{0.0f, 0.0f}};

                for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                    const half2 tmpx = x2[col2];
                    half2 tmpx_gate = make_half2(0.0f, 0.0f);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmpx_gate = gate_x2[col2];
                        }
                    }
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const float2 tmpy = y2[j*stride_col_y2 + col2];
                        sumh2[j] += tmpx * make_half2(tmpy.x, tmpy.y);

                        if constexpr (has_fusion) {
                            if (use_gate) {
                                sumh2_gate[j] += tmpx_gate * make_half2(tmpy.x, tmpy.y);
                            }
                        }
                    }
                }

#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    sumf[j] = __low2float(sumh2[j]) + __high2float(sumh2[j]);
                }

                if constexpr (has_fusion) {
                    if (use_gate) {
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            sumf_gate[j] = __low2float(sumh2_gate[j]) + __high2float(sumh2_gate[j]);
                        }
                    }
                }
#else
                NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
            }
        } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
            const T_y2 * y2 = (const T_y2 *) y;
//TODO: add support for ggml_cuda_mad for hip_bfloat162
#if defined(GGML_USE_HIP)
            const int * x2 = (const int *) x;
            const int * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const int *) gate_x;
                }
            }
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const int tmpx = x2[col2];
                int tmpx_gate = 0;
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    const float tmpx0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[0]);
                    const float tmpx1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[1]);
                    ggml_cuda_mad(sumf[j], tmpx0, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx1, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            const float tmpx0_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[0]);
                            const float tmpx1_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[1]);
                            ggml_cuda_mad(sumf_gate[j], tmpx0_gate, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx1_gate, tmpy.y);
                        }
                    }
                }
            }
#else
            const nv_bfloat162 * x2 = (const nv_bfloat162 *) x;
            [[maybe_unused]] const nv_bfloat162 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const nv_bfloat162 *) gate_x;
                }
            }
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const nv_bfloat162 tmpx = x2[col2];
                [[maybe_unused]] nv_bfloat162 tmpx_gate;
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
#endif
        } else if constexpr (std::is_same_v<T, ggml_fp8_e4m3_t>) {
            const T_y2 * y2 = (const T_y2 *) y;
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = mmvf_load_fp8x2(x, col2);
                float2 tmpx_gate = {};
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = mmvf_load_fp8x2(gate_x, col2);
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    ggml_cuda_mad(sumf[j], tmpx, tmpy);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate, tmpy);
                        }
                    }
                }
            }
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    }

    ggml_cuda_pdl_lc();
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<warp_size, (block_size > warp_size || ncols_dst == 1)>(sumf[j]);

        if constexpr (has_fusion) {
            if (use_gate) {
                sumf_gate[j] = warp_reduce_sum<warp_size, (block_size > warp_size || ncols_dst == 1)>(sumf_gate[j]);
            }
        }

        if (block_size > warp_size) {
            // one write per warp
            if (tid % warp_size == 0) {
                buf_iw[tid/warp_size] = sumf[j];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        buf_iw_gate[tid/warp_size] = sumf_gate[j];
                    }
                }
            }
            __syncthreads();
            if (tid < warp_size) {
                sumf[j] = buf_iw[tid];
                sumf[j] = warp_reduce_sum<warp_size, ncols_dst == 1>(sumf[j]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        sumf_gate[j] = buf_iw_gate[tid];
                        sumf_gate[j] = warp_reduce_sum<warp_size, ncols_dst == 1>(sumf_gate[j]);
                    }
                }
            }

            if (j < ncols_dst) {
                __syncthreads();
            }
        }
    }

    if (tid >= ncols_dst) {
        return;
    }

    float value = sumf[tid];

    if constexpr (has_fusion) {
        if (ids && channel_x < 0) {
            dst[tid*stride_col_dst + row] = 0.0f;
            return;
        }
        if (use_scale) {
            value *= x_scale[ids ? channel_x : 0];
        }
        if (use_bias) {
            value += x_bias[tid*stride_col_dst + row];
        }

        if (use_gate) {
            float gate_value = sumf_gate[tid];
            if (use_gate_scale) {
                gate_value *= gate_scale[ids ? channel_x : 0];
            }
            if (use_gate_bias) {
                gate_value += gate_bias[tid*stride_col_dst + row];
            }
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    value *= ggml_cuda_op_silu_single(gate_value);
                    break;
                case GGML_GLU_OP_GEGLU:
                    value *= ggml_cuda_op_gelu_single(gate_value);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI: {
                    value = ggml_cuda_op_swiglu_oai_single(gate_value, value);
                    break;
                }
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    value = ggml_cuda_op_swiglu_clamp_single(gate_value, value, glu_limit);
                    break;
                default:
                    break;
            }
        }
    }

    dst[tid*stride_col_dst + row] = value;

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, glu_op, glu_limit, gate_x, x_bias, gate_bias,
            x_scale, gate_scale, sumf_gate);
    }
    if constexpr (!std::is_same_v<T, ggml_fp8_e4m3_t>) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale);
    }
}

template<typename T, typename type_acc, int ncols_dst, int block_size, bool is_multi_token_id = false, typename T_y = float>
static void mul_mat_vec_f_switch_fusion(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const uint3 nchannels_y,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const dim3 & block_dims, const dim3 & block_nums, const int nbytes_shared, const int ids_stride, const cudaStream_t stream) {

    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, nbytes_shared, stream};

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
        fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (ncols_dst == 1) {
        if (has_fusion) {
            ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, true, is_multi_token_id, T_y>, launch_params,
                x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
       }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, false, is_multi_token_id, T_y>, launch_params,
        x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);

}

template <typename T, typename type_acc, int ncols_dst, bool is_multi_token_id = false, typename T_y = float>
void launch_mul_mat_vec_f_cuda(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t nsamples_or_ntokens, const int64_t ids_stride, cudaStream_t stream) {
    GGML_ASSERT(ncols        % 2 == 0);
    GGML_ASSERT(stride_row   % 2 == 0);
    GGML_ASSERT(stride_col_y % 2 == 0);
    GGML_ASSERT(ids || nchannels_dst % nchannels_x == 0);
    GGML_ASSERT(       nsamples_dst  % nsamples_x  == 0);
    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0) : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    int64_t block_size_best = warp_size;
    int64_t niter_best      = (ncols + 2*warp_size - 1) / (2*warp_size);
    int64_t max_block_size  = 256;
    if(ggml_cuda_info().devices[device].cc > GGML_CUDA_CC_OFFSET_AMD && ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_RDNA1) {
        max_block_size = 128;
    }
    for (int64_t block_size = 2*warp_size; block_size <= max_block_size; block_size += warp_size) {
        const int64_t niter = (ncols + 2*block_size - 1) / (2*block_size);
        if (niter < niter_best) {
            niter_best      = niter;
            block_size_best = block_size;
        }
    }

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;

    const int nbytes_shared = warp_size*sizeof(float) + (has_fusion ? warp_size*sizeof(float) : 0);
    const dim3 block_nums(nrows, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(block_size_best, 1, 1);
    switch (block_size_best) {
        case   32: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 32, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   64: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 64, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   96: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 96, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  128: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 128, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  160: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 160, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  192: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 192, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  224: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 224, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  256: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 256, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

template <typename T, typename type_acc, typename T_y>
static void mul_mat_vec_f_cuda_switch_ncols_dst(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, cudaStream_t stream) {

    const bool has_ids = ids != nullptr;

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path only - single-token goes through regular path below
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst, true>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    if (has_ids) {
        // Single-token MUL_MAT_ID path
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    switch (ncols_dst) {
        case 1:
            launch_mul_mat_vec_f_cuda<T, type_acc, 1>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 2:
            launch_mul_mat_vec_f_cuda<T, type_acc, 2>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 3:
            launch_mul_mat_vec_f_cuda<T, type_acc, 3>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 4:
            launch_mul_mat_vec_f_cuda<T, type_acc, 4>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 5:
            launch_mul_mat_vec_f_cuda<T, type_acc, 5>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 6:
            launch_mul_mat_vec_f_cuda<T, type_acc, 6>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 7:
            launch_mul_mat_vec_f_cuda<T, type_acc, 7>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 8:
            launch_mul_mat_vec_f_cuda<T, type_acc, 8>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static inline bool ggml_cuda_sm52_wpr_f_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("GGML_CUDA_SM52_WPR_F");
        if (!v || v[0] == '\0') {
            return true;
        }
        return std::atoi(v) != 0;
    }();
    return enabled;
}

template <int ncols_dst>
static __global__ void __launch_bounds__(128, 4)
mul_mat_vec_f32_sm52_wpr_r1(
        const float * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols, const int nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio, const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const uint3 sample_ratio, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst) {
    const int row  = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= nrows) {
        return;
    }

    const int channel_dst = blockIdx.y;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_dst  = blockIdx.z;
    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);

    const float4 * __restrict__ x4 = reinterpret_cast<const float4 *>(
        x + int64_t(sample_x) * stride_sample_x + int64_t(channel_x) * stride_channel_x + int64_t(row) * stride_row);
    const float4 * __restrict__ y4 = reinterpret_cast<const float4 *>(
        y + int64_t(sample_dst) * stride_sample_y + int64_t(channel_dst) * stride_channel_y);
    float * __restrict__ dst_row =
        dst + int64_t(sample_dst) * stride_sample_dst + int64_t(channel_dst) * stride_channel_dst + row;

    const int     ncols4        = ncols >> 2;
    const int64_t stride_col_y4 = stride_col_y >> 2;

    float sumf[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = 0.0f;
    }

    for (int c = lane; c < ncols4; c += 32) {
        const float4 vx = __ldg(x4 + c);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 vy = __ldg(y4 + int64_t(j) * stride_col_y4 + c);
            sumf[j] = fmaf(vx.x, vy.x, sumf[j]);
            sumf[j] = fmaf(vx.y, vy.y, sumf[j]);
            sumf[j] = fmaf(vx.z, vy.z, sumf[j]);
            sumf[j] = fmaf(vx.w, vy.w, sumf[j]);
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float v = warp_reduce_sum<32, true>(sumf[j]);
        if (lane == 0) {
            dst_row[int64_t(j) * stride_col_dst] = v;
        }
    }
}

static __global__ void __launch_bounds__(128, 4)
mul_mat_vec_bf16_sm52_wpr_r1(
        const uint16_t * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols, const int nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio, const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const uint3 sample_ratio, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst) {
    GGML_UNUSED_VARS(stride_col_y, stride_col_dst);
    const int row  = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= nrows) {
        return;
    }

    const int channel_dst = blockIdx.y;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_dst  = blockIdx.z;
    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);

    const uint4 * __restrict__ x8 = reinterpret_cast<const uint4 *>(
        x + int64_t(sample_x) * stride_sample_x + int64_t(channel_x) * stride_channel_x + int64_t(row) * stride_row);
    const float4 * __restrict__ y4 = reinterpret_cast<const float4 *>(
        y + int64_t(sample_dst) * stride_sample_y + int64_t(channel_dst) * stride_channel_y);
    float * __restrict__ dst_row =
        dst + int64_t(sample_dst) * stride_sample_dst + int64_t(channel_dst) * stride_channel_dst + row;

    const int ncols8 = ncols >> 3;
    float sumf = 0.0f;

    for (int c = lane; c < ncols8; c += 32) {
        const uint4  u   = __ldg(x8 + c);
        const float4 vya = __ldg(y4 + (c << 1));
        const float4 vyb = __ldg(y4 + (c << 1) + 1);
        sumf = fmaf(__uint_as_float(u.x << 16),          vya.x, sumf);
        sumf = fmaf(__uint_as_float(u.x & 0xFFFF0000u),  vya.y, sumf);
        sumf = fmaf(__uint_as_float(u.y << 16),          vya.z, sumf);
        sumf = fmaf(__uint_as_float(u.y & 0xFFFF0000u),  vya.w, sumf);
        sumf = fmaf(__uint_as_float(u.z << 16),          vyb.x, sumf);
        sumf = fmaf(__uint_as_float(u.z & 0xFFFF0000u),  vyb.y, sumf);
        sumf = fmaf(__uint_as_float(u.w << 16),          vyb.z, sumf);
        sumf = fmaf(__uint_as_float(u.w & 0xFFFF0000u),  vyb.w, sumf);
    }

    const float v = warp_reduce_sum<32, true>(sumf);
    if (lane == 0) {
        dst_row[0] = v;
    }
}

template <int ncols_dst>
static __global__ void __launch_bounds__(128, 4)
mul_mat_vec_bf16_sm52_wpr_r2(
        const uint16_t * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols, const int nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio, const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const uint3 sample_ratio, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst) {
    const int r0   = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
    const int lane = threadIdx.x & 31;
    if (r0 >= nrows) {
        return;
    }
    const bool has_r1 = (r0 + 1 < nrows);

    const int channel_dst = blockIdx.y;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_dst  = blockIdx.z;
    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);

    const uint16_t * x_base = x + int64_t(sample_x) * stride_sample_x + int64_t(channel_x) * stride_channel_x;
    const uint2 * __restrict__ x0 = reinterpret_cast<const uint2 *>(x_base + int64_t(r0) * stride_row);
    const uint2 * __restrict__ x1 = has_r1 ? reinterpret_cast<const uint2 *>(x_base + int64_t(r0 + 1) * stride_row) : x0;
    const float4 * __restrict__ y4 = reinterpret_cast<const float4 *>(
        y + int64_t(sample_dst) * stride_sample_y + int64_t(channel_dst) * stride_channel_y);
    float * __restrict__ dst_row =
        dst + int64_t(sample_dst) * stride_sample_dst + int64_t(channel_dst) * stride_channel_dst + r0;

    const int     ncols4        = ncols >> 2;
    const int64_t stride_col_y4 = stride_col_y >> 2;

    float s0[ncols_dst];
    float s1[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        s0[j] = 0.0f;
        s1[j] = 0.0f;
    }

    for (int c = lane; c < ncols4; c += 32) {
        const uint2 u0 = __ldg(x0 + c);
        const uint2 u1 = has_r1 ? __ldg(x1 + c) : make_uint2(0, 0);
        const float a0 = __uint_as_float(u0.x << 16);
        const float a1 = __uint_as_float(u0.x & 0xFFFF0000u);
        const float a2 = __uint_as_float(u0.y << 16);
        const float a3 = __uint_as_float(u0.y & 0xFFFF0000u);
        const float b0 = __uint_as_float(u1.x << 16);
        const float b1 = __uint_as_float(u1.x & 0xFFFF0000u);
        const float b2 = __uint_as_float(u1.y << 16);
        const float b3 = __uint_as_float(u1.y & 0xFFFF0000u);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 vy = __ldg(y4 + int64_t(j) * stride_col_y4 + c);
            s0[j] = fmaf(a0, vy.x, s0[j]);
            s0[j] = fmaf(a1, vy.y, s0[j]);
            s0[j] = fmaf(a2, vy.z, s0[j]);
            s0[j] = fmaf(a3, vy.w, s0[j]);
            if (has_r1) {
                s1[j] = fmaf(b0, vy.x, s1[j]);
                s1[j] = fmaf(b1, vy.y, s1[j]);
                s1[j] = fmaf(b2, vy.z, s1[j]);
                s1[j] = fmaf(b3, vy.w, s1[j]);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float v0 = warp_reduce_sum<32, true>(s0[j]);
        const float v1 = has_r1 ? warp_reduce_sum<32, true>(s1[j]) : 0.0f;
        if (lane == 0) {
            dst_row[int64_t(j) * stride_col_dst] = v0;
            if (has_r1) {
                dst_row[int64_t(j) * stride_col_dst + 1] = v1;
            }
        }
    }
}

template <typename T>
static bool launch_mul_mat_vec_f_sm52_wpr(
        const T * x, const float * y, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const int64_t nsamples_x, const int64_t nsamples_dst,
        const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        cudaStream_t stream) {
    if (nchannels_x <= 0 || nsamples_x <= 0 ||
        nchannels_dst % nchannels_x != 0 || nsamples_dst % nsamples_x != 0 ||
        nchannels_dst > 65535 || nsamples_dst > 65535) {
        return false;
    }
    if (stride_col_y % 4 != 0 || ((uintptr_t) y & 15) != 0 ||
        (nchannels_dst > 1 && stride_channel_y % 4 != 0) ||
        (nsamples_dst > 1 && stride_sample_y % 4 != 0)) {
        return false;
    }

    const uint3 channel_ratio_fd = init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst / nsamples_x);
    const dim3  block_dims(128, 1, 1);

    if constexpr (std::is_same_v<T, float>) {
        if (ncols < 128 || ncols % 4 != 0 || stride_row % 4 != 0 || ((uintptr_t) x & 15) != 0 ||
            (nchannels_dst > 1 && stride_channel_x % 4 != 0) ||
            (nsamples_dst > 1 && stride_sample_x % 4 != 0)) {
            return false;
        }
        const dim3 block_nums((nrows + 3) / 4, nchannels_dst, nsamples_dst);
        switch (ncols_dst) {
            case 1: mul_mat_vec_f32_sm52_wpr_r1<1><<<block_nums, block_dims, 0, stream>>>(x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 2: mul_mat_vec_f32_sm52_wpr_r1<2><<<block_nums, block_dims, 0, stream>>>(x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 3: mul_mat_vec_f32_sm52_wpr_r1<3><<<block_nums, block_dims, 0, stream>>>(x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 4: mul_mat_vec_f32_sm52_wpr_r1<4><<<block_nums, block_dims, 0, stream>>>(x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 5: mul_mat_vec_f32_sm52_wpr_r1<5><<<block_nums, block_dims, 0, stream>>>(x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 6: mul_mat_vec_f32_sm52_wpr_r1<6><<<block_nums, block_dims, 0, stream>>>(x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 7: mul_mat_vec_f32_sm52_wpr_r1<7><<<block_nums, block_dims, 0, stream>>>(x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 8: mul_mat_vec_f32_sm52_wpr_r1<8><<<block_nums, block_dims, 0, stream>>>(x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            default: return false;
        }
    } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
        const uint16_t * x_u16 = reinterpret_cast<const uint16_t *>(x);
        if (ncols_dst == 1) {
            if (ncols < 256 || ncols % 8 != 0 || stride_row % 8 != 0 || ((uintptr_t) x_u16 & 15) != 0 ||
                (nchannels_dst > 1 && stride_channel_x % 8 != 0) ||
                (nsamples_dst > 1 && stride_sample_x % 8 != 0)) {
                return false;
            }
            const dim3 block_nums((nrows + 3) / 4, nchannels_dst, nsamples_dst);
            mul_mat_vec_bf16_sm52_wpr_r1<<<block_nums, block_dims, 0, stream>>>(
                x_u16, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
            return true;
        }
        if (ncols < 128 || ncols % 4 != 0 || stride_row % 4 != 0 || ((uintptr_t) x_u16 & 7) != 0 ||
            (nchannels_dst > 1 && stride_channel_x % 4 != 0) ||
            (nsamples_dst > 1 && stride_sample_x % 4 != 0)) {
            return false;
        }
        const dim3 block_nums((nrows + 7) / 8, nchannels_dst, nsamples_dst);
        switch (ncols_dst) {
            case 2: mul_mat_vec_bf16_sm52_wpr_r2<2><<<block_nums, block_dims, 0, stream>>>(x_u16, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 3: mul_mat_vec_bf16_sm52_wpr_r2<3><<<block_nums, block_dims, 0, stream>>>(x_u16, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 4: mul_mat_vec_bf16_sm52_wpr_r2<4><<<block_nums, block_dims, 0, stream>>>(x_u16, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 5: mul_mat_vec_bf16_sm52_wpr_r2<5><<<block_nums, block_dims, 0, stream>>>(x_u16, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 6: mul_mat_vec_bf16_sm52_wpr_r2<6><<<block_nums, block_dims, 0, stream>>>(x_u16, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 7: mul_mat_vec_bf16_sm52_wpr_r2<7><<<block_nums, block_dims, 0, stream>>>(x_u16, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 8: mul_mat_vec_bf16_sm52_wpr_r2<8><<<block_nums, block_dims, 0, stream>>>(x_u16, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            default: return false;
        }
    }
    return false;
}

static inline bool ggml_cuda_sm86_mmvf_f_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("GGML_CUDA_SM86_MMVF_F");
        return v && std::atoi(v) != 0;
    }();
    return enabled;
}

static inline int ggml_cuda_sm86_mmvf_bf16_max_n() {
    static const int max_n = []() {
        const char * v = std::getenv("GGML_CUDA_SM86_MMVF_BF16_MAX_N");
        if (v && v[0] != '\0') {
            const int n = std::atoi(v);
            return n < 0 ? 0 : (n > MMVF_MAX_BATCH_SIZE ? MMVF_MAX_BATCH_SIZE : n);
        }
        return 3;
    }();
    return max_n;
}

static inline int ggml_cuda_sm86_mmvf_f32_max_n() {
    static const int max_n = []() {
        const char * v = std::getenv("GGML_CUDA_SM86_MMVF_F32_MAX_N");
        if (v && v[0] != '\0') {
            const int n = std::atoi(v);
            return n < 0 ? 0 : (n > MMVF_MAX_BATCH_SIZE ? MMVF_MAX_BATCH_SIZE : n);
        }
        return 6;
    }();
    return max_n;
}

static inline int ggml_cuda_sm86_mmvf_rpw_override() {
    static const int rpw = []() {
        const char * v = std::getenv("GGML_CUDA_SM86_MMVF_RPW");
        return (v && v[0] != '\0') ? std::atoi(v) : 0;
    }();
    return rpw;
}

// Unfused 2-rows-per-warp 128-bit BF16 MMVF for sm_86+ small batches (n = 2..3):
// Shares y loads across 2 rows with zero shared memory and zero __syncthreads().
template <int ncols_dst, int rpw>
static __global__ void __launch_bounds__(128, 4)
mul_mat_vec_bf16_sm86_i4_rpw(
        const uint16_t * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols, const int nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio, const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const uint3 sample_ratio, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst) {
    static_assert(rpw == 2 || rpw == 4, "rpw must be 2 or 4");

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * rpw;
    if (row0 >= nrows) {
        return;
    }

    const int channel_dst = blockIdx.y;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_dst  = blockIdx.z;
    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);

    const uint16_t * x_base = x + int64_t(sample_x) * stride_sample_x + int64_t(channel_x) * stride_channel_x + int64_t(row0) * stride_row;
    const uint4    * __restrict__ x8_0 = reinterpret_cast<const uint4 *>(x_base);
    const int64_t    stride_row_u4 = stride_row >> 3;
    const float4   * __restrict__ y4 = reinterpret_cast<const float4 *>(
        y + int64_t(sample_dst) * stride_sample_y + int64_t(channel_dst) * stride_channel_y);
    float * __restrict__ dst_row =
        dst + int64_t(sample_dst) * stride_sample_dst + int64_t(channel_dst) * stride_channel_dst + row0;

    const int     ncols8        = ncols >> 3;
    const int64_t stride_col_y4 = stride_col_y >> 2;

    float sumf[rpw][ncols_dst];
#pragma unroll
    for (int i = 0; i < rpw; ++i) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf[i][j] = 0.0f;
        }
    }

    if (row0 + rpw <= nrows) {
        for (int c = lane; c < ncols8; c += 32) {
            uint4 u[rpw];
#pragma unroll
            for (int i = 0; i < rpw; ++i) {
                u[i] = __ldg(x8_0 + int64_t(i) * stride_row_u4 + c);
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float4 * yj  = y4 + int64_t(j) * stride_col_y4 + (c << 1);
                const float4   vya = __ldg(yj);
                const float4   vyb = __ldg(yj + 1);
#pragma unroll
                for (int i = 0; i < rpw; ++i) {
                    sumf[i][j] = fmaf(__uint_as_float(u[i].x << 16),         vya.x, sumf[i][j]);
                    sumf[i][j] = fmaf(__uint_as_float(u[i].x & 0xFFFF0000u), vya.y, sumf[i][j]);
                    sumf[i][j] = fmaf(__uint_as_float(u[i].y << 16),         vya.z, sumf[i][j]);
                    sumf[i][j] = fmaf(__uint_as_float(u[i].y & 0xFFFF0000u), vya.w, sumf[i][j]);
                    sumf[i][j] = fmaf(__uint_as_float(u[i].z << 16),         vyb.x, sumf[i][j]);
                    sumf[i][j] = fmaf(__uint_as_float(u[i].z & 0xFFFF0000u), vyb.y, sumf[i][j]);
                    sumf[i][j] = fmaf(__uint_as_float(u[i].w << 16),         vyb.z, sumf[i][j]);
                    sumf[i][j] = fmaf(__uint_as_float(u[i].w & 0xFFFF0000u), vyb.w, sumf[i][j]);
                }
            }
        }
    } else {
        for (int c = lane; c < ncols8; c += 32) {
            uint4 u[rpw];
#pragma unroll
            for (int i = 0; i < rpw; ++i) {
                u[i] = (row0 + i < nrows) ? __ldg(x8_0 + int64_t(i) * stride_row_u4 + c) : make_uint4(0, 0, 0, 0);
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float4 * yj  = y4 + int64_t(j) * stride_col_y4 + (c << 1);
                const float4   vya = __ldg(yj);
                const float4   vyb = __ldg(yj + 1);
#pragma unroll
                for (int i = 0; i < rpw; ++i) {
                    if (row0 + i < nrows) {
                        sumf[i][j] = fmaf(__uint_as_float(u[i].x << 16),         vya.x, sumf[i][j]);
                        sumf[i][j] = fmaf(__uint_as_float(u[i].x & 0xFFFF0000u), vya.y, sumf[i][j]);
                        sumf[i][j] = fmaf(__uint_as_float(u[i].y << 16),         vya.z, sumf[i][j]);
                        sumf[i][j] = fmaf(__uint_as_float(u[i].y & 0xFFFF0000u), vya.w, sumf[i][j]);
                        sumf[i][j] = fmaf(__uint_as_float(u[i].z << 16),         vyb.x, sumf[i][j]);
                        sumf[i][j] = fmaf(__uint_as_float(u[i].z & 0xFFFF0000u), vyb.y, sumf[i][j]);
                        sumf[i][j] = fmaf(__uint_as_float(u[i].w << 16),         vyb.z, sumf[i][j]);
                        sumf[i][j] = fmaf(__uint_as_float(u[i].w & 0xFFFF0000u), vyb.w, sumf[i][j]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < rpw; ++i) {
        if (row0 + i < nrows) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float v = warp_reduce_sum<32, true>(sumf[i][j]);
                if (lane == 0) {
                    dst_row[int64_t(j) * stride_col_dst + i] = v;
                }
            }
        }
    }
}

template <int ncols_dst, int wpr, bool has_fusion>
static __global__ void __launch_bounds__(128, 4)
mul_mat_vec_bf16_sm86_i4(
        const uint16_t * __restrict__ x, const float * __restrict__ y,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const int ncols, const int nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio, const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const uint3 sample_ratio, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst) {
    static_assert(wpr == 1 || wpr == 4, "wpr must be 1 or 4");
    static_assert(!has_fusion || ncols_dst == 1, "fusion only supported for ncols_dst == 1");

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = (wpr == 1) ? (blockIdx.x * 4 + warp_id) : blockIdx.x;
    if (row >= nrows) {
        return;
    }

    const int channel_dst = blockIdx.y;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_dst  = blockIdx.z;
    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);

    const int64_t x_off = int64_t(sample_x) * stride_sample_x + int64_t(channel_x) * stride_channel_x + int64_t(row) * stride_row;
    const uint4  * __restrict__ x8 = reinterpret_cast<const uint4 *>(x + x_off);
    const float4 * __restrict__ y4 = reinterpret_cast<const float4 *>(
        y + int64_t(sample_dst) * stride_sample_y + int64_t(channel_dst) * stride_channel_y);
    float * __restrict__ dst_row =
        dst + int64_t(sample_dst) * stride_sample_dst + int64_t(channel_dst) * stride_channel_dst + row;

    [[maybe_unused]] const bool use_gate = has_fusion && (fusion.gate != nullptr);
    [[maybe_unused]] const uint4 * __restrict__ g8 = use_gate
        ? reinterpret_cast<const uint4 *>(static_cast<const uint16_t *>(fusion.gate) + x_off)
        : nullptr;

    const int     ncols8        = ncols >> 3;
    const int64_t stride_col_y4 = stride_col_y >> 2;
    const int     tid_in_row    = (wpr == 1) ? lane : threadIdx.x;
    constexpr int row_threads   = 32 * wpr;

    float sumf[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = 0.0f;
    }
    [[maybe_unused]] float sumf_gate = 0.0f;

    for (int c = tid_in_row; c < ncols8; c += row_threads) {
        const uint4 u  = __ldg(x8 + c);
        const float x0 = __uint_as_float(u.x << 16);
        const float x1 = __uint_as_float(u.x & 0xFFFF0000u);
        const float x2 = __uint_as_float(u.y << 16);
        const float x3 = __uint_as_float(u.y & 0xFFFF0000u);
        const float x4 = __uint_as_float(u.z << 16);
        const float x5 = __uint_as_float(u.z & 0xFFFF0000u);
        const float x6 = __uint_as_float(u.w << 16);
        const float x7 = __uint_as_float(u.w & 0xFFFF0000u);

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
        if constexpr (has_fusion) {
            if (use_gate) {
                const uint4 ug = __ldg(g8 + c);
                g0 = __uint_as_float(ug.x << 16);
                g1 = __uint_as_float(ug.x & 0xFFFF0000u);
                g2 = __uint_as_float(ug.y << 16);
                g3 = __uint_as_float(ug.y & 0xFFFF0000u);
                g4 = __uint_as_float(ug.z << 16);
                g5 = __uint_as_float(ug.z & 0xFFFF0000u);
                g6 = __uint_as_float(ug.w << 16);
                g7 = __uint_as_float(ug.w & 0xFFFF0000u);
            }
        }

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 * yj  = y4 + int64_t(j) * stride_col_y4 + (c << 1);
            const float4   vya = __ldg(yj);
            const float4   vyb = __ldg(yj + 1);
            sumf[j] = fmaf(x0, vya.x, sumf[j]);
            sumf[j] = fmaf(x1, vya.y, sumf[j]);
            sumf[j] = fmaf(x2, vya.z, sumf[j]);
            sumf[j] = fmaf(x3, vya.w, sumf[j]);
            sumf[j] = fmaf(x4, vyb.x, sumf[j]);
            sumf[j] = fmaf(x5, vyb.y, sumf[j]);
            sumf[j] = fmaf(x6, vyb.z, sumf[j]);
            sumf[j] = fmaf(x7, vyb.w, sumf[j]);

            if constexpr (has_fusion) {
                if (use_gate) {
                    sumf_gate = fmaf(g0, vya.x, sumf_gate);
                    sumf_gate = fmaf(g1, vya.y, sumf_gate);
                    sumf_gate = fmaf(g2, vya.z, sumf_gate);
                    sumf_gate = fmaf(g3, vya.w, sumf_gate);
                    sumf_gate = fmaf(g4, vyb.x, sumf_gate);
                    sumf_gate = fmaf(g5, vyb.y, sumf_gate);
                    sumf_gate = fmaf(g6, vyb.z, sumf_gate);
                    sumf_gate = fmaf(g7, vyb.w, sumf_gate);
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<32, true>(sumf[j]);
    }
    if constexpr (has_fusion) {
        if (use_gate) {
            sumf_gate = warp_reduce_sum<32, true>(sumf_gate);
        }
    }

    if constexpr (wpr == 4) {
        __shared__ float sh_sum[ncols_dst][4];
        __shared__ float sh_gate[4];
        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                sh_sum[j][warp_id] = sumf[j];
            }
            if constexpr (has_fusion) {
                if (use_gate) {
                    sh_gate[warp_id] = sumf_gate;
                }
            }
        }
        __syncthreads();
        if (threadIdx.x != 0) {
            return;
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf[j] = sh_sum[j][0] + sh_sum[j][1] + sh_sum[j][2] + sh_sum[j][3];
        }
        if constexpr (has_fusion) {
            if (use_gate) {
                sumf_gate = sh_gate[0] + sh_gate[1] + sh_gate[2] + sh_gate[3];
            }
        }
    } else {
        if (lane != 0) {
            return;
        }
    }

    if constexpr (has_fusion) {
        float value = sumf[0];
        const int64_t bias_off = int64_t(sample_dst) * stride_sample_dst + int64_t(channel_dst) * stride_channel_dst + row;
        if (fusion.x_bias != nullptr) {
            value += static_cast<const float *>(fusion.x_bias)[bias_off];
        }
        if (use_gate) {
            float gate_value = sumf_gate;
            if (fusion.gate_bias != nullptr) {
                gate_value += static_cast<const float *>(fusion.gate_bias)[bias_off];
            }
            switch (fusion.glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    value *= ggml_cuda_op_silu_single(gate_value);
                    break;
                case GGML_GLU_OP_GEGLU:
                    value *= ggml_cuda_op_gelu_single(gate_value);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    value = ggml_cuda_op_swiglu_oai_single(gate_value, value);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    value = ggml_cuda_op_swiglu_clamp_single(gate_value, value, fusion.glu_limit);
                    break;
                default:
                    break;
            }
        }
        dst_row[0] = value;
    } else {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            dst_row[int64_t(j) * stride_col_dst] = sumf[j];
        }
    }
}

template <int ncols_dst, int wpr, bool has_fusion>
static __global__ void __launch_bounds__(128, 4)
mul_mat_vec_f32_sm86_i4(
        const float * __restrict__ x, const float * __restrict__ y,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const int ncols, const int nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio, const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const uint3 sample_ratio, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst) {
    static_assert(wpr == 1 || wpr == 4, "wpr must be 1 or 4");
    static_assert(!has_fusion || ncols_dst == 1, "fusion only supported for ncols_dst == 1");

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = (wpr == 1) ? (blockIdx.x * 4 + warp_id) : blockIdx.x;
    if (row >= nrows) {
        return;
    }

    const int channel_dst = blockIdx.y;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_dst  = blockIdx.z;
    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);

    const int64_t x_off = int64_t(sample_x) * stride_sample_x + int64_t(channel_x) * stride_channel_x + int64_t(row) * stride_row;
    const float4 * __restrict__ x4 = reinterpret_cast<const float4 *>(x + x_off);
    const float4 * __restrict__ y4 = reinterpret_cast<const float4 *>(
        y + int64_t(sample_dst) * stride_sample_y + int64_t(channel_dst) * stride_channel_y);
    float * __restrict__ dst_row =
        dst + int64_t(sample_dst) * stride_sample_dst + int64_t(channel_dst) * stride_channel_dst + row;

    [[maybe_unused]] const bool use_gate = has_fusion && (fusion.gate != nullptr);
    [[maybe_unused]] const float4 * __restrict__ g4 = use_gate
        ? reinterpret_cast<const float4 *>(static_cast<const float *>(fusion.gate) + x_off)
        : nullptr;

    const int     ncols4        = ncols >> 2;
    const int64_t stride_col_y4 = stride_col_y >> 2;
    const int     tid_in_row    = (wpr == 1) ? lane : threadIdx.x;
    constexpr int row_threads   = 32 * wpr;

    float sumf[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = 0.0f;
    }
    [[maybe_unused]] float sumf_gate = 0.0f;

    for (int c = tid_in_row; c < ncols4; c += row_threads) {
        const float4 vx = __ldg(x4 + c);
        float4 vg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (has_fusion) {
            if (use_gate) {
                vg = __ldg(g4 + c);
            }
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 vy = __ldg(y4 + int64_t(j) * stride_col_y4 + c);
            sumf[j] = fmaf(vx.x, vy.x, sumf[j]);
            sumf[j] = fmaf(vx.y, vy.y, sumf[j]);
            sumf[j] = fmaf(vx.z, vy.z, sumf[j]);
            sumf[j] = fmaf(vx.w, vy.w, sumf[j]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    sumf_gate = fmaf(vg.x, vy.x, sumf_gate);
                    sumf_gate = fmaf(vg.y, vy.y, sumf_gate);
                    sumf_gate = fmaf(vg.z, vy.z, sumf_gate);
                    sumf_gate = fmaf(vg.w, vy.w, sumf_gate);
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<32, true>(sumf[j]);
    }
    if constexpr (has_fusion) {
        if (use_gate) {
            sumf_gate = warp_reduce_sum<32, true>(sumf_gate);
        }
    }

    if constexpr (wpr == 4) {
        __shared__ float sh_sum[ncols_dst][4];
        __shared__ float sh_gate[4];
        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                sh_sum[j][warp_id] = sumf[j];
            }
            if constexpr (has_fusion) {
                if (use_gate) {
                    sh_gate[warp_id] = sumf_gate;
                }
            }
        }
        __syncthreads();
        if (threadIdx.x != 0) {
            return;
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf[j] = sh_sum[j][0] + sh_sum[j][1] + sh_sum[j][2] + sh_sum[j][3];
        }
        if constexpr (has_fusion) {
            if (use_gate) {
                sumf_gate = sh_gate[0] + sh_gate[1] + sh_gate[2] + sh_gate[3];
            }
        }
    } else {
        if (lane != 0) {
            return;
        }
    }

    if constexpr (has_fusion) {
        float value = sumf[0];
        const int64_t bias_off = int64_t(sample_dst) * stride_sample_dst + int64_t(channel_dst) * stride_channel_dst + row;
        if (fusion.x_bias != nullptr) {
            value += static_cast<const float *>(fusion.x_bias)[bias_off];
        }
        if (use_gate) {
            float gate_value = sumf_gate;
            if (fusion.gate_bias != nullptr) {
                gate_value += static_cast<const float *>(fusion.gate_bias)[bias_off];
            }
            switch (fusion.glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    value *= ggml_cuda_op_silu_single(gate_value);
                    break;
                case GGML_GLU_OP_GEGLU:
                    value *= ggml_cuda_op_gelu_single(gate_value);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    value = ggml_cuda_op_swiglu_oai_single(gate_value, value);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    value = ggml_cuda_op_swiglu_clamp_single(gate_value, value, fusion.glu_limit);
                    break;
                default:
                    break;
            }
        }
        dst_row[0] = value;
    } else {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            dst_row[int64_t(j) * stride_col_dst] = sumf[j];
        }
    }
}

template <typename T, int wpr>
static bool launch_mul_mat_vec_f_sm86_i4_wpr(
        const T * x, const float * y, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio_fd, const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const uint3 sample_ratio_fd, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const bool has_fusion, const dim3 block_nums, const dim3 block_dims, cudaStream_t stream) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        const uint16_t * x_u16 = reinterpret_cast<const uint16_t *>(x);
        if (has_fusion) {
            if (ncols_dst != 1) {
                return false;
            }
            mul_mat_vec_bf16_sm86_i4<1, wpr, true><<<block_nums, block_dims, 0, stream>>>(
                x_u16, y, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
            return true;
        }
        switch (ncols_dst) {
            case 1: mul_mat_vec_bf16_sm86_i4<1, wpr, false><<<block_nums, block_dims, 0, stream>>>(x_u16, y, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 2: mul_mat_vec_bf16_sm86_i4<2, wpr, false><<<block_nums, block_dims, 0, stream>>>(x_u16, y, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 3: mul_mat_vec_bf16_sm86_i4<3, wpr, false><<<block_nums, block_dims, 0, stream>>>(x_u16, y, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 4: mul_mat_vec_bf16_sm86_i4<4, wpr, false><<<block_nums, block_dims, 0, stream>>>(x_u16, y, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 5: mul_mat_vec_bf16_sm86_i4<5, wpr, false><<<block_nums, block_dims, 0, stream>>>(x_u16, y, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 6: mul_mat_vec_bf16_sm86_i4<6, wpr, false><<<block_nums, block_dims, 0, stream>>>(x_u16, y, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 7: mul_mat_vec_bf16_sm86_i4<7, wpr, false><<<block_nums, block_dims, 0, stream>>>(x_u16, y, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 8: mul_mat_vec_bf16_sm86_i4<8, wpr, false><<<block_nums, block_dims, 0, stream>>>(x_u16, y, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            default: return false;
        }
    } else if constexpr (std::is_same_v<T, float>) {
        if (has_fusion) {
            if (ncols_dst != 1) {
                return false;
            }
            mul_mat_vec_f32_sm86_i4<1, wpr, true><<<block_nums, block_dims, 0, stream>>>(
                x, y, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
            return true;
        }
        switch (ncols_dst) {
            case 1: mul_mat_vec_f32_sm86_i4<1, wpr, false><<<block_nums, block_dims, 0, stream>>>(x, y, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 2: mul_mat_vec_f32_sm86_i4<2, wpr, false><<<block_nums, block_dims, 0, stream>>>(x, y, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 3: mul_mat_vec_f32_sm86_i4<3, wpr, false><<<block_nums, block_dims, 0, stream>>>(x, y, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 4: mul_mat_vec_f32_sm86_i4<4, wpr, false><<<block_nums, block_dims, 0, stream>>>(x, y, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 5: mul_mat_vec_f32_sm86_i4<5, wpr, false><<<block_nums, block_dims, 0, stream>>>(x, y, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 6: mul_mat_vec_f32_sm86_i4<6, wpr, false><<<block_nums, block_dims, 0, stream>>>(x, y, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 7: mul_mat_vec_f32_sm86_i4<7, wpr, false><<<block_nums, block_dims, 0, stream>>>(x, y, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            case 8: mul_mat_vec_f32_sm86_i4<8, wpr, false><<<block_nums, block_dims, 0, stream>>>(x, y, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
            default: return false;
        }
    }
    return false;
}

template <typename T>
static bool launch_mul_mat_vec_f_sm86_i4(
        const T * x, const float * y, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const int64_t nsamples_x, const int64_t nsamples_dst,
        const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int nsm, cudaStream_t stream) {
    if (nrows <= 0 || ncols < 128 || ncols_dst < 1 || ncols_dst > 8 ||
        nchannels_x <= 0 || nsamples_x <= 0 ||
        nchannels_dst % nchannels_x != 0 || nsamples_dst % nsamples_x != 0 ||
        nchannels_dst > 65535 || nsamples_dst > 65535) {
        return false;
    }
    if (fusion.x_scale != nullptr || fusion.gate_scale != nullptr) {
        return false;
    }
    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    if (has_fusion && ncols_dst != 1) {
        return false;
    }
    if ((ncols_dst > 1 && stride_col_y % 4 != 0) || ((uintptr_t) y & 15) != 0 ||
        (nchannels_dst > 1 && stride_channel_y % 4 != 0) ||
        (nsamples_dst > 1 && stride_sample_y % 4 != 0)) {
        return false;
    }

    constexpr int align_elems = std::is_same_v<T, nv_bfloat16> ? 8 : 4;
    if (ncols % align_elems != 0 || stride_row % align_elems != 0 ||
        ((uintptr_t) x & 15) != 0 ||
        (fusion.gate != nullptr && ((uintptr_t) fusion.gate & 15) != 0) ||
        (nchannels_x > 1 && stride_channel_x % align_elems != 0) ||
        (nsamples_x > 1 && stride_sample_x % align_elems != 0)) {
        return false;
    }

    const uint3 channel_ratio_fd = init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst / nsamples_x);
    const dim3  block_dims(128, 1, 1);

    const int64_t total_rows = nrows * nchannels_dst * nsamples_dst;
    const bool    use_wpr4   = (total_rows < int64_t(nsm) * 16) && (ncols >= 1024);
    if (use_wpr4) {
        const dim3 block_nums(nrows, nchannels_dst, nsamples_dst);
        return launch_mul_mat_vec_f_sm86_i4_wpr<T, 4>(
            x, y, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
            has_fusion, block_nums, block_dims, stream);
    }

    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        if (!has_fusion) {
            const uint16_t * x_u16 = reinterpret_cast<const uint16_t *>(x);
            const int rpw_ovr = ggml_cuda_sm86_mmvf_rpw_override();
            const bool use_rpw2 =
                (rpw_ovr == 2 && ncols_dst <= 4) ||
                (rpw_ovr == 0 && ncols_dst >= 2 && ncols_dst <= 3 && total_rows >= int64_t(nsm) * 16);
            if (use_rpw2) {
                const dim3 block_nums((nrows + 7) / 8, nchannels_dst, nsamples_dst);
                switch (ncols_dst) {
                    case 1: mul_mat_vec_bf16_sm86_i4_rpw<1, 2><<<block_nums, block_dims, 0, stream>>>(x_u16, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
                    case 2: mul_mat_vec_bf16_sm86_i4_rpw<2, 2><<<block_nums, block_dims, 0, stream>>>(x_u16, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
                    case 3: mul_mat_vec_bf16_sm86_i4_rpw<3, 2><<<block_nums, block_dims, 0, stream>>>(x_u16, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
                    case 4: mul_mat_vec_bf16_sm86_i4_rpw<4, 2><<<block_nums, block_dims, 0, stream>>>(x_u16, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst); return true;
                    default: break;
                }
            }
        }
    }

    const dim3 block_nums((nrows + 3) / 4, nchannels_dst, nsamples_dst);
    return launch_mul_mat_vec_f_sm86_i4_wpr<T, 1>(
        x, y, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
        channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
        has_fusion, block_nums, block_dims, stream);
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

template<typename T, typename T_y>
static void mul_mat_vec_f_cuda(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, enum ggml_prec prec, cudaStream_t stream) {

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr ((std::is_same_v<T, float> || std::is_same_v<T, nv_bfloat16>) && std::is_same_v<T_y, float>) {
        const int device = ggml_cuda_get_device();
        const int cc = ggml_cuda_info().devices[device].cc;
        const int warp_size = ggml_cuda_info().devices[device].warp_size;
        const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                                fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= 500 && cc < GGML_CUDA_CC_PASCAL && warp_size == 32 &&
            ids == nullptr && !has_fusion && ncols_dst >= 1 && ncols_dst <= 8 && nrows >= 32 &&
            ggml_cuda_sm52_wpr_f_enabled()) {
            if (launch_mul_mat_vec_f_sm52_wpr<T>(
                    x, y, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
                    nchannels_x, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                    nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, stream)) {
                return;
            }
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE && warp_size == 32 &&
            ids == nullptr && ncols_dst >= 1 && ncols_dst <= 8 &&
            ggml_cuda_sm86_mmvf_f_enabled()) {
            const int dtype_max_n = std::is_same_v<T, nv_bfloat16>
                ? ggml_cuda_sm86_mmvf_bf16_max_n()
                : ggml_cuda_sm86_mmvf_f32_max_n();
            if (dtype_max_n > 0) {
                const int nsm = ggml_cuda_info().devices[device].nsm;
                if (launch_mul_mat_vec_f_sm86_i4<T>(
                        x, y, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
                        nchannels_x, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                        nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, nsm, stream)) {
                    return;
                }
            }
        }
    }
#endif

    if constexpr(std::is_same_v<T, half>) {
        if (prec == GGML_PREC_UNDEFINED) {
            mul_mat_vec_f_cuda_switch_ncols_dst<T, half>
                (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            return;
        }
    }
    mul_mat_vec_f_cuda_switch_ncols_dst<T, float>
        (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
        nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
        stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
}

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion) {
    // a BF16 src1 only for BF16 and FP8 weights
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 ||
                       (src1->type == GGML_TYPE_BF16 && (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F8_E4M3)));
    GGML_ASSERT(!ids ||  ids->type == GGML_TYPE_I32);
    GGML_ASSERT(         dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(!ids || ne12 <= MMVF_MAX_BATCH_SIZE);
    GGML_ASSERT(ne13 == ne3);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(src0->type != GGML_TYPE_F8_E4M3 || (uintptr_t) src0->data % alignof(uint16_t) == 0);

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    // the fused GLU path gets the GLU node as dst, which carries no matmul precision, so it accumulates in F32
    const enum ggml_prec prec = fast_fp16_available(cc) && !(fusion && fusion->gate) ? ggml_prec_get_acc(dst) : GGML_PREC_F32;

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        GGML_ASSERT( !ids || dst->ne[2] == 1);
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_F8_E4M3);
        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            GGML_ASSERT(src0->type != GGML_TYPE_F8_E4M3 || (uintptr_t) fusion->gate->data % alignof(uint16_t) == 0);
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0->data;
            if (src1->type == GGML_TYPE_BF16) {
                mul_mat_vec_f_cuda(src0_d, (const nv_bfloat16 *) src1->data, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01,
                    stride_col_y, stride_col_dst, ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                    ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
                break;
            }
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_F8_E4M3: {
            const ggml_fp8_e4m3_t * src0_d = (const ggml_fp8_e4m3_t *) src0->data;
            if (src1->type == GGML_TYPE_BF16) {
                mul_mat_vec_f_cuda(src0_d, (const nv_bfloat16 *) src1->data, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01,
                    stride_col_y, stride_col_dst, ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                    ne03, ne3, s03, s13, s3, ids_stride, prec, ctx.stream());
                break;
            }
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03, s13, s3, ids_stride, prec, ctx.stream());
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }
}

void ggml_cuda_op_mul_mat_vec_f(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne0  =  dst->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_prec_get_acc(dst) : GGML_PREC_F32;

    // ggml_cuda_op provides single, contiguous matrices
    const int64_t stride_row         = ne00;
    const int64_t stride_col_y       = ne10;
    const int64_t stride_col_dst     = id == ctx.device ? ne0 : row_diff; // main device has larger memory buffer
    const int64_t nchannels_x        = 1;
    const int64_t nchannels_y        = 1;
    const int64_t nchannels_dst      = 1;
    const int64_t stride_channel_x   = 0;
    const int64_t stride_channel_y   = 0;
    const int64_t stride_channel_dst = 0;
    const int64_t nsamples_x         = 1;
    const int64_t nsamples_dst       = 1;
    const int64_t stride_sample_x    = 0;
    const int64_t stride_sample_y    = 0;
    const int64_t stride_sample_dst  = 0;

    ggml_cuda_mm_fusion_args_device empty{};
    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }

    GGML_UNUSED_VARS(ctx, src1, dst, src1_ddq_i, src1_ncols, src1_padded_row_size);
}

bool ggml_cuda_should_use_mmvf(const ggml_tensor * src0, ggml_type type_src1, int cc, int warp_size, int64_t ne11, bool mul_mat_id) {
    const ggml_type type_src0 = src0->type;
    const int64_t * src0_ne = src0->ne;
    const size_t * src0_nb = src0->nb;

    if (src0_ne[0] % 2 != 0) {
        return false;
    }

    const size_t ts = ggml_type_size(type_src0);
    if (src0_nb[0] != ts) {
        return false;
    }

    if (!ggml_cuda_is_aligned(src0, 2*ts)) {
        return false;
    }

    // MMVF reads a BF16 src1 only for BF16 and FP8 weights
    if (type_src1 == GGML_TYPE_BF16 && type_src0 != GGML_TYPE_BF16 && type_src0 != GGML_TYPE_F8_E4M3) {
        return false;
    }

    if (mul_mat_id) {
        // FP8 experts on all GPUs, F32/F16/BF16 experts on AMD, and BF16 experts with a BF16 src1, which MMF can not read
        // (with an F32 src1 NVIDIA takes MMF where it supports the experts, otherwise the sorted fallback)
        switch (type_src0) {
            case GGML_TYPE_F32:
            case GGML_TYPE_F16:
            case GGML_TYPE_BF16:
                return ne11 <= MMVF_MAX_BATCH_SIZE && (GGML_CUDA_CC_IS_AMD(cc) || type_src1 == GGML_TYPE_BF16);
            case GGML_TYPE_F8_E4M3:
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            default:
                return false;
        }
    }

    switch (type_src0) {
        case GGML_TYPE_F32:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                if (cc >= GGML_CUDA_CC_AMPERE && warp_size == 32 && ggml_cuda_sm86_mmvf_f_enabled() &&
                    ggml_cuda_sm86_mmvf_f32_max_n() > 0 &&
                    src0_ne[2]*src0_ne[3] == 1 && src0_ne[0] >= 128 && src0_ne[0] % 4 == 0) {
                    return ne11 <= ggml_cuda_sm86_mmvf_f32_max_n();
                }
#endif
                if (ampere_mma_available(cc)) {
                    return ne11 <= 3;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    return ne11 <= 4;
                }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                if (cc >= 500 && cc < GGML_CUDA_CC_PASCAL && ggml_cuda_sm52_wpr_f_enabled()) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
#endif
                return ne11 <= 3;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (fp32_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_F16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
                // MMF needs full row tiles, for other row counts MMVF still beats cuBLAS at small batch size
                if (src0_small && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (fp16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (GGML_CUDA_CC_IS_RDNA(cc) && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (fp16_mma_hardware_available(cc)) {
                    if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
                        return ne11 <= 3;
                    }
                    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
                        return ne11 <= 5;
                    }
                    return ne11 <= 2;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_BF16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
                // MMF needs full row tiles, for other row counts MMVF still beats cuBLAS at small batch size
                if (src0_small && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                // MMF tiles 32 rows per block, so a matrix of few rows leaves most SMs idle while MMVF runs a block
                // per row: with a long enough K, MMVF wins for the small batches of speculative decoding as long as
                // its work (rows x batch) stays small relative to the SM count, with a budget that grows with K
                if (src0_small && src0_ne[0] >= 1024) {
                    const bool    blackwell = cc >= GGML_CUDA_CC_BLACKWELL;
                    const int     nsm       = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
                    const int64_t max_ncols = blackwell ? MMVF_MAX_BATCH_SIZE : 5;
                    const int64_t max_k     = blackwell ? 6144 : 4096;
                    if (ne11 <= max_ncols && src0_ne[1]*ne11*256 <= nsm*std::min(src0_ne[0], max_k)) {
                        return true;
                    }
                }
                if (ampere_mma_available(cc)) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                    if (cc >= GGML_CUDA_CC_AMPERE && warp_size == 32 && ggml_cuda_sm86_mmvf_f_enabled() &&
                        ggml_cuda_sm86_mmvf_bf16_max_n() > 0 &&
                        src0_small && type_src1 == GGML_TYPE_F32 &&
                        src0_ne[0] >= 128 && src0_ne[0] % 8 == 0 && ne11 <= ggml_cuda_sm86_mmvf_bf16_max_n()) {
                        return true;
                    }
#endif
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (GGML_CUDA_CC_IS_RDNA(cc) && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_F8_E4M3:
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        default:
            return false;
    }
}
