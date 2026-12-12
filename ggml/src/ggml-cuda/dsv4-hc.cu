#include "common.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "q8-1-cache.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

template <bool gated, typename T>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        block_q8_1 * q8_1_dst) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        sum += xv * wv;
    }

    const float val = scale * sum;
    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(val);

    if constexpr (std::is_same_v<T, float>) {
        if (q8_1_dst != nullptr) {
            float amax = fabsf(val);
            amax = warp_reduce_max<QK8_1>(amax);
            const float d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(val / d);
            const int sum_q = warp_reduce_sum<QK8_1, true>((int) q);
            const int64_t ib  = ir / QK8_1;
            const int64_t iqs = ir % QK8_1;
            q8_1_dst[ib].qs[iqs] = q;
            if (iqs == 0) {
                q8_1_dst[ib].ds = make_half2(d, d * sum_q);
            }
        }
    } else {
        GGML_UNUSED(q8_1_dst);
    }
}

// Vectorized float4 dsv4_hc_pre for contiguous 16B-aligned F32 (0-bit-diff with scalar dsv4_hc_pre).
template <bool gated>
static __global__ void dsv4_hc_pre_f32_vec4(
        const float * __restrict__ x,
        const float * __restrict__ weights,
        float * __restrict__       dst,
        int64_t                    n_embd4,
        int64_t                    hc,
        int64_t                    n_tokens,
        int64_t                    sx1_4,
        int64_t                    sx2_4,
        int64_t                    sw0,
        int64_t                    sw1,
        int64_t                    sw2_4,
        int64_t                    sd1_4,
        float                      scale,
        block_q8_1 * __restrict__  q8_1_dst) {
    ggml_cuda_pdl_lc();
    const int64_t ir4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr4 = n_embd4 * n_tokens;
    if (ir4 >= nr4) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i4 = ir4 % n_embd4;
    const int64_t it = ir4 / n_embd4;

    const float4 * x4 = (const float4 *) x;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (gated) {
        const float4 * w4 = (const float4 *) weights;
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float4 xv = x4[i4 + ih * sx1_4 + it * sx2_4];
            const float4 wv = w4[i4 + ih * sw1 + it * sw2_4];
            const float s0 = 1.0f / (1.0f + expf(-wv.x));
            const float s1 = 1.0f / (1.0f + expf(-wv.y));
            const float s2 = 1.0f / (1.0f + expf(-wv.z));
            const float s3 = 1.0f / (1.0f + expf(-wv.w));
            sum.x += xv.x * s0;
            sum.y += xv.y * s1;
            sum.z += xv.z * s2;
            sum.w += xv.w * s3;
        }
    } else {
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float4 xv = x4[i4 + ih * sx1_4 + it * sx2_4];
            const float  wv = weights[ih * sw0 + it * sw1];
            sum.x += xv.x * wv;
            sum.y += xv.y * wv;
            sum.z += xv.z * wv;
            sum.w += xv.w * wv;
        }
    }

    const float4 r = make_float4(scale * sum.x, scale * sum.y, scale * sum.z, scale * sum.w);
    ((float4 *) dst)[i4 + it * sd1_4] = r;

    if (q8_1_dst != nullptr) {
        float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        amax = warp_reduce_max<8>(amax);
        const float d = amax / 127.0f;
        const int8_t q0 = amax == 0.0f ? 0 : (int8_t) roundf(r.x / d);
        const int8_t q1 = amax == 0.0f ? 0 : (int8_t) roundf(r.y / d);
        const int8_t q2 = amax == 0.0f ? 0 : (int8_t) roundf(r.z / d);
        const int8_t q3 = amax == 0.0f ? 0 : (int8_t) roundf(r.w / d);
        const int sum_q = warp_reduce_sum_impl<int, 8>(int(q0) + int(q1) + int(q2) + int(q3));
        block_q8_1 & blk = q8_1_dst[ir4 >> 3];
        ((char4 *) blk.qs)[ir4 & 7] = make_char4(q0, q1, q2, q3);
        if ((ir4 & 7) == 0) {
            blk.ds = make_half2(d, d * sum_q);
        }
    }
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]) * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
        }
    } else {
        sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_q8_1_cache * q8_cache = nullptr;
    block_q8_1 * q8_1_dst = nullptr;
    if constexpr (std::is_same_v<T, float>) {
        if (ctx.curr_stream_no == 0 &&
            ggml_cuda_q8_1_cache::enabled() &&
            ggml_cuda_q8_1_cache::rms_fuse_enabled() &&
            dst->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(dst) &&
            n_embd > 0 && (n_embd % MATRIX_ROW_PADDING) == 0 &&
            dst->ne[0] == n_embd && dst->ne[1] == n_tokens && dst->ne[2] == 1 && dst->ne[3] == 1 &&
            (nbd0 / sizeof(float)) == 1 && (nbd1 / sizeof(float)) == (size_t) n_embd) {
            const size_t q8_bytes = (size_t)(n_tokens * n_embd) * sizeof(block_q8_1) / QK8_1;
            if (q8_bytes <= 256 * 1024) {
                q8_cache = ggml_cuda_get_q8_1_cache(&ctx);
                if (q8_cache != nullptr) {
                    q8_1_dst = (block_q8_1 *) q8_cache->ensure(ctx.device, q8_bytes, ctx.stream());
                }
            }
        }
    }

    bool launched_vec4 = false;
    if constexpr (std::is_same_v<T, float>) {
        const bool vec4_ok =
            (n_embd & 3) == 0 &&
            nbx0 == sizeof(float) && nbd0 == sizeof(float) &&
            ((uintptr_t) x->data & 15u) == 0u && ((uintptr_t) dst->data & 15u) == 0u &&
            (nbx1 & 15u) == 0u && (nbx2 & 15u) == 0u && (nbd1 & 15u) == 0u &&
            (!gated || (nbw0 == sizeof(float) && ((uintptr_t) weights->data & 15u) == 0u &&
                        (nbw1 & 15u) == 0u && (nbw2 & 15u) == 0u)) &&
            (q8_1_dst == nullptr || (n_embd % QK8_1) == 0);
        if (vec4_ok) {
            const int64_t n_embd4 = n_embd >> 2;
            const int64_t nr4 = n_embd4 * n_tokens;
            const dim3 grid4((nr4 + block_size - 1) / block_size, 1, 1);
            const ggml_cuda_kernel_launch_params lp4(grid4, block_dims, 0, ctx.stream());
            auto k4 = gated ? dsv4_hc_pre_f32_vec4<true> : dsv4_hc_pre_f32_vec4<false>;
            ggml_cuda_kernel_launch(k4, lp4,
                    (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                    n_embd4, hc, n_tokens,
                    (int64_t) (nbx1 / sizeof(float4)), (int64_t) (nbx2 / sizeof(float4)),
                    (int64_t) (nbw0 / sizeof(float)),
                    gated ? (int64_t) (nbw1 / sizeof(float4)) : (int64_t) (nbw1 / sizeof(float)),
                    gated ? (int64_t) (nbw2 / sizeof(float4)) : 0,
                    (int64_t) (nbd1 / sizeof(float4)),
                    scale, q8_1_dst);
            launched_vec4 = true;
        }
    }
    if (!launched_vec4) {
        auto kernel = gated ? dsv4_hc_pre<true, T> : dsv4_hc_pre<false, T>;
        ggml_cuda_kernel_launch(kernel, launch_params,
                (const T *) x->data, (const T *) weights->data, (T *) dst->data,
                n_embd, hc, n_tokens,
                nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
                nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
                nbd0 / sizeof(T), nbd1 / sizeof(T),
                scale, q8_1_dst);
    }

    if (q8_cache != nullptr) {
        if (q8_1_dst != nullptr) {
            q8_cache->record(dst,
                dst->nb[1] / sizeof(float),
                dst->nb[2] / sizeof(float),
                dst->nb[3] / sizeof(float),
                n_embd);
            q8_cache->rms_fills++;
        } else {
            q8_cache->invalidate();
        }
    }
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T),
            nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
            nbp0 / sizeof(T), nbp1 / sizeof(T),
            nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
            gate_in, gate_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

// Fused DSV4_HC_POST (has_comb=false, F32, n_embd=2048) -> RMS_NORM -> MUL (+ optional Q8_1 cache emit).
// Uses exact 512-thread float4 reduction order matching rms_norm_f32<float, 512, 1, true, true> (0-bit-diff).
template <bool gated>
static __global__ void dsv4_hc_post_rms_norm_mul_f32_2048(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ mul,
        float * __restrict__       post_dst,
        float * __restrict__       norm_dst,
        int64_t                    hc,
        int64_t                    sx1,
        int64_t                    sr1,
        int64_t                    sr2,
        int64_t                    sp0,
        int64_t                    sp1,
        int64_t                    sd1,
        int64_t                    sd2,
        int64_t                    mul_stride_row,
        int64_t                    mul_nrows,
        float                      gate_scale_in,
        float                      gate_scale_out,
        float                      eps,
        block_q8_1 * __restrict__  q8_1_dst) {
    constexpr int n_embd     = 2048;
    constexpr int block_size = 512;

    const int idst = blockIdx.x;
    const int it   = blockIdx.y;
    const int tid  = threadIdx.x;

    __shared__ float s_sum[32];

    ggml_cuda_pdl_sync();

    float p = post[idst * sp0 + it * sp1];
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    const float4 xv = ((const float4 *)(x + it * sx1))[tid];
    const float4 rv = ((const float4 *)(residual + idst * sr1 + it * sr2))[tid];
    const float4 s  = make_float4(xv.x * p + rv.x, xv.y * p + rv.y, xv.z * p + rv.z, xv.w * p + rv.w);
    ((float4 *)(post_dst + idst * sd1 + it * sd2))[tid] = s;

    float tmp = s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / n_embd + eps);

    const int64_t mul_row = (mul_nrows == 1) ? 0 : idst;
    const float4 m = ((const float4 *)(mul + mul_row * mul_stride_row))[tid];
    const float4 r = make_float4((scale * s.x) * m.x, (scale * s.y) * m.y, (scale * s.z) * m.z, (scale * s.w) * m.w);
    ((float4 *)(norm_dst + (int64_t)(it * hc + idst) * n_embd))[tid] = r;

    if (q8_1_dst != nullptr) {
        block_q8_1 * q8_row = q8_1_dst + (int64_t)(it * hc + idst) * (n_embd / QK8_1);
        float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        amax = warp_reduce_max<8>(amax);
        const float d = amax / 127.0f;
        const int8_t q0 = amax == 0.0f ? 0 : (int8_t) roundf(r.x / d);
        const int8_t q1 = amax == 0.0f ? 0 : (int8_t) roundf(r.y / d);
        const int8_t q2 = amax == 0.0f ? 0 : (int8_t) roundf(r.z / d);
        const int8_t q3 = amax == 0.0f ? 0 : (int8_t) roundf(r.w / d);
        const int sum_q = warp_reduce_sum_impl<int, 8>(int(q0) + int(q1) + int(q2) + int(q3));
        block_q8_1 & blk = q8_row[tid >> 3];
        ((char4 *) blk.qs)[tid & 7] = make_char4(q0, q1, q2, q3);
        if ((tid & 7) == 0) {
            blk.ds = make_half2(d, d * sum_q);
        }
    }
}

static inline bool ggml_cuda_hc_post_rms_fuse_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("GGML_CUDA_HC_POST_RMS_FUSE");
        if (!v || v[0] == '\0') {
            return true;
        }
        return std::atoi(v) != 0;
    }();
    return enabled;
}

bool ggml_cuda_dsv4_hc_post_rms_norm_mul_eligible(const ggml_tensor * post_dst, const ggml_tensor * rms_node,
        const ggml_tensor * mul_node, const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    if (!ggml_cuda_hc_post_rms_fuse_enabled()) {
        return false;
    }
    if (!post_dst || !rms_node || !mul_node) {
        return false;
    }
    if (post_dst->op != GGML_OP_DSV4_HC_POST || rms_node->op != GGML_OP_RMS_NORM || mul_node->op != GGML_OP_MUL) {
        return false;
    }
    if (post_dst->src[3] != nullptr || rms_node->src[0] != post_dst) {
        return false;
    }
    if (mul_node->src[0] == mul_node->src[1] || (mul_node->src[0] != rms_node && mul_node->src[1] != rms_node)) {
        return false;
    }
    const ggml_tensor * x        = post_dst->src[0];
    const ggml_tensor * residual = post_dst->src[1];
    const ggml_tensor * gamma    = (mul_node->src[0] == rms_node) ? mul_node->src[1] : mul_node->src[0];
    const bool          gated    = gate_scale_out != nullptr;
    const ggml_tensor * post     = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : post_dst->src[2];
    if (!x || !residual || !post || !gamma) {
        return false;
    }
    if (post_dst->type != GGML_TYPE_F32 || rms_node->type != GGML_TYPE_F32 || mul_node->type != GGML_TYPE_F32 ||
        x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 || gamma->type != GGML_TYPE_F32) {
        return false;
    }
    constexpr int64_t n_embd = 2048;
    const int64_t hc       = residual->ne[1];
    const int64_t n_tokens = x->ne[1];
    if (x->ne[0] != n_embd || residual->ne[0] != n_embd || post_dst->ne[0] != n_embd ||
        mul_node->ne[0] != n_embd || gamma->ne[0] != n_embd) {
        return false;
    }
    if (hc <= 0 || n_tokens <= 0 || n_tokens > 65535 ||
        post_dst->ne[1] != hc || post_dst->ne[2] != n_tokens || post_dst->ne[3] != 1 ||
        mul_node->ne[1] != hc || mul_node->ne[2] != n_tokens || mul_node->ne[3] != 1 ||
        residual->ne[2] != n_tokens || residual->ne[3] != 1 ||
        post->ne[0] != hc || post->ne[1] != n_tokens || post->ne[2] != 1 || post->ne[3] != 1 ||
        (gamma->ne[1] != hc && gamma->ne[1] != 1) || gamma->ne[2] != 1 || gamma->ne[3] != 1) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || residual->nb[0] != sizeof(float) ||
        post_dst->nb[0] != sizeof(float) || mul_node->nb[0] != sizeof(float) || gamma->nb[0] != sizeof(float)) {
        return false;
    }
    if (!ggml_is_contiguous(mul_node) || !ggml_is_contiguous(gamma)) {
        return false;
    }
    // Stride alignment for float4 (16B) vector access on all rows.
    if ((x->nb[1] & 15u) != 0u || (residual->nb[1] & 15u) != 0u || (residual->nb[2] & 15u) != 0u ||
        (post_dst->nb[1] & 15u) != 0u || (post_dst->nb[2] & 15u) != 0u || (gamma->nb[1] & 15u) != 0u) {
        return false;
    }
    // Check base pointer alignment & non-aliasing only when buffers are already allocated (try_fuse time).
    if (post_dst->data != nullptr && mul_node->data != nullptr) {
        if (((uintptr_t) x->data & 15u) != 0u || ((uintptr_t) residual->data & 15u) != 0u ||
            ((uintptr_t) post_dst->data & 15u) != 0u || ((uintptr_t) mul_node->data & 15u) != 0u ||
            ((uintptr_t) gamma->data & 15u) != 0u) {
            return false;
        }
        if (post_dst->data == mul_node->data || post_dst->data == x->data || x->data == mul_node->data ||
            residual->data == mul_node->data || gamma->data == post_dst->data || gamma->data == mul_node->data) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_op_dsv4_hc_post_rms_norm_mul(ggml_backend_cuda_context & ctx, ggml_tensor * post_dst,
        const ggml_tensor * rms_node, ggml_tensor * mul_node,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = post_dst->src[0];
    const ggml_tensor * residual = post_dst->src[1];
    const ggml_tensor * gamma    = (mul_node->src[0] == rms_node) ? mul_node->src[1] : mul_node->src[0];
    const bool          gated    = gate_scale_out != nullptr;
    const ggml_tensor * post     = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : post_dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in, 0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;
    float eps = 0.0f;
    memcpy(&eps, rms_node->op_params, sizeof(float));

    const int64_t hc       = residual->ne[1];
    const int64_t n_tokens = x->ne[1];
    constexpr int64_t n_embd = 2048;

    ggml_cuda_q8_1_cache * q8_cache = nullptr;
    block_q8_1 * q8_1_dst = nullptr;
    if (ctx.curr_stream_no == 0 &&
        ggml_cuda_q8_1_cache::enabled() &&
        ggml_cuda_q8_1_cache::rms_fuse_enabled()) {
        const size_t q8_bytes = (size_t)(n_tokens * hc * n_embd) * sizeof(block_q8_1) / QK8_1;
        if (q8_bytes <= 256 * 1024) {
            q8_cache = ggml_cuda_get_q8_1_cache(&ctx);
            if (q8_cache != nullptr) {
                q8_1_dst = (block_q8_1 *) q8_cache->ensure(ctx.device, q8_bytes, ctx.stream());
            }
        }
    }

    const dim3 grid_dims((unsigned) hc, (unsigned) n_tokens, 1);
    const dim3 block_dims(512, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = gated ? dsv4_hc_post_rms_norm_mul_f32_2048<true> : dsv4_hc_post_rms_norm_mul_f32_2048<false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, (const float *) gamma->data,
            (float *) post_dst->data, (float *) mul_node->data,
            hc,
            (int64_t) (x->nb[1] / sizeof(float)),
            (int64_t) (residual->nb[1] / sizeof(float)),
            (int64_t) (residual->nb[2] / sizeof(float)),
            (int64_t) (post->nb[0] / sizeof(float)),
            (int64_t) (post->nb[1] / sizeof(float)),
            (int64_t) (post_dst->nb[1] / sizeof(float)),
            (int64_t) (post_dst->nb[2] / sizeof(float)),
            (int64_t) (gamma->nb[1] / sizeof(float)),
            gamma->ne[1],
            gate_in, gate_out, eps, q8_1_dst);

    if (q8_cache != nullptr) {
        if (q8_1_dst != nullptr) {
            q8_cache->record(mul_node,
                mul_node->nb[1] / sizeof(float),
                mul_node->nb[2] / sizeof(float),
                mul_node->nb[3] / sizeof(float),
                n_embd);
            q8_cache->rms_fills++;
        } else {
            q8_cache->invalidate();
        }
    }
}

template <bool gated>
static __global__ void dsv4_hc_post_rms_norm_mul_shexp_f32_2048(
        const float * __restrict__ w_gate,
        const float * __restrict__ cur,
        const float * __restrict__ moe_out,
        const float * __restrict__ shexp,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ mul,
        float * __restrict__       post_dst,
        float * __restrict__       norm_dst,
        int64_t                    hc,
        int64_t                    sr1,
        int64_t                    sr2,
        int64_t                    sp0,
        int64_t                    sp1,
        int64_t                    sd1,
        int64_t                    sd2,
        int64_t                    mul_stride_row,
        int64_t                    mul_nrows,
        float                      gate_scale_in,
        float                      gate_scale_out,
        float                      eps,
        block_q8_1 * __restrict__  q8_1_dst) {
    constexpr int n_embd     = 2048;
    constexpr int block_size = 512;

    const int idst = blockIdx.x;
    const int it   = blockIdx.y;
    const int tid  = threadIdx.x;

    __shared__ float s_sum[32];
    __shared__ float s_g;

    ggml_cuda_pdl_sync();

    const float4 wg4 = ((const float4 *) w_gate)[tid];
    const float4 c4  = ((const float4 *) (cur + (size_t) it * n_embd))[tid];
    float gdot = wg4.x * c4.x + wg4.y * c4.y + wg4.z * c4.z + wg4.w * c4.w;
    gdot = block_reduce<block_reduce_method::SUM, block_size>(gdot, s_sum);
    if (tid == 0) {
        s_g = 1.0f / (1.0f + expf(-gdot));
    }
    __syncthreads();
    const float g = s_g;

    float p = post[idst * sp0 + it * sp1];
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    const float4 mv = ((const float4 *) (moe_out + (size_t) it * n_embd))[tid];
    const float4 sv = ((const float4 *) (shexp   + (size_t) it * n_embd))[tid];
    const float4 xv = make_float4(
        __fadd_rn(mv.x, __fmul_rn(sv.x, g)),
        __fadd_rn(mv.y, __fmul_rn(sv.y, g)),
        __fadd_rn(mv.z, __fmul_rn(sv.z, g)),
        __fadd_rn(mv.w, __fmul_rn(sv.w, g)));
    const float4 rv = ((const float4 *) (residual + idst * sr1 + it * sr2))[tid];
    const float4 s  = make_float4(xv.x * p + rv.x, xv.y * p + rv.y, xv.z * p + rv.z, xv.w * p + rv.w);
    ((float4 *) (post_dst + idst * sd1 + it * sd2))[tid] = s;

    float tmp = s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / n_embd + eps);

    const int64_t mul_row = (mul_nrows == 1) ? 0 : idst;
    const float4 m = ((const float4 *) (mul + mul_row * mul_stride_row))[tid];
    const float4 r = make_float4((scale * s.x) * m.x, (scale * s.y) * m.y, (scale * s.z) * m.z, (scale * s.w) * m.w);
    ((float4 *) (norm_dst + (int64_t) (it * hc + idst) * n_embd))[tid] = r;

    if (q8_1_dst != nullptr) {
        block_q8_1 * q8_row = q8_1_dst + (int64_t) (it * hc + idst) * (n_embd / QK8_1);
        float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        amax = warp_reduce_max<8>(amax);
        const float d = amax / 127.0f;
        const int8_t q0 = amax == 0.0f ? 0 : (int8_t) roundf(r.x / d);
        const int8_t q1 = amax == 0.0f ? 0 : (int8_t) roundf(r.y / d);
        const int8_t q2 = amax == 0.0f ? 0 : (int8_t) roundf(r.z / d);
        const int8_t q3 = amax == 0.0f ? 0 : (int8_t) roundf(r.w / d);
        const int sum_q = warp_reduce_sum_impl<int, 8>(int(q0) + int(q1) + int(q2) + int(q3));
        block_q8_1 & blk = q8_row[tid >> 3];
        ((char4 *) blk.qs)[tid & 7] = make_char4(q0, q1, q2, q3);
        if ((tid & 7) == 0) {
            blk.ds = make_half2(d, d * sum_q);
        }
    }
}

static inline bool ggml_cuda_shexp_hc_post_rms_fuse_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("GGML_CUDA_SHEXP_HC_POST_RMS_FUSE");
        if (!v || v[0] == '\0') {
            return true;
        }
        return std::atoi(v) != 0;
    }();
    return enabled;
}

static inline bool ranges_disjoint(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t a1 = a0 + ggml_nbytes(a);
    const uintptr_t b0 = (uintptr_t) b->data;
    const uintptr_t b1 = b0 + ggml_nbytes(b);
    return a1 <= b0 || b1 <= a0;
}

bool ggml_cuda_dsv4_hc_post_rms_norm_mul_shexp_eligible(
        const ggml_tensor * w_gate, const ggml_tensor * cur,
        const ggml_tensor * moe_out, const ggml_tensor * shexp,
        const ggml_tensor * post_dst, const ggml_tensor * rms_node,
        const ggml_tensor * mul_node, const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    if (!ggml_cuda_shexp_hc_post_rms_fuse_enabled()) {
        return false;
    }
    if (!w_gate || !cur || !moe_out || !shexp) {
        return false;
    }
    if (!ggml_cuda_dsv4_hc_post_rms_norm_mul_eligible(post_dst, rms_node, mul_node, gate_scale_in, gate_scale_out)) {
        return false;
    }
    const ggml_tensor * x = post_dst->src[0];
    const int64_t n_tokens = x->ne[1];
    if (n_tokens > 8) {
        return false;
    }
    if (w_gate->type != GGML_TYPE_F32 || cur->type != GGML_TYPE_F32 ||
        moe_out->type != GGML_TYPE_F32 || shexp->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(w_gate) || !ggml_is_contiguous(cur) ||
        !ggml_is_contiguous(moe_out) || !ggml_is_contiguous(shexp)) {
        return false;
    }
    if (w_gate->ne[0] != 2048 || w_gate->ne[1] != 1 || w_gate->ne[2] != 1 || w_gate->ne[3] != 1) {
        return false;
    }
    if (!ggml_are_same_shape(cur, x) || !ggml_are_same_shape(moe_out, x) || !ggml_are_same_shape(shexp, x)) {
        return false;
    }
    if (post_dst->data != nullptr && mul_node->data != nullptr) {
        if (!w_gate->data || !cur->data || !moe_out->data || !shexp->data) {
            return false;
        }
        if ((((uintptr_t) w_gate->data | (uintptr_t) cur->data |
              (uintptr_t) moe_out->data | (uintptr_t) shexp->data) & 15u) != 0u) {
            return false;
        }
        if (!ranges_disjoint(post_dst, w_gate) || !ranges_disjoint(post_dst, cur) ||
            !ranges_disjoint(post_dst, moe_out) || !ranges_disjoint(post_dst, shexp) ||
            !ranges_disjoint(mul_node, w_gate) || !ranges_disjoint(mul_node, cur) ||
            !ranges_disjoint(mul_node, moe_out) || !ranges_disjoint(mul_node, shexp)) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_op_dsv4_hc_post_rms_norm_mul_shexp(ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_gate, const ggml_tensor * cur,
        const ggml_tensor * moe_out, const ggml_tensor * shexp,
        ggml_tensor * post_dst, const ggml_tensor * rms_node, ggml_tensor * mul_node,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = post_dst->src[0];
    const ggml_tensor * residual = post_dst->src[1];
    const ggml_tensor * gamma    = (mul_node->src[0] == rms_node) ? mul_node->src[1] : mul_node->src[0];
    const bool          gated    = gate_scale_out != nullptr;
    const ggml_tensor * post     = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : post_dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in, 0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;
    float eps = 0.0f;
    memcpy(&eps, rms_node->op_params, sizeof(float));

    const int64_t hc       = residual->ne[1];
    const int64_t n_tokens = x->ne[1];
    constexpr int64_t n_embd = 2048;

    ggml_cuda_q8_1_cache * q8_cache = nullptr;
    block_q8_1 * q8_1_dst = nullptr;
    if (ctx.curr_stream_no == 0 &&
        ggml_cuda_q8_1_cache::enabled() &&
        ggml_cuda_q8_1_cache::rms_fuse_enabled()) {
        const size_t q8_bytes = (size_t) (n_tokens * hc * n_embd) * sizeof(block_q8_1) / QK8_1;
        if (q8_bytes <= 256 * 1024) {
            q8_cache = ggml_cuda_get_q8_1_cache(&ctx);
            if (q8_cache != nullptr) {
                q8_1_dst = (block_q8_1 *) q8_cache->ensure(ctx.device, q8_bytes, ctx.stream());
            }
        }
    }

    const dim3 grid_dims((unsigned) hc, (unsigned) n_tokens, 1);
    const dim3 block_dims(512, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = gated ? dsv4_hc_post_rms_norm_mul_shexp_f32_2048<true>
                        : dsv4_hc_post_rms_norm_mul_shexp_f32_2048<false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) w_gate->data, (const float *) cur->data,
            (const float *) moe_out->data, (const float *) shexp->data,
            (const float *) residual->data, (const float *) post->data, (const float *) gamma->data,
            (float *) post_dst->data, (float *) mul_node->data,
            hc,
            (int64_t) (residual->nb[1] / sizeof(float)),
            (int64_t) (residual->nb[2] / sizeof(float)),
            (int64_t) (post->nb[0] / sizeof(float)),
            (int64_t) (post->nb[1] / sizeof(float)),
            (int64_t) (post_dst->nb[1] / sizeof(float)),
            (int64_t) (post_dst->nb[2] / sizeof(float)),
            (int64_t) (gamma->nb[1] / sizeof(float)),
            gamma->ne[1],
            gate_in, gate_out, eps, q8_1_dst);

    if (q8_cache != nullptr) {
        if (q8_1_dst != nullptr) {
            q8_cache->record(mul_node,
                mul_node->nb[1] / sizeof(float),
                mul_node->nb[2] / sizeof(float),
                mul_node->nb[3] / sizeof(float),
                n_embd);
            q8_cache->rms_fills++;
        } else {
            q8_cache->invalidate();
        }
    }
}
