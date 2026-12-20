// Standalone bit-exactness, compute-sanitizer, and microbenchmark harness for r28b fused MTP pre-projection
// (k_mtp_pre_proj_f32 in fusion.cu, gated by GGML_CUDA_SM52_MTP_FUSE_PRE=1).
//
// Compile (CPU-only nvcc check or GPU binary):
//   F="-arch=sm_52 -O3 -use_fast_math -extended-lambda -std=c++17 -DGGML_USE_CUDA -Iggml/include -Iggml/src -Iggml/src/ggml-cuda"
//   nvcc $F test_r28b_mtp_pre.cu -o test_r28b_mtp_pre
// Run on idle GPU (e.g. GPU 2):
//   CUDA_VISIBLE_DEVICES=2 compute-sanitizer --tool memcheck ./test_r28b_mtp_pre
//   CUDA_VISIBLE_DEVICES=2 compute-sanitizer --tool synccheck ./test_r28b_mtp_pre
//   CUDA_VISIBLE_DEVICES=2 ./test_r28b_mtp_pre --bench

#include "common.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

extern "C" void ggml_abort(const char * file, int line, const char * fmt, ...) {
    fprintf(stderr, "GGML_ABORT at %s:%d: %s\n", file, line, fmt);
    std::abort();
}
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    fprintf(stderr, "CUDA error (%s) in %s at %s:%d: %s\n", stmt, func, file, line, msg);
    std::abort();
}
int ggml_cuda_get_device() { int d = 0; cudaGetDevice(&d); return d; }
const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = {};
    return info;
}

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(2); } } while (0)

// Exact copy of k_mtp_pre_proj_f32 from ggml/src/ggml-cuda/fusion.cu
static __global__ void __launch_bounds__(1024, 1)
k_mtp_pre_proj_f32_test(const float * __restrict__   tok_embd,
                        const float * __restrict__   enorm,
                        const float * __restrict__   h_src,
                        const int32_t * __restrict__ h_rows,
                        const float * __restrict__   hnorm,
                        float * __restrict__         dst,
                        block_q8_1 * __restrict__    q8_1_dst,
                        const int                    n_embd,
                        const int                    hc,
                        const size_t                 nb_e1,
                        const size_t                 nb_h1,
                        const float                  eps_e,
                        const float                  eps_h) {
    const int token = blockIdx.x;
    const int tid   = threadIdx.x;

    __shared__ float2 s_sum2[32];

    const int n4_e = n_embd / 4;
    const int n4_h = (n_embd * hc) / 4;

    float4 xe    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  tmp_e = 0.0f;
    if (tid < n4_e) {
        const float * ec = (const float *) ((const char *) tok_embd + (size_t) token * nb_e1);
        xe    = ((const float4 *) ec)[tid];
        tmp_e = xe.x*xe.x + xe.y*xe.y + xe.z*xe.z + xe.w*xe.w;
    }

    const int64_t h_row  = h_rows ? (int64_t) h_rows[token] : (int64_t) token;
    const float * hc_ptr = (const float *) ((const char *) h_src + (size_t) h_row * nb_h1);

    float4 xh[4];
    float  tmp_h = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * 1024;
        if (idx < n4_h) {
            xh[k] = ((const float4 *) hc_ptr)[idx];
            tmp_h += xh[k].x*xh[k].x + xh[k].y*xh[k].y + xh[k].z*xh[k].z + xh[k].w*xh[k].w;
        }
    }

    const float2 sums    = block_reduce<block_reduce_method::SUM, 1024>(make_float2(tmp_e, tmp_h), s_sum2);
    const float  scale_e = rsqrtf(sums.x / (float) n_embd + eps_e);
    const float  scale_h = rsqrtf(sums.y / (float) (n_embd * hc) + eps_h);

    const int row_len4   = (2 * n_embd) / 4;
    const int row_q8_len = (2 * n_embd) / QK8_1;
    const int e_q8_len   = n_embd / QK8_1;

    float4 *     dst4_tok = ((float4 *) dst) + (size_t) token * hc * row_len4;
    block_q8_1 * q8_tok   = q8_1_dst ? (q8_1_dst + (size_t) token * hc * row_q8_len) : nullptr;

    if (tid < n4_e) {
        const float4 me = ((const float4 *) enorm)[tid];
        const float4 re = make_float4((scale_e * xe.x) * me.x,
                                      (scale_e * xe.y) * me.y,
                                      (scale_e * xe.z) * me.z,
                                      (scale_e * xe.w) * me.w);
        for (int c = 0; c < hc; ++c) {
            dst4_tok[c * row_len4 + tid] = re;
        }
        if (q8_tok != nullptr) {
            float amax = fmaxf(fmaxf(fabsf(re.x), fabsf(re.y)), fmaxf(fabsf(re.z), fabsf(re.w)));
            amax = warp_reduce_max<8>(amax);
            const float d = amax / 127.0f;
            const int8_t q0 = amax == 0.0f ? 0 : (int8_t) roundf(re.x / d);
            const int8_t q1 = amax == 0.0f ? 0 : (int8_t) roundf(re.y / d);
            const int8_t q2 = amax == 0.0f ? 0 : (int8_t) roundf(re.z / d);
            const int8_t q3 = amax == 0.0f ? 0 : (int8_t) roundf(re.w / d);
            const int sum = warp_reduce_sum_impl<int, 8>(int(q0) + int(q1) + int(q2) + int(q3));
            const char4 q4 = make_char4(q0, q1, q2, q3);
            const half2 ds = make_half2(d, d * sum);
            for (int c = 0; c < hc; ++c) {
                block_q8_1 & blk = q8_tok[c * row_q8_len + (tid >> 3)];
                ((char4 *) blk.qs)[tid & 7] = q4;
                if ((tid & 7) == 0) {
                    blk.ds = ds;
                }
            }
        }
    }

    const float4 * mh4 = (const float4 *) hnorm;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * 1024;
        if (idx < n4_h) {
            const float4 mh = mh4[idx];
            const float4 rh = make_float4((scale_h * xh[k].x) * mh.x,
                                          (scale_h * xh[k].y) * mh.y,
                                          (scale_h * xh[k].z) * mh.z,
                                          (scale_h * xh[k].w) * mh.w);
            const int c    = idx / n4_e;
            const int off4 = idx - c * n4_e;
            dst4_tok[c * row_len4 + n4_e + off4] = rh;

            if (q8_tok != nullptr) {
                float amax = fmaxf(fmaxf(fabsf(rh.x), fabsf(rh.y)), fmaxf(fabsf(rh.z), fabsf(rh.w)));
                amax = warp_reduce_max<8>(amax);
                const float d = amax / 127.0f;
                const int8_t q0 = amax == 0.0f ? 0 : (int8_t) roundf(rh.x / d);
                const int8_t q1 = amax == 0.0f ? 0 : (int8_t) roundf(rh.y / d);
                const int8_t q2 = amax == 0.0f ? 0 : (int8_t) roundf(rh.z / d);
                const int8_t q3 = amax == 0.0f ? 0 : (int8_t) roundf(rh.w / d);
                const int sum = warp_reduce_sum_impl<int, 8>(int(q0) + int(q1) + int(q2) + int(q3));
                block_q8_1 & blk = q8_tok[c * row_q8_len + e_q8_len + (off4 >> 3)];
                ((char4 *) blk.qs)[off4 & 7] = make_char4(q0, q1, q2, q3);
                if ((off4 & 7) == 0) {
                    blk.ds = make_half2(d, d * sum);
                }
            }
        }
    }
}

// Reference unfused kernels matching norm.cu + get_rows + repeat + concat + quantize_q8_1
static __global__ void k_ref_get_rows(const float * src, const int32_t * rows, float * dst, int ncols) {
    const int r = blockIdx.x;
    const int src_r = rows[r];
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) {
        dst[(size_t) r * ncols + i] = src[(size_t) src_r * ncols + i];
    }
}

template <int BS, int VPT>
static __global__ void k_ref_rms_norm_mul(const float * x, const float * mul, float * dst, int ncols, float eps) {
    __shared__ float s_sum[32];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int n4  = ncols / 4;
    const float4 * xc4 = (const float4 *) (x + (size_t) row * ncols);
    const float4 * mc4 = (const float4 *) mul;
    float4 *       dc4 = (float4 *) (dst + (size_t) row * ncols);

    float4 xs[VPT];
    float  tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < VPT; ++k) {
        const int i = tid + k * BS;
        if (i < n4) {
            xs[k] = xc4[i];
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, BS>(tmp, s_sum);
    const float sc = rsqrtf(tmp / (float) ncols + eps);
#pragma unroll
    for (int k = 0; k < VPT; ++k) {
        const int i = tid + k * BS;
        if (i < n4) {
            const float4 m = mc4[i];
            dc4[i] = make_float4((sc * xs[k].x) * m.x, (sc * xs[k].y) * m.y, (sc * xs[k].z) * m.z, (sc * xs[k].w) * m.w);
        }
    }
}

static __global__ void k_ref_repeat(const float * e_norm, float * e_rep, int n_embd, int hc) {
    const int tok = blockIdx.y;
    const int c   = blockIdx.x;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        e_rep[((size_t) tok * hc + c) * n_embd + i] = e_norm[(size_t) tok * n_embd + i];
    }
}

static __global__ void k_ref_concat0(const float * e_rep, const float * h_norm, float * dst, int n_embd, int total_rows) {
    const int r = blockIdx.x;
    if (r >= total_rows) return;
    for (int i = threadIdx.x; i < 2 * n_embd; i += blockDim.x) {
        dst[(size_t) r * (2 * n_embd) + i] = (i < n_embd)
            ? e_rep[(size_t) r * n_embd + i]
            : h_norm[(size_t) r * n_embd + (i - n_embd)];
    }
}

static __global__ void k_ref_quantize_q8_1(const float * x, block_q8_1 * y, int ncols) {
    const int row = blockIdx.y;
    const int ib  = blockIdx.x * (blockDim.x / 8) + (threadIdx.x >> 3);
    const int nblocks = ncols / QK8_1;
    if (ib >= nblocks) return;
    const int lane8 = threadIdx.x & 7;
    const float4 v = ((const float4 *) (x + (size_t) row * ncols))[ib * 8 + lane8];
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = warp_reduce_max<8>(amax);
    const float d = amax / 127.0f;
    const int8_t q0 = amax == 0.0f ? 0 : (int8_t) roundf(v.x / d);
    const int8_t q1 = amax == 0.0f ? 0 : (int8_t) roundf(v.y / d);
    const int8_t q2 = amax == 0.0f ? 0 : (int8_t) roundf(v.z / d);
    const int8_t q3 = amax == 0.0f ? 0 : (int8_t) roundf(v.w / d);
    const int sum = warp_reduce_sum_impl<int, 8>(int(q0) + int(q1) + int(q2) + int(q3));
    block_q8_1 & blk = y[(size_t) row * nblocks + ib];
    ((char4 *) blk.qs)[lane8] = make_char4(q0, q1, q2, q3);
    if (lane8 == 0) {
        blk.ds = make_half2(d, d * sum);
    }
}

static uint64_t rng_s = 0x123456789ABCDEF0ULL;
static float rnd_f() {
    rng_s ^= rng_s << 13; rng_s ^= rng_s >> 7; rng_s ^= rng_s << 17;
    return ((int32_t)(rng_s & 0xFFFF) - 32768) / 16384.0f;
}

static void run_case(int n_embd, int hc, int n_tokens, bool use_rows, bool bench) {
    const int hc_dim   = n_embd * hc;
    const int h_pool   = n_tokens + 16;
    const int out_cols = 2 * n_embd;
    const int out_rows = hc * n_tokens;
    const int q8_blks  = out_rows * (out_cols / QK8_1);
    const float eps    = 1e-6f;

    std::vector<float>   h_e((size_t) n_tokens * n_embd);
    std::vector<float>   h_enorm(n_embd);
    std::vector<float>   h_hsrc((size_t) h_pool * hc_dim);
    std::vector<int32_t> h_rows(n_tokens);
    std::vector<float>   h_hnorm(hc_dim);

    for (size_t i = 0; i < h_e.size(); ++i) h_e[i] = (i < (size_t) n_embd && n_tokens > 1) ? 0.0f : rnd_f(); // include all-zero row edge case!
    for (int i = 0; i < n_embd; ++i) h_enorm[i] = 0.5f + 0.5f * fabsf(rnd_f());
    for (size_t i = 0; i < h_hsrc.size(); ++i) h_hsrc[i] = rnd_f();
    for (int i = 0; i < hc_dim; ++i) h_hnorm[i] = 0.5f + 0.5f * fabsf(rnd_f());
    for (int i = 0; i < n_tokens; ++i) h_rows[i] = use_rows ? (h_pool - 1 - i) : i;

    float *d_e, *d_enorm, *d_hsrc, *d_hnorm;
    float *d_tmp_h, *d_tmp_en, *d_tmp_hn, *d_tmp_erep;
    float *d_out_ref, *d_out_fus;
    int32_t *d_rows;
    block_q8_1 *d_q8_ref, *d_q8_fus;

    CK(cudaMalloc(&d_e,        h_e.size() * sizeof(float)));
    CK(cudaMalloc(&d_enorm,    h_enorm.size() * sizeof(float)));
    CK(cudaMalloc(&d_hsrc,     h_hsrc.size() * sizeof(float)));
    CK(cudaMalloc(&d_rows,     h_rows.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_hnorm,    h_hnorm.size() * sizeof(float)));
    CK(cudaMalloc(&d_tmp_h,    (size_t) n_tokens * hc_dim * sizeof(float)));
    CK(cudaMalloc(&d_tmp_en,   (size_t) n_tokens * n_embd * sizeof(float)));
    CK(cudaMalloc(&d_tmp_hn,   (size_t) n_tokens * hc_dim * sizeof(float)));
    CK(cudaMalloc(&d_tmp_erep, (size_t) out_rows * n_embd * sizeof(float)));
    CK(cudaMalloc(&d_out_ref,  (size_t) out_rows * out_cols * sizeof(float)));
    CK(cudaMalloc(&d_out_fus,  (size_t) out_rows * out_cols * sizeof(float)));
    CK(cudaMalloc(&d_q8_ref,   (size_t) q8_blks * sizeof(block_q8_1)));
    CK(cudaMalloc(&d_q8_fus,   (size_t) q8_blks * sizeof(block_q8_1)));

    CK(cudaMemcpy(d_e,     h_e.data(),     h_e.size() * sizeof(float),     cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_enorm, h_enorm.data(), h_enorm.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hsrc,  h_hsrc.data(),  h_hsrc.size() * sizeof(float),  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rows,  h_rows.data(),  h_rows.size() * sizeof(int32_t),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hnorm, h_hnorm.data(), h_hnorm.size() * sizeof(float), cudaMemcpyHostToDevice));

    auto launch_ref = [&]() {
        const float * h_in = d_hsrc;
        if (use_rows) {
            k_ref_get_rows<<<n_tokens, 256>>>(d_hsrc, d_rows, d_tmp_h, hc_dim);
            h_in = d_tmp_h;
        }
        if (n_embd == 2048) {
            k_ref_rms_norm_mul<512, 1><<<n_tokens, 512>>>(d_e, d_enorm, d_tmp_en, n_embd, eps);
        } else {
            k_ref_rms_norm_mul<256, 1><<<n_tokens, 256>>>(d_e, d_enorm, d_tmp_en, n_embd, eps);
        }
        k_ref_rms_norm_mul<1024, 4><<<n_tokens, 1024>>>(h_in, d_hnorm, d_tmp_hn, hc_dim, eps);
        k_ref_repeat<<<dim3(hc, n_tokens), 256>>>(d_tmp_en, d_tmp_erep, n_embd, hc);
        k_ref_concat0<<<out_rows, 256>>>(d_tmp_erep, d_tmp_hn, d_out_ref, n_embd, out_rows);
        k_ref_quantize_q8_1<<<dim3((out_cols / QK8_1 + 31) / 32, out_rows), 256>>>(d_out_ref, d_q8_ref, out_cols);
    };

    auto launch_fus = [&]() {
        k_mtp_pre_proj_f32_test<<<n_tokens, 1024>>>(
            d_e, d_enorm, d_hsrc, use_rows ? d_rows : nullptr, d_hnorm,
            d_out_fus, d_q8_fus, n_embd, hc,
            (size_t) n_embd * sizeof(float), (size_t) hc_dim * sizeof(float), eps, eps);
    };

    launch_ref();
    launch_fus();
    CK(cudaDeviceSynchronize());

    std::vector<float> h_out_ref((size_t) out_rows * out_cols), h_out_fus((size_t) out_rows * out_cols);
    std::vector<block_q8_1> h_q8_ref(q8_blks), h_q8_fus(q8_blks);
    CK(cudaMemcpy(h_out_ref.data(), d_out_ref, h_out_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_out_fus.data(), d_out_fus, h_out_fus.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_q8_ref.data(),  d_q8_ref,  q8_blks * sizeof(block_q8_1),     cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_q8_fus.data(),  d_q8_fus,  q8_blks * sizeof(block_q8_1),     cudaMemcpyDeviceToHost));

    if (std::memcmp(h_out_ref.data(), h_out_fus.data(), h_out_ref.size() * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: F32 eh_in mismatch at n_embd=%d hc=%d n_tokens=%d use_rows=%d\n", n_embd, hc, n_tokens, (int) use_rows);
        exit(1);
    }
    if (std::memcmp(h_q8_ref.data(), h_q8_fus.data(), q8_blks * sizeof(block_q8_1)) != 0) {
        fprintf(stderr, "FAIL: Q8_1 cache mismatch at n_embd=%d hc=%d n_tokens=%d use_rows=%d\n", n_embd, hc, n_tokens, (int) use_rows);
        exit(1);
    }
    printf("PASS [0-bit-diff F32+Q8_1]: n_embd=%d hc=%d n_tokens=%d use_rows=%d\n", n_embd, hc, n_tokens, (int) use_rows);

    if (bench && n_embd == 2048 && hc == 4 && use_rows && (n_tokens == 1 || n_tokens == 5)) {
        const int iters = 2000;
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        for (int w = 0; w < 50; ++w) { launch_ref(); launch_fus(); }
        CK(cudaDeviceSynchronize());

        CK(cudaEventRecord(e0));
        for (int it = 0; it < iters; ++it) launch_ref();
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms_ref = 0.0f;
        CK(cudaEventElapsedTime(&ms_ref, e0, e1));

        CK(cudaEventRecord(e0));
        for (int it = 0; it < iters; ++it) launch_fus();
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms_fus = 0.0f;
        CK(cudaEventElapsedTime(&ms_fus, e0, e1));

        printf("BENCH n_tokens=%d (2000 iters): unfused_6k=%.3f us/step vs fused_1k=%.3f us/step (%.2fx)\n",
               n_tokens, (ms_ref * 1000.0f) / iters, (ms_fus * 1000.0f) / iters, ms_ref / ms_fus);
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
    }

    CK(cudaFree(d_e)); CK(cudaFree(d_enorm)); CK(cudaFree(d_hsrc)); CK(cudaFree(d_rows)); CK(cudaFree(d_hnorm));
    CK(cudaFree(d_tmp_h)); CK(cudaFree(d_tmp_en)); CK(cudaFree(d_tmp_hn)); CK(cudaFree(d_tmp_erep));
    CK(cudaFree(d_out_ref)); CK(cudaFree(d_out_fus)); CK(cudaFree(d_q8_ref)); CK(cudaFree(d_q8_fus));
}

// Delay spin kernel on h_nextn_backend stream to deterministically test the multi-stream WAW ordering
// of delayed async D2D copy_h_nextn_rows -> host set_state restore (cudaStreamPerThread) -> readback.
static __global__ void k_delay_spin_cycles(long long min_cycles, int * sink) {
    const long long t0 = clock64();
    while (clock64() - t0 < min_cycles) {
        __threadfence_block();
    }
    if (threadIdx.x == 0 && sink != nullptr) {
        *sink = (int) (clock64() - t0);
    }
}

static void verify_h_nextn_set_state_waw_ordering() {
    constexpr int n_embd = 2048 * 4; // 8192 floats = 32 KiB per h_nextn row
    const size_t  row_bytes = (size_t) n_embd * sizeof(float);

    float * d_h = nullptr; // row 0 = stale target row, row 1 = pending_h row
    int   * d_sink = nullptr;
    CK(cudaMalloc(&d_h,    2 * row_bytes));
    CK(cudaMalloc(&d_sink, sizeof(int)));

    std::vector<float> h_stale(n_embd, -999.25f);
    std::vector<float> h_restored(n_embd);
    for (int i = 0; i < n_embd; ++i) {
        h_restored[i] = 42.0f + 0.125f * (float) (i % 1024);
    }
    CK(cudaMemcpy(d_h, h_stale.data(), row_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_h + n_embd, 0, row_bytes));

    cudaStream_t h_nextn_stream, restore_stream;
    cudaEvent_t  ev_written, ev_read;
    CK(cudaStreamCreateWithFlags(&h_nextn_stream, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&restore_stream, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_written, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_read,    cudaEventDisableTiming));

    // Enqueue ~30M-cycle GPU delay + async D2D copy_h_nextn_rows (row 0 -> row 1) on h_nextn_stream + record ev_written
    k_delay_spin_cycles<<<1, 32, 0, h_nextn_stream>>>(30000000LL, d_sink);
    CK(cudaMemcpyAsync(d_h + n_embd, d_h, row_bytes, cudaMemcpyDeviceToDevice, h_nextn_stream));
    CK(cudaEventRecord(ev_written, h_nextn_stream));
    CK(cudaEventRecord(ev_read,    h_nextn_stream));

    // Exact set_h_nextn_rows contract: wait for BOTH ev_written and ev_read before host->device restore on restore_stream
    CK(cudaEventSynchronize(ev_written));
    CK(cudaEventSynchronize(ev_read));
    CK(cudaMemcpyAsync(d_h + n_embd, h_restored.data(), row_bytes, cudaMemcpyHostToDevice, restore_stream));
    CK(cudaStreamSynchronize(restore_stream));

    // Readback after full device sync: restored state MUST win deterministically!
    CK(cudaDeviceSynchronize());
    std::vector<float> h_readback(n_embd, 0.0f);
    CK(cudaMemcpy(h_readback.data(), d_h + n_embd, row_bytes, cudaMemcpyDeviceToHost));
    if (std::memcmp(h_readback.data(), h_restored.data(), row_bytes) != 0) {
        fprintf(stderr, "FAIL: set_h_nextn_rows WAW race corrupted restored pending_h state!\n");
        std::exit(1);
    }
    printf("PASS [WAW ordering]: delayed D2D copy -> host set_state restore -> readback won deterministically\n");

    CK(cudaEventDestroy(ev_written));
    CK(cudaEventDestroy(ev_read));
    CK(cudaStreamDestroy(h_nextn_stream));
    CK(cudaStreamDestroy(restore_stream));
    CK(cudaFree(d_h));
    CK(cudaFree(d_sink));
}

int main(int argc, char ** argv) {
    const bool bench = (argc > 1 && std::strcmp(argv[1], "--bench") == 0);
    run_case(2048, 4, 1,   true,  bench);
    run_case(2048, 4, 1,   false, false);
    run_case(2048, 4, 5,   true,  bench);
    run_case(2048, 4, 6,   true,  false);
    run_case(2048, 4, 32,  true,  false);
    run_case(1024, 4, 3,   true,  false);
    verify_h_nextn_set_state_waw_ordering();
    printf("ALL test_r28b_mtp_pre checks PASSED!\n");
    return 0;
}
