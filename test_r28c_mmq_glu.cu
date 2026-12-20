// Standalone bit-exactness, compute-sanitizer, and microbenchmark harness for r28c-1:
//   - sm_52 hoisted PRMT+XMAD MMQ unpack (default GGML_CUDA_SM52_MMQ_HOIST, newly added Q2_K hoist, NJ<=4 sub-tiling)
//   - sm_52 DP4A/XMAD fused gate+up+GLU MMQ (GGML_CUDA_MMQ_FUSION_ROWS_DP4A = 32, GGML_CUDA_SM52_MMQ_FUSE_GLU=1)
//     across IQ4_NL, Q4_K, Q3_K, Q2_K, Q5_K, Q6_K, and Q8_0 (standard + planar_x).
//
// Compile (CPU-only nvcc check or GPU binary):
//   F="-arch=sm_52 -O3 -use_fast_math -extended-lambda -std=c++17 -DGGML_USE_CUDA -Iggml/include -Iggml/src -Iggml/src/ggml-cuda"
//   nvcc $F test_r28c_mmq_glu.cu -o test_r28c_mmq_glu
//   nvcc $F -DGGML_CUDA_SM52_NO_MMQ_HOIST test_r28c_mmq_glu.cu -o test_r28c_mmq_glu_nohoist
//
// Run on idle GPU (e.g. GPU 2):
//   CUDA_VISIBLE_DEVICES=2 compute-sanitizer --tool memcheck ./test_r28c_mmq_glu
//   CUDA_VISIBLE_DEVICES=2 compute-sanitizer --tool synccheck ./test_r28c_mmq_glu
//   CUDA_VISIBLE_DEVICES=2 ./test_r28c_mmq_glu_nohoist --dump /tmp/mmq_ref.bin
//   CUDA_VISIBLE_DEVICES=2 ./test_r28c_mmq_glu --cmp /tmp/mmq_ref.bin --bench

#include "mmq.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Minimal standalone host stubs so test_r28c_mmq_glu.cu links without libggml-cuda.so
extern "C" void ggml_abort(const char * file, int line, const char * fmt, ...) {
    fprintf(stderr, "GGML_ABORT at %s:%d: %s\n", file, line, fmt);
    std::abort();
}

void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    fprintf(stderr, "CUDA error (%s) in %s at %s:%d: %s\n", stmt, func, file, line, msg);
    std::abort();
}

int ggml_cuda_get_device() {
    int dev = 0;
    cudaGetDevice(&dev);
    return dev;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = []() {
        ggml_cuda_device_info d = {};
        cudaGetDeviceCount(&d.device_count);
        for (int i = 0; i < d.device_count && i < GGML_CUDA_MAX_DEVICES; ++i) {
            cudaDeviceProp prop = {};
            cudaGetDeviceProperties(&prop, i);
            d.devices[i].cc                 = 100 * prop.major + 10 * prop.minor;
            d.devices[i].nsm                = prop.multiProcessorCount;
            d.devices[i].smpb               = prop.sharedMemPerBlock;
            d.devices[i].smpbo              = prop.sharedMemPerBlockOptin;
            d.devices[i].warp_size          = prop.warpSize;
            d.devices[i].vmm                = false;
            d.devices[i].total_vram         = prop.totalGlobalMem;
        }
        return d;
    }();
    return info;
}

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); std::exit(2); } } while (0)

static uint64_t mmq_rng = 0x9E3779B97F4A7C15ULL;
static uint32_t mmq_u32() {
    mmq_rng ^= mmq_rng << 13;
    mmq_rng ^= mmq_rng >> 7;
    mmq_rng ^= mmq_rng << 17;
    return (uint32_t) (mmq_rng & 0xFFFFFFFFu);
}

static half f32_to_f16_host(float f) {
    return __float2half(f);
}

// Reference device SWIGLU/GEGLU/REGLU kernel (matches unfused MUL_MAT(up) + MUL_MAT(gate) + GLU op)
static __global__ void k_ref_glu_f32(
        const float * __restrict__ gate,
        const float * __restrict__ up,
        float * __restrict__       dst,
        const int                  n,
        const ggml_glu_op          glu_op,
        const float                glu_limit) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = ggml_cuda_op_glu_single(glu_op, gate[idx], up[idx], glu_limit);
    }
}

// Fill block_q8_1_mmq vector y for ncols_y columns and K elements (including extreme int8 -128/+127 edge values)
static void build_q8_1_mmq_y(std::vector<uint8_t> & hy_bytes, ggml_type type_x, int ncols_y, int K) {
    const int n_mmq_blocks_k = K / QK8_1_MMQ; // K / 128
    hy_bytes.resize((size_t) ncols_y * n_mmq_blocks_k * sizeof(block_q8_1_mmq));
    auto * hy = (block_q8_1_mmq *) hy_bytes.data();
    const mmq_q8_1_ds_layout layout = mmq_get_q8_1_ds_layout(type_x);

    for (int kb = 0; kb < n_mmq_blocks_k; ++kb) {
        for (int col = 0; col < ncols_y; ++col) {
            block_q8_1_mmq & b = hy[(size_t) kb * ncols_y + col];
            float d_sub[4];
            int   sum32[4] = {0, 0, 0, 0};
            int   sum16[8] = {0, 0, 0, 0, 0, 0, 0, 0};

            for (int s = 0; s < 4; ++s) {
                d_sub[s] = 0.015f * (1 + ((mmq_u32() + col + s) % 9));
            }
            for (int i = 0; i < QK8_1_MMQ; ++i) {
                int8_t q;
                if (kb == 0 && col == 0 && i < 8) {
                    // Explicit signed int8 extremes (-128, +127, 0, -1) to catch any sign-extension bug in PRMT+XMAD
                    static const int8_t extremes[8] = { -128, 127, -128, -1, 0, 127, -127, 1 };
                    q = extremes[i];
                } else {
                    q = (int8_t) ((int) (mmq_u32() % 255) - 127);
                }
                b.qs[i] = q;
                sum32[i / 32] += (int) q;
                sum16[i / 16] += (int) q;
            }

            if (layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                for (int s = 0; s < 4; ++s) {
                    b.d4[s] = d_sub[s];
                }
            } else if (layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                for (int s = 0; s < 4; ++s) {
                    const float d = d_sub[s];
                    const float sv = d * (float) sum32[s];
                    b.ds4[s] = __floats2half2_rn(d, sv);
                }
            } else {
                // MMQ_Q8_1_DS_LAYOUT_D2S6 (Q2_K): 1 scale per 64 values + 6 partial sums of 16 values
                const float d0 = d_sub[0];
                const float d1 = d_sub[2];
                b.d2s6[0] = f32_to_f16_host(d0);
                b.d2s6[1] = f32_to_f16_host(d1);
                for (int s = 0; s < 6; ++s) {
                    const float ds = (s < 4 ? d0 : d1) * (float) sum16[s];
                    b.d2s6[2 + s] = f32_to_f16_host(ds);
                }
            }
        }
    }
}

template <ggml_type type>
static size_t fill_quantized_weights(std::vector<char> & buf, int nrows, int K, int n_experts, bool planar_q8_0 = false) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    const int blocks_per_row = K / qk;
    size_t block_bytes = 0;
    if constexpr (type == GGML_TYPE_Q8_0)   block_bytes = sizeof(block_q8_0);
    if constexpr (type == GGML_TYPE_IQ4_NL) block_bytes = sizeof(block_iq4_nl);
    if constexpr (type == GGML_TYPE_Q2_K)   block_bytes = sizeof(block_q2_K);
    if constexpr (type == GGML_TYPE_Q3_K)   block_bytes = sizeof(block_q3_K);
    if constexpr (type == GGML_TYPE_Q4_K)   block_bytes = sizeof(block_q4_K);
    if constexpr (type == GGML_TYPE_Q5_K)   block_bytes = sizeof(block_q5_K);
    if constexpr (type == GGML_TYPE_Q6_K)   block_bytes = sizeof(block_q6_K);

    const size_t n_blocks = (size_t) n_experts * nrows * blocks_per_row;
    buf.resize(n_blocks * block_bytes);

    if constexpr (type == GGML_TYPE_Q8_0) {
        if (planar_q8_0) {
            // Planar Q8_0 layout per expert: [qs plane: nrows * blocks_per_row * 32B] followed by [d plane: nrows * blocks_per_row * 2B]
            const size_t exp_blocks = (size_t) nrows * blocks_per_row;
            for (int e = 0; e < n_experts; ++e) {
                char * base   = buf.data() + (size_t) e * exp_blocks * sizeof(block_q8_0);
                int8_t * q_pl = (int8_t *) base;
                half *   d_pl = (half *) (base + exp_blocks * QK8_0);
                for (size_t b = 0; b < exp_blocks; ++b) {
                    d_pl[b] = f32_to_f16_host(0.02f * ((int) (mmq_u32() % 17) - 8));
                    for (int i = 0; i < QK8_0; ++i) {
                        q_pl[b * QK8_0 + i] = (b == 0 && i == 0) ? (int8_t) -128 : (int8_t) ((int) (mmq_u32() % 256) - 128);
                    }
                }
            }
            return block_bytes;
        }
        auto * blks = (block_q8_0 *) buf.data();
        for (size_t b = 0; b < n_blocks; ++b) {
            blks[b].d = f32_to_f16_host(0.02f * ((int) (mmq_u32() % 17) - 8));
            for (int i = 0; i < QK8_0; ++i) {
                blks[b].qs[i] = (b == 0 && i < 4) ? (int8_t) (i % 2 ? 127 : -128) : (int8_t) ((int) (mmq_u32() % 256) - 128);
            }
        }
    } else if constexpr (type == GGML_TYPE_IQ4_NL) {
        auto * blks = (block_iq4_nl *) buf.data();
        for (size_t b = 0; b < n_blocks; ++b) {
            blks[b].d = f32_to_f16_host(0.025f * ((int) (mmq_u32() % 15) - 7));
            for (int i = 0; i < QK4_NL / 2; ++i) {
                blks[b].qs[i] = (uint8_t) (mmq_u32() & 0xFF);
            }
        }
    } else if constexpr (type == GGML_TYPE_Q2_K) {
        auto * blks = (block_q2_K *) buf.data();
        for (size_t b = 0; b < n_blocks; ++b) {
            const half d    = f32_to_f16_host(0.03f * (1 + (mmq_u32() % 7)));
            const half dmin = f32_to_f16_host(0.02f * (mmq_u32() % 6));
            blks[b].dm = __halves2half2(d, dmin);
            for (int i = 0; i < QK_K / 16; ++i) blks[b].scales[i] = (uint8_t) (mmq_u32() & 0xFF);
            for (int i = 0; i < QK_K / 4;  ++i) blks[b].qs[i]     = (uint8_t) (mmq_u32() & 0xFF);
        }
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        auto * blks = (block_q3_K *) buf.data();
        for (size_t b = 0; b < n_blocks; ++b) {
            blks[b].d = f32_to_f16_host(0.025f * ((int) (mmq_u32() % 15) - 7));
            for (int i = 0; i < QK_K / 8; ++i) blks[b].hmask[i]  = (uint8_t) (mmq_u32() & 0xFF);
            for (int i = 0; i < QK_K / 4; ++i) blks[b].qs[i]     = (uint8_t) (mmq_u32() & 0xFF);
            for (int i = 0; i < 12;       ++i) blks[b].scales[i] = (uint8_t) (mmq_u32() & 0xFF);
        }
    } else if constexpr (type == GGML_TYPE_Q4_K) {
        auto * blks = (block_q4_K *) buf.data();
        for (size_t b = 0; b < n_blocks; ++b) {
            const half d    = f32_to_f16_host(0.03f * (1 + (mmq_u32() % 7)));
            const half dmin = f32_to_f16_host(0.02f * (mmq_u32() % 6));
            blks[b].dm = __halves2half2(d, dmin);
            for (int i = 0; i < K_SCALE_SIZE; ++i) blks[b].scales[i] = (uint8_t) (mmq_u32() & 0xFF);
            for (int i = 0; i < QK_K / 2;     ++i) blks[b].qs[i]     = (uint8_t) (mmq_u32() & 0xFF);
        }
    } else if constexpr (type == GGML_TYPE_Q5_K) {
        auto * blks = (block_q5_K *) buf.data();
        for (size_t b = 0; b < n_blocks; ++b) {
            const half d    = f32_to_f16_host(0.03f * (1 + (mmq_u32() % 7)));
            const half dmin = f32_to_f16_host(0.02f * (mmq_u32() % 6));
            blks[b].dm = __halves2half2(d, dmin);
            for (int i = 0; i < K_SCALE_SIZE; ++i) blks[b].scales[i] = (uint8_t) (mmq_u32() & 0xFF);
            for (int i = 0; i < QK_K / 8;     ++i) blks[b].qh[i]     = (uint8_t) (mmq_u32() & 0xFF);
            for (int i = 0; i < QK_K / 2;     ++i) blks[b].qs[i]     = (uint8_t) (mmq_u32() & 0xFF);
        }
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        auto * blks = (block_q6_K *) buf.data();
        for (size_t b = 0; b < n_blocks; ++b) {
            blks[b].d = f32_to_f16_host(0.025f * ((int) (mmq_u32() % 15) - 7));
            for (int i = 0; i < QK_K / 2;  ++i) blks[b].ql[i]     = (uint8_t) (mmq_u32() & 0xFF);
            for (int i = 0; i < QK_K / 4;  ++i) blks[b].qh[i]     = (uint8_t) (mmq_u32() & 0xFF);
            for (int i = 0; i < QK_K / 16; ++i) blks[b].scales[i] = (int8_t)  ((int) (mmq_u32() % 255) - 127);
        }
    }
    return block_bytes;
}

template <ggml_type type, int J>
static void run_fused_and_unfused_test(
        const char * name,
        int K,
        int nrows,
        int ncols_y,
        bool is_moe,
        bool planar_q8_0,
        ggml_glu_op glu_op,
        float glu_limit,
        std::vector<float> * dump_acc) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    const int blocks_per_row = K / qk;
    const int n_experts      = is_moe ? 6 : 1;

    std::vector<char> h_up, h_gate;
    fill_quantized_weights<type>(h_up,   nrows, K, n_experts, planar_q8_0);
    fill_quantized_weights<type>(h_gate, nrows, K, n_experts, planar_q8_0);

    std::vector<uint8_t> h_y;
    build_q8_1_mmq_y(h_y, type, ncols_y, K);

    std::vector<int32_t>                 h_ids_dst;
    std::vector<ggml_cuda_mm_id_tile_spec> h_tiles;
    int ntj = (ncols_y + J - 1) / J;

    if (is_moe) {
        // Non-trivial MoE routing: partial tiles, empty tile (col_low == col_high), multi-tile expert, permuted ids_dst
        h_ids_dst.resize(ncols_y);
        for (int c = 0; c < ncols_y; ++c) {
            h_ids_dst[c] = (c * 7) % ncols_y; // bijection over [0, ncols_y)
        }
        int cur = 0;
        for (int e = 0; e < n_experts; ++e) {
            if (e == 2) {
                // Empty tile edge case (col_low == col_high)
                h_tiles.push_back({ e, cur, cur, 0 });
                continue;
            }
            const int rem = ncols_y - cur;
            if (rem <= 0) break;
            const int take = (e == n_experts - 1) ? rem : std::min(rem, (e % 2 == 0) ? (J + 3) : (J - 3 > 0 ? J - 3 : 1));
            for (int c0 = cur; c0 < cur + take; c0 += J) {
                h_tiles.push_back({ e, c0, std::min(c0 + J, cur + take), 0 });
            }
            cur += take;
        }
        ntj = (int) h_tiles.size();
    }

    char * d_up = nullptr, * d_gate = nullptr;
    int *  d_y  = nullptr;
    int32_t * d_ids_dst = nullptr;
    ggml_cuda_mm_id_tile_spec * d_tiles = nullptr;
    float * d_out_up = nullptr, * d_out_gate = nullptr, * d_out_ref = nullptr, * d_out_fused = nullptr;

    CK(cudaMalloc(&d_up,   h_up.size()));
    CK(cudaMalloc(&d_gate, h_gate.size()));
    CK(cudaMalloc(&d_y,    h_y.size()));
    CK(cudaMemcpy(d_up,   h_up.data(),   h_up.size(),   cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_y,    h_y.data(),    h_y.size(),    cudaMemcpyHostToDevice));

    if (is_moe) {
        CK(cudaMalloc(&d_ids_dst, h_ids_dst.size() * sizeof(int32_t)));
        CK(cudaMalloc(&d_tiles,   h_tiles.size()   * sizeof(ggml_cuda_mm_id_tile_spec)));
        CK(cudaMemcpy(d_ids_dst, h_ids_dst.data(), h_ids_dst.size() * sizeof(int32_t),                 cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tiles,   h_tiles.data(),   h_tiles.size()   * sizeof(ggml_cuda_mm_id_tile_spec), cudaMemcpyHostToDevice));
    }

    const size_t n_elem_dst = (size_t) nrows * ncols_y;
    CK(cudaMalloc(&d_out_up,    n_elem_dst * sizeof(float)));
    CK(cudaMalloc(&d_out_gate,  n_elem_dst * sizeof(float)));
    CK(cudaMalloc(&d_out_ref,   n_elem_dst * sizeof(float)));
    CK(cudaMalloc(&d_out_fused, n_elem_dst * sizeof(float)));
    CK(cudaMemset(d_out_up,    0, n_elem_dst * sizeof(float)));
    CK(cudaMemset(d_out_gate,  0, n_elem_dst * sizeof(float)));
    CK(cudaMemset(d_out_ref,   0, n_elem_dst * sizeof(float)));
    CK(cudaMemset(d_out_fused, 0, n_elem_dst * sizeof(float)));

    // Launch via force_tiling=true (unfused) and has_fusion=true (fused) directly so no pool allocation is needed
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_cuda_mmq_config cfg = ggml_cuda_mmq_get_config(type, J, false, cc, GGML_PREC_Q8);
    const int nbytes_shared = (int) mmq_get_nbytes_shared(cfg, cc);
    const dim3 block_dims(32, cfg.nthreads / 32, 1);

    const uint3 blocks_fd = init_fastdiv_values(blocks_per_row);
    const uint3 ntj_fd    = init_fastdiv_values(ntj);
    const uint3 one_fd    = init_fastdiv_values(1);
    const int stride_ch_x = nrows * blocks_per_row;
    const int stride_ch_y = ncols_y * (K / QK8_1_MMQ) * (int) (sizeof(block_q8_1_mmq) / sizeof(int));

    // 1. Unfused UP + GATE + GLU reference
    const dim3 grid_unfused(ntj, (nrows + cfg.I - 1) / cfg.I, 1);
    mul_mat_q<type, J, false, GGML_PREC_Q8, false, true><<<grid_unfused, block_dims, nbytes_shared>>>(
        d_up, nullptr, d_y, d_ids_dst, d_tiles, d_out_up, nullptr, nullptr,
        GGML_GLU_OP_SWIGLU, 0.0f, nullptr, nullptr,
        blocks_fd, nrows, ncols_y, blocks_per_row, ncols_y, nrows,
        one_fd, one_fd, stride_ch_x, stride_ch_y, (int) n_elem_dst,
        one_fd, one_fd, n_experts * stride_ch_x, stride_ch_y, (int) n_elem_dst,
        ntj_fd, make_uint3(0, 0, 0), planar_q8_0);
    CK(cudaGetLastError());

    mul_mat_q<type, J, false, GGML_PREC_Q8, false, true><<<grid_unfused, block_dims, nbytes_shared>>>(
        d_gate, nullptr, d_y, d_ids_dst, d_tiles, d_out_gate, nullptr, nullptr,
        GGML_GLU_OP_SWIGLU, 0.0f, nullptr, nullptr,
        blocks_fd, nrows, ncols_y, blocks_per_row, ncols_y, nrows,
        one_fd, one_fd, stride_ch_x, stride_ch_y, (int) n_elem_dst,
        one_fd, one_fd, n_experts * stride_ch_x, stride_ch_y, (int) n_elem_dst,
        ntj_fd, make_uint3(0, 0, 0), planar_q8_0);
    CK(cudaGetLastError());

    k_ref_glu_f32<<<(int) ((n_elem_dst + 255) / 256), 256>>>(d_out_gate, d_out_up, d_out_ref, (int) n_elem_dst, glu_op, glu_limit);
    CK(cudaGetLastError());

    // 2. Fused Gate+Up+GLU MMQ (1 launch)
    const int I_dst = cfg.I / 2;
    const dim3 grid_fused(ntj, (nrows + I_dst - 1) / I_dst, 1);
    mul_mat_q<type, J, false, GGML_PREC_Q8, true, true><<<grid_fused, block_dims, nbytes_shared>>>(
        d_up, d_gate, d_y, d_ids_dst, d_tiles, d_out_fused, nullptr, nullptr,
        glu_op, glu_limit, nullptr, nullptr,
        blocks_fd, nrows, ncols_y, blocks_per_row, ncols_y, nrows,
        one_fd, one_fd, stride_ch_x, stride_ch_y, (int) n_elem_dst,
        one_fd, one_fd, n_experts * stride_ch_x, stride_ch_y, (int) n_elem_dst,
        ntj_fd, make_uint3(0, 0, 0), planar_q8_0);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    std::vector<float> h_ref(n_elem_dst), h_fused(n_elem_dst), h_up_out(n_elem_dst);
    CK(cudaMemcpy(h_ref.data(),    d_out_ref,   n_elem_dst * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_fused.data(),  d_out_fused, n_elem_dst * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_up_out.data(), d_out_up,    n_elem_dst * sizeof(float), cudaMemcpyDeviceToHost));

    int bit_diffs = 0;
    for (size_t i = 0; i < n_elem_dst; ++i) {
        if (std::memcmp(&h_ref[i], &h_fused[i], sizeof(float)) != 0) {
            if (bit_diffs < 5) {
                fprintf(stderr, "MISMATCH [%s J=%d moe=%d planar=%d] idx=%zu ref=%.8g fused=%.8g\n",
                        name, J, (int) is_moe, (int) planar_q8_0, i, h_ref[i], h_fused[i]);
            }
            bit_diffs++;
        }
    }
    if (bit_diffs != 0) {
        fprintf(stderr, "FAIL [%s J=%d moe=%d planar=%d]: %d / %zu bit mismatches!\n",
                name, J, (int) is_moe, (int) planar_q8_0, bit_diffs, n_elem_dst);
        std::exit(1);
    }
    printf("PASS [%-7s J=%2d moe=%d planar=%d glu=%d] 0-ULP bit-exact (%zu elems, shmem=%d B)\n",
           name, J, (int) is_moe, (int) planar_q8_0, (int) glu_op, n_elem_dst, nbytes_shared);

    if (dump_acc) {
        dump_acc->insert(dump_acc->end(), h_up_out.begin(), h_up_out.end());
        dump_acc->insert(dump_acc->end(), h_fused.begin(),  h_fused.end());
    }

    CK(cudaFree(d_up));
    CK(cudaFree(d_gate));
    CK(cudaFree(d_y));
    if (d_ids_dst) CK(cudaFree(d_ids_dst));
    if (d_tiles)   CK(cudaFree(d_tiles));
    CK(cudaFree(d_out_up));
    CK(cudaFree(d_out_gate));
    CK(cudaFree(d_out_ref));
    CK(cudaFree(d_out_fused));
}

template <ggml_type type, int J>
static void bench_moe_448(const char * label) {
    // Qwen4-35B-A3B -b 448 MoE geometry: K=2048, N_ff=512, E=256, n_tokens=448, top_k=8 -> 3584 routes (~14 tok/expert)
    constexpr int K        = 2048;
    constexpr int nrows    = 512;
    constexpr int n_exp    = 256;
    constexpr int ncols_y  = 448 * 8; // 3584 routed token-expert pairs
    constexpr int qk       = ggml_cuda_type_traits<type>::qk;
    const int blocks_row   = K / qk;

    std::vector<char> h_up, h_gate;
    fill_quantized_weights<type>(h_up,   nrows, K, n_exp, false);
    fill_quantized_weights<type>(h_gate, nrows, K, n_exp, false);

    std::vector<uint8_t> h_y;
    build_q8_1_mmq_y(h_y, type, ncols_y, K);

    std::vector<int32_t> h_ids_dst(ncols_y);
    for (int i = 0; i < ncols_y; ++i) h_ids_dst[i] = i;

    std::vector<ggml_cuda_mm_id_tile_spec> h_tiles;
    int cur = 0;
    for (int e = 0; e < n_exp; ++e) {
        const int cnt = (e < (ncols_y % n_exp)) ? (ncols_y / n_exp + 1) : (ncols_y / n_exp); // 14 tokens/expert
        for (int c0 = cur; c0 < cur + cnt; c0 += J) {
            h_tiles.push_back({ e, c0, std::min(c0 + J, cur + cnt), 0 });
        }
        cur += cnt;
    }
    const int ntj = (int) h_tiles.size();

    char * d_up = nullptr, * d_gate = nullptr;
    int * d_y = nullptr;
    int32_t * d_ids = nullptr;
    ggml_cuda_mm_id_tile_spec * d_tiles = nullptr;
    float * d_u = nullptr, * d_g = nullptr, * d_dst = nullptr;

    CK(cudaMalloc(&d_up,    h_up.size()));
    CK(cudaMalloc(&d_gate,  h_gate.size()));
    CK(cudaMalloc(&d_y,     h_y.size()));
    CK(cudaMalloc(&d_ids,   h_ids_dst.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_tiles, h_tiles.size() * sizeof(ggml_cuda_mm_id_tile_spec)));
    const size_t n_elem = (size_t) nrows * ncols_y;
    CK(cudaMalloc(&d_u,   n_elem * sizeof(float)));
    CK(cudaMalloc(&d_g,   n_elem * sizeof(float)));
    CK(cudaMalloc(&d_dst, n_elem * sizeof(float)));

    CK(cudaMemcpy(d_up,    h_up.data(),      h_up.size(),                                      cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gate,  h_gate.data(),    h_gate.size(),                                    cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_y,     h_y.data(),       h_y.size(),                                       cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ids,   h_ids_dst.data(), h_ids_dst.size() * sizeof(int32_t),               cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tiles, h_tiles.data(),   h_tiles.size() * sizeof(ggml_cuda_mm_id_tile_spec), cudaMemcpyHostToDevice));

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_cuda_mmq_config cfg = ggml_cuda_mmq_get_config(type, J, false, cc, GGML_PREC_Q8);
    const int nbytes_shared = (int) mmq_get_nbytes_shared(cfg, cc);
    const dim3 block_dims(32, cfg.nthreads / 32, 1);
    const dim3 grid_unfused(ntj, (nrows + cfg.I - 1) / cfg.I, 1);
    const dim3 grid_fused(ntj, (nrows + (cfg.I / 2) - 1) / (cfg.I / 2), 1);

    const uint3 blocks_fd = init_fastdiv_values(blocks_row);
    const uint3 ntj_fd    = init_fastdiv_values(ntj);
    const uint3 one_fd    = init_fastdiv_values(1);
    const int stride_ch_x = nrows * blocks_row;
    const int stride_ch_y = ncols_y * (K / QK8_1_MMQ) * (int) (sizeof(block_q8_1_mmq) / sizeof(int));

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    const int iters = 40;

    // Warmup
    for (int w = 0; w < 5; ++w) {
        mul_mat_q<type, J, false, GGML_PREC_Q8, true, true><<<grid_fused, block_dims, nbytes_shared>>>(
            d_up, d_gate, d_y, d_ids, d_tiles, d_dst, nullptr, nullptr,
            GGML_GLU_OP_SWIGLU, 0.0f, nullptr, nullptr,
            blocks_fd, nrows, ncols_y, blocks_row, ncols_y, nrows,
            one_fd, one_fd, stride_ch_x, stride_ch_y, (int) n_elem,
            one_fd, one_fd, n_exp * stride_ch_x, stride_ch_y, (int) n_elem,
            ntj_fd, make_uint3(0, 0, 0), false);
    }
    CK(cudaDeviceSynchronize());

    CK(cudaEventRecord(ev0));
    for (int it = 0; it < iters; ++it) {
        mul_mat_q<type, J, false, GGML_PREC_Q8, false, true><<<grid_unfused, block_dims, nbytes_shared>>>(
            d_up, nullptr, d_y, d_ids, d_tiles, d_u, nullptr, nullptr,
            GGML_GLU_OP_SWIGLU, 0.0f, nullptr, nullptr,
            blocks_fd, nrows, ncols_y, blocks_row, ncols_y, nrows,
            one_fd, one_fd, stride_ch_x, stride_ch_y, (int) n_elem,
            one_fd, one_fd, n_exp * stride_ch_x, stride_ch_y, (int) n_elem,
            ntj_fd, make_uint3(0, 0, 0), false);
        mul_mat_q<type, J, false, GGML_PREC_Q8, false, true><<<grid_unfused, block_dims, nbytes_shared>>>(
            d_gate, nullptr, d_y, d_ids, d_tiles, d_g, nullptr, nullptr,
            GGML_GLU_OP_SWIGLU, 0.0f, nullptr, nullptr,
            blocks_fd, nrows, ncols_y, blocks_row, ncols_y, nrows,
            one_fd, one_fd, stride_ch_x, stride_ch_y, (int) n_elem,
            one_fd, one_fd, n_exp * stride_ch_x, stride_ch_y, (int) n_elem,
            ntj_fd, make_uint3(0, 0, 0), false);
        k_ref_glu_f32<<<(int) ((n_elem + 255) / 256), 256>>>(d_g, d_u, d_dst, (int) n_elem, GGML_GLU_OP_SWIGLU, 0.0f);
    }
    CK(cudaEventRecord(ev1));
    CK(cudaEventSynchronize(ev1));
    float ms_unfused = 0.0f;
    CK(cudaEventElapsedTime(&ms_unfused, ev0, ev1));

    CK(cudaEventRecord(ev0));
    for (int it = 0; it < iters; ++it) {
        mul_mat_q<type, J, false, GGML_PREC_Q8, true, true><<<grid_fused, block_dims, nbytes_shared>>>(
            d_up, d_gate, d_y, d_ids, d_tiles, d_dst, nullptr, nullptr,
            GGML_GLU_OP_SWIGLU, 0.0f, nullptr, nullptr,
            blocks_fd, nrows, ncols_y, blocks_row, ncols_y, nrows,
            one_fd, one_fd, stride_ch_x, stride_ch_y, (int) n_elem,
            one_fd, one_fd, n_exp * stride_ch_x, stride_ch_y, (int) n_elem,
            ntj_fd, make_uint3(0, 0, 0), false);
    }
    CK(cudaEventRecord(ev1));
    CK(cudaEventSynchronize(ev1));
    float ms_fused = 0.0f;
    CK(cudaEventElapsedTime(&ms_fused, ev0, ev1));

    printf("BENCH [%-7s MoE b=448 E=256 top8 J=%2d] unfused=%.3f ms/layer  fused=%.3f ms/layer  speedup=%.3fx\n",
           label, J, ms_unfused / iters, ms_fused / iters, ms_unfused / ms_fused);

    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    CK(cudaFree(d_up));
    CK(cudaFree(d_gate));
    CK(cudaFree(d_y));
    CK(cudaFree(d_ids));
    CK(cudaFree(d_tiles));
    CK(cudaFree(d_u));
    CK(cudaFree(d_g));
    CK(cudaFree(d_dst));
}

// Negative NVFP4 (& unsupported types) non-MMA fused GLU routing verification under GGML_CUDA_SM52_MMQ=5 + GGML_CUDA_SM52_MMQ_FUSE_GLU=1
static void verify_nvfp4_non_mma_fusion_rejected() {
    setenv("GGML_CUDA_SM52_MMQ",          "5", 1);
    setenv("GGML_CUDA_SM52_MMQ_FUSE_GLU", "1", 1);
    const bool env_fuse = std::atoi(std::getenv("GGML_CUDA_SM52_MMQ_FUSE_GLU")) != 0;
    const int  env_mmq  = std::atoi(std::getenv("GGML_CUDA_SM52_MMQ"));
    if (!env_fuse || env_mmq != 5) {
        fprintf(stderr, "FAIL: env setup for GGML_CUDA_SM52_MMQ=5 + GGML_CUDA_SM52_MMQ_FUSE_GLU=1 failed\n");
        std::exit(1);
    }

    const int non_mma_ccs[] = { 500, 520, 530, 600, 610, 620, 700 };
    const ggml_type supported_dp4a_types[] = {
        GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
        GGML_TYPE_Q4_K,   GGML_TYPE_Q5_K,   GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
    };
    const ggml_type rejected_dp4a_types[] = {
        GGML_TYPE_NVFP4,  GGML_TYPE_MXFP4,  GGML_TYPE_Q4_0,   GGML_TYPE_Q4_1,
        GGML_TYPE_Q5_0,   GGML_TYPE_Q5_1,   GGML_TYPE_IQ1_S,  GGML_TYPE_IQ2_XXS,
        GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,  GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
    };

    // Full-tile geometry (nrows_x = 512 -> !ggml_cuda_mmq_needs_fallback(512))
    if (ggml_cuda_mmq_needs_fallback(512)) {
        fprintf(stderr, "FAIL: unexpected fallback for nrows_x=512\n");
        std::exit(1);
    }
    if (ggml_cuda_mmq_dp4a_fusion_supported(GGML_TYPE_NVFP4)) {
        fprintf(stderr, "FAIL: ggml_cuda_mmq_dp4a_fusion_supported accepted NVFP4!\n");
        std::exit(1);
    }

    for (int cc : non_mma_ccs) {
        for (ggml_type rt : rejected_dp4a_types) {
            if (ggml_cuda_mmq_fusion_type_arch_supported(rt, cc, /*sm52_fuse_glu=*/true, /*fuse_all_mma=*/true)) {
                fprintf(stderr, "FAIL: non-MMA cc=%d accepted unsupported fused GLU type=%d!\n", cc, (int) rt);
                std::exit(1);
            }
        }
        for (ggml_type st : supported_dp4a_types) {
            if (!ggml_cuda_mmq_fusion_type_arch_supported(st, cc, /*sm52_fuse_glu=*/true, /*fuse_all_mma=*/false)) {
                fprintf(stderr, "FAIL: non-MMA cc=%d rejected implemented DP4A fused GLU type=%d!\n", cc, (int) st);
                std::exit(1);
            }
            if (ggml_cuda_mmq_fusion_type_arch_supported(st, cc, /*sm52_fuse_glu=*/false, /*fuse_all_mma=*/true)) {
                fprintf(stderr, "FAIL: non-MMA cc=%d accepted fused GLU when GGML_CUDA_SM52_MMQ_FUSE_GLU=0!\n", cc);
                std::exit(1);
            }
        }
    }

    // Turing+ MMA (cc=750, 860, 1000): accepts NVFP4 iff turing_mma_available(cc) was compiled into this binary;
    // when compiled as -arch=sm_52 only, turing_mma_available(cc) is false (falls back to DP4A) and MUST reject NVFP4!
    for (int cc : { 750, 860, 1000 }) {
        const bool expect_nvfp4 = turing_mma_available(cc);
        if (ggml_cuda_mmq_fusion_type_arch_supported(GGML_TYPE_NVFP4, cc, /*sm52_fuse_glu=*/true, false) != expect_nvfp4) {
            fprintf(stderr, "FAIL: cc=%d NVFP4 fusion mismatch (expected %d)!\n", cc, (int) expect_nvfp4);
            std::exit(1);
        }
    }
    printf("PASS [NVFP4 negative routing]: NVFP4 & all unimplemented DP4A types strictly rejected on sm_50..sm_70\n");
}

// Ragged 17-expert MoE GLU test with empty experts, 1-token tails, multi-tile experts, non-contiguous ids_dst holes,
// and pre/post canary guard bands for compute-sanitizer bounds verification.
template <ggml_type type, int J>
static void run_ragged_moe_glu_test(const char * name, int K, int nrows) {
    static const int expert_counts[17] = { 0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 0, 3, 63, 64, 5 };
    constexpr int n_experts = 17;
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    const int blocks_per_row = K / qk;

    int ncols_y = 0;
    for (int e = 0; e < n_experts; ++e) ncols_y += expert_counts[e]; // 306 active routes
    const int ncols_dst = ncols_y + 19; // extra unrouted destination columns (must stay 0.0f untouched!)

    std::vector<char> h_up, h_gate;
    fill_quantized_weights<type>(h_up,   nrows, K, n_experts, false);
    fill_quantized_weights<type>(h_gate, nrows, K, n_experts, false);

    std::vector<uint8_t> h_y;
    build_q8_1_mmq_y(h_y, type, ncols_y, K);

    // Scatter active routes across [0, ncols_dst) leaving deterministic holes to verify untouched columns
    std::vector<int32_t> perm(ncols_dst);
    for (int c = 0; c < ncols_dst; ++c) perm[c] = (c * 13 + 5) % ncols_dst;
    std::vector<int32_t> h_ids_dst(ncols_y);
    for (int c = 0; c < ncols_y; ++c) h_ids_dst[c] = perm[c];

    std::vector<ggml_cuda_mm_id_tile_spec> h_tiles;
    int cur = 0;
    for (int e = 0; e < n_experts; ++e) {
        const int cnt = expert_counts[e];
        if (cnt == 0) {
            h_tiles.push_back({ e, cur, cur, 0 });
            continue;
        }
        for (int c0 = cur; c0 < cur + cnt; c0 += J) {
            h_tiles.push_back({ e, c0, std::min(c0 + J, cur + cnt), 0 });
        }
        cur += cnt;
    }
    const int ntj = (int) h_tiles.size();

    char * d_up = nullptr, * d_gate = nullptr;
    int * d_y = nullptr;
    int32_t * d_ids_dst = nullptr;
    ggml_cuda_mm_id_tile_spec * d_tiles = nullptr;
    constexpr size_t guard = 256;
    const size_t n_elem_dst = (size_t) nrows * ncols_dst;
    float * d_up_raw = nullptr, * d_gate_raw = nullptr, * d_ref_raw = nullptr, * d_fused_raw = nullptr;

    CK(cudaMalloc(&d_up,        h_up.size()));
    CK(cudaMalloc(&d_gate,      h_gate.size()));
    CK(cudaMalloc(&d_y,         h_y.size()));
    CK(cudaMalloc(&d_ids_dst,   h_ids_dst.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_tiles,     h_tiles.size() * sizeof(ggml_cuda_mm_id_tile_spec)));
    CK(cudaMalloc(&d_up_raw,    (n_elem_dst + 2 * guard) * sizeof(float)));
    CK(cudaMalloc(&d_gate_raw,  (n_elem_dst + 2 * guard) * sizeof(float)));
    CK(cudaMalloc(&d_ref_raw,   (n_elem_dst + 2 * guard) * sizeof(float)));
    CK(cudaMalloc(&d_fused_raw, (n_elem_dst + 2 * guard) * sizeof(float)));

    CK(cudaMemcpy(d_up,      h_up.data(),      h_up.size(),                                      cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gate,    h_gate.data(),    h_gate.size(),                                    cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_y,       h_y.data(),       h_y.size(),                                       cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ids_dst, h_ids_dst.data(), h_ids_dst.size() * sizeof(int32_t),               cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tiles,   h_tiles.data(),   h_tiles.size() * sizeof(ggml_cuda_mm_id_tile_spec), cudaMemcpyHostToDevice));

    std::vector<float> h_init(n_elem_dst + 2 * guard, -7777.0f);
    for (size_t i = 0; i < n_elem_dst; ++i) h_init[guard + i] = 0.0f;
    CK(cudaMemcpy(d_up_raw,    h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gate_raw,  h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ref_raw,   h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_fused_raw, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice));

    float * d_out_up    = d_up_raw    + guard;
    float * d_out_gate  = d_gate_raw  + guard;
    float * d_out_ref   = d_ref_raw   + guard;
    float * d_out_fused = d_fused_raw + guard;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_cuda_mmq_config cfg = ggml_cuda_mmq_get_config(type, J, false, cc, GGML_PREC_Q8);
    const int nbytes_shared = (int) mmq_get_nbytes_shared(cfg, cc);
    const dim3 block_dims(32, cfg.nthreads / 32, 1);
    const uint3 blocks_fd = init_fastdiv_values(blocks_per_row);
    const uint3 ntj_fd    = init_fastdiv_values(ntj);
    const uint3 one_fd    = init_fastdiv_values(1);
    const int stride_ch_x = nrows * blocks_per_row;
    const int stride_ch_y = ncols_y * (K / QK8_1_MMQ) * (int) (sizeof(block_q8_1_mmq) / sizeof(int));

    const dim3 grid_unfused(ntj, (nrows + cfg.I - 1) / cfg.I, 1);
    mul_mat_q<type, J, false, GGML_PREC_Q8, false, true><<<grid_unfused, block_dims, nbytes_shared>>>(
        d_up, nullptr, d_y, d_ids_dst, d_tiles, d_out_up, nullptr, nullptr,
        GGML_GLU_OP_SWIGLU, 0.0f, nullptr, nullptr,
        blocks_fd, nrows, ncols_dst, blocks_per_row, ncols_y, nrows,
        one_fd, one_fd, stride_ch_x, stride_ch_y, (int) n_elem_dst,
        one_fd, one_fd, n_experts * stride_ch_x, stride_ch_y, (int) n_elem_dst,
        ntj_fd, make_uint3(0, 0, 0), false);
    mul_mat_q<type, J, false, GGML_PREC_Q8, false, true><<<grid_unfused, block_dims, nbytes_shared>>>(
        d_gate, nullptr, d_y, d_ids_dst, d_tiles, d_out_gate, nullptr, nullptr,
        GGML_GLU_OP_SWIGLU, 0.0f, nullptr, nullptr,
        blocks_fd, nrows, ncols_dst, blocks_per_row, ncols_y, nrows,
        one_fd, one_fd, stride_ch_x, stride_ch_y, (int) n_elem_dst,
        one_fd, one_fd, n_experts * stride_ch_x, stride_ch_y, (int) n_elem_dst,
        ntj_fd, make_uint3(0, 0, 0), false);
    k_ref_glu_f32<<<(int) ((n_elem_dst + 255) / 256), 256>>>(d_out_gate, d_out_up, d_out_ref, (int) n_elem_dst, GGML_GLU_OP_SWIGLU, 0.0f);

    const int I_dst = cfg.I / 2;
    const dim3 grid_fused(ntj, (nrows + I_dst - 1) / I_dst, 1);
    mul_mat_q<type, J, false, GGML_PREC_Q8, true, true><<<grid_fused, block_dims, nbytes_shared>>>(
        d_up, d_gate, d_y, d_ids_dst, d_tiles, d_out_fused, nullptr, nullptr,
        GGML_GLU_OP_SWIGLU, 0.0f, nullptr, nullptr,
        blocks_fd, nrows, ncols_dst, blocks_per_row, ncols_y, nrows,
        one_fd, one_fd, stride_ch_x, stride_ch_y, (int) n_elem_dst,
        one_fd, one_fd, n_experts * stride_ch_x, stride_ch_y, (int) n_elem_dst,
        ntj_fd, make_uint3(0, 0, 0), false);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    std::vector<float> h_ref_full(n_elem_dst + 2 * guard), h_fus_full(n_elem_dst + 2 * guard);
    CK(cudaMemcpy(h_ref_full.data(), d_ref_raw,   h_ref_full.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_fus_full.data(), d_fused_raw, h_fus_full.size() * sizeof(float), cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < guard; ++i) {
        if (h_fus_full[i] != -7777.0f || h_fus_full[guard + n_elem_dst + i] != -7777.0f) {
            fprintf(stderr, "FAIL [ragged %s J=%d]: canary guard corrupted at %zu!\n", name, J, i);
            std::exit(1);
        }
    }
    if (std::memcmp(h_ref_full.data() + guard, h_fus_full.data() + guard, n_elem_dst * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL [ragged %s J=%d nrows=%d]: output mismatch vs unfused!\n", name, J, nrows);
        std::exit(1);
    }
    printf("PASS [ragged %-7s J=%2d E=17 routes=306 nrows=%d] 0-ULP bit-exact + guard canaries intact\n", name, J, nrows);

    CK(cudaFree(d_up)); CK(cudaFree(d_gate)); CK(cudaFree(d_y)); CK(cudaFree(d_ids_dst)); CK(cudaFree(d_tiles));
    CK(cudaFree(d_up_raw)); CK(cudaFree(d_gate_raw)); CK(cudaFree(d_ref_raw)); CK(cudaFree(d_fused_raw));
}

int main(int argc, char ** argv) {
    bool run_bench    = false;
    bool routing_only = false;
    const char * dump_path = nullptr;
    const char * cmp_path  = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            run_bench = true;
        } else if (std::strcmp(argv[i], "--routing-only") == 0) {
            routing_only = true;
        } else if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump_path = argv[++i];
        } else if (std::strcmp(argv[i], "--cmp") == 0 && i + 1 < argc) {
            cmp_path = argv[++i];
        }
    }

    std::vector<float> acc;

    // 0. Negative NVFP4 (& unimplemented DP4A types) non-MMA fused GLU routing check
    verify_nvfp4_non_mma_fusion_rejected();
    if (routing_only) {
        return 0;
    }

    // 1. IQ4_NL (91 MoE tensors in GSQ-RCO-Q4_K_S) across J=8, 16, 24, 32, 64 (dense + MoE + GEGLU + clamped SWIGLU)
    run_fused_and_unfused_test<GGML_TYPE_IQ4_NL,  8>("IQ4_NL", 512, 256, 21, true,  false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);
    run_fused_and_unfused_test<GGML_TYPE_IQ4_NL, 16>("IQ4_NL", 512, 512, 53, true,  false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);
    run_fused_and_unfused_test<GGML_TYPE_IQ4_NL, 24>("IQ4_NL", 512, 256, 48, false, false, GGML_GLU_OP_GEGLU,  0.0f, &acc);
    run_fused_and_unfused_test<GGML_TYPE_IQ4_NL, 32>("IQ4_NL", 512, 256, 64, false, false, GGML_GLU_OP_SWIGLU, 7.0f, &acc);
    run_fused_and_unfused_test<GGML_TYPE_IQ4_NL, 40>("IQ4_NL", 512, 256, 75, false, false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);
    run_fused_and_unfused_test<GGML_TYPE_IQ4_NL, 48>("IQ4_NL", 512, 256, 91, false, false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);
    run_fused_and_unfused_test<GGML_TYPE_IQ4_NL, 64>("IQ4_NL", 512, 256, 96, false, false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);

    // 2. Q4_K (20 MoE tensors in GSQ-RCO-Q4_K_S) across J=8, 16, 32, 64
    run_fused_and_unfused_test<GGML_TYPE_Q4_K,  8>("Q4_K", 512, 256, 19, true,  false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);
    run_fused_and_unfused_test<GGML_TYPE_Q4_K, 16>("Q4_K", 512, 512, 55, true,  false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);
    run_fused_and_unfused_test<GGML_TYPE_Q4_K, 32>("Q4_K", 512, 256, 64, false, false, GGML_GLU_OP_REGLU,  0.0f, &acc);
    run_fused_and_unfused_test<GGML_TYPE_Q4_K, 64>("Q4_K", 512, 256, 80, false, false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);

    // 3. Q3_K (8 MoE tensors in GSQ-RCO-Q4_K_S) across J=8, 16, 32, 64
    run_fused_and_unfused_test<GGML_TYPE_Q3_K,  8>("Q3_K", 512, 256, 23, true,  false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);
    run_fused_and_unfused_test<GGML_TYPE_Q3_K, 16>("Q3_K", 512, 512, 51, true,  false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);
    run_fused_and_unfused_test<GGML_TYPE_Q3_K, 64>("Q3_K", 512, 256, 64, false, false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);

    // 4. Q2_K (newly added sm_52 hoisted PRMT+XMAD unpack + NJ<=4 sub-tiling, blk.0 MoE) across J=8, 16, 32, 64
    run_fused_and_unfused_test<GGML_TYPE_Q2_K,  8>("Q2_K", 512, 256, 22, true,  false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);
    run_fused_and_unfused_test<GGML_TYPE_Q2_K, 16>("Q2_K", 512, 512, 57, true,  false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);
    run_fused_and_unfused_test<GGML_TYPE_Q2_K, 32>("Q2_K", 512, 256, 64, false, false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);
    run_fused_and_unfused_test<GGML_TYPE_Q2_K, 64>("Q2_K", 512, 256, 80, false, false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);

    // 5. Q5_K & Q6_K across J=16, 64
    run_fused_and_unfused_test<GGML_TYPE_Q5_K, 16>("Q5_K", 512, 256, 37, true,  false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);
    run_fused_and_unfused_test<GGML_TYPE_Q5_K, 64>("Q5_K", 512, 256, 64, false, false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);
    run_fused_and_unfused_test<GGML_TYPE_Q6_K, 16>("Q6_K", 512, 256, 39, true,  false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);
    run_fused_and_unfused_test<GGML_TYPE_Q6_K, 64>("Q6_K", 512, 256, 64, false, false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);

    // 6. Q8_0 (360 tensors in GSQ-RCO-Q4_K_S: dense shexp, attn, GDN) standard + planar_x across J=16, 64
    run_fused_and_unfused_test<GGML_TYPE_Q8_0, 16>("Q8_0", 512, 256, 41, true,  false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);
    run_fused_and_unfused_test<GGML_TYPE_Q8_0, 16>("Q8_0", 512, 256, 41, true,  true,  GGML_GLU_OP_SWIGLU, 0.0f, &acc);
    run_fused_and_unfused_test<GGML_TYPE_Q8_0, 64>("Q8_0", 512, 512, 96, false, false, GGML_GLU_OP_SWIGLU, 0.0f, &acc);

    // 7. Ragged 17-expert MoE GLU shapes (0/1/2/7/8/9/15/16/17/31/32/33/63/64-token tails + unrouted holes + canary guards)
    run_ragged_moe_glu_test<GGML_TYPE_IQ4_NL,  8>("IQ4_NL", 512, 128);
    run_ragged_moe_glu_test<GGML_TYPE_IQ4_NL, 16>("IQ4_NL", 512, 384);
    run_ragged_moe_glu_test<GGML_TYPE_Q4_K,   16>("Q4_K",   512, 384);
    run_ragged_moe_glu_test<GGML_TYPE_Q4_K,   32>("Q4_K",   512, 256);
    run_ragged_moe_glu_test<GGML_TYPE_Q2_K,   16>("Q2_K",   512, 256);
    run_ragged_moe_glu_test<GGML_TYPE_Q3_K,   16>("Q3_K",   512, 256);
    run_ragged_moe_glu_test<GGML_TYPE_Q8_0,   16>("Q8_0",   512, 256);

    if (dump_path) {
        FILE * fp = std::fopen(dump_path, "wb");
        if (!fp || std::fwrite(acc.data(), sizeof(float), acc.size(), fp) != acc.size()) {
            fprintf(stderr, "Failed to dump %zu floats to %s\n", acc.size(), dump_path);
            return 2;
        }
        std::fclose(fp);
        printf("DUMPED %zu floats to %s\n", acc.size(), dump_path);
    }

    if (cmp_path) {
        FILE * fp = std::fopen(cmp_path, "rb");
        std::vector<float> ref(acc.size());
        if (!fp || std::fread(ref.data(), sizeof(float), ref.size(), fp) != ref.size()) {
            fprintf(stderr, "Failed to read %zu reference floats from %s\n", ref.size(), cmp_path);
            return 2;
        }
        std::fclose(fp);
        int hoist_diffs = 0;
        for (size_t i = 0; i < acc.size(); ++i) {
            if (std::memcmp(&ref[i], &acc[i], sizeof(float)) != 0) {
                if (hoist_diffs < 5) {
                    fprintf(stderr, "HOIST MISMATCH idx=%zu nohoist=%.8g hoist=%.8g\n", i, ref[i], acc[i]);
                }
                hoist_diffs++;
            }
        }
        if (hoist_diffs != 0) {
            fprintf(stderr, "FAIL: %d / %zu bit mismatches between hoisted and unhoisted sm_52 vec_dot!\n", hoist_diffs, acc.size());
            return 1;
        }
        printf("PASS [HOIST vs NO_HOIST]: 0-ULP bit-exact across all %zu output elements!\n", acc.size());
    }

    if (run_bench) {
        bench_moe_448<GGML_TYPE_IQ4_NL, 16>("IQ4_NL");
        bench_moe_448<GGML_TYPE_Q4_K,   16>("Q4_K");
        bench_moe_448<GGML_TYPE_Q8_0,   16>("Q8_0");
    }

    printf("ALL R28C-1 MMQ HOIST + FUSED GLU TESTS PASSED!\n");
    return 0;
}
