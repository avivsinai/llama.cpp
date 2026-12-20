// Standalone bit-exactness, compute-sanitizer, and microbenchmark harness for r28c-2:
// sm_52 multi-warp chunk-staged Gated DeltaNet prefill kernel (gated_delta_net_cuda_sm52_chunk, GGML_CUDA_SM52_GDN_CHUNK=1).
//
// Compile:
//   F="-arch=sm_52 -O3 -use_fast_math -extended-lambda -std=c++17 -DGGML_USE_CUDA -Iggml/include -Iggml/src -Iggml/src/ggml-cuda -Xlinker --unresolved-symbols=ignore-in-object-files"
//   nvcc $F test_r28c_gdn_chunk.cu -o test_r28c_gdn_chunk
// Run on idle GPU (e.g. GPU 2):
//   CUDA_VISIBLE_DEVICES=2 compute-sanitizer --tool memcheck ./test_r28c_gdn_chunk
//   CUDA_VISIBLE_DEVICES=2 compute-sanitizer --tool synccheck ./test_r28c_gdn_chunk
//   CUDA_VISIBLE_DEVICES=2 ./test_r28c_gdn_chunk --bench

#include "gated_delta_net.cu"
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

static uint64_t gdn_rng = 0xCAFEBABE12345678ULL;
static float gdn_rnd() {
    gdn_rng ^= gdn_rng << 13; gdn_rng ^= gdn_rng >> 7; gdn_rng ^= gdn_rng << 17;
    return ((int32_t)(gdn_rng & 0xFFFF) - 32768) / 32768.0f;
}

template <bool keep_rs_t, bool replay, bool prologue>
static void verify_gdn_case(int64_t n_tokens, int n_rep_val, bool rep_keep_val, bool with_rep_stores, bool run_bench) {
    constexpr int64_t S_v    = 128;
    constexpr int64_t H      = 32;
    constexpr int64_t neqk1  = 16;
    constexpr int64_t n_seqs = 1;
    constexpr int     K      = 5;
    const float       scale  = 1.0f / sqrtf(128.0f);

    const int64_t sq1 = S_v, sq2 = S_v * neqk1, sq3 = sq2 * n_tokens;
    const int64_t sv1 = S_v, sv2 = S_v * H,     sv3 = sv2 * n_tokens;
    const int64_t sb1 = 1,   sb2 = H,           sb3 = H * n_tokens;
    const int64_t state_elems = H * S_v * S_v;
    const int64_t out_slots   = keep_rs_t ? K : 1;
    const int64_t slot_stride = S_v * S_v; // per-slot stride inside head, or full H*S_v*S_v: use H*S_v*S_v so slots never overlap!
    const int64_t full_slot_stride = H * S_v * S_v;

    std::vector<float> h_q((size_t) sq3 * n_seqs), h_k((size_t) sq3 * n_seqs), h_v((size_t) sv3 * n_seqs);
    std::vector<float> h_g((size_t) sb3 * n_seqs), h_b((size_t) sb3 * n_seqs), h_s((size_t) state_elems * n_seqs);
    std::vector<float> h_dt(H), h_a(H);

    for (auto & x : h_q) x = gdn_rnd();
    for (auto & x : h_k) x = gdn_rnd();
    for (auto & x : h_v) x = gdn_rnd();
    for (size_t i = 0; i < h_g.size(); ++i) {
        // Exercise both alpha > 20.0f linear branch and log1pf(expf(alpha)) branch!
        h_g[i] = prologue ? ((i % 17 == 0) ? 25.0f : 2.0f * gdn_rnd()) : (-0.2f * fabsf(gdn_rnd()));
    }
    for (auto & x : h_b) x = prologue ? (3.0f * gdn_rnd()) : (0.5f * fabsf(gdn_rnd()));
    for (auto & x : h_s) x = 0.1f * gdn_rnd();
    for (int h = 0; h < H; ++h) {
        h_dt[h] = 0.2f * gdn_rnd();
        h_a[h]  = -0.15f - 0.1f * fabsf(gdn_rnd());
    }

    float *d_q, *d_k, *d_v, *d_g, *d_b, *d_s, *d_dt, *d_a;
    float *d_dst_ref, *d_dst_chk, *d_st_ref, *d_st_chk;
    CK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
    CK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
    CK(cudaMalloc(&d_g, h_g.size() * sizeof(float)));
    CK(cudaMalloc(&d_b, h_b.size() * sizeof(float)));
    CK(cudaMalloc(&d_s, h_s.size() * sizeof(float)));
    CK(cudaMalloc(&d_dt, H * sizeof(float)));
    CK(cudaMalloc(&d_a,  H * sizeof(float)));
    CK(cudaMalloc(&d_dst_ref, h_v.size() * sizeof(float)));
    CK(cudaMalloc(&d_dst_chk, h_v.size() * sizeof(float)));
    CK(cudaMalloc(&d_st_ref,  (size_t) out_slots * full_slot_stride * sizeof(float)));
    CK(cudaMalloc(&d_st_chk,  (size_t) out_slots * full_slot_stride * sizeof(float)));

    CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_g, h_g.data(), h_g.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s, h_s.data(), h_s.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dt, h_dt.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_a,  h_a.data(),  H * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_st_ref, 0x5A, (size_t) out_slots * full_slot_stride * sizeof(float)));
    CK(cudaMemset(d_st_chk, 0x5A, (size_t) out_slots * full_slot_stride * sizeof(float)));

    gdn_replay_args rep_ref{}, rep_chk{};
    rep_ref.dt       = d_dt;
    rep_ref.a        = d_a;
    rep_ref.eps      = 1e-6f;
    rep_ref.qk_scale = 1.0f / sqrtf(128.0f);
    rep_chk          = rep_ref;

    int32_t *d_nrep = nullptr;
    float *d_pk = nullptr, *d_pv = nullptr, *d_pgb = nullptr;
    float *d_rst_ref[4] = {}, *d_rst_chk[4] = {};
    size_t rst_bytes[4] = {};

    if constexpr (replay) {
        const int n_pend = std::max(n_rep_val, 24);
        std::vector<int32_t> h_nrep = { n_rep_val };
        std::vector<float> h_pk((size_t) n_pend * neqk1 * S_v);
        std::vector<float> h_pv((size_t) n_pend * H * S_v);
        std::vector<float> h_pgb((size_t) 2 * n_pend * H);
        for (auto & x : h_pk) x = gdn_rnd();
        for (auto & x : h_pv) x = gdn_rnd();
        for (int t = 0; t < n_pend; ++t) {
            for (int h = 0; h < H; ++h) {
                h_pgb[t * H + h]              = -0.2f * fabsf(gdn_rnd());
                h_pgb[(n_pend + t) * H + h]   = 0.4f * fabsf(gdn_rnd());
            }
        }
        CK(cudaMalloc(&d_nrep, sizeof(int32_t)));
        CK(cudaMalloc(&d_pk,  h_pk.size()  * sizeof(float)));
        CK(cudaMalloc(&d_pv,  h_pv.size()  * sizeof(float)));
        CK(cudaMalloc(&d_pgb, h_pgb.size() * sizeof(float)));
        CK(cudaMemcpy(d_nrep, h_nrep.data(), sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pk,  h_pk.data(),  h_pk.size()  * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pv,  h_pv.data(),  h_pv.size()  * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pgb, h_pgb.data(), h_pgb.size() * sizeof(float), cudaMemcpyHostToDevice));

        rep_ref.n_rep  = d_nrep;
        rep_ref.n_pend = n_pend;
        rep_ref.keep   = rep_keep_val ? 1 : 0;
        rep_ref.pk     = d_pk;  rep_ref.sk1 = S_v; rep_ref.sk2 = neqk1 * S_v; rep_ref.sk3 = n_pend * neqk1 * S_v;
        rep_ref.pv     = d_pv;  rep_ref.sv1 = S_v; rep_ref.sv2 = H * S_v;     rep_ref.sv3 = n_pend * H * S_v;
        rep_ref.pgb    = d_pgb; rep_ref.sg1 = 1;   rep_ref.sg2 = H;           rep_ref.sg3 = 2 * n_pend * H;
        rep_chk        = rep_ref;

        if (with_rep_stores) {
            rst_bytes[0] = (size_t) n_tokens * neqk1 * S_v * sizeof(float);
            rst_bytes[1] = (size_t) n_tokens * H * S_v * sizeof(float);
            rst_bytes[2] = (size_t) n_tokens * H * sizeof(float);
            rst_bytes[3] = (size_t) n_tokens * H * sizeof(float);
            for (int m = 0; m < 4; ++m) {
                CK(cudaMalloc(&d_rst_ref[m], rst_bytes[m]));
                CK(cudaMalloc(&d_rst_chk[m], rst_bytes[m]));
                CK(cudaMemset(d_rst_ref[m], 0x3C, rst_bytes[m]));
                CK(cudaMemset(d_rst_chk[m], 0x3C, rst_bytes[m]));
                rep_ref.st[m] = d_rst_ref[m];
                rep_chk.st[m] = d_rst_chk[m];
            }
            rep_ref.st2[0] = neqk1 * S_v; rep_ref.st3[0] = n_tokens * neqk1 * S_v;
            rep_ref.st2[1] = H * S_v;     rep_ref.st3[1] = n_tokens * H * S_v;
            rep_ref.st2[2] = H;           rep_ref.st3[2] = n_tokens * H;
            rep_ref.st2[3] = H;           rep_ref.st3[3] = n_tokens * H;
            for (int m = 0; m < 4; ++m) { rep_chk.st2[m] = rep_ref.st2[m]; rep_chk.st3[m] = rep_ref.st3[m]; }
        }
    }

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(1);
    const dim3  grid(H, n_seqs, 8);
    const dim3  block(32, 8, 1);

    gated_delta_net_cuda_sm52_f4<keep_rs_t, replay, prologue><<<grid, block>>>(
        d_q, d_k, d_v, d_g, d_b, d_s, d_dst_ref, d_st_ref, H,
        n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
        neqk1_magic, rq3_magic, scale, full_slot_stride, K, rep_ref);

    gated_delta_net_cuda_sm52_chunk<keep_rs_t, replay, prologue><<<grid, block>>>(
        d_q, d_k, d_v, d_g, d_b, d_s, d_dst_chk, d_st_chk, H,
        n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
        neqk1_magic, rq3_magic, scale, full_slot_stride, K, rep_chk);

    CK(cudaDeviceSynchronize());

    std::vector<float> out_ref(h_v.size()), out_chk(h_v.size());
    std::vector<float> st_ref((size_t) out_slots * full_slot_stride), st_chk((size_t) out_slots * full_slot_stride);
    CK(cudaMemcpy(out_ref.data(), d_dst_ref, out_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_chk.data(), d_dst_chk, out_chk.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(st_ref.data(),  d_st_ref,  st_ref.size()  * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(st_chk.data(),  d_st_chk,  st_chk.size()  * sizeof(float), cudaMemcpyDeviceToHost));

    if (std::memcmp(out_ref.data(), out_chk.data(), out_ref.size() * sizeof(float)) != 0 ||
        std::memcmp(st_ref.data(),  st_chk.data(),  st_ref.size()  * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: 0-bit-diff check failed at n_tokens=%lld keep_rs=%d replay=%d prologue=%d\n",
                (long long) n_tokens, (int) keep_rs_t, (int) replay, (int) prologue);
        exit(1);
    }
    if constexpr (replay) {
        if (with_rep_stores) {
            for (int m = 0; m < 4; ++m) {
                std::vector<uint8_t> b_ref(rst_bytes[m]), b_chk(rst_bytes[m]);
                CK(cudaMemcpy(b_ref.data(), d_rst_ref[m], rst_bytes[m], cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(b_chk.data(), d_rst_chk[m], rst_bytes[m], cudaMemcpyDeviceToHost));
                if (b_ref != b_chk) {
                    fprintf(stderr, "FAIL: rep.st[%d] mismatch at n_tokens=%lld\n", m, (long long) n_tokens);
                    exit(1);
                }
            }
        }
    }
    printf("PASS [0-bit-diff]: n_tokens=%3lld keep_rs=%d replay=%d(n_rep=%d,st=%d) prologue=%d\n",
           (long long) n_tokens, (int) keep_rs_t, (int) replay, n_rep_val, (int) with_rep_stores, (int) prologue);

    if (run_bench && n_tokens == 448 && prologue && !keep_rs_t) {
        const int iters = 200;
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        for (int w = 0; w < 15; ++w) {
            gated_delta_net_cuda_sm52_f4<keep_rs_t, replay, prologue><<<grid, block>>>(
                d_q, d_k, d_v, d_g, d_b, d_s, d_dst_ref, d_st_ref, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                neqk1_magic, rq3_magic, scale, full_slot_stride, K, rep_ref);
            gated_delta_net_cuda_sm52_chunk<keep_rs_t, replay, prologue><<<grid, block>>>(
                d_q, d_k, d_v, d_g, d_b, d_s, d_dst_chk, d_st_chk, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                neqk1_magic, rq3_magic, scale, full_slot_stride, K, rep_chk);
        }
        CK(cudaDeviceSynchronize());

        CK(cudaEventRecord(e0));
        for (int it = 0; it < iters; ++it) {
            gated_delta_net_cuda_sm52_f4<keep_rs_t, replay, prologue><<<grid, block>>>(
                d_q, d_k, d_v, d_g, d_b, d_s, d_dst_ref, d_st_ref, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                neqk1_magic, rq3_magic, scale, full_slot_stride, K, rep_ref);
        }
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms_f4 = 0.0f; CK(cudaEventElapsedTime(&ms_f4, e0, e1));

        CK(cudaEventRecord(e0));
        for (int it = 0; it < iters; ++it) {
            gated_delta_net_cuda_sm52_chunk<keep_rs_t, replay, prologue><<<grid, block>>>(
                d_q, d_k, d_v, d_g, d_b, d_s, d_dst_chk, d_st_chk, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                neqk1_magic, rq3_magic, scale, full_slot_stride, K, rep_chk);
        }
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms_chk = 0.0f; CK(cudaEventElapsedTime(&ms_chk, e0, e1));

        printf("BENCH GDN (H=32, S_v=128, n_tokens=448, replay=%d, prologue=1): sm52_f4=%.3f ms/layer (%.2f ms/30L) vs sm52_chunk=%.3f ms/layer (%.2f ms/30L) [%.2fx]\n",
               (int) replay, ms_f4 / iters, 30.0f * ms_f4 / iters, ms_chk / iters, 30.0f * ms_chk / iters, ms_f4 / ms_chk);
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    }

    if (d_nrep) { CK(cudaFree(d_nrep)); CK(cudaFree(d_pk)); CK(cudaFree(d_pv)); CK(cudaFree(d_pgb)); }
    for (int m = 0; m < 4; ++m) { if (d_rst_ref[m]) { CK(cudaFree(d_rst_ref[m])); CK(cudaFree(d_rst_chk[m])); } }
    CK(cudaFree(d_q)); CK(cudaFree(d_k)); CK(cudaFree(d_v)); CK(cudaFree(d_g)); CK(cudaFree(d_b)); CK(cudaFree(d_s));
    CK(cudaFree(d_dt)); CK(cudaFree(d_a)); CK(cudaFree(d_dst_ref)); CK(cudaFree(d_dst_chk)); CK(cudaFree(d_st_ref)); CK(cudaFree(d_st_chk));
}

int main(int argc, char ** argv) {
    const bool bench = (argc > 1 && std::strcmp(argv[1], "--bench") == 0);
    // Exhaustive chunk boundary & tail matrix: T = 8, 15, 16, 17, 31, 32, 33 across non-prologue, prologue,
    // saved-state (keep_rs_t=true), and partial speculative replay (with and without intermediate snapshot stores).
    for (int64_t T : { 8LL, 15LL, 16LL, 17LL, 31LL, 32LL, 33LL }) {
        verify_gdn_case<false, false, false>(T, 0,  false, false, false);
        verify_gdn_case<false, false, true >(T, 0,  false, false, false);
        verify_gdn_case<true,  false, false>(T, 0,  false, false, false);
        verify_gdn_case<false, true,  false>(T, 3,  false, true,  false);
        verify_gdn_case<false, true,  true >(T, 3,  true,  true,  false);
        verify_gdn_case<false, true,  true >(T, 18, false, false, false);
    }
    verify_gdn_case<false, false, true >(448, 0, false, false, bench);
    verify_gdn_case<false, false, true >(449, 0, false, false, false);
    verify_gdn_case<false, true,  true >(448, 0, false, true,  bench);
    printf("ALL test_r28c_gdn_chunk checks PASSED!\n");
    return 0;
}
