// Bit-exactness test for GGML_CUDA_SM52_INDEXER_T4: lightning_indexer_kernel_tile<4> vs <8> (and vs vec).
// Build (from repo root, on a box with nvcc; runs on any GPU, intended for yedid2 GPU2/3 off-prod):
//   nvcc -arch=sm_52 -use_fast_math -extended-lambda -std=c++17 -DGGML_USE_CUDA -Iggml/include -Iggml/src \
//        -Iggml/src/ggml-cuda test_r28a_indexer.cu -o test_r28a_indexer -Xlinker --unresolved-symbols=ignore-all
// Run: CUDA_VISIBLE_DEVICES=2 ./test_r28a_indexer ; compute-sanitizer --tool memcheck|synccheck ./test_r28a_indexer --quick
//
// Contract checked:
//   T4 == T8 tile kernel BIT-FOR-BIT (same per key head/element fmaf order) for every n_batch 1..9, masks, tails.
//   T4 top-k indices (ties broken by lowest index) == T8 top-k indices.
//   T4 vs the vec kernel (the production path for n_batch<8 when T4=0) is only reported: the vec kernel uses a
//   warp-shuffle reduction, a different fp32 summation order, so it can differ by ulps (NOT expected bit-exact).
#include "lightning-indexer.cu"
#include <vector>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(2); } } while (0)

static constexpr int NE = 128, NH = 4, WARPS = 8, KVB = 64;
static uint64_t rng_s = 88172645463325252ull;
static uint32_t rnd() { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 7; rng_s ^= rng_s << 17; return (uint32_t) (rng_s >> 16); }
static float frnd() { return (float) (rnd() % 2001) / 1000.0f - 1.0f; }

struct Case { int n_batch, n_stream, n_kv, mask_kind; bool ties; };

static std::vector<int> topk(const float * s, int n, int k) {
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    k = std::min(k, n);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        uint32_t ua, ub; memcpy(&ua, s + a, 4); memcpy(&ub, s + b, 4);
        if (s[a] != s[b]) return s[a] > s[b];
        return a < b;
    });
    idx.resize(k);
    return idx;
}

static bool run(const Case & c, bool verbose) {
    const int nb = c.n_batch, ns = c.n_stream, nkv = c.n_kv;
    // layouts: Q [NE][NH][nb][ns] f32, K [NE][1][nkv][ns] f16, W [NH][nb][1][ns] f32, M [nkv][nb][ns] f16 (nem3 = ns)
    std::vector<float>  q((size_t) NE*NH*nb*ns), w((size_t) NH*nb*ns);
    std::vector<half>   k((size_t) NE*nkv*ns), m((size_t) nkv*nb*ns);
    for (auto & x : q) x = frnd();
    for (auto & x : w) x = frnd();
    for (auto & x : k) x = __float2half(c.ties ? (float) (rnd() % 3) - 1.0f : frnd());
    if (c.ties) { // duplicate keys so that exactly equal scores exist
        for (int s = 0; s < ns; ++s) for (int i = 1; i < nkv; i += 2) memcpy(&k[((size_t) s*nkv + i)*NE], &k[((size_t) s*nkv + i - 1)*NE], NE*sizeof(half));
        for (auto & x : q) x = (float) (int) (x*4)/4.0f;
        for (auto & x : w) x = (float) (int) (x*4)/4.0f;
    }
    const half ninf = __float2half(-INFINITY), zero = __float2half(0.0f);
    for (int s = 0; s < ns; ++s) for (int b = 0; b < nb; ++b) for (int i = 0; i < nkv; ++i) {
        bool ok = true;
        switch (c.mask_kind) {
            case 0: ok = true; break;                                       // no mask
            case 1: ok = i <= nkv - nb + b; break;                          // causal, one new token per row
            case 2: ok = (i % 3 != 0) && i <= nkv - nb + b; break;         // causal + stride
            case 3: ok = ((i / 7 + s) % 2 == 0) && i < nkv - (nb - b); break; // sequence-id like blocks + partial pool
            case 4: ok = i < (nkv * (b + 1)) / (nb + 1); break;            // ragged per-row bound
        }
        m[((size_t) s*nb + b)*nkv + i] = ok ? zero : ninf;
    }
    float *dq, *dw, *d4, *d8, *dv; half *dk, *dm;
    const size_t nd = (size_t) nkv*nb*ns, pad = 256;
    CK(cudaMalloc(&dq, q.size()*4)); CK(cudaMalloc(&dw, w.size()*4));
    CK(cudaMalloc(&dk, k.size()*2)); CK(cudaMalloc(&dm, m.size()*2));
    CK(cudaMalloc(&d4, (nd + 2*pad)*4)); CK(cudaMalloc(&d8, (nd + 2*pad)*4)); CK(cudaMalloc(&dv, (nd + 2*pad)*4));
    CK(cudaMemcpy(dq, q.data(), q.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dw, w.data(), w.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dk, k.data(), k.size()*2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dm, m.data(), m.size()*2, cudaMemcpyHostToDevice));
    for (float * d : { d4, d8, dv }) CK(cudaMemset(d, 0xAB, (nd + 2*pad)*4));

    const size_t nb1 = (size_t) nkv*4, nb2 = nb1*nb, nb3 = nb2; // dst: row = batch? see below
    // dst[i_kv] at i_batch*nb1 + i_stream*nb3 -> nb1 = nkv*4 per batch row, nb3 = nkv*nb*4 per stream
    const size_t DNB1 = (size_t) nkv*4, DNB2 = DNB1, DNB3 = DNB1*nb; (void) nb2; (void) nb3; (void) nb1;
    const size_t nbq1 = NE*4, nbq2 = nbq1*NH, nbq3 = nbq2*nb;
    const size_t nbk1 = (size_t) NE*2*nkv, nbk2 = NE*2, nbk3 = nbk2*nkv;
    const size_t nbw1 = NH*4, nbw2 = nbw1*nb, nbw3 = nbw2;
    const size_t nbm1 = (size_t) nkv*2, nbm2 = nbm1*nb, nbm3 = nbm2;
    const int nkvb = (nkv + KVB - 1)/KVB;
    dim3 block(32, WARPS);
    #define ARGS(dst) dq, (const char *) dk, dw, dm, (dst) + pad, (int64_t) ns, (int64_t) nb, (int64_t) nkv, \
        DNB1, DNB2, DNB3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, (int64_t) ns
    lightning_indexer_kernel_tile<4, WARPS, KVB, NE, NH, GGML_TYPE_F16><<<dim3(nkvb, (nb + 3)/4, ns), block>>>(ARGS(d4));
    lightning_indexer_kernel_tile<8, WARPS, KVB, NE, NH, GGML_TYPE_F16><<<dim3(nkvb, (nb + 7)/8, ns), block>>>(ARGS(d8));
    lightning_indexer_kernel_vec<WARPS, KVB, NE, NH, GGML_TYPE_F16><<<dim3(nkvb, nb, ns), block>>>(ARGS(dv));
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<float> h4(nd + 2*pad), h8(nd + 2*pad), hv(nd + 2*pad);
    CK(cudaMemcpy(h4.data(), d4, h4.size()*4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h8.data(), d8, h8.size()*4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hv.data(), dv, hv.size()*4, cudaMemcpyDeviceToHost));
    bool ok = true;
    // bitwise T4 == T8 over the whole buffer including canary padding (catches out-of-range writes and missed writes)
    if (memcmp(h4.data(), h8.data(), h4.size()*4) != 0) {
        size_t bad = 0, first = (size_t) -1;
        for (size_t i = 0; i < h4.size(); ++i) if (memcmp(&h4[i], &h8[i], 4)) { if (!bad++) first = i; }
        printf("  FAIL T4!=T8 bitwise: %zu words differ, first at %zd (pad=%zu)\n", bad, (ssize_t) first - (ssize_t) pad, pad);
        ok = false;
    }
    // top-k (k=2048 or all) identical per row, ties -> lowest index
    int topk_bad = 0; double max_ulp_vec = 0; int vec_set_diff = 0;
    for (int s = 0; s < ns; ++s) for (int b = 0; b < nb; ++b) {
        const float * r4 = &h4[pad + (size_t) s*nkv*nb + (size_t) b*nkv];
        const float * r8 = &h8[pad + (size_t) s*nkv*nb + (size_t) b*nkv];
        const float * rv = &hv[pad + (size_t) s*nkv*nb + (size_t) b*nkv];
        const int K = std::min(nkv, 2048);
        if (topk(r4, nkv, K) != topk(r8, nkv, K)) ++topk_bad;
        auto a = topk(r4, nkv, K), v = topk(rv, nkv, K);
        std::sort(a.begin(), a.end()); std::sort(v.begin(), v.end());
        if (a != v) ++vec_set_diff;
        for (int i = 0; i < nkv; ++i) {
            if (std::isinf(r4[i]) || std::isinf(rv[i])) { if (std::isinf(r4[i]) != std::isinf(rv[i])) max_ulp_vec = 1e30; continue; }
            max_ulp_vec = std::max(max_ulp_vec, (double) fabsf(r4[i] - rv[i]));
        }
    }
    if (topk_bad) { printf("  FAIL top-k indices differ T4 vs T8 on %d rows\n", topk_bad); ok = false; }
    if (verbose || !ok) printf("%s nb=%d ns=%d nkv=%d mask=%d ties=%d  T4==T8:%s  [info] vec max|d|=%.3g topk-set-diff rows=%d\n", ok ? "ok  " : "FAIL",
        nb, ns, nkv, c.mask_kind, (int) c.ties, ok ? "bit-exact" : "NO", max_ulp_vec, vec_set_diff);
    for (void * p : { (void *) dq, (void *) dw, (void *) dk, (void *) dm, (void *) d4, (void *) d8, (void *) dv }) cudaFree(p);
    return ok;
}

int main(int argc, char ** argv) {
    const bool quick = argc > 1 && !strcmp(argv[1], "--quick");
    std::vector<Case> cases;
    const int kvs_q[] = { 1, 2, 63, 64, 65, 127, 1000, 4099 };
    const int kvs_f[] = { 65537, 65536 + 31, 131072, 131072 + 37 };
    for (int nb = 1; nb <= 9; ++nb) {          // includes partial final tiles 5,6,7 and the >=8 boundary 8,9
        for (int kv : kvs_q) for (int mk = 0; mk < 5; ++mk) for (int t = 0; t < 2; ++t) cases.push_back({ nb, (nb % 2) + 1, kv, mk, (bool) t });
        if (!quick) for (int kv : kvs_f) cases.push_back({ nb, nb == 7 ? 2 : 1, kv, nb % 5, nb % 2 == 0 });
        else        cases.push_back({ nb, 1, 65537, 1, false });
    }
    int fails = 0;
    for (const Case & c : cases) fails += !run(c, false);
    printf("%s: %zu cases, %d failures\n", fails ? "FAILED" : "PASSED", cases.size(), fails);
    return fails != 0;
}
