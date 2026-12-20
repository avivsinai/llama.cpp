// Bit-exact test for GGML_CUDA_SM52_MMQ_HOIST (hoisted PRMT unpack in the sm_52 dp4a MMQ vec-dot for the
// q8_0-style tile (IQ4_XS, Q8_0, ...) and Q3_K).  Compile the SAME file twice and diff the dumps:
//   F="-arch=sm_52 -use_fast_math -extended-lambda -std=c++17 -DGGML_USE_CUDA -Iggml/include -Iggml/src -Iggml/src/ggml-cuda -Xlinker --unresolved-symbols=ignore-all"
//   nvcc $F test_r28a_mmq.cu -o mmq_base
//   nvcc $F -DGGML_CUDA_SM52_MMQ_HOIST=1 test_r28a_mmq.cu -o mmq_hoist
//   CUDA_VISIBLE_DEVICES=2 ./mmq_base base.bin && CUDA_VISIBLE_DEVICES=2 ./mmq_hoist hoist.bin && cmp base.bin hoist.bin
// Each binary also checks itself against a plain scalar int8 reference in the original summation order, so a
// PASS needs (a) self-check 0 mismatches in both binaries and (b) cmp of the dumps identical.
// Run under: compute-sanitizer --tool memcheck ./mmq_hoist x.bin ; --tool synccheck
#include "mmq.cuh"
#include <vector>
#include <cstdio>
#include <cstring>
#include <cstdlib>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(2); } } while (0)

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t) (rs >> 20); }

// byte pattern kinds exercising signed lane extraction, sign extension and products at the int8 extremes
static uint32_t pat_int(int kind) {
    static const uint8_t special[] = { 0x80, 0x7f, 0x00, 0xff, 0x01, 0x81 };
    switch (kind) {
        case 0: return rnd();
        case 1: return 0x80808080u;                         // all -128 (max |product| 16384 per lane)
        case 2: return 0x7f7f7f7fu;
        case 3: return 0x807f807fu;                         // alternating signs
        case 4: return 0x00000000u;
        case 5: return 0x7f80ff00u;
        default: { uint32_t v = 0; for (int b = 0; b < 4; ++b) v |= (uint32_t) special[rnd() % 6] << (8*b); return v; }
    }
}
static float pat_f(int kind) {
    static const float f[] = { 0.0f, 1.0f, -1.0f, 65504.0f, -65504.0f, 6.1e-5f, 1e-7f, 0.333251953125f, 127.0f };
    if (kind == 4) return 0.0f;                              // zero scales
    if (kind == 1 || kind == 2) return 65504.0f;             // max (half) scales
    return f[rnd() % 9];
}

template <ggml_type type, int J, bool Q3>
static __global__ void k_test(const int * xi, const float * xf, const int * yi, const float * yf, const float * sum_init,
                              int ntrial, float * out, int * mism) {
    constexpr int warp_size = 32;
    constexpr int nwarps = ggml_cuda_mmq_get_nthreads(type, J, false, GGML_PREC_Q8) / warp_size;
    constexpr int I = ggml_cuda_mmq_get_I(type, J, false, GGML_PREC_Q8);
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(Q3 ? GGML_TYPE_Q3_K : GGML_TYPE_Q8_0, I);
    constexpr int NI = I / warp_size, NJ = J / nwarps, NS = NI*NJ;
    extern __shared__ int smem[];
    // x tile: [qs ints][df floats (txs.dm)][sc ints (q3_K)], y tile: J rows of MMQ_TILE_Y_K ints (4 float ds + 32 qs)
    const int x_total = txs.qs + txs.dm + txs.sc;
    int * x = smem; int * y = smem + x_total;
    const int tid = threadIdx.y*warp_size + threadIdx.x, nt = nwarps*warp_size;
    const int * xip = xi + (size_t) blockIdx.x*x_total; const float * xfp = xf + (size_t) blockIdx.x*x_total;
    for (int t = tid; t < x_total; t += nt) x[t] = (t >= txs.qs && t < txs.qs + txs.dm) ? __float_as_int(xfp[t]) : xip[t];
    for (int t = tid; t < J*MMQ_TILE_Y_K; t += nt) {
        const size_t g = (size_t) blockIdx.x*J*MMQ_TILE_Y_K + t;
        y[t] = (t % MMQ_TILE_Y_K < 4) ? __float_as_int(yf[g]) : yi[g];
    }
    __syncthreads();
    float sum[NS], ref[NS];
    for (int s = 0; s < NS; ++s) sum[s] = ref[s] = sum_init[((size_t) blockIdx.x*NS + s)*nt + tid];

    for (int k00 = 0; k00 < 2*MMQ_TILE_NE_K; k00 += MMQ_TILE_NE_K) {
        if constexpr (Q3) ggml_cuda_mmq_vec_dot_q3_K_q8_1_dp4a<type, J, false>(x, y, sum, k00);
        else              ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, false>(x, y, sum, k00);
        // scalar reference in the original order
        const int * x_qs = x; const float * x_df = (const float *) x + txs.qs; const int * x_sc = x + txs.qs + txs.dm;
        const int * y_qs = y + 4; const float * y_df = (const float *) y;
        for (int jj = 0; jj < NJ; ++jj) for (int ii = 0; ii < NI; ++ii) {
            const int i = ii*warp_size + threadIdx.x, j = jj*nwarps + threadIdx.y;
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
                const int k0 = k00 + k01;
                auto dot4 = [](int a, int b) { int s = 0; for (int l = 0; l < 4; ++l) s += (int) (int8_t) (a >> (8*l)) * (int) (int8_t) (b >> (8*l)); return s; };
                if (!Q3) {
                    int s = 0;
                    for (int k = 0; k < 8; ++k) s += dot4(x_qs[i*(2*MMQ_TILE_NE_K + 1) + k0 + k], y_qs[j*MMQ_TILE_Y_K + k0 % MMQ_TILE_NE_K + k]);
                    const float d0 = x_df[i*(2*MMQ_TILE_NE_K/QI8_0) + i/(QI8_0/2) + k0/QI8_0], d1 = y_df[j*MMQ_TILE_Y_K + (k0/QI8_1) % (MMQ_TILE_NE_K/QI8_1)];
                    ref[jj*NI + ii] += d0*d1 * ((float) s);
                } else {
                    const int8_t * scales = ((const int8_t *) (x_sc + i*(MMQ_TILE_NE_K/8) + i/8)) + k0/4;
                    int s = 0;
                    for (int g = 0; g < 2; ++g) {
                        int sc = 0;
                        for (int k = 4*g; k < 4*g + 4; ++k) sc += dot4(x_qs[i*(2*MMQ_TILE_NE_K + 1) + k0 + k], y_qs[j*MMQ_TILE_Y_K + k01 + k]);
                        s += sc * scales[g];
                    }
                    ref[jj*NI + ii] += x_df[i]*y_df[j*MMQ_TILE_Y_K + k01/QI8_1] * s;
                }
            }
        }
    }
    for (int s = 0; s < NS; ++s) {
        out[((size_t) blockIdx.x*NS + s)*nt + tid] = sum[s];
        if (__float_as_int(sum[s]) != __float_as_int(ref[s]) && !(sum[s] != sum[s] && ref[s] != ref[s])) atomicAdd(mism, 1);
    }
}

template <ggml_type type, int J, bool Q3>
static bool run(FILE * dump, int nblocks) {
    constexpr int warp_size = 32;
    constexpr int nwarps = ggml_cuda_mmq_get_nthreads(type, J, false, GGML_PREC_Q8) / warp_size;
    constexpr int I = ggml_cuda_mmq_get_I(type, J, false, GGML_PREC_Q8);
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(Q3 ? GGML_TYPE_Q3_K : GGML_TYPE_Q8_0, I);
    constexpr int NS = (I/warp_size)*(J/nwarps), nt = nwarps*warp_size;
    const int x_total = txs.qs + txs.dm + txs.sc;
    std::vector<int> xi((size_t) nblocks*x_total), yi((size_t) nblocks*J*MMQ_TILE_Y_K);
    std::vector<float> xf(xi.size()), yf(yi.size()), si((size_t) nblocks*NS*nt);
    for (int b = 0; b < nblocks; ++b) {
        const int kind = b % 8;   // 0 random, 1 all -128 & max scales, 2 all 127, 3 alternating, 4 zeros/zero scales, 5.. mixed extremes
        for (int t = 0; t < x_total; ++t) { xi[(size_t) b*x_total + t] = (int) pat_int(kind); xf[(size_t) b*x_total + t] = pat_f(kind); }
        for (size_t t = 0; t < (size_t) J*MMQ_TILE_Y_K; ++t) { yi[(size_t) b*J*MMQ_TILE_Y_K + t] = (int) pat_int((kind + b/8) % 8); yf[(size_t) b*J*MMQ_TILE_Y_K + t] = pat_f((kind + b/8) % 8); }
        for (int s = 0; s < NS*nt; ++s) si[(size_t) b*NS*nt + s] = (b % 3 == 0) ? 0.0f : pat_f(0);
    }
    int *dxi, *dyi, *dm; float *dxf, *dyf, *dsi, *dout;
    CK(cudaMalloc(&dxi, xi.size()*4)); CK(cudaMalloc(&dyi, yi.size()*4)); CK(cudaMalloc(&dxf, xf.size()*4)); CK(cudaMalloc(&dyf, yf.size()*4));
    CK(cudaMalloc(&dsi, si.size()*4)); CK(cudaMalloc(&dout, si.size()*4)); CK(cudaMalloc(&dm, 4)); CK(cudaMemset(dm, 0, 4));
    CK(cudaMemcpy(dxi, xi.data(), xi.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dyi, yi.data(), yi.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dxf, xf.data(), xf.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dyf, yf.data(), yf.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsi, si.data(), si.size()*4, cudaMemcpyHostToDevice));
    const size_t smem = (size_t) (x_total + J*MMQ_TILE_Y_K)*4;
    CK(cudaFuncSetAttribute(k_test<type, J, Q3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
    k_test<type, J, Q3><<<nblocks, dim3(warp_size, nwarps), smem>>>(dxi, dxf, dyi, dyf, dsi, 0, dout, dm);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    int mism; CK(cudaMemcpy(&mism, dm, 4, cudaMemcpyDeviceToHost));
    std::vector<float> out(si.size()); CK(cudaMemcpy(out.data(), dout, out.size()*4, cudaMemcpyDeviceToHost));
    fwrite(out.data(), 4, out.size(), dump);
    printf("%-6s J=%-3d I=%-3d nwarps=%d blocks=%d : scalar-reference mismatches = %d\n", Q3 ? "Q3_K" : "q8_0", J, I, nwarps, nblocks, mism);
    for (void * p : { (void *) dxi, (void *) dyi, (void *) dxf, (void *) dyf, (void *) dsi, (void *) dout, (void *) dm }) cudaFree(p);
    return mism == 0;
}

int main(int argc, char ** argv) {
    FILE * dump = fopen(argc > 1 ? argv[1] : "mmq_dump.bin", "wb");
    const int nb = 64;
    bool ok = true;
#ifdef GGML_CUDA_SM52_MMQ_HOIST
    printf("variant: HOIST\n");
#else
    printf("variant: BASE\n");
#endif
    ok &= run<GGML_TYPE_IQ4_XS, 8,  false>(dump, nb);
    ok &= run<GGML_TYPE_IQ4_XS, 16, false>(dump, nb);
    ok &= run<GGML_TYPE_IQ4_XS, 24, false>(dump, nb);
    ok &= run<GGML_TYPE_IQ4_XS, 32, false>(dump, nb);
    ok &= run<GGML_TYPE_IQ4_XS, 48, false>(dump, nb);
    ok &= run<GGML_TYPE_IQ4_XS, 64, false>(dump, nb);
    ok &= run<GGML_TYPE_Q3_K, 8,  true>(dump, nb);
    ok &= run<GGML_TYPE_Q3_K, 16, true>(dump, nb);
    ok &= run<GGML_TYPE_Q3_K, 24, true>(dump, nb);
    ok &= run<GGML_TYPE_Q3_K, 32, true>(dump, nb);
    ok &= run<GGML_TYPE_Q3_K, 48, true>(dump, nb);
    ok &= run<GGML_TYPE_Q3_K, 64, true>(dump, nb);
    fclose(dump);
    printf("%s (self-check vs scalar reference; now cmp the two dumps)\n", ok ? "SELF-CHECK PASSED" : "SELF-CHECK FAILED");
    return ok ? 0 : 1;
}
