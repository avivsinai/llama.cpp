#include "mmvq.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"
#include "q8-1-cache.cuh"
#include "planar-q6k.cuh"

#include <cstdint>
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);


static __device__ __forceinline__ float sm52_ue4m3_to_fp32(uint8_t x) {
    const uint32_t u = x & 0x7Fu;
    const uint32_t sign = (uint32_t)(x & 0x80u) << 24;
    const float normal    = __uint_as_float(sign | ((u << 20) + 0x3b800000u));
    const float subnormal = __uint_as_float(sign | __float_as_uint((float)u * (1.0f / 1024.0f)));
    const float val = (u >= 8u) ? normal : subnormal;
    return (u == 0x7Fu) ? 0.0f : val;
}

static __device__ __forceinline__ int sm52_nvfp4_dot8(uint32_t q4, uint32_t u_lo, uint32_t u_hi, int sumi) {
    const uint32_t m0 = __byte_perm(0x03020100u, 0x0C080604u, q4);
    const uint32_t m1 = __byte_perm(0x03020100u, 0x0C080604u, q4 >> 16);
    #define SM52_NV_T(mv, qm, uw, us) do {         int16_t w = (int16_t)(uint8_t)(mv);         if (q4 & (qm)) w = (int16_t)(-w);         int16_t a = (int16_t)(int8_t)((uw) >> (us));         asm("mad.wide.s16 %0, %1, %2, %0;" : "+r"(sumi) : "h"(w), "h"(a));     } while (0)
    SM52_NV_T(m0 >>  0, 0x00000008u, u_lo,  0);
    SM52_NV_T(m0 >>  8, 0x00000080u, u_hi,  0);
    SM52_NV_T(m0 >> 16, 0x00000800u, u_lo,  8);
    SM52_NV_T(m0 >> 24, 0x00008000u, u_hi,  8);
    SM52_NV_T(m1 >>  0, 0x00080000u, u_lo, 16);
    SM52_NV_T(m1 >>  8, 0x00800000u, u_hi, 16);
    SM52_NV_T(m1 >> 16, 0x08000000u, u_lo, 24);
    SM52_NV_T(m1 >> 24, 0x80000000u, u_hi, 24);
    #undef SM52_NV_T
    return sumi;
}

static __device__ __forceinline__ float vec_dot_nvfp4_q8_1_sm52(
        const void * __restrict__ vbq,
        const block_q8_1 * __restrict__ bq8_1,
        const int32_t & kbx,
        const int32_t & iqs) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_DP4A
    const block_nvfp4 * bq4 = (const block_nvfp4 *) vbq + kbx;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < VDR_NVFP4_Q8_1_MMVQ/2; i++) {
        const int32_t iqs0 = iqs + 2*i;
        const int32_t iqs1 = iqs0 + 1;
        const int32_t is   = iqs0 >> 1;
        const uint32_t q0  = (uint32_t) get_int_b4(bq4->qs, iqs0);
        const uint32_t q1  = (uint32_t) get_int_b4(bq4->qs, iqs1);
        const block_q8_1 * bq8 = bq8_1 + (is >> 1);
        const int32_t i8   = ((is & 1) << 2);

        int sumi = sm52_nvfp4_dot8(q0, (uint32_t) get_int_b4(bq8->qs, i8 + 0), (uint32_t) get_int_b4(bq8->qs, i8 + 2), 0);
        sumi     = sm52_nvfp4_dot8(q1, (uint32_t) get_int_b4(bq8->qs, i8 + 1), (uint32_t) get_int_b4(bq8->qs, i8 + 3), sumi);

        const float d = sm52_ue4m3_to_fp32(bq4->d[is]) * __low2float(bq8->ds);
        sum += d * float(sumi);
    }
    return sum;
#else
    return vec_dot_nvfp4_q8_1(vbq, bq8_1, kbx, iqs);
#endif
}

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1_sm52;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2) || defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 6;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 6;
        case GGML_TYPE_Q8_0:    return 6;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_DP4A) {
        static const int sm52_max_b = []() {
            const char * v = getenv("GGML_CUDA_SM52_MMVQ_MAX_BATCH");
            int val = (v && v[0] != '\0') ? atoi(v) : 7;
            if (val < 1) val = 1;
            if (val > MMVQ_MAX_BATCH_SIZE) val = MMVQ_MAX_BATCH_SIZE;
            return val;
        }();
        return ne11 <= sm52_max_b;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        switch (type) { // tuned on Radeon RX 6600M (gfx1032)
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const bool shared_q8_0 = false) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    sample_dst = blockIdx.z;
    if (ncols_dst == 1 && ids) {
        const int32_t id = shared_expert ? 0 : ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
                dst[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x] = 0.0f;
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
            if (use_bias) {
                x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    bool handled_shared_q8_0 = false;
    if constexpr (has_fusion && ncols_dst == 1 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_IQ4_XS)) {
        if (shared_expert && shared_q8_0) {
            handled_shared_q8_0 = true;
            constexpr int qk_s  = QK8_0;
            constexpr int qi_s  = QI8_0;
            constexpr int vdr_s = VDR_Q8_0_Q8_1_MMVQ;
            constexpr int bpi_s = vdr_s * nwarps * warp_size / qi_s;
            const int sr_s      = (int) (ncols_x / qk_s);
            const int kbx_off_s = row0 * sr_s;
            const int kqs_s     = vdr_s * (tid % (qi_s / vdr_s));
            for (int kbx = tid / (qi_s / vdr_s); kbx < sr_s; kbx += bpi_s) {
                const int kby = kbx * (qk_s / QK8_1);
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[0][i]      += vec_dot_q8_0_q8_1(vx,    &y[kby], kbx_off_s + i * sr_s + kbx, kqs_s);
                    tmp_gate[0][i] += vec_dot_q8_0_q8_1(vgate, &y[kby], kbx_off_s + i * sr_s + kbx, kqs_s);
                }
            }
        }
    }
    if (!handled_shared_q8_0)
    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                    }
                }
            }

            tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }

            if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < stride_col_dst)) {
                float result = tmp[j][i];
                if constexpr (has_fusion) {
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        result *= x_scales;
                    }
                    result += x_biases[j];
                    if (use_gate) {
                        float gate_value = tmp_gate[j][i];
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            gate_value *= gate_scales;
                        }
                        gate_value += gate_biases[j];
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            case GGML_GLU_OP_SWIGLU_CLAMP:
                                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
                dst[j*stride_col_dst + i] = result;
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
template <ggml_type type, int c_rows_per_block, bool has_fusion = false>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const uint32_t * __restrict__ sorted_slots = nullptr,
        const bool shared_q8_0 = false) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    uint32_t       token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    uint32_t       channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    int32_t id = 0;
    if (!shared_expert) {
        if (sorted_slots != nullptr) {
            const uint32_t slot  = sorted_slots[blockIdx.y * ncols_dst + threadIdx.y];
            const uint32_t exp_u = slot >> 16;
            token_idx   = (slot >> 8) & 0xFFu;
            channel_dst = slot & 0xFFu;
            id          = (exp_u == 0xFFFFu) ? -1 : (int32_t) exp_u;
        } else {
            id = ids[channel_dst + token_idx * ids_stride];
        }
    }
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = 0.0f;
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    bool handled_shared_q8_0 = false;
    if constexpr (has_fusion && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_IQ4_XS)) {
        if (shared_expert && shared_q8_0) {
            handled_shared_q8_0 = true;
            constexpr int qk_s  = QK8_0;
            constexpr int qi_s  = QI8_0;
            constexpr int vdr_s = VDR_Q8_0_Q8_1_MMVQ;
            constexpr int bpi_s = vdr_s * warp_size / qi_s;
            const int sr_s      = (int) (ncols_x / qk_s);
            const int kbx_off_s = row0 * sr_s;
            const int kqs_s     = vdr_s * ((int) threadIdx.x % (qi_s / vdr_s));
            for (int kbx = (int) threadIdx.x / (qi_s / vdr_s); kbx < sr_s; kbx += bpi_s) {
                const int kby = kbx * (qk_s / QK8_1);
#pragma unroll
                for (int i = 0; i < c_rows_per_block; ++i) {
                    tmp[i]      += vec_dot_q8_0_q8_1(vx,    &y[kby], kbx_off_s + i * sr_s + kbx, kqs_s);
                    tmp_gate[i] += vec_dot_q8_0_q8_1(vgate, &y[kby], kbx_off_s + i * sr_s + kbx, kqs_s);
                }
            }
        }
    }
    if (!handled_shared_q8_0)
    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results (unrolled register select avoids spilling tmp[]/tmp_gate[] to local stack)
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = 0.0f;
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            if ((int) threadIdx.x == i) {
                result = tmp[i];
            }
        }
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = 0.0f;
#pragma unroll
                for (int i = 0; i < c_rows_per_block; ++i) {
                    if ((int) threadIdx.x == i) {
                        gate_value = tmp_gate[i];
                    }
                }
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result;
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}


// ============================================================================
// Maxwell sm_52 Round 2 zero-sync / zero-shared-mem Warp-Per-Row MMVQ kernels
// ============================================================================
static inline bool get_sm52_wpr_moe() {
    static const bool enabled = []() {
        const char * v = getenv("GGML_CUDA_SM52_WPR_MOE");
        if (!v || v[0] == '\0') return true;
        return atoi(v) != 0;
    }();
    return enabled;
}

static inline int get_sm52_wpr_mode() {
    static const int mode = []() {
        const char * v = getenv("GGML_CUDA_SM52_WPR");
        if (!v || v[0] == '\0') return 0;
        if (strcmp(v, "auto") == 0 || strcmp(v, "AUTO") == 0) return 99;
        return atoi(v);
    }();
    return mode;
}

static inline int get_sm52_q8_0_hoist_mode() {
    static const int mode = []() {
        const char * v = getenv("GGML_CUDA_SM52_Q8_0_HOIST");
        if (!v || v[0] == '\0') return 1; // 1=on (default: hoisted __ldg + r19 WPR auto), 0=off (exact r18 WPR auto)
        return atoi(v);
    }();
    return mode;
}

struct sm52_u4_unpacked {
    int16_t b0, b1, b2, b3;
};

static __device__ __forceinline__ sm52_u4_unpacked sm52_unpack_s8x4(uint32_t u) {
    sm52_u4_unpacked out;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500 && __CUDA_ARCH__ < GGML_CUDA_CC_DP4A
    uint32_t b01, b23;
    asm("prmt.b32 %0, %1, 0, 0x9180;" : "=r"(b01) : "r"(u));
    asm("prmt.b32 %0, %1, 0, 0xb3a2;" : "=r"(b23) : "r"(u));
    asm("mov.b32 {%0, %1}, %2;" : "=h"(out.b0), "=h"(out.b1) : "r"(b01));
    asm("mov.b32 {%0, %1}, %2;" : "=h"(out.b2), "=h"(out.b3) : "r"(b23));
#else
    out.b0 = (int16_t)(int8_t)(u >>  0);
    out.b1 = (int16_t)(int8_t)(u >>  8);
    out.b2 = (int16_t)(int8_t)(u >> 16);
    out.b3 = (int16_t)(int8_t)(u >> 24);
#endif
    return out;
}

static __device__ __forceinline__ int sm52_dp4a_prepacked(uint32_t a, const sm52_u4_unpacked & ub, int c) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500 && __CUDA_ARCH__ < GGML_CUDA_CC_DP4A
    uint32_t a01, a23;
    asm("prmt.b32 %0, %1, 0, 0x9180;" : "=r"(a01) : "r"(a));
    asm("prmt.b32 %0, %1, 0, 0xb3a2;" : "=r"(a23) : "r"(a));
    int16_t a0, a1, a2, a3;
    asm("mov.b32 {%0, %1}, %2;" : "=h"(a0), "=h"(a1) : "r"(a01));
    asm("mov.b32 {%0, %1}, %2;" : "=h"(a2), "=h"(a3) : "r"(a23));
    asm("mad.wide.s16 %0, %1, %2, %0;" : "+r"(c) : "h"(a0), "h"(ub.b0));
    asm("mad.wide.s16 %0, %1, %2, %0;" : "+r"(c) : "h"(a1), "h"(ub.b1));
    asm("mad.wide.s16 %0, %1, %2, %0;" : "+r"(c) : "h"(a2), "h"(ub.b2));
    asm("mad.wide.s16 %0, %1, %2, %0;" : "+r"(c) : "h"(a3), "h"(ub.b3));
    return c;
#else
    const uint32_t u =
        ((uint32_t)(uint8_t)ub.b0 <<  0) |
        ((uint32_t)(uint8_t)ub.b1 <<  8) |
        ((uint32_t)(uint8_t)ub.b2 << 16) |
        ((uint32_t)(uint8_t)ub.b3 << 24);
    return ggml_cuda_dp4a((int) a, (int) u, c);
#endif
}

static __device__ __forceinline__ int sm52_dp4a_unpacked(const sm52_u4_unpacked & ua, const sm52_u4_unpacked & ub, int c) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500 && __CUDA_ARCH__ < GGML_CUDA_CC_DP4A
    asm("mad.wide.s16 %0, %1, %2, %0;" : "+r"(c) : "h"(ua.b0), "h"(ub.b0));
    asm("mad.wide.s16 %0, %1, %2, %0;" : "+r"(c) : "h"(ua.b1), "h"(ub.b1));
    asm("mad.wide.s16 %0, %1, %2, %0;" : "+r"(c) : "h"(ua.b2), "h"(ub.b2));
    asm("mad.wide.s16 %0, %1, %2, %0;" : "+r"(c) : "h"(ua.b3), "h"(ub.b3));
    return c;
#else
    return c + (int)ua.b0 * (int)ub.b0 + (int)ua.b1 * (int)ub.b1 + (int)ua.b2 * (int)ub.b2 + (int)ua.b3 * (int)ub.b3;
#endif
}

#include "sm52-moe.cuh"
#include "sm52-moe-grouped.cuh"
#include "sm86-moe-lds.cuh"
#include "sm52-q8-0.cuh"
#include "sm86-q8-0.cuh"

// Zero-divergence __ldg block_q8_0 loader: uses Maxwell unified Texture/RO L1 coalescer
// for arbitrary 2-byte aligned block_q8_0 rows without warp divergence or shuffle barriers.
static __device__ __forceinline__ void sm52_q8_0_load_nodiv(
        const block_q8_0 * __restrict__ bq,
        const int kqs,
        uint32_t & v0,
        uint32_t & v1,
        float & d_x) {
    const uint16_t * p16 = (const uint16_t *)(bq->qs + 4 * kqs);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    const uint32_t a0 = (uint32_t) __ldg(p16 + 0);
    const uint32_t a1 = (uint32_t) __ldg(p16 + 1);
    const uint32_t a2 = (uint32_t) __ldg(p16 + 2);
    const uint32_t a3 = (uint32_t) __ldg(p16 + 3);
    const uint16_t d16 = __ldg((const uint16_t *) &bq->d);
#else
    const uint32_t a0 = (uint32_t) p16[0];
    const uint32_t a1 = (uint32_t) p16[1];
    const uint32_t a2 = (uint32_t) p16[2];
    const uint32_t a3 = (uint32_t) p16[3];
    const uint16_t d16 = *(const uint16_t *) &bq->d;
#endif
    v0  = a0 | (a1 << 16);
    v1  = a2 | (a3 << 16);
    d_x = __half2float(__ushort_as_half(d16));
}

// Specialized Q8_0 WPR hoisted Maxwell kernel (ncols_dst == 1; bit-exact with vec_dot_q8_0_q8_1)
template <int c_nwarps, int c_rows_per_warp, bool has_fusion>
__launch_bounds__(c_nwarps * 32, 2)
static __global__ void mul_mat_vec_q8_0_sm52_hoist(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y,
        const uint32_t stride_row_x, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint3 sample_ratio, const uint32_t stride_sample_x,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {

    const uint32_t row0 = (blockIdx.x * c_nwarps + threadIdx.y) * c_rows_per_warp;
    if (row0 >= nrows_x) {
        return;
    }

    const int blocks_per_row_x = ncols_x / QK8_0;
    constexpr int blocks_per_iter = 8; // 32 lanes / 4 lanes-per-block

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
    }

    const uint32_t sample_dst = blockIdx.z;
    uint32_t channel_x;
    if (shared_expert) {
        channel_x = 0;
    } else if (ids) {
        const int32_t id = ids[channel_dst];
        if (id < 0) {
            if (threadIdx.x == 0) {
                float * dst_row = dst + sample_dst * stride_sample_dst + channel_dst * stride_channel_dst + row0;
#pragma unroll
                for (int i = 0; i < c_rows_per_warp; ++i) {
                    if (row0 + i < nrows_x) {
                        dst_row[i] = 0.0f;
                    }
                }
            }
            return;
        }
        channel_x = (uint32_t) id;
    } else {
        channel_x = fastdiv(channel_dst, channel_ratio);
    }
    const uint32_t channel_y  = ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    const uint32_t sample_x   = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y   = sample_dst;

    bool use_gate = false;
    [[maybe_unused]] const block_q8_0 * vgate = nullptr;
    if constexpr (has_fusion) {
        use_gate = fusion.gate != nullptr;
        vgate = (const block_q8_0 *)(shared_expert ? fusion.shared_gate : fusion.gate);
    }

    const block_q8_0 * x_base = ((const block_q8_0 *) vx) + sample_x * stride_sample_x + channel_x * stride_channel_x + row0 * stride_row_x;
    const block_q8_0 * g_base = (has_fusion && use_gate) ? (vgate + sample_x * stride_sample_x + channel_x * stride_channel_x + row0 * stride_row_x) : nullptr;
    const block_q8_1 * y_base = ((const block_q8_1 *) vy) + sample_y * stride_sample_y + channel_y * stride_channel_y;

    const int kbx0    = threadIdx.x >> 2; // 0..7
    const int lane4   = threadIdx.x & 3;  // 0..3
    const int kqs     = lane4 << 1;       // 0, 2, 4, 6

    float tmp[c_rows_per_warp] = {0.0f};
    float tmp_gate[c_rows_per_warp] = {0.0f};

    if (row0 + c_rows_per_warp <= nrows_x) {
        const block_q8_0 * bx_rows[c_rows_per_warp];
        const block_q8_0 * bg_rows[c_rows_per_warp];
#pragma unroll
        for (int i = 0; i < c_rows_per_warp; ++i) {
            bx_rows[i] = x_base + i * stride_row_x + kbx0;
            if constexpr (has_fusion) {
                bg_rows[i] = g_base ? (g_base + i * stride_row_x + kbx0) : nullptr;
            }
        }
        for (int kbx = kbx0; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const block_q8_1 * bq8_1 = y_base + kbx;
            const uint32_t raw0 = __ldg((const uint32_t *) bq8_1->qs + kqs + 0);
            const uint32_t raw1 = __ldg((const uint32_t *) bq8_1->qs + kqs + 1);
            const sm52_u4_unpacked u0 = sm52_unpack_s8x4(raw0);
            const sm52_u4_unpacked u1 = sm52_unpack_s8x4(raw1);
            const float d8_1 = __low2float(__ldg(&bq8_1->ds));

            uint32_t rv0[c_rows_per_warp], rv1[c_rows_per_warp];
            float rd_x[c_rows_per_warp];
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                sm52_q8_0_load_nodiv(bx_rows[i], kqs, rv0[i], rv1[i], rd_x[i]);
                bx_rows[i] += blocks_per_iter;
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                int sumi = sm52_dp4a_prepacked(rv0[i], u0, 0);
                sumi     = sm52_dp4a_prepacked(rv1[i], u1, sumi);
                tmp[i]  += (rd_x[i] * d8_1) * float(sumi);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        uint32_t gv0, gv1;
                        float gd_x;
                        sm52_q8_0_load_nodiv(bg_rows[i], kqs, gv0, gv1, gd_x);
                        bg_rows[i] += blocks_per_iter;
                        int gsumi = sm52_dp4a_prepacked(gv0, u0, 0);
                        gsumi     = sm52_dp4a_prepacked(gv1, u1, gsumi);
                        tmp_gate[i] += (gd_x * d8_1) * float(gsumi);
                    }
                }
            }
        }
    } else {
        for (int kbx = kbx0; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const block_q8_1 * bq8_1 = y_base + kbx;
            const uint32_t raw0 = __ldg((const uint32_t *) bq8_1->qs + kqs + 0);
            const uint32_t raw1 = __ldg((const uint32_t *) bq8_1->qs + kqs + 1);
            const sm52_u4_unpacked u0 = sm52_unpack_s8x4(raw0);
            const sm52_u4_unpacked u1 = sm52_unpack_s8x4(raw1);
            const float d8_1 = __low2float(__ldg(&bq8_1->ds));
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                if (row0 + i < nrows_x) {
                    uint32_t v0, v1;
                    float d_x;
                    sm52_q8_0_load_nodiv(x_base + i * stride_row_x + kbx, kqs, v0, v1, d_x);
                    int sumi = sm52_dp4a_prepacked(v0, u0, 0);
                    sumi     = sm52_dp4a_prepacked(v1, u1, sumi);
                    tmp[i]  += (d_x * d8_1) * float(sumi);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            uint32_t gv0, gv1;
                            float gd_x;
                            sm52_q8_0_load_nodiv(g_base + i * stride_row_x + kbx, kqs, gv0, gv1, gd_x);
                            int gsumi = sm52_dp4a_prepacked(gv0, u0, 0);
                            gsumi     = sm52_dp4a_prepacked(gv1, u1, gsumi);
                            tmp_gate[i] += (gd_x * d8_1) * float(gsumi);
                        }
                    }
                }
            }
        }
    }

    float * dst_base = dst + sample_dst * stride_sample_dst + channel_dst * stride_channel_dst + row0;

#pragma unroll
    for (int i = 0; i < c_rows_per_warp; ++i) {
        tmp[i] = warp_reduce_sum<32>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = warp_reduce_sum<32>(tmp_gate[i]);
            }
        }
        if (threadIdx.x == 0 && row0 + i < nrows_x) {
            float result = tmp[i];
            if constexpr (has_fusion) {
                const uint32_t channel_bias = ids ? channel_x : channel_dst;
                if (fusion.x_bias) {
                    result += ((const float *) fusion.x_bias)[sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0 + i];
                }
                if (use_gate) {
                    float gate_value = tmp_gate[i];
                    if (fusion.gate_bias) {
                        gate_value += ((const float *) fusion.gate_bias)[sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0 + i];
                    }
                    switch (fusion.glu_op) {
                        case GGML_GLU_OP_SWIGLU:
                            result *= ggml_cuda_op_silu_single(gate_value);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            result *= ggml_cuda_op_gelu_single(gate_value);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI:
                            result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                            break;
                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, fusion.glu_limit);
                            break;
                        default:
                            result = result * gate_value;
                            break;
                    }
                }
            }
            dst_base[i] = result;
        }
    }
    GGML_UNUSED_VARS(stride_col_dst, tmp_gate);
}

// Specialized Q8_0 WPR batch hoisted Maxwell kernel for ncols_dst = 2..6 (MTP verify & multi-slot decode).
// Uses __ldg coalesced loads and splits qs[0..3] / qs[4..7] into two phases so both x rows and y cols
// are prmt-unpacked ONCE (4*(rpw + ncols_dst) prmt instead of 8*rpw*ncols_dst) with minimal register pressure.
template <int c_ncols_dst, int c_nwarps, int c_rows_per_warp>
__launch_bounds__(c_nwarps * 32, 2)
static __global__ void mul_mat_vec_q8_0_sm52_batch_hoist(
        const void * __restrict__ vx, const void * __restrict__ vy,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint3 sample_ratio, const uint32_t stride_sample_x,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {

    const uint32_t row0 = (blockIdx.x * c_nwarps + threadIdx.y) * c_rows_per_warp;
    if (row0 >= nrows_x) {
        return;
    }

    const int blocks_per_row_x = ncols_x / QK8_0;
    constexpr int blocks_per_iter = 8; // 32 lanes / 4 lanes-per-block

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const uint32_t channel_y   = channel_dst;
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    const block_q8_0 * x_base = ((const block_q8_0 *) vx) + sample_x * stride_sample_x + channel_x * stride_channel_x + row0 * stride_row_x;
    const block_q8_1 * y_base = ((const block_q8_1 *) vy) + sample_y * stride_sample_y + channel_y * stride_channel_y;

    const int kbx0  = threadIdx.x >> 2; // 0..7
    const int lane4 = threadIdx.x & 3;  // 0..3
    const int kqs   = lane4 << 1;       // 0, 2, 4, 6

    float tmp[c_ncols_dst][c_rows_per_warp] = {{0.0f}};

    if (row0 + c_rows_per_warp <= nrows_x) {
        const block_q8_0 * bx_rows[c_rows_per_warp];
#pragma unroll
        for (int i = 0; i < c_rows_per_warp; ++i) {
            bx_rows[i] = x_base + i * stride_row_x + kbx0;
        }
        for (int kbx = kbx0; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            uint32_t rv0[c_rows_per_warp], rv1[c_rows_per_warp];
            float rd_x[c_rows_per_warp];
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                sm52_q8_0_load_nodiv(bx_rows[i], kqs, rv0[i], rv1[i], rd_x[i]);
                bx_rows[i] += blocks_per_iter;
            }
            uint32_t ry0[c_ncols_dst], ry1[c_ncols_dst];
            float d8_1[c_ncols_dst];
#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const block_q8_1 * bq8_1 = y_base + j * stride_col_y + kbx;
                ry0[j]  = __ldg((const uint32_t *) bq8_1->qs + kqs + 0);
                ry1[j]  = __ldg((const uint32_t *) bq8_1->qs + kqs + 1);
                d8_1[j] = __low2float(__ldg(&bq8_1->ds));
            }

            int sumi[c_ncols_dst][c_rows_per_warp];
            sm52_u4_unpacked ux[c_rows_per_warp];
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                ux[i] = sm52_unpack_s8x4(rv0[i]);
            }
#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const sm52_u4_unpacked uy = sm52_unpack_s8x4(ry0[j]);
#pragma unroll
                for (int i = 0; i < c_rows_per_warp; ++i) {
                    sumi[j][i] = sm52_dp4a_unpacked(ux[i], uy, 0);
                }
            }

#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                ux[i] = sm52_unpack_s8x4(rv1[i]);
            }
#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const sm52_u4_unpacked uy = sm52_unpack_s8x4(ry1[j]);
#pragma unroll
                for (int i = 0; i < c_rows_per_warp; ++i) {
                    const int s = sm52_dp4a_unpacked(ux[i], uy, sumi[j][i]);
                    tmp[j][i] += (rd_x[i] * d8_1[j]) * float(s);
                }
            }
        }
    } else {
        for (int kbx = kbx0; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            uint32_t ry0[c_ncols_dst], ry1[c_ncols_dst];
            float d8_1[c_ncols_dst];
#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const block_q8_1 * bq8_1 = y_base + j * stride_col_y + kbx;
                ry0[j]  = __ldg((const uint32_t *) bq8_1->qs + kqs + 0);
                ry1[j]  = __ldg((const uint32_t *) bq8_1->qs + kqs + 1);
                d8_1[j] = __low2float(__ldg(&bq8_1->ds));
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                if (row0 + i < nrows_x) {
                    uint32_t v0, v1;
                    float d_x;
                    sm52_q8_0_load_nodiv(x_base + i * stride_row_x + kbx, kqs, v0, v1, d_x);
                    const sm52_u4_unpacked ux0 = sm52_unpack_s8x4(v0);
                    const sm52_u4_unpacked ux1 = sm52_unpack_s8x4(v1);
#pragma unroll
                    for (int j = 0; j < c_ncols_dst; ++j) {
                        int s = sm52_dp4a_unpacked(ux0, sm52_unpack_s8x4(ry0[j]), 0);
                        s     = sm52_dp4a_unpacked(ux1, sm52_unpack_s8x4(ry1[j]), s);
                        tmp[j][i] += (d_x * d8_1[j]) * float(s);
                    }
                }
            }
        }
    }

    float * dst_base = dst + sample_dst * stride_sample_dst + channel_dst * stride_channel_dst + row0;

#pragma unroll
    for (int j = 0; j < c_ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < c_rows_per_warp; ++i) {
            tmp[j][i] = warp_reduce_sum<32>(tmp[j][i]);
            if (threadIdx.x == 0 && row0 + i < nrows_x) {
                dst_base[j * stride_col_dst + i] = tmp[j][i];
            }
        }
    }
}

template <ggml_type type, int c_nwarps, int c_rows_per_warp, bool has_fusion>
__launch_bounds__(c_nwarps * 32, 2)
static __global__ void mul_mat_vec_q_sm52_wpr(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y,
        const uint32_t stride_row_x, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint3 sample_ratio, const uint32_t stride_sample_x,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {

    const uint32_t row0 = (blockIdx.x * c_nwarps + threadIdx.y) * c_rows_per_warp;
    if (row0 >= nrows_x) {
        return;
    }

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = 32;
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * warp_size / qi;
    static_assert(blocks_per_iter >= 1, "blocks_per_iter must be >= 1");

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
    }

    const uint32_t sample_dst = blockIdx.z;
    uint32_t channel_x;
    if (shared_expert) {
        channel_x = 0;
    } else if (ids) {
        const int32_t id = ids[channel_dst];
        if (id < 0) {
            if (threadIdx.x == 0) {
                float * dst_row = dst + sample_dst * stride_sample_dst + channel_dst * stride_channel_dst + row0;
#pragma unroll
                for (int i = 0; i < c_rows_per_warp; ++i) {
                    if (row0 + i < nrows_x) {
                        dst_row[i] = 0.0f;
                    }
                }
            }
            return;
        }
        channel_x = (uint32_t) id;
    } else {
        channel_x = fastdiv(channel_dst, channel_ratio);
    }
    const uint32_t channel_y  = ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    const uint32_t sample_x   = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y   = sample_dst;

    bool use_gate = false;
    [[maybe_unused]] const void * vgate = nullptr;
    if constexpr (has_fusion) {
        use_gate = fusion.gate != nullptr;
        vgate = shared_expert ? fusion.shared_gate : fusion.gate;
    }

    float tmp[c_rows_per_warp] = {0.0f};
    float tmp_gate[c_rows_per_warp] = {0.0f};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y * stride_sample_y + channel_y * stride_channel_y;
    const int kbx_offset = sample_x * stride_sample_x + channel_x * stride_channel_x + row0 * stride_row_x;
    const int kqs = vdr * (threadIdx.x % (qi / vdr));
    const int kbx0 = threadIdx.x / (qi / vdr);

    if (c_rows_per_warp == 1 || row0 + c_rows_per_warp <= nrows_x) {
        // Branchless hot loop: lets nvcc hoist y[kby] loads and overlap all c_rows_per_warp LDG streams
        for (int kbx = kbx0; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i * stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i * stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    } else {
        for (int kbx = kbx0; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                if (row0 + i < nrows_x) {
                    tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i * stride_row_x + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i * stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
        }
    }

    float * dst_row = dst + sample_dst * stride_sample_dst + channel_dst * stride_channel_dst + row0;

#pragma unroll
    for (int i = 0; i < c_rows_per_warp; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
        if (threadIdx.x == 0 && (c_rows_per_warp == 1 || row0 + i < nrows_x)) {
            float result = tmp[i];
            if constexpr (has_fusion) {
                const uint32_t channel_bias = ids ? channel_x : channel_dst;
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (fusion.x_scale) {
                        result *= ((const float *) fusion.x_scale)[ids ? channel_x : 0];
                    }
                }
                if (fusion.x_bias) {
                    result += ((const float *) fusion.x_bias)[sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0 + i];
                }
                if (use_gate) {
                    float gate_value = tmp_gate[i];
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        if (fusion.gate_scale) {
                            gate_value *= ((const float *) fusion.gate_scale)[ids ? channel_x : 0];
                        }
                    }
                    if (fusion.gate_bias) {
                        gate_value += ((const float *) fusion.gate_bias)[sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0 + i];
                    }
                    switch (fusion.glu_op) {
                        case GGML_GLU_OP_SWIGLU:
                            result *= ggml_cuda_op_silu_single(gate_value);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            result *= ggml_cuda_op_gelu_single(gate_value);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI:
                            result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                            break;
                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, fusion.glu_limit);
                            break;
                        default:
                            result = result * gate_value;
                            break;
                    }
                }
            }
            dst_row[i] = result;
        }
    }
    GGML_UNUSED_VARS(stride_col_dst);
}

// Per-row planar Q6_K Maxwell kernel (16B-aligned rows, 64-bit coalesced __ldg, 100% bit-exact with vec_dot_q6_K_q8_1)
template <int c_ncols_dst, int c_nwarps, int c_rows_per_warp>
__launch_bounds__(c_nwarps * 32, 2)
static __global__ void mul_mat_vec_q6_k_sm52_planar(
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
    const int nb = ncols_x / QK_K;
    const size_t row_bytes = (size_t) nb * sizeof(block_q6_K);
    const int kbx0    = threadIdx.x >> 4;        // 0 or 1 (2 blocks/iter)
    const int lane16  = threadIdx.x & 15;        // 0..15
    const int kqs     = lane16 << 1;             // 0, 2, ..., 30
    const int half128 = kqs >> 4;
    const int rem16   = kqs & 15;
    const int bq8_offset   = 4 * half128 + (rem16 >> 3);
    const int scale_offset = 8 * half128 + (rem16 >> 2);
    const int vh_shift     = 2 * (rem16 >> 3);
    const int qh_u2_idx    = 4 * half128 + ((rem16 & 7) >> 1);
    const int iqs8         = kqs & 7;

    const int qh_off = nb * 128;
    const int sc_off = nb * 192;
    const int d_off  = nb * 208;

    const uint8_t * x_base = ((const uint8_t *) vx) + (size_t) row0 * row_bytes;
    const block_q8_1 * y_base = ((const block_q8_1 *) vy)
        + (size_t) blockIdx.z * stride_sample_y + (size_t) blockIdx.y * stride_channel_y;

    float tmp[c_ncols_dst][c_rows_per_warp] = {{0.0f}};

    auto process_row = [&](int i, const uint8_t * r, int kbx, int kby) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
        const uint2 vl = __ldg(((const uint2 *) r) + kbx * 16 + lane16);
        const uint2 vh = __ldg(((const uint2 *) (r + qh_off)) + kbx * 8 + qh_u2_idx);
        const int8_t * sc = (const int8_t *) (r + sc_off) + kbx * 16;
        const int sc0 = (int) __ldg(sc + scale_offset + 0);
        const int sc1 = (int) __ldg(sc + scale_offset + 4);
        const float d = __half2float(__ldg(((const half *) (r + d_off)) + kbx));
#else
        const uint2 vl = (((const uint2 *) r) + kbx * 16 + lane16)[0];
        const uint2 vh = (((const uint2 *) (r + qh_off)) + kbx * 8 + qh_u2_idx)[0];
        const int8_t * sc = (const int8_t *) (r + sc_off) + kbx * 16;
        const int sc0 = (int) sc[scale_offset + 0];
        const int sc1 = (int) sc[scale_offset + 4];
        const float d = __half2float((((const half *) (r + d_off)) + kbx)[0]);
#endif
        const int vh0 = ((int) vh.x) >> vh_shift;
        const int vh1 = ((int) vh.y) >> vh_shift;
        const int q00 = (int) (((uint32_t) ((vl.x & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
        const int q01 = (int) (((uint32_t) ((vl.y & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
        const int q10 = (int) (((uint32_t) (((vl.x >> 4) & 0x0F0F0F0Fu) | (((vh0 >> 4) << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
        const int q11 = (int) (((uint32_t) (((vl.y >> 4) & 0x0F0F0F0Fu) | (((vh1 >> 4) << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
#pragma unroll
        for (int j = 0; j < c_ncols_dst; ++j) {
            const block_q8_1 * by = y_base + (size_t) j * stride_col_y + kby;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
            const int u00 = (int) __ldg((const uint32_t *) by[bq8_offset + 0].qs + iqs8 + 0);
            const int u01 = (int) __ldg((const uint32_t *) by[bq8_offset + 0].qs + iqs8 + 1);
            const int u10 = (int) __ldg((const uint32_t *) by[bq8_offset + 2].qs + iqs8 + 0);
            const int u11 = (int) __ldg((const uint32_t *) by[bq8_offset + 2].qs + iqs8 + 1);
            const float d8_0 = __low2float(__ldg(&by[bq8_offset + 0].ds));
            const float d8_1 = __low2float(__ldg(&by[bq8_offset + 2].ds));
#else
            const int u00 = get_int_b4(by[bq8_offset + 0].qs, iqs8 + 0);
            const int u01 = get_int_b4(by[bq8_offset + 0].qs, iqs8 + 1);
            const int u10 = get_int_b4(by[bq8_offset + 2].qs, iqs8 + 0);
            const int u11 = get_int_b4(by[bq8_offset + 2].qs, iqs8 + 1);
            const float d8_0 = __low2float(by[bq8_offset + 0].ds);
            const float d8_1 = __low2float(by[bq8_offset + 2].ds);
#endif
            int s0 = ggml_cuda_dp4a(q00, u00, 0);
            s0     = ggml_cuda_dp4a(q01, u01, s0);
            int s1 = ggml_cuda_dp4a(q10, u10, 0);
            s1     = ggml_cuda_dp4a(q11, u11, s1);
            tmp[j][i] += d * (d8_0 * (s0 * sc0) + d8_1 * (s1 * sc1));
        }
    };

    if (row0 + c_rows_per_warp <= nrows_x) {
        for (int kbx = kbx0; kbx < nb; kbx += 2) {
            const int kby = kbx * 8;
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                process_row(i, x_base + (size_t) i * row_bytes, kbx, kby);
            }
        }
    } else {
        for (int kbx = kbx0; kbx < nb; kbx += 2) {
            const int kby = kbx * 8;
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                if (row0 + i < nrows_x) {
                    process_row(i, x_base + (size_t) i * row_bytes, kbx, kby);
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

// Per-row planar Q6_K Maxwell batched kernel (n=5..8): flips (j, i) inner loop so Q8_1 activations
// and their PRMT int16x2 unpacks are reused across c_rows_per_warp rows while weight PRMT unpacks
// are reused across c_ncols_dst columns (0-ULP bit-exact with mul_mat_vec_q6_k_sm52_planar).
template <int c_ncols_dst, int c_nwarps, int c_rows_per_warp>
__launch_bounds__(c_nwarps * 32, 2)
static __global__ void mul_mat_vec_q6_k_sm52_planar_batch(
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
    const int nb = ncols_x / QK_K;
    const size_t row_bytes = (size_t) nb * sizeof(block_q6_K);
    const int kbx0    = threadIdx.x >> 4;        // 0 or 1 (2 blocks/iter)
    const int lane16  = threadIdx.x & 15;        // 0..15
    const int kqs     = lane16 << 1;             // 0, 2, ..., 30
    const int half128 = kqs >> 4;
    const int rem16   = kqs & 15;
    const int bq8_offset   = 4 * half128 + (rem16 >> 3);
    const int scale_offset = 8 * half128 + (rem16 >> 2);
    const int vh_shift     = 2 * (rem16 >> 3);
    const int qh_u2_idx    = 4 * half128 + ((rem16 & 7) >> 1);
    const int iqs8         = kqs & 7;

    const int qh_off = nb * 128;
    const int sc_off = nb * 192;
    const int d_off  = nb * 208;

    const uint8_t * x_base = ((const uint8_t *) vx) + (size_t) row0 * row_bytes;
    const block_q8_1 * y_base = ((const block_q8_1 *) vy)
        + (size_t) blockIdx.z * stride_sample_y + (size_t) blockIdx.y * stride_channel_y;

    float tmp[c_ncols_dst][c_rows_per_warp] = {{0.0f}};
    const bool full_rows = (row0 + c_rows_per_warp <= nrows_x);

    for (int kbx = kbx0; kbx < nb; kbx += 2) {
        const int kby = kbx * 8;
        int q00[c_rows_per_warp], q01[c_rows_per_warp], q10[c_rows_per_warp], q11[c_rows_per_warp];
        int sc0[c_rows_per_warp], sc1[c_rows_per_warp];
        float d[c_rows_per_warp];

#pragma unroll
        for (int i = 0; i < c_rows_per_warp; ++i) {
            if (full_rows || row0 + i < nrows_x) {
                const uint8_t * r = x_base + (size_t) i * row_bytes;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                const uint2 vl = __ldg(((const uint2 *) r) + kbx * 16 + lane16);
                const uint2 vh = __ldg(((const uint2 *) (r + qh_off)) + kbx * 8 + qh_u2_idx);
                const int8_t * sc = (const int8_t *) (r + sc_off) + kbx * 16;
                sc0[i] = (int) __ldg(sc + scale_offset + 0);
                sc1[i] = (int) __ldg(sc + scale_offset + 4);
                d[i]   = __half2float(__ldg(((const half *) (r + d_off)) + kbx));
#else
                const uint2 vl = (((const uint2 *) r) + kbx * 16 + lane16)[0];
                const uint2 vh = (((const uint2 *) (r + qh_off)) + kbx * 8 + qh_u2_idx)[0];
                const int8_t * sc = (const int8_t *) (r + sc_off) + kbx * 16;
                sc0[i] = (int) sc[scale_offset + 0];
                sc1[i] = (int) sc[scale_offset + 4];
                d[i]   = __half2float((((const half *) (r + d_off)) + kbx)[0]);
#endif
                const int vh0 = ((int) vh.x) >> vh_shift;
                const int vh1 = ((int) vh.y) >> vh_shift;
                q00[i] = (int) (((uint32_t) ((vl.x & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
                q01[i] = (int) (((uint32_t) ((vl.y & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
                q10[i] = (int) (((uint32_t) (((vl.x >> 4) & 0x0F0F0F0Fu) | (((vh0 >> 4) << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
                q11[i] = (int) (((uint32_t) (((vl.y >> 4) & 0x0F0F0F0Fu) | (((vh1 >> 4) << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
            } else {
                q00[i] = q01[i] = q10[i] = q11[i] = 0;
                sc0[i] = sc1[i] = 0;
                d[i] = 0.0f;
            }
        }

#pragma unroll
        for (int j = 0; j < c_ncols_dst; ++j) {
            const block_q8_1 * by = y_base + (size_t) j * stride_col_y + kby;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
            const int u00 = (int) __ldg((const uint32_t *) by[bq8_offset + 0].qs + iqs8 + 0);
            const int u01 = (int) __ldg((const uint32_t *) by[bq8_offset + 0].qs + iqs8 + 1);
            const int u10 = (int) __ldg((const uint32_t *) by[bq8_offset + 2].qs + iqs8 + 0);
            const int u11 = (int) __ldg((const uint32_t *) by[bq8_offset + 2].qs + iqs8 + 1);
            const float d8_0 = __low2float(__ldg(&by[bq8_offset + 0].ds));
            const float d8_1 = __low2float(__ldg(&by[bq8_offset + 2].ds));
#else
            const int u00 = get_int_b4(by[bq8_offset + 0].qs, iqs8 + 0);
            const int u01 = get_int_b4(by[bq8_offset + 0].qs, iqs8 + 1);
            const int u10 = get_int_b4(by[bq8_offset + 2].qs, iqs8 + 0);
            const int u11 = get_int_b4(by[bq8_offset + 2].qs, iqs8 + 1);
            const float d8_0 = __low2float(by[bq8_offset + 0].ds);
            const float d8_1 = __low2float(by[bq8_offset + 2].ds);
#endif
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                int s0 = ggml_cuda_dp4a(q00[i], u00, 0);
                s0     = ggml_cuda_dp4a(q01[i], u01, s0);
                int s1 = ggml_cuda_dp4a(q10[i], u10, 0);
                s1     = ggml_cuda_dp4a(q11[i], u11, s1);
                tmp[j][i] += d[i] * (d8_0 * (s0 * sc0[i]) + d8_1 * (s1 * sc1[i]));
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

// Per-row planar Q8_0 Maxwell n=1 kernel using 128-bit coalesced int4 __ldg loads (291+ GB/s on GM200).
// Supports optional SwiGLU/bias fusion (shared experts ffn_gate_shexp + ffn_up_shexp).
template <int c_nwarps, int c_rows_per_warp, bool has_fusion>
__launch_bounds__(c_nwarps * 32, 2)
static __global__ void mul_mat_vec_q8_0_sm52_planar_i4_n1(
        const void * __restrict__ vx, const void * __restrict__ vy,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    const uint32_t row0 = (blockIdx.x * c_nwarps + threadIdx.y) * c_rows_per_warp;
    if (row0 >= nrows_x) {
        return;
    }
    const int nb = ncols_x / QK8_0;
    const size_t row_bytes = (size_t) nb * sizeof(block_q8_0);
    const size_t d_off = (size_t) nb * QK8_0;
    const int blk0 = threadIdx.x >> 1;      // 0..15 (16 blocks/iter)
    const int half_blk = threadIdx.x & 1;   // 0 or 1

    const uint8_t * x_base = ((const uint8_t *) vx) + (size_t) row0 * row_bytes;
    const block_q8_1 * y_base = ((const block_q8_1 *) vy)
        + (size_t) blockIdx.z * stride_sample_y + (size_t) blockIdx.y * stride_channel_y;

    bool use_gate = false;
    const uint8_t * g_base = nullptr;
    if constexpr (has_fusion) {
        use_gate = fusion.gate != nullptr;
        if (use_gate) {
            g_base = ((const uint8_t *) fusion.gate) + (size_t) row0 * row_bytes;
        }
    }

    float tmp[c_rows_per_warp] = {0.0f};
    float tmp_gate[c_rows_per_warp] = {0.0f};

    if (row0 + c_rows_per_warp <= nrows_x) {
        const int4 * px[c_rows_per_warp];
        const half * pd[c_rows_per_warp];
        const int4 * pg[c_rows_per_warp];
        const half * pgd[c_rows_per_warp];
#pragma unroll
        for (int i = 0; i < c_rows_per_warp; ++i) {
            const uint8_t * r = x_base + (size_t) i * row_bytes;
            px[i] = ((const int4 *) r) + threadIdx.x;
            pd[i] = ((const half *) (r + d_off)) + blk0;
            if constexpr (has_fusion) {
                if (use_gate) {
                    const uint8_t * gr = g_base + (size_t) i * row_bytes;
                    pg[i]  = ((const int4 *) gr) + threadIdx.x;
                    pgd[i] = ((const half *) (gr + d_off)) + blk0;
                }
            }
        }
        for (int blk = blk0; blk < nb; blk += 16) {
            int4 qx[c_rows_per_warp];
            float dx[c_rows_per_warp];
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                qx[i] = __ldg(px[i]);
                dx[i] = __half2float(__ldg(pd[i]));
#else
                qx[i] = *px[i];
                dx[i] = __half2float(*pd[i]);
#endif
                px[i] += 32;
                pd[i] += 16;
            }
            const block_q8_1 * by = y_base + blk;
            const uint32_t * py = ((const uint32_t *) by->qs) + half_blk * 4;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
            const float d8 = __low2float(__ldg(&by->ds));
            const sm52_u4_unpacked u0 = sm52_unpack_s8x4(__ldg(py + 0));
            const sm52_u4_unpacked u1 = sm52_unpack_s8x4(__ldg(py + 1));
            const sm52_u4_unpacked u2 = sm52_unpack_s8x4(__ldg(py + 2));
            const sm52_u4_unpacked u3 = sm52_unpack_s8x4(__ldg(py + 3));
#else
            const float d8 = __low2float(by->ds);
            const sm52_u4_unpacked u0 = sm52_unpack_s8x4(py[0]);
            const sm52_u4_unpacked u1 = sm52_unpack_s8x4(py[1]);
            const sm52_u4_unpacked u2 = sm52_unpack_s8x4(py[2]);
            const sm52_u4_unpacked u3 = sm52_unpack_s8x4(py[3]);
#endif
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                int s = sm52_dp4a_prepacked((uint32_t) qx[i].x, u0, 0);
                s     = sm52_dp4a_prepacked((uint32_t) qx[i].y, u1, s);
                s     = sm52_dp4a_prepacked((uint32_t) qx[i].z, u2, s);
                s     = sm52_dp4a_prepacked((uint32_t) qx[i].w, u3, s);
                tmp[i] += (dx[i] * d8) * float(s);
                if constexpr (has_fusion) {
                    if (use_gate) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                        const int4 gq  = __ldg(pg[i]);
                        const float gd = __half2float(__ldg(pgd[i]));
#else
                        const int4 gq  = *pg[i];
                        const float gd = __half2float(*pgd[i]);
#endif
                        pg[i]  += 32;
                        pgd[i] += 16;
                        int gs = sm52_dp4a_prepacked((uint32_t) gq.x, u0, 0);
                        gs     = sm52_dp4a_prepacked((uint32_t) gq.y, u1, gs);
                        gs     = sm52_dp4a_prepacked((uint32_t) gq.z, u2, gs);
                        gs     = sm52_dp4a_prepacked((uint32_t) gq.w, u3, gs);
                        tmp_gate[i] += (gd * d8) * float(gs);
                    }
                }
            }
        }
    } else {
        for (int blk = blk0; blk < nb; blk += 16) {
            const block_q8_1 * by = y_base + blk;
            const uint32_t * py = ((const uint32_t *) by->qs) + half_blk * 4;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
            const float d8 = __low2float(__ldg(&by->ds));
            const sm52_u4_unpacked u0 = sm52_unpack_s8x4(__ldg(py + 0));
            const sm52_u4_unpacked u1 = sm52_unpack_s8x4(__ldg(py + 1));
            const sm52_u4_unpacked u2 = sm52_unpack_s8x4(__ldg(py + 2));
            const sm52_u4_unpacked u3 = sm52_unpack_s8x4(__ldg(py + 3));
#else
            const float d8 = __low2float(by->ds);
            const sm52_u4_unpacked u0 = sm52_unpack_s8x4(py[0]);
            const sm52_u4_unpacked u1 = sm52_unpack_s8x4(py[1]);
            const sm52_u4_unpacked u2 = sm52_unpack_s8x4(py[2]);
            const sm52_u4_unpacked u3 = sm52_unpack_s8x4(py[3]);
#endif
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                if (row0 + i < nrows_x) {
                    const uint8_t * r = x_base + (size_t) i * row_bytes;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                    const int4 q  = __ldg(((const int4 *) r) + blk * 2 + half_blk);
                    const float d = __half2float(__ldg(((const half *) (r + d_off)) + blk));
#else
                    const int4 q  = ((const int4 *) r)[blk * 2 + half_blk];
                    const float d = __half2float(((const half *) (r + d_off))[blk]);
#endif
                    int s = sm52_dp4a_prepacked((uint32_t) q.x, u0, 0);
                    s     = sm52_dp4a_prepacked((uint32_t) q.y, u1, s);
                    s     = sm52_dp4a_prepacked((uint32_t) q.z, u2, s);
                    s     = sm52_dp4a_prepacked((uint32_t) q.w, u3, s);
                    tmp[i] += (d * d8) * float(s);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            const uint8_t * gr = g_base + (size_t) i * row_bytes;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                            const int4 gq  = __ldg(((const int4 *) gr) + blk * 2 + half_blk);
                            const float gd = __half2float(__ldg(((const half *) (gr + d_off)) + blk));
#else
                            const int4 gq  = ((const int4 *) gr)[blk * 2 + half_blk];
                            const float gd = __half2float(((const half *) (gr + d_off))[blk]);
#endif
                            int gs = sm52_dp4a_prepacked((uint32_t) gq.x, u0, 0);
                            gs     = sm52_dp4a_prepacked((uint32_t) gq.y, u1, gs);
                            gs     = sm52_dp4a_prepacked((uint32_t) gq.z, u2, gs);
                            gs     = sm52_dp4a_prepacked((uint32_t) gq.w, u3, gs);
                            tmp_gate[i] += (gd * d8) * float(gs);
                        }
                    }
                }
            }
        }
    }

    float * dst_base = dst + (size_t) blockIdx.z * stride_sample_dst + (size_t) blockIdx.y * stride_channel_dst + row0;

#pragma unroll
    for (int i = 0; i < c_rows_per_warp; ++i) {
        tmp[i] = warp_reduce_sum<32>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = warp_reduce_sum<32>(tmp_gate[i]);
            }
        }
        if (threadIdx.x == 0 && row0 + i < nrows_x) {
            float result = tmp[i];
            if constexpr (has_fusion) {
                const size_t bias_idx = (size_t) blockIdx.z * stride_sample_dst + (size_t) blockIdx.y * stride_channel_dst + row0 + i;
                if (fusion.x_bias) {
                    result += ((const float *) fusion.x_bias)[bias_idx];
                }
                if (use_gate) {
                    float gate_value = tmp_gate[i];
                    if (fusion.gate_bias) {
                        gate_value += ((const float *) fusion.gate_bias)[bias_idx];
                    }
                    switch (fusion.glu_op) {
                        case GGML_GLU_OP_SWIGLU:
                            result *= ggml_cuda_op_silu_single(gate_value);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            result *= ggml_cuda_op_gelu_single(gate_value);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI:
                            result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                            break;
                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, fusion.glu_limit);
                            break;
                        default:
                            result = result * gate_value;
                            break;
                    }
                }
            }
            dst_base[i] = result;
        }
    }
    GGML_UNUSED_VARS(tmp_gate);
}

// Per-row planar Q8_0 Maxwell n=1 uint2 kernel (for nb == 8, i.e., ne0 == 256, keeping all 32 lanes active).
template <int c_nwarps, int c_rows_per_warp, bool has_fusion>
__launch_bounds__(c_nwarps * 32, 2)
static __global__ void mul_mat_vec_q8_0_sm52_planar_i2_n1(
        const void * __restrict__ vx, const void * __restrict__ vy,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    const uint32_t row0 = (blockIdx.x * c_nwarps + threadIdx.y) * c_rows_per_warp;
    if (row0 >= nrows_x) {
        return;
    }
    const int nb = ncols_x / QK8_0;
    const size_t row_bytes = (size_t) nb * sizeof(block_q8_0);
    const size_t d_off = (size_t) nb * QK8_0;
    const int blk0 = threadIdx.x >> 2;        // 0..7 (8 blocks/iter)
    const int kqs  = (threadIdx.x & 3) << 1;  // 0, 2, 4, 6

    const uint8_t * x_base = ((const uint8_t *) vx) + (size_t) row0 * row_bytes;
    const block_q8_1 * y_base = ((const block_q8_1 *) vy)
        + (size_t) blockIdx.z * stride_sample_y + (size_t) blockIdx.y * stride_channel_y;

    bool use_gate = false;
    const uint8_t * g_base = nullptr;
    if constexpr (has_fusion) {
        use_gate = fusion.gate != nullptr;
        if (use_gate) {
            g_base = ((const uint8_t *) fusion.gate) + (size_t) row0 * row_bytes;
        }
    }

    float tmp[c_rows_per_warp] = {0.0f};
    float tmp_gate[c_rows_per_warp] = {0.0f};

    for (int blk = blk0; blk < nb; blk += 8) {
        const block_q8_1 * by = y_base + blk;
        const uint32_t * py = ((const uint32_t *) by->qs) + kqs;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
        const float d8 = __low2float(__ldg(&by->ds));
        const sm52_u4_unpacked u0 = sm52_unpack_s8x4(__ldg(py + 0));
        const sm52_u4_unpacked u1 = sm52_unpack_s8x4(__ldg(py + 1));
#else
        const float d8 = __low2float(by->ds);
        const sm52_u4_unpacked u0 = sm52_unpack_s8x4(py[0]);
        const sm52_u4_unpacked u1 = sm52_unpack_s8x4(py[1]);
#endif
#pragma unroll
        for (int i = 0; i < c_rows_per_warp; ++i) {
            if (row0 + i < nrows_x) {
                const uint8_t * r = x_base + (size_t) i * row_bytes;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                const uint2 q = __ldg(((const uint2 *) r) + blk * 4 + (threadIdx.x & 3));
                const float d = __half2float(__ldg(((const half *) (r + d_off)) + blk));
#else
                const uint2 q = ((const uint2 *) r)[blk * 4 + (threadIdx.x & 3)];
                const float d = __half2float(((const half *) (r + d_off))[blk]);
#endif
                int s = sm52_dp4a_prepacked(q.x, u0, 0);
                s     = sm52_dp4a_prepacked(q.y, u1, s);
                tmp[i] += (d * d8) * float(s);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        const uint8_t * gr = g_base + (size_t) i * row_bytes;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                        const uint2 gq = __ldg(((const uint2 *) gr) + blk * 4 + (threadIdx.x & 3));
                        const float gd = __half2float(__ldg(((const half *) (gr + d_off)) + blk));
#else
                        const uint2 gq = ((const uint2 *) gr)[blk * 4 + (threadIdx.x & 3)];
                        const float gd = __half2float(((const half *) (gr + d_off))[blk]);
#endif
                        int gs = sm52_dp4a_prepacked(gq.x, u0, 0);
                        gs     = sm52_dp4a_prepacked(gq.y, u1, gs);
                        tmp_gate[i] += (gd * d8) * float(gs);
                    }
                }
            }
        }
    }

    float * dst_base = dst + (size_t) blockIdx.z * stride_sample_dst + (size_t) blockIdx.y * stride_channel_dst + row0;

#pragma unroll
    for (int i = 0; i < c_rows_per_warp; ++i) {
        tmp[i] = warp_reduce_sum<32>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = warp_reduce_sum<32>(tmp_gate[i]);
            }
        }
        if (threadIdx.x == 0 && row0 + i < nrows_x) {
            float result = tmp[i];
            if constexpr (has_fusion) {
                const size_t bias_idx = (size_t) blockIdx.z * stride_sample_dst + (size_t) blockIdx.y * stride_channel_dst + row0 + i;
                if (fusion.x_bias) {
                    result += ((const float *) fusion.x_bias)[bias_idx];
                }
                if (use_gate) {
                    float gate_value = tmp_gate[i];
                    if (fusion.gate_bias) {
                        gate_value += ((const float *) fusion.gate_bias)[bias_idx];
                    }
                    switch (fusion.glu_op) {
                        case GGML_GLU_OP_SWIGLU:
                            result *= ggml_cuda_op_silu_single(gate_value);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            result *= ggml_cuda_op_gelu_single(gate_value);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI:
                            result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                            break;
                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, fusion.glu_limit);
                            break;
                        default:
                            result = result * gate_value;
                            break;
                    }
                }
            }
            dst_base[i] = result;
        }
    }
    GGML_UNUSED_VARS(tmp_gate);
}

// Per-row planar Q8_0 streaming kernel for n=2..4 large-m (nrows_x > 512, nw=4, rpw=4).
// Streams 1 row at a time with 64-bit uint2 __ldg loads to avoid register spill while keeping high occupancy.
template <int c_ncols_dst, int c_nwarps, int c_rows_per_warp>
__launch_bounds__(c_nwarps * 32, 2)
static __global__ void mul_mat_vec_q8_0_sm52_planar_i2_stream(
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
    const int nb = ncols_x / QK8_0;
    const size_t row_bytes = (size_t) nb * sizeof(block_q8_0);
    const size_t d_off = (size_t) nb * QK8_0;
    const int blk0 = threadIdx.x >> 2;        // 0..7
    const int kqs  = (threadIdx.x & 3) << 1;  // 0, 2, 4, 6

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
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                const uint2 qx = __ldg(px[i]);
                const float dx = __half2float(__ldg(pd[i]));
#else
                const uint2 qx = *px[i];
                const float dx = __half2float(*pd[i]);
#endif
                px[i] += 32;
                pd[i] += 8;
                const sm52_u4_unpacked ux0 = sm52_unpack_s8x4(qx.x);
                const sm52_u4_unpacked ux1 = sm52_unpack_s8x4(qx.y);
#pragma unroll
                for (int j = 0; j < c_ncols_dst; ++j) {
                    const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                    const uint32_t u0 = __ldg((const uint32_t *) by->qs + kqs + 0);
                    const uint32_t u1 = __ldg((const uint32_t *) by->qs + kqs + 1);
                    const float d8 = __low2float(__ldg(&by->ds));
#else
                    const uint32_t u0 = ((const uint32_t *) by->qs)[kqs + 0];
                    const uint32_t u1 = ((const uint32_t *) by->qs)[kqs + 1];
                    const float d8 = __low2float(by->ds);
#endif
                    int s = sm52_dp4a_prepacked(u0, ux0, 0);
                    s     = sm52_dp4a_prepacked(u1, ux1, s);
                    tmp[j][i] += (dx * d8) * float(s);
                }
            }
        }
    } else {
        for (int blk = blk0; blk < nb; blk += 8) {
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                if (row0 + i < nrows_x) {
                    const uint8_t * r = x_base + (size_t) i * row_bytes;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                    const uint2 qx = __ldg(((const uint2 *) r) + blk * 4 + (threadIdx.x & 3));
                    const float dx = __half2float(__ldg(((const half *) (r + d_off)) + blk));
#else
                    const uint2 qx = ((const uint2 *) r)[blk * 4 + (threadIdx.x & 3)];
                    const float dx = __half2float(((const half *) (r + d_off))[blk]);
#endif
                    const sm52_u4_unpacked ux0 = sm52_unpack_s8x4(qx.x);
                    const sm52_u4_unpacked ux1 = sm52_unpack_s8x4(qx.y);
#pragma unroll
                    for (int j = 0; j < c_ncols_dst; ++j) {
                        const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                        const uint32_t u0 = __ldg((const uint32_t *) by->qs + kqs + 0);
                        const uint32_t u1 = __ldg((const uint32_t *) by->qs + kqs + 1);
                        const float d8 = __low2float(__ldg(&by->ds));
#else
                        const uint32_t u0 = ((const uint32_t *) by->qs)[kqs + 0];
                        const uint32_t u1 = ((const uint32_t *) by->qs)[kqs + 1];
                        const float d8 = __low2float(by->ds);
#endif
                        int s = sm52_dp4a_prepacked(u0, ux0, 0);
                        s     = sm52_dp4a_prepacked(u1, ux1, s);
                        tmp[j][i] += (dx * d8) * float(s);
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

// Per-row planar Q8_0 4-phase int4 batch kernel for n=2..4 small-m (nrows_x <= 512, nb >= 16, nw=2, rpw=2).
template <int c_ncols_dst, int c_nwarps, int c_rows_per_warp>
__launch_bounds__(c_nwarps * 32, 2)
static __global__ void mul_mat_vec_q8_0_sm52_planar_i4_batch(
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
    const int nb = ncols_x / QK8_0;
    const size_t row_bytes = (size_t) nb * sizeof(block_q8_0);
    const size_t d_off = (size_t) nb * QK8_0;
    const int blk0 = threadIdx.x >> 1;      // 0..15
    const int half_blk = threadIdx.x & 1;   // 0 or 1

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
            int4 qx[c_rows_per_warp];
            float dx[c_rows_per_warp];
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                qx[i] = __ldg(px[i]);
                dx[i] = __half2float(__ldg(pd[i]));
#else
                qx[i] = *px[i];
                dx[i] = __half2float(*pd[i]);
#endif
                px[i] += 32;
                pd[i] += 16;
            }
            uint32_t qy0[c_ncols_dst], qy1[c_ncols_dst], qy2[c_ncols_dst], qy3[c_ncols_dst];
            float d8[c_ncols_dst];
#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
                const uint32_t * py = ((const uint32_t *) by->qs) + half_blk * 4;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                qy0[j] = __ldg(py + 0);
                qy1[j] = __ldg(py + 1);
                qy2[j] = __ldg(py + 2);
                qy3[j] = __ldg(py + 3);
                d8[j]  = __low2float(__ldg(&by->ds));
#else
                qy0[j] = py[0];
                qy1[j] = py[1];
                qy2[j] = py[2];
                qy3[j] = py[3];
                d8[j]  = __low2float(by->ds);
#endif
            }
            int sumi[c_ncols_dst][c_rows_per_warp];
            sm52_u4_unpacked ux[c_rows_per_warp];
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) ux[i] = sm52_unpack_s8x4((uint32_t) qx[i].x);
#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const sm52_u4_unpacked uy = sm52_unpack_s8x4(qy0[j]);
#pragma unroll
                for (int i = 0; i < c_rows_per_warp; ++i) sumi[j][i] = sm52_dp4a_unpacked(ux[i], uy, 0);
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) ux[i] = sm52_unpack_s8x4((uint32_t) qx[i].y);
#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const sm52_u4_unpacked uy = sm52_unpack_s8x4(qy1[j]);
#pragma unroll
                for (int i = 0; i < c_rows_per_warp; ++i) sumi[j][i] = sm52_dp4a_unpacked(ux[i], uy, sumi[j][i]);
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) ux[i] = sm52_unpack_s8x4((uint32_t) qx[i].z);
#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const sm52_u4_unpacked uy = sm52_unpack_s8x4(qy2[j]);
#pragma unroll
                for (int i = 0; i < c_rows_per_warp; ++i) sumi[j][i] = sm52_dp4a_unpacked(ux[i], uy, sumi[j][i]);
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) ux[i] = sm52_unpack_s8x4((uint32_t) qx[i].w);
#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const sm52_u4_unpacked uy = sm52_unpack_s8x4(qy3[j]);
#pragma unroll
                for (int i = 0; i < c_rows_per_warp; ++i) {
                    const int s = sm52_dp4a_unpacked(ux[i], uy, sumi[j][i]);
                    tmp[j][i] += (dx[i] * d8[j]) * float(s);
                }
            }
        }
    } else {
        for (int blk = blk0; blk < nb; blk += 16) {
            uint32_t qy0[c_ncols_dst], qy1[c_ncols_dst], qy2[c_ncols_dst], qy3[c_ncols_dst];
            float d8[c_ncols_dst];
#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
                const uint32_t * py = ((const uint32_t *) by->qs) + half_blk * 4;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                qy0[j] = __ldg(py + 0);
                qy1[j] = __ldg(py + 1);
                qy2[j] = __ldg(py + 2);
                qy3[j] = __ldg(py + 3);
                d8[j]  = __low2float(__ldg(&by->ds));
#else
                qy0[j] = py[0];
                qy1[j] = py[1];
                qy2[j] = py[2];
                qy3[j] = py[3];
                d8[j]  = __low2float(by->ds);
#endif
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                if (row0 + i < nrows_x) {
                    const uint8_t * r = x_base + (size_t) i * row_bytes;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                    const int4 q  = __ldg(((const int4 *) r) + blk * 2 + half_blk);
                    const float d = __half2float(__ldg(((const half *) (r + d_off)) + blk));
#else
                    const int4 q  = ((const int4 *) r)[blk * 2 + half_blk];
                    const float d = __half2float(((const half *) (r + d_off))[blk]);
#endif
                    const sm52_u4_unpacked ux0 = sm52_unpack_s8x4((uint32_t) q.x);
                    const sm52_u4_unpacked ux1 = sm52_unpack_s8x4((uint32_t) q.y);
                    const sm52_u4_unpacked ux2 = sm52_unpack_s8x4((uint32_t) q.z);
                    const sm52_u4_unpacked ux3 = sm52_unpack_s8x4((uint32_t) q.w);
#pragma unroll
                    for (int j = 0; j < c_ncols_dst; ++j) {
                        int s = sm52_dp4a_prepacked(qy0[j], ux0, 0);
                        s     = sm52_dp4a_prepacked(qy1[j], ux1, s);
                        s     = sm52_dp4a_prepacked(qy2[j], ux2, s);
                        s     = sm52_dp4a_prepacked(qy3[j], ux3, s);
                        tmp[j][i] += (d * d8[j]) * float(s);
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

// Per-row planar Q8_0 2-phase uint2 batch kernel for n=5..8 (and nb==8 n=2..4), nw=2, rpw=2.
template <int c_ncols_dst, int c_nwarps, int c_rows_per_warp>
__launch_bounds__(c_nwarps * 32, 2)
static __global__ void mul_mat_vec_q8_0_sm52_planar_i2_batch(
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
    const int nb = ncols_x / QK8_0;
    const size_t row_bytes = (size_t) nb * sizeof(block_q8_0);
    const size_t d_off = (size_t) nb * QK8_0;
    const int blk0 = threadIdx.x >> 2;        // 0..7
    const int kqs  = (threadIdx.x & 3) << 1;  // 0, 2, 4, 6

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
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                qx[i] = __ldg(px[i]);
                dx[i] = __half2float(__ldg(pd[i]));
#else
                qx[i] = *px[i];
                dx[i] = __half2float(*pd[i]);
#endif
                px[i] += 32;
                pd[i] += 8;
            }
            uint32_t ry0[c_ncols_dst], ry1[c_ncols_dst];
            float d8[c_ncols_dst];
#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                ry0[j] = __ldg((const uint32_t *) by->qs + kqs + 0);
                ry1[j] = __ldg((const uint32_t *) by->qs + kqs + 1);
                d8[j]  = __low2float(__ldg(&by->ds));
#else
                ry0[j] = ((const uint32_t *) by->qs)[kqs + 0];
                ry1[j] = ((const uint32_t *) by->qs)[kqs + 1];
                d8[j]  = __low2float(by->ds);
#endif
            }
            int sumi[c_ncols_dst][c_rows_per_warp];
            sm52_u4_unpacked ux[c_rows_per_warp];
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) ux[i] = sm52_unpack_s8x4(qx[i].x);
#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const sm52_u4_unpacked uy = sm52_unpack_s8x4(ry0[j]);
#pragma unroll
                for (int i = 0; i < c_rows_per_warp; ++i) sumi[j][i] = sm52_dp4a_unpacked(ux[i], uy, 0);
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) ux[i] = sm52_unpack_s8x4(qx[i].y);
#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const sm52_u4_unpacked uy = sm52_unpack_s8x4(ry1[j]);
#pragma unroll
                for (int i = 0; i < c_rows_per_warp; ++i) {
                    const int s = sm52_dp4a_unpacked(ux[i], uy, sumi[j][i]);
                    tmp[j][i] += (dx[i] * d8[j]) * float(s);
                }
            }
        }
    } else {
        for (int blk = blk0; blk < nb; blk += 8) {
            uint32_t ry0[c_ncols_dst], ry1[c_ncols_dst];
            float d8[c_ncols_dst];
#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                ry0[j] = __ldg((const uint32_t *) by->qs + kqs + 0);
                ry1[j] = __ldg((const uint32_t *) by->qs + kqs + 1);
                d8[j]  = __low2float(__ldg(&by->ds));
#else
                ry0[j] = ((const uint32_t *) by->qs)[kqs + 0];
                ry1[j] = ((const uint32_t *) by->qs)[kqs + 1];
                d8[j]  = __low2float(by->ds);
#endif
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                if (row0 + i < nrows_x) {
                    const uint8_t * r = x_base + (size_t) i * row_bytes;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                    const uint2 qx = __ldg(((const uint2 *) r) + blk * 4 + (threadIdx.x & 3));
                    const float dx = __half2float(__ldg(((const half *) (r + d_off)) + blk));
#else
                    const uint2 qx = ((const uint2 *) r)[blk * 4 + (threadIdx.x & 3)];
                    const float dx = __half2float(((const half *) (r + d_off))[blk]);
#endif
                    const sm52_u4_unpacked ux0 = sm52_unpack_s8x4(qx.x);
                    const sm52_u4_unpacked ux1 = sm52_unpack_s8x4(qx.y);
#pragma unroll
                    for (int j = 0; j < c_ncols_dst; ++j) {
                        int s = sm52_dp4a_prepacked(ry0[j], ux0, 0);
                        s     = sm52_dp4a_prepacked(ry1[j], ux1, s);
                        tmp[j][i] += (dx * d8[j]) * float(s);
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


// Per-row planar Q8_0 multi-token fused gate+up+GLU kernel for n=2..8 (shared experts ffn_gate_shexp + ffn_up_shexp).
// Uses 1 row/warp, 2 warps/CTA so y (Q8_1) is loaded and PRMT-unpacked ONCE across both up and gate without spilling regs.
template <int c_ncols_dst, int c_nwarps>
__launch_bounds__(c_nwarps * 32, 4)
static __global__ void mul_mat_vec_q8_0_sm52_planar_i2_batch_fused(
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
    const int nb = ncols_x / QK8_0;
    const size_t row_bytes = (size_t) nb * sizeof(block_q8_0);
    const size_t d_off = (size_t) nb * QK8_0;
    const int blk0 = threadIdx.x >> 2;        // 0..7
    const int kqs  = (threadIdx.x & 3) << 1;  // 0, 2, 4, 6

    const uint8_t * r_up   = ((const uint8_t *) vx)          + (size_t) row * row_bytes;
    const uint8_t * r_gate = ((const uint8_t *) fusion.gate) + (size_t) row * row_bytes;
    const uint2 * px_up   = ((const uint2 *) r_up)   + threadIdx.x;
    const half  * pd_up   = ((const half  *) (r_up   + d_off)) + blk0;
    const uint2 * px_gate = ((const uint2 *) r_gate) + threadIdx.x;
    const half  * pd_gate = ((const half  *) (r_gate + d_off)) + blk0;

    const block_q8_1 * y_base = ((const block_q8_1 *) vy)
        + (size_t) blockIdx.z * stride_sample_y + (size_t) blockIdx.y * stride_channel_y;

    float tmp_up[c_ncols_dst]   = {0.0f};
    float tmp_gate[c_ncols_dst] = {0.0f};

    for (int blk = blk0; blk < nb; blk += 8) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
        const uint2 qx_u = __ldg(px_up);
        const float dx_u = __half2float(__ldg(pd_up));
        const uint2 qx_g = __ldg(px_gate);
        const float dx_g = __half2float(__ldg(pd_gate));
#else
        const uint2 qx_u = *px_up;
        const float dx_u = __half2float(*pd_up);
        const uint2 qx_g = *px_gate;
        const float dx_g = __half2float(*pd_gate);
#endif
        px_up   += 32;
        pd_up   += 8;
        px_gate += 32;
        pd_gate += 8;

        int sum_u[c_ncols_dst], sum_g[c_ncols_dst];
        float d8[c_ncols_dst];
        {
            const sm52_u4_unpacked ux_u = sm52_unpack_s8x4(qx_u.x);
            const sm52_u4_unpacked ux_g = sm52_unpack_s8x4(qx_g.x);
#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                const uint32_t ry0 = __ldg((const uint32_t *) by->qs + kqs + 0);
                d8[j]              = __low2float(__ldg(&by->ds));
#else
                const uint32_t ry0 = ((const uint32_t *) by->qs)[kqs + 0];
                d8[j]              = __low2float(by->ds);
#endif
                const sm52_u4_unpacked uy = sm52_unpack_s8x4(ry0);
                sum_u[j] = sm52_dp4a_unpacked(ux_u, uy, 0);
                sum_g[j] = sm52_dp4a_unpacked(ux_g, uy, 0);
            }
        }
        {
            const sm52_u4_unpacked ux_u = sm52_unpack_s8x4(qx_u.y);
            const sm52_u4_unpacked ux_g = sm52_unpack_s8x4(qx_g.y);
#pragma unroll
            for (int j = 0; j < c_ncols_dst; ++j) {
                const block_q8_1 * by = y_base + (size_t) j * stride_col_y + blk;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
                const uint32_t ry1 = __ldg((const uint32_t *) by->qs + kqs + 1);
#else
                const uint32_t ry1 = ((const uint32_t *) by->qs)[kqs + 1];
#endif
                const sm52_u4_unpacked uy = sm52_unpack_s8x4(ry1);
                const int su = sm52_dp4a_unpacked(ux_u, uy, sum_u[j]);
                const int sg = sm52_dp4a_unpacked(ux_g, uy, sum_g[j]);
                tmp_up[j]   += (dx_u * d8[j]) * float(su);
                tmp_gate[j] += (dx_g * d8[j]) * float(sg);
            }
        }
    }

    float * dst_base = dst + (size_t) blockIdx.z * stride_sample_dst + (size_t) blockIdx.y * stride_channel_dst + row;
#pragma unroll
    for (int j = 0; j < c_ncols_dst; ++j) {
        const float u = warp_reduce_sum<32>(tmp_up[j]);
        const float g = warp_reduce_sum<32>(tmp_gate[j]);
        if (threadIdx.x == 0) {
            float res = u;
            switch (fusion.glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    res *= ggml_cuda_op_silu_single(g);
                    break;
                case GGML_GLU_OP_GEGLU:
                    res *= ggml_cuda_op_gelu_single(g);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    res = ggml_cuda_op_swiglu_oai_single(g, res);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    res = ggml_cuda_op_swiglu_clamp_single(g, res, fusion.glu_limit);
                    break;
                default:
                    res = res * g;
                    break;
            }
            dst_base[(size_t) j * stride_col_dst] = res;
        }
    }
}

// Zero-sync / zero-shared-mem Maxwell batch WPR kernel for ncols_dst = 2..4 (MTP & n-gram speculative verify!)
template <ggml_type type, int c_ncols_dst, int c_nwarps, int c_rows_per_warp>
__launch_bounds__(c_nwarps * 32, 2)
static __global__ void mul_mat_vec_q_sm52_wpr_batch(
        const void * __restrict__ vx, const void * __restrict__ vy,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint3 sample_ratio, const uint32_t stride_sample_x,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {

    const uint32_t row0 = (blockIdx.x * c_nwarps + threadIdx.y) * c_rows_per_warp;
    if (row0 >= nrows_x) {
        return;
    }

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = 32;
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const uint32_t channel_y   = channel_dst;
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    float tmp[c_ncols_dst][c_rows_per_warp] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y * stride_sample_y + channel_y * stride_channel_y;
    const int kbx_offset = sample_x * stride_sample_x + channel_x * stride_channel_x + row0 * stride_row_x;
    const int kqs  = vdr * (threadIdx.x % (qi / vdr));
    const int kbx0 = threadIdx.x / (qi / vdr);

    if (row0 + c_rows_per_warp <= nrows_x) {
        if constexpr (type == GGML_TYPE_Q8_0) {
            const block_q8_0 * bx_rows[c_rows_per_warp];
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                bx_rows[i] = ((const block_q8_0 *) vx) + kbx_offset + i * stride_row_x + kbx0;
            }
            for (int kbx = kbx0; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
#pragma unroll
                for (int i = 0; i < c_rows_per_warp; ++i) {
                    const block_q8_0 * bq8_0 = bx_rows[i];
                    bx_rows[i] += blocks_per_iter;
                    int v[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
                    for (int t = 0; t < VDR_Q8_0_Q8_1_MMVQ; ++t) {
                        v[t] = get_int_b2(bq8_0->qs, kqs + t);
                    }
                    const half d_x = bq8_0->d;
#pragma unroll
                    for (int j = 0; j < c_ncols_dst; ++j) {
                        const block_q8_1 * bq8_1 = &y[j * stride_col_y + kbx];
                        int u[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
                        for (int t = 0; t < VDR_Q8_0_Q8_1_MMVQ; ++t) {
                            u[t] = get_int_b4(bq8_1->qs, kqs + t);
                        }
                        tmp[j][i] += vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, u, d_x, __low2half(bq8_1->ds));
                    }
                }
            }
        } else {
            for (int kbx = kbx0; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk / QK8_1);
#pragma unroll
                for (int i = 0; i < c_rows_per_warp; ++i) {
                    const int kbx_row = kbx_offset + i * stride_row_x + kbx;
#pragma unroll
                    for (int j = 0; j < c_ncols_dst; ++j) {
                        tmp[j][i] += vec_dot_q_cuda(vx, &y[j * stride_col_y + kby], kbx_row, kqs);
                    }
                }
            }
        }
    } else {
        for (int kbx = kbx0; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                if (row0 + i < nrows_x) {
                    const int kbx_row = kbx_offset + i * stride_row_x + kbx;
#pragma unroll
                    for (int j = 0; j < c_ncols_dst; ++j) {
                        tmp[j][i] += vec_dot_q_cuda(vx, &y[j * stride_col_y + kby], kbx_row, kqs);
                    }
                }
            }
        }
    }

    float * dst_base = dst + sample_dst * stride_sample_dst + channel_dst * stride_channel_dst + row0;

#pragma unroll
    for (int j = 0; j < c_ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < c_rows_per_warp; ++i) {
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
            if (threadIdx.x == 0 && row0 + i < nrows_x) {
                dst_base[j * stride_col_dst + i] = tmp[j][i];
            }
        }
    }
}

// Q4_K specialized u-hoisted + dot2-hoisted Maxwell kernel (100% bit-exact with stock!)
static __device__ __forceinline__ float sm52_q4k_dot_hoisted(
        const block_q4_K * __restrict__ bq,
        const int bq8_offset, const int ir, const int j, const int jm, const uint32_t hi,
        const int u0, const int u1, const int u2, const int u3,
        const float d8_0, const float d8_1,
        const float d8_dot2_0, const float d8_dot2_1) {
    const int * q4 = (const int *)(bq->qs + 16 * bq8_offset + 4 * ir);
    const int v0 = __ldg(&q4[0]);
    const int v1 = __ldg(&q4[4]);

    const uint16_t * scales = (const uint16_t *)bq->scales;
    const uint32_t s0 = __ldg(&scales[jm + 0]);
    const uint32_t s2 = __ldg(&scales[jm + 2]);
    const uint32_t s4 = __ldg(&scales[jm + 4]);

    const uint16_t aux0 = (uint16_t)(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    const uint16_t aux1 = (uint16_t)(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));

    const int sc0 = aux0 & 0xFF;
    const int sc1 = aux0 >> 8;
    const int m0  = aux1 & 0xFF;
    const int m1  = aux1 >> 8;

    const int dot1_0 = ggml_cuda_dp4a(v1 & 0x0F0F0F0F, u1, ggml_cuda_dp4a(v0 & 0x0F0F0F0F, u0, 0));
    const int dot1_1 = ggml_cuda_dp4a((v1 >> 4) & 0x0F0F0F0F, u3, ggml_cuda_dp4a((v0 >> 4) & 0x0F0F0F0F, u2, 0));

    const float sumf_d = d8_0 * (float)(dot1_0 * sc0) + d8_1 * (float)(dot1_1 * sc1);
    const float sumf_m = d8_dot2_0 * (float)m0 + d8_dot2_1 * (float)m1;

    const float2 dm4f = __half22float2(__ldg(&bq->dm));
    return fmaf(dm4f.x, sumf_d, -dm4f.y * sumf_m);
}

template <int c_nwarps, int c_rows_per_warp, bool has_fusion>
__launch_bounds__(c_nwarps * 32, 2)
static __global__ void mul_mat_vec_q4k_sm52_hoist(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y,
        const uint32_t stride_row_x,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint3 sample_ratio, const uint32_t stride_sample_x,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {

    const uint32_t row0 = (blockIdx.x * c_nwarps + threadIdx.y) * c_rows_per_warp;
    if (row0 >= nrows_x) {
        return;
    }

    const int blocks_per_row_x = ncols_x / QK_K;
    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
    }

    const uint32_t sample_dst = blockIdx.z;
    uint32_t channel_x;
    if (shared_expert) {
        channel_x = 0;
    } else if (ids) {
        const int32_t id = ids[channel_dst];
        if (id < 0) {
            if (threadIdx.x == 0) {
                float * dst_row = dst + sample_dst * stride_sample_dst + channel_dst * stride_channel_dst + row0;
#pragma unroll
                for (int i = 0; i < c_rows_per_warp; ++i) {
                    if (row0 + i < nrows_x) {
                        dst_row[i] = 0.0f;
                    }
                }
            }
            return;
        }
        channel_x = (uint32_t) id;
    } else {
        channel_x = fastdiv(channel_dst, channel_ratio);
    }
    const uint32_t channel_y  = ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    const uint32_t sample_x   = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y   = sample_dst;

    bool use_gate = false;
    [[maybe_unused]] const block_q4_K * vgate = nullptr;
    if constexpr (has_fusion) {
        use_gate = fusion.gate != nullptr;
        vgate = (const block_q4_K *)(shared_expert ? fusion.shared_gate : fusion.gate);
    }

    const block_q4_K * x_base = ((const block_q4_K *) vx) + sample_x * stride_sample_x + channel_x * stride_channel_x + row0 * stride_row_x;
    const block_q4_K * g_base = (has_fusion && use_gate) ? (vgate + sample_x * stride_sample_x + channel_x * stride_channel_x + row0 * stride_row_x) : nullptr;
    const block_q8_1 * y_base = ((const block_q8_1 *) vy) + sample_y * stride_sample_y + channel_y * stride_channel_y;

    const int kbx0 = threadIdx.x >> 4; // 0 or 1
    const int tid16 = threadIdx.x & 15;
    const int bq8_offset = 2 * (tid16 >> 2); // 0, 2, 4, 6
    const int ir = tid16 & 3;
    const int j  = bq8_offset >> 1;
    const int jm = j & 1;
    const uint32_t hi = (uint32_t) -(int32_t)(j >= 2);

    float tmp[c_rows_per_warp] = {0.0f};
    float tmp_gate[c_rows_per_warp] = {0.0f};

    if (row0 + c_rows_per_warp <= nrows_x) {
        for (int kbx = kbx0; kbx < blocks_per_row_x; kbx += 2) {
            const block_q8_1 * bq8_0 = y_base + kbx * (QK_K / QK8_1) + bq8_offset;
            const block_q8_1 * bq8_1 = bq8_0 + 1;
            const int * q8_0 = (const int *)bq8_0->qs + ir;
            const int * q8_1 = (const int *)bq8_1->qs + ir;
            const int u0 = __ldg(&q8_0[0]);
            const int u1 = __ldg(&q8_0[4]);
            const int u2 = __ldg(&q8_1[0]);
            const int u3 = __ldg(&q8_1[4]);
            const float d8_0 = __low2float(__ldg(&bq8_0->ds));
            const float d8_1 = __low2float(__ldg(&bq8_1->ds));
            // Compute dot2 ONCE across all c_rows_per_warp rows + gate!
            const int dot2_0 = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, 0));
            const int dot2_1 = ggml_cuda_dp4a(0x01010101, u3, ggml_cuda_dp4a(0x01010101, u2, 0));
            const float d8_dot2_0 = d8_0 * (float)dot2_0;
            const float d8_dot2_1 = d8_1 * (float)dot2_1;

#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                tmp[i] += sm52_q4k_dot_hoisted(x_base + i * stride_row_x + kbx, bq8_offset, ir, j, jm, hi, u0, u1, u2, u3, d8_0, d8_1, d8_dot2_0, d8_dot2_1);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] += sm52_q4k_dot_hoisted(g_base + i * stride_row_x + kbx, bq8_offset, ir, j, jm, hi, u0, u1, u2, u3, d8_0, d8_1, d8_dot2_0, d8_dot2_1);
                    }
                }
            }
        }
    } else {
        for (int kbx = kbx0; kbx < blocks_per_row_x; kbx += 2) {
            const block_q8_1 * bq8_0 = y_base + kbx * (QK_K / QK8_1) + bq8_offset;
            const block_q8_1 * bq8_1 = bq8_0 + 1;
            const int * q8_0 = (const int *)bq8_0->qs + ir;
            const int * q8_1 = (const int *)bq8_1->qs + ir;
            const int u0 = __ldg(&q8_0[0]);
            const int u1 = __ldg(&q8_0[4]);
            const int u2 = __ldg(&q8_1[0]);
            const int u3 = __ldg(&q8_1[4]);
            const float d8_0 = __low2float(__ldg(&bq8_0->ds));
            const float d8_1 = __low2float(__ldg(&bq8_1->ds));
            const int dot2_0 = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, 0));
            const int dot2_1 = ggml_cuda_dp4a(0x01010101, u3, ggml_cuda_dp4a(0x01010101, u2, 0));
            const float d8_dot2_0 = d8_0 * (float)dot2_0;
            const float d8_dot2_1 = d8_1 * (float)dot2_1;

#pragma unroll
            for (int i = 0; i < c_rows_per_warp; ++i) {
                if (row0 + i < nrows_x) {
                    tmp[i] += sm52_q4k_dot_hoisted(x_base + i * stride_row_x + kbx, bq8_offset, ir, j, jm, hi, u0, u1, u2, u3, d8_0, d8_1, d8_dot2_0, d8_dot2_1);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[i] += sm52_q4k_dot_hoisted(g_base + i * stride_row_x + kbx, bq8_offset, ir, j, jm, hi, u0, u1, u2, u3, d8_0, d8_1, d8_dot2_0, d8_dot2_1);
                        }
                    }
                }
            }
        }
    }

    float * dst_row = dst + sample_dst * stride_sample_dst + channel_dst * stride_channel_dst + row0;

#pragma unroll
    for (int i = 0; i < c_rows_per_warp; ++i) {
        tmp[i] = warp_reduce_sum<32>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = warp_reduce_sum<32>(tmp_gate[i]);
            }
        }
        if (threadIdx.x == 0 && row0 + i < nrows_x) {
            float result = tmp[i];
            if constexpr (has_fusion) {
                const uint32_t channel_bias = ids ? channel_x : channel_dst;
                if (fusion.x_bias) {
                    result += ((const float *) fusion.x_bias)[sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0 + i];
                }
                if (use_gate) {
                    float gate_value = tmp_gate[i];
                    if (fusion.gate_bias) {
                        gate_value += ((const float *) fusion.gate_bias)[sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0 + i];
                    }
                    switch (fusion.glu_op) {
                        case GGML_GLU_OP_SWIGLU:
                            result *= ggml_cuda_op_silu_single(gate_value);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            result *= ggml_cuda_op_gelu_single(gate_value);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI:
                            result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                            break;
                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, fusion.glu_limit);
                            break;
                        default:
                            result = result * gate_value;
                            break;
                    }
                }
            }
            dst_row[i] = result;
        }
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream, const bool shared_q8_0 = false) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    constexpr bool multi_col_fusion_type =
        type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
    if constexpr (c_ncols_dst == 1 || (c_ncols_dst <= 4 && multi_col_fusion_type)) {
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, shared_q8_0);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1 (or ncols_dst<=4 for Q8_0/Q4_K/Q5_K/Q6_K)");

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, false);
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream,
        const uint32_t * sorted_slots = nullptr, const bool shared_q8_0 = false) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;

    if (has_fusion) {
        constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
        const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
        const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
        const dim3 block_dims(warp_size, ncols_dst);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, true>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, sorted_slots, shared_q8_0);
    } else if constexpr (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_0) {
        if ((nrows_x & 3u) == 0u) {
            constexpr int rows_per_block = 4; // stays <=56 regs (<=64 Maxwell occupancy tier), STACK:0
            const int64_t nblocks_rows = nrows_x / rows_per_block;
            const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
            const dim3 block_dims(warp_size, ncols_dst);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, false>, launch_params,
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, ids_stride, sorted_slots, false);
            return;
        }
        constexpr int rows_per_block = 2;
        const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
        const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
        const dim3 block_dims(warp_size, ncols_dst);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, false>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, sorted_slots, false);
    } else {
        constexpr int rows_per_block = 2; // keeps Q4_K/Q5_K/Q6_K within <=64 reg occupancy tier
        const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
        const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
        const dim3 block_dims(warp_size, ncols_dst);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, false>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, sorted_slots, false);
    }
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream, const bool shared_q8_0 = false) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream, nullptr, shared_q8_0);
        return;
    }

    // Preserve r23 WPR dispatch by default for 0-bit-diff parity; opt Turing+/Ampere (sm_86)
    // into stock native dp4a MMVQ explicitly via GGML_CUDA_SM86_NATIVE_MMVQ=1.
    static const bool sm86_native_mmvq = []() {
        const char * v = std::getenv("GGML_CUDA_SM86_NATIVE_MMVQ");
        if (!v || v[0] == '\0') {
            return false;
        }
        return std::atoi(v) != 0;
    }();
    const bool allow_sm52_wpr = !sm86_native_mmvq || (GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA);

    switch (ncols_dst) {
        case 1: {
            const int sm52_wpr = (allow_sm52_wpr && !shared_q8_0) ? get_sm52_wpr_mode() : 0;
            if (sm52_wpr >= 1 && (!has_ids || get_sm52_wpr_moe())) {
                const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                                        fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
                const int nch = nchannels_dst + (fusion.shared_up != nullptr);
                auto run_wpr = [&](auto nw_tag, auto rpw_tag) {
                    constexpr int nw  = decltype(nw_tag)::value;
                    constexpr int rpw = decltype(rpw_tag)::value;
                    const int nblocks = (nrows_x + nw * rpw - 1) / (nw * rpw);
                    const dim3 grid(nblocks, nch, nsamples_dst);
                    const dim3 block(32, nw, 1);
                    const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                    if constexpr (type == GGML_TYPE_Q8_0) {
                        if (get_sm52_q8_0_hoist_mode() != 0) {
                            if (has_fusion) {
                                ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm52_hoist<nw, rpw, true>, lp,
                                    vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_dst,
                                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                            } else {
                                ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm52_hoist<nw, rpw, false>, lp,
                                    vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_dst,
                                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                            }
                            return;
                        }
                    }
                    if (has_fusion) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q_sm52_wpr<type, nw, rpw, true>, lp,
                            vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_dst,
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                    } else {
                        ggml_cuda_kernel_launch(mul_mat_vec_q_sm52_wpr<type, nw, rpw, false>, lp,
                            vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_dst,
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                    }
                };
                auto run_q4k_hoist = [&](auto nw_tag, auto rpw_tag) {
                    if constexpr (type == GGML_TYPE_Q4_K) {
                        constexpr int nw  = decltype(nw_tag)::value;
                        constexpr int rpw = decltype(rpw_tag)::value;
                        const int nblocks = (nrows_x + nw * rpw - 1) / (nw * rpw);
                        const dim3 grid(nblocks, nch, nsamples_dst);
                        const dim3 block(32, nw, 1);
                        const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                        if (has_fusion) {
                            ggml_cuda_kernel_launch(mul_mat_vec_q4k_sm52_hoist<nw, rpw, true>, lp,
                                vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x,
                                channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                                sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                        } else {
                            ggml_cuda_kernel_launch(mul_mat_vec_q4k_sm52_hoist<nw, rpw, false>, lp,
                                vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x,
                                channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                                sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                        }
                    } else {
                        run_wpr(nw_tag, rpw_tag);
                    }
                };
                if (sm52_wpr == 1) {
                    run_wpr(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
                } else if (sm52_wpr == 2) {
                    run_wpr(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
                } else if (sm52_wpr == 3) {
                    run_wpr(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
                } else if (sm52_wpr == 6) {
                    run_wpr(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
                } else if (sm52_wpr == 7) {
                    run_wpr(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
                } else if (sm52_wpr == 8) {
                    run_wpr(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
                } else if (sm52_wpr == 9) {
                    if (has_fusion) {
                        run_wpr(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
                    } else {
                        run_wpr(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
                    }
                } else if (sm52_wpr == 10) {
                    run_q4k_hoist(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
                } else if (sm52_wpr == 11) {
                    if (has_fusion) {
                        run_q4k_hoist(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
                    } else {
                        run_q4k_hoist(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
                    }
                } else if (sm52_wpr == 99) {
                    // auto: measured Maxwell sm_52 per-quant optimum
                    const int q8_hoist = get_sm52_q8_0_hoist_mode();
                    if constexpr (type == GGML_TYPE_Q8_0) {
                        if (q8_hoist != 0) {
                            run_wpr(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
                        } else {
                            run_wpr(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
                        }
                    } else if constexpr (type == GGML_TYPE_Q6_K) {
                        if (q8_hoist != 0) {
                            run_wpr(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
                        } else {
                            run_wpr(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
                        }
                    } else if constexpr (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 ||
                                         type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 ||
                                         type == GGML_TYPE_MXFP4 || type == GGML_TYPE_NVFP4) {
                        run_wpr(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
                    } else if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K ||
                                         type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
                        run_wpr(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
                    } else {
                        run_wpr(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
                    }
                } else {
                    run_wpr(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
                }
                break;
            }
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag) {
                constexpr bool c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                              nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream, shared_q8_0);
            };

            if (should_use_small_k(c_ncols_dst)) {
                launch(std::true_type{},  std::false_type{});
            } else if (should_halve_iters()) {
                launch(std::false_type{}, std::true_type{});
            } else {
                launch(std::false_type{}, std::false_type{});
            }
        } break;
        case 2: {
            const int sm52_wpr_b = allow_sm52_wpr ? get_sm52_wpr_mode() : 0;
            if (!has_ids && sm52_wpr_b >= 1 && fusion.gate == nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr && fusion.x_scale == nullptr && fusion.gate_scale == nullptr) {
                if constexpr (type == GGML_TYPE_Q8_0) {
                    if (get_sm52_q8_0_hoist_mode() != 0 && nrows_x <= 512) {
                        constexpr int nw = 2, rpw = 2;
                        const int nblocks = (nrows_x + nw * rpw - 1) / (nw * rpw);
                        const dim3 grid(nblocks, nchannels_dst, nsamples_dst);
                        const dim3 block(32, nw, 1);
                        const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                        ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm52_batch_hoist<2, nw, rpw>, lp,
                            vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                        break;
                    }
                }
                constexpr int nw = 4;
                constexpr int rpw = (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 ||
                                     type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 ||
                                     type == GGML_TYPE_Q8_0 || type == GGML_TYPE_MXFP4 || type == GGML_TYPE_NVFP4) ? 4 : 2;
                const int nblocks = (nrows_x + nw * rpw - 1) / (nw * rpw);
                const dim3 grid(nblocks, nchannels_dst, nsamples_dst);
                const dim3 block(32, nw, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q_sm52_wpr_batch<type, 2, nw, rpw>, lp,
                    vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                break;
            }
            constexpr int c_ncols_dst = 2;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            const int sm52_wpr_b = allow_sm52_wpr ? get_sm52_wpr_mode() : 0;
            if (!has_ids && sm52_wpr_b >= 1 && fusion.gate == nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr && fusion.x_scale == nullptr && fusion.gate_scale == nullptr) {
                if constexpr (type == GGML_TYPE_Q8_0) {
                    if (get_sm52_q8_0_hoist_mode() != 0 && nrows_x <= 512) {
                        constexpr int nw = 2, rpw = 2;
                        const int nblocks = (nrows_x + nw * rpw - 1) / (nw * rpw);
                        const dim3 grid(nblocks, nchannels_dst, nsamples_dst);
                        const dim3 block(32, nw, 1);
                        const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                        ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm52_batch_hoist<3, nw, rpw>, lp,
                            vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                        break;
                    }
                }
                constexpr int nw = 4;
                constexpr int rpw = (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 ||
                                     type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 ||
                                     type == GGML_TYPE_Q8_0 || type == GGML_TYPE_MXFP4 || type == GGML_TYPE_NVFP4) ? 4 : 2;
                const int nblocks = (nrows_x + nw * rpw - 1) / (nw * rpw);
                const dim3 grid(nblocks, nchannels_dst, nsamples_dst);
                const dim3 block(32, nw, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q_sm52_wpr_batch<type, 3, nw, rpw>, lp,
                    vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                break;
            }
            constexpr int c_ncols_dst = 3;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            const int sm52_wpr_b = allow_sm52_wpr ? get_sm52_wpr_mode() : 0;
            if (!has_ids && sm52_wpr_b >= 1 && fusion.gate == nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr && fusion.x_scale == nullptr && fusion.gate_scale == nullptr) {
                if constexpr (type == GGML_TYPE_Q8_0) {
                    if (get_sm52_q8_0_hoist_mode() != 0 && nrows_x <= 512) {
                        constexpr int nw = 2, rpw = 2;
                        const int nblocks = (nrows_x + nw * rpw - 1) / (nw * rpw);
                        const dim3 grid(nblocks, nchannels_dst, nsamples_dst);
                        const dim3 block(32, nw, 1);
                        const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                        ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm52_batch_hoist<4, nw, rpw>, lp,
                            vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                        break;
                    }
                }
                constexpr int nw = 4;
                constexpr int rpw = (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 ||
                                     type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 ||
                                     type == GGML_TYPE_Q8_0 || type == GGML_TYPE_MXFP4 || type == GGML_TYPE_NVFP4) ? 4 : 2;
                const int nblocks = (nrows_x + nw * rpw - 1) / (nw * rpw);
                const dim3 grid(nblocks, nchannels_dst, nsamples_dst);
                const dim3 block(32, nw, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q_sm52_wpr_batch<type, 4, nw, rpw>, lp,
                    vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                break;
            }
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            const int sm52_wpr_b = allow_sm52_wpr ? get_sm52_wpr_mode() : 0;
            if (!has_ids && sm52_wpr_b >= 1 && fusion.gate == nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr && fusion.x_scale == nullptr && fusion.gate_scale == nullptr) {
                if constexpr (type == GGML_TYPE_Q8_0) {
                    const int q8_hoist = get_sm52_q8_0_hoist_mode();
                    if (q8_hoist != 0) {
                        constexpr int nw = 2, rpw = 2;
                        const int nblocks = (nrows_x + nw * rpw - 1) / (nw * rpw);
                        const dim3 grid(nblocks, nchannels_dst, nsamples_dst);
                        const dim3 block(32, nw, 1);
                        const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                        ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm52_batch_hoist<5, nw, rpw>, lp,
                            vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                        break;
                    }
                }
                constexpr int nw = 4;
                constexpr int rpw = 1;
                const int nblocks = (nrows_x + nw * rpw - 1) / (nw * rpw);
                const dim3 grid(nblocks, nchannels_dst, nsamples_dst);
                const dim3 block(32, nw, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q_sm52_wpr_batch<type, 5, nw, rpw>, lp,
                    vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                break;
            }
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            const int sm52_wpr_b = allow_sm52_wpr ? get_sm52_wpr_mode() : 0;
            if (!has_ids && sm52_wpr_b >= 1 && fusion.gate == nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr && fusion.x_scale == nullptr && fusion.gate_scale == nullptr) {
                if constexpr (type == GGML_TYPE_Q8_0) {
                    const int q8_hoist = get_sm52_q8_0_hoist_mode();
                    if (q8_hoist != 0) {
                        constexpr int nw = 2, rpw = 2;
                        const int nblocks = (nrows_x + nw * rpw - 1) / (nw * rpw);
                        const dim3 grid(nblocks, nchannels_dst, nsamples_dst);
                        const dim3 block(32, nw, 1);
                        const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                        ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm52_batch_hoist<6, nw, rpw>, lp,
                            vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                        break;
                    }
                }
                constexpr int nw = 4;
                constexpr int rpw = 1;
                const int nblocks = (nrows_x + nw * rpw - 1) / (nw * rpw);
                const dim3 grid(nblocks, nchannels_dst, nsamples_dst);
                const dim3 block(32, nw, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q_sm52_wpr_batch<type, 6, nw, rpw>, lp,
                    vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                break;
            }
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            const int sm52_wpr_b = allow_sm52_wpr ? get_sm52_wpr_mode() : 0;
            if (!has_ids && sm52_wpr_b >= 1 && fusion.gate == nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr && fusion.x_scale == nullptr && fusion.gate_scale == nullptr) {
                constexpr int nw = 4;
                constexpr int rpw = 1;
                const int nblocks = (nrows_x + nw * rpw - 1) / (nw * rpw);
                const dim3 grid(nblocks, nchannels_dst, nsamples_dst);
                const dim3 block(32, nw, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q_sm52_wpr_batch<type, 7, nw, rpw>, lp,
                    vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                break;
            }
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            const int sm52_wpr_b = allow_sm52_wpr ? get_sm52_wpr_mode() : 0;
            if (!has_ids && sm52_wpr_b >= 1 && fusion.gate == nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr && fusion.x_scale == nullptr && fusion.gate_scale == nullptr) {
                constexpr int nw = 4;
                constexpr int rpw = 1;
                const int nblocks = (nrows_x + nw * rpw - 1) / (nw * rpw);
                const dim3 grid(nblocks, nchannels_dst, nsamples_dst);
                const dim3 block(32, nw, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q_sm52_wpr_batch<type, 8, nw, rpw>, lp,
                    vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                break;
            }
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream, const bool shared_q8_0 = false) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, shared_q8_0);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, shared_q8_0);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    bool shared_is_q8_0 = false;

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] == 1 ||
            (cc < GGML_CUDA_CC_VOLTA && src0->type == GGML_TYPE_Q8_0 && fusion->gate != nullptr &&
             !fusion->x_bias && !fusion->gate_bias && dst->ne[1] <= MMVQ_MAX_BATCH_SIZE) ||
            (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING && src0->type == GGML_TYPE_Q8_0 &&
             fusion->gate != nullptr && !fusion->x_bias && !fusion->gate_bias &&
             !fusion->x_scale && !fusion->gate_scale && dst->ne[1] <= MMVQ_MAX_BATCH_SIZE) ||
            (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING && fusion->gate != nullptr &&
             !fusion->x_scale && !fusion->gate_scale && dst->ne[1] <= 4 &&
             (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_K ||
              src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K)));
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            shared_is_q8_0 = fusion->shared_up->type == GGML_TYPE_Q8_0 &&
                fusion->shared_gate->type == GGML_TYPE_Q8_0 &&
                (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_IQ4_XS);
            GGML_ASSERT((fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type) || shared_is_q8_0);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT((shared_is_q8_0 ? fusion->shared_up->nb[1] == (size_t) (ne00 / QK8_0) * sizeof(block_q8_0)
                                        : fusion->shared_up->nb[1] == nb01) && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            if (shared_is_q8_0) {
                ggml_cuda_planar_unrepack_and_exclude(fusion->shared_up, ctx.device, stream);
                ggml_cuda_planar_unrepack_and_exclude(fusion->shared_gate, ctx.device, stream);
            }
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = (float *) fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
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

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t q8_1_bytes = (size_t)(ne13*ne12 * ne11*ne10_padded) * sizeof(block_q8_1)/QK8_1;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const void * src1_q8_1_ptr = nullptr;
    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        ggml_cuda_q8_1_cache * q8_cache =
            (ctx.curr_stream_no == 0 && ggml_cuda_q8_1_cache::enabled() && q8_1_bytes <= ggml_cuda_q8_1_cache::MAX_CACHE_BYTES)
                ? ggml_cuda_get_q8_1_cache(&ctx)
                : nullptr;
        if (q8_cache != nullptr && q8_cache->matches(src1, s11, s12, s13, ne10_padded)) {
            src1_q8_1_ptr = q8_cache->buf;
            q8_cache->hits++;
        } else {
            void * cache_buf = (q8_cache != nullptr) ? q8_cache->ensure(ctx.device, q8_1_bytes, stream) : nullptr;
            if (cache_buf != nullptr) {
                quantize_row_q8_1_cuda(src1->data, src1->type, cache_buf, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
                q8_cache->record(src1, s11, s12, s13, ne10_padded);
                q8_cache->misses++;
                src1_q8_1_ptr = cache_buf;
            } else {
                src1_q8_1.alloc(q8_1_bytes);
                quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
                src1_q8_1_ptr = src1_q8_1.get();
            }
        }
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    if (!ids && !fusion && src0->type == GGML_TYPE_Q6_K &&
        ne02 == 1 && ne03 == 1 &&
        ncols_dst >= 1 && ncols_dst <= 8 && get_sm52_wpr_mode() >= 1 &&
        ggml_cuda_planar_q6k_maybe_repack(src0, ctx.device, stream)) {
        auto launch_planar_q6k = [&](auto n_tag, auto nw_tag, auto rpw_tag) {
            constexpr int n   = decltype(n_tag)::value;
            constexpr int nw  = decltype(nw_tag)::value;
            constexpr int rpw = decltype(rpw_tag)::value;
            const int nblocks = (ne01 + nw * rpw - 1) / (nw * rpw);
            const dim3 grid(nblocks, (unsigned) nchannels_dst, (unsigned) ne3);
            const dim3 block(32, nw, 1);
            const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q6_k_sm52_planar<n, nw, rpw>, lp,
                src0->data, src1_q8_1_ptr, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                (uint32_t) s13, (uint32_t) s3);
        };
        auto launch_planar_q6k_batch = [&](auto n_tag, auto nw_tag, auto rpw_tag) {
            constexpr int n   = decltype(n_tag)::value;
            constexpr int nw  = decltype(nw_tag)::value;
            constexpr int rpw = decltype(rpw_tag)::value;
            const int nblocks = (ne01 + nw * rpw - 1) / (nw * rpw);
            const dim3 grid(nblocks, (unsigned) nchannels_dst, (unsigned) ne3);
            const dim3 block(32, nw, 1);
            const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q6_k_sm52_planar_batch<n, nw, rpw>, lp,
                src0->data, src1_q8_1_ptr, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                (uint32_t) s13, (uint32_t) s3);
        };
        static const int q6k_batch_mode = []() {
            const char * v = std::getenv("GGML_CUDA_SM52_Q6K_BATCH");
            return (!v || v[0] == '\0') ? 1 : std::atoi(v);
        }();
        if (q6k_batch_mode >= 1 && ncols_dst >= 5) {
            switch (ncols_dst) {
                case 5: launch_planar_q6k_batch(std::integral_constant<int, 5>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}); return;
                case 6: launch_planar_q6k_batch(std::integral_constant<int, 6>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}); return;
                case 7: launch_planar_q6k_batch(std::integral_constant<int, 7>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}); return;
                case 8: launch_planar_q6k_batch(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}); return;
                default: break;
            }
        }
        switch (ncols_dst) {
            case 1: launch_planar_q6k(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}); return;
            case 2: launch_planar_q6k(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}); return;
            case 3: launch_planar_q6k(std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}); return;
            case 4: launch_planar_q6k(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}); return;
            case 5: launch_planar_q6k(std::integral_constant<int, 5>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{}); return;
            case 6: launch_planar_q6k(std::integral_constant<int, 6>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{}); return;
            case 7: launch_planar_q6k(std::integral_constant<int, 7>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{}); return;
            case 8: launch_planar_q6k(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{}); return;
            default: break;
        }
    }

    if (!ids && src0->type == GGML_TYPE_Q8_0 &&
        ne02 == 1 && ne03 == 1 &&
        ncols_dst >= 1 && ncols_dst <= 8 && get_sm52_wpr_mode() >= 1 &&
        GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[ctx.device].cc) &&
        ggml_cuda_info().devices[ctx.device].cc < GGML_CUDA_CC_VOLTA &&
        (!fusion || (!fusion->shared_up && !fusion->x_scale && !fusion->gate_scale &&
                     (ncols_dst == 1 || (fusion->gate != nullptr && !fusion->x_bias && !fusion->gate_bias)))) &&
        ggml_cuda_planar_q8_0_eligible(src0, ctx.device) &&
        (!fusion || !fusion->gate || ggml_cuda_planar_q8_0_eligible(fusion->gate, ctx.device)) &&
        ggml_cuda_planar_q8_0_maybe_repack(src0, ctx.device, stream) &&
        (!fusion || !fusion->gate || ggml_cuda_planar_q8_0_maybe_repack(fusion->gate, ctx.device, stream))) {
        const int nb_q8 = (int) (ne00 / QK8_0);
        if (ncols_dst == 1) {
            const bool has_f = fusion != nullptr;
            auto launch_i4_n1 = [&](auto nw_tag, auto rpw_tag, auto f_tag) {
                constexpr int nw  = decltype(nw_tag)::value;
                constexpr int rpw = decltype(rpw_tag)::value;
                constexpr bool hf = decltype(f_tag)::value;
                const int nblocks = (ne01 + nw * rpw - 1) / (nw * rpw);
                const dim3 grid(nblocks, (unsigned) nchannels_dst, (unsigned) ne3);
                const dim3 block(32, nw, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm52_planar_i4_n1<nw, rpw, hf>, lp,
                    src0->data, src1_q8_1_ptr, fusion_local, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                    (uint32_t) s13, (uint32_t) s3);
            };
            auto launch_i2_n1 = [&](auto nw_tag, auto rpw_tag, auto f_tag) {
                constexpr int nw  = decltype(nw_tag)::value;
                constexpr int rpw = decltype(rpw_tag)::value;
                constexpr bool hf = decltype(f_tag)::value;
                const int nblocks = (ne01 + nw * rpw - 1) / (nw * rpw);
                const dim3 grid(nblocks, (unsigned) nchannels_dst, (unsigned) ne3);
                const dim3 block(32, nw, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm52_planar_i2_n1<nw, rpw, hf>, lp,
                    src0->data, src1_q8_1_ptr, fusion_local, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                    (uint32_t) s13, (uint32_t) s3);
            };
            if (nb_q8 >= 16) {
                if (ne01 <= 512) {
                    if (has_f) launch_i4_n1(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, std::true_type{});
                    else       launch_i4_n1(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, std::false_type{});
                } else {
                    if (has_f) launch_i4_n1(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::true_type{});
                    else       launch_i4_n1(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::false_type{});
                }
            } else {
                if (has_f) launch_i2_n1(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, std::true_type{});
                else       launch_i2_n1(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, std::false_type{});
            }
            return;
        } else {
            auto launch_i2_stream = [&](auto n_tag) {
                constexpr int n = decltype(n_tag)::value;
                const int nblocks = (ne01 + 15) / 16;
                const dim3 grid(nblocks, (unsigned) nchannels_dst, (unsigned) ne3);
                const dim3 block(32, 4, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm52_planar_i2_stream<n, 4, 4>, lp,
                    src0->data, src1_q8_1_ptr, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                    (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                    (uint32_t) s13, (uint32_t) s3);
            };
            auto launch_i4_batch = [&](auto n_tag) {
                constexpr int n = decltype(n_tag)::value;
                const int nblocks = (ne01 + 3) / 4;
                const dim3 grid(nblocks, (unsigned) nchannels_dst, (unsigned) ne3);
                const dim3 block(32, 2, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm52_planar_i4_batch<n, 2, 2>, lp,
                    src0->data, src1_q8_1_ptr, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                    (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                    (uint32_t) s13, (uint32_t) s3);
            };
            auto launch_i2_batch = [&](auto n_tag) {
                constexpr int n = decltype(n_tag)::value;
                const int nblocks = (ne01 + 3) / 4;
                const dim3 grid(nblocks, (unsigned) nchannels_dst, (unsigned) ne3);
                const dim3 block(32, 2, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm52_planar_i2_batch<n, 2, 2>, lp,
                    src0->data, src1_q8_1_ptr, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                    (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                    (uint32_t) s13, (uint32_t) s3);
            };
            auto launch_i2_batch_fused = [&](auto n_tag) {
                constexpr int n = decltype(n_tag)::value;
                const int nblocks = (ne01 + 1) / 2;
                const dim3 grid(nblocks, (unsigned) nchannels_dst, (unsigned) ne3);
                const dim3 block(32, 2, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm52_planar_i2_batch_fused<n, 2>, lp,
                    src0->data, src1_q8_1_ptr, fusion_local, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                    (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                    (uint32_t) s13, (uint32_t) s3);
            };
            auto dispatch_q8_batch = [&](auto n_tag) {
                constexpr int n = decltype(n_tag)::value;
                if (fusion != nullptr) {
                    launch_i2_batch_fused(n_tag);
                    return;
                }
                if constexpr (n >= 4) {
                    if (get_sm52_q8_0_xu_mode() >= 1 && ne01 >= 256) {
                        constexpr int nw  = 2;
                        constexpr int rpw = 4;
                        const int nblocks = (ne01 + nw * rpw - 1) / (nw * rpw);
                        const dim3 grid(nblocks, (unsigned) nchannels_dst, (unsigned) ne3);
                        const dim3 block(32, nw, 1);
                        const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                        ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm52_planar_i2_outer<n, nw, rpw>, lp,
                            src0->data, src1_q8_1_ptr, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                            (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) s13, (uint32_t) s3);
                        return;
                    }
                }
                if constexpr (n <= 4) {
                    if (ne01 > 512) {
                        launch_i2_stream(n_tag);
                    } else if constexpr (n == 2) {
                        if (nb_q8 >= 16) {
                            launch_i4_batch(n_tag);
                        } else {
                            launch_i2_batch(n_tag);
                        }
                    } else {
                        launch_i2_batch(n_tag);
                    }
                } else {
                    launch_i2_batch(n_tag);
                }
            };
            switch (ncols_dst) {
                case 2: dispatch_q8_batch(std::integral_constant<int, 2>{}); return;
                case 3: dispatch_q8_batch(std::integral_constant<int, 3>{}); return;
                case 4: dispatch_q8_batch(std::integral_constant<int, 4>{}); return;
                case 5: dispatch_q8_batch(std::integral_constant<int, 5>{}); return;
                case 6: dispatch_q8_batch(std::integral_constant<int, 6>{}); return;
                case 7: dispatch_q8_batch(std::integral_constant<int, 7>{}); return;
                case 8: dispatch_q8_batch(std::integral_constant<int, 8>{}); return;
                default: break;
            }
        }
    }

    // Native Turing/Ampere+ (sm_86) 128-bit (int4) Planar Q8_0 __dp4a MMVQ (unfused & fused n=1..8).
    if (!ids && src0->type == GGML_TYPE_Q8_0 &&
        ne02 == 1 && ne03 == 1 &&
        ncols_dst >= 1 && ncols_dst <= 8 &&
        GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[ctx.device].cc) &&
        ggml_cuda_info().devices[ctx.device].cc >= GGML_CUDA_CC_TURING &&
        (!fusion || (!fusion->shared_up && !fusion->x_scale && !fusion->gate_scale &&
                     (ncols_dst == 1 || (ncols_dst <= MMVQ_MAX_BATCH_SIZE && fusion->gate != nullptr && !fusion->x_bias && !fusion->gate_bias)))) &&
        ggml_cuda_planar_q8_0_eligible(src0, ctx.device) &&
        (!fusion || !fusion->gate || ggml_cuda_planar_q8_0_eligible(fusion->gate, ctx.device)) &&
        ggml_cuda_planar_q8_0_maybe_repack(src0, ctx.device, stream) &&
        (!fusion || !fusion->gate || ggml_cuda_planar_q8_0_maybe_repack(fusion->gate, ctx.device, stream))) {
        static const int sm86_planar_v2 = []() {
            const char * v = std::getenv("GGML_CUDA_SM86_PLANAR_V2");
            if (!v || v[0] == '\0') {
                return 5; // bit1: k256 half-warp + bit4: med-N (4096,2048) ksplit (verified best in r25 ABBA)
            }
            return std::atoi(v);
        }();
        auto launch_sm86_unfused = [&](auto n_tag, auto nw_tag, auto rpw_tag, auto u2_tag) {
            constexpr int  n   = decltype(n_tag)::value;
            constexpr int  nw  = decltype(nw_tag)::value;
            constexpr int  rpw = decltype(rpw_tag)::value;
            constexpr bool u2  = decltype(u2_tag)::value;
            const int nblocks = (ne01 + nw * rpw - 1) / (nw * rpw);
            const dim3 grid(nblocks, (unsigned) nchannels_dst, (unsigned) ne3);
            const dim3 block(32, nw, 1);
            const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm86_planar_i4<n, nw, rpw, u2>, lp,
                src0->data, src1_q8_1_ptr, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                (uint32_t) s13, (uint32_t) s3);
        };
        auto launch_sm86_k256 = [&](auto n_tag, auto nw_tag, auto rphw_tag) {
            constexpr int n    = decltype(n_tag)::value;
            constexpr int nw   = decltype(nw_tag)::value;
            constexpr int rphw = decltype(rphw_tag)::value;
            const int rows_per_blk = nw * 2 * rphw;
            const int nblocks = (ne01 + rows_per_blk - 1) / rows_per_blk;
            const dim3 grid(nblocks, (unsigned) nchannels_dst, (unsigned) ne3);
            const dim3 block(32, nw, 1);
            const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm86_planar_i4_k256<n, nw, rphw>, lp,
                src0->data, src1_q8_1_ptr, dst_d, (uint32_t) ne01,
                (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                (uint32_t) s13, (uint32_t) s3);
        };
        auto launch_sm86_ksplit = [&](auto n_tag, auto kw_tag) {
            constexpr int n  = decltype(n_tag)::value;
            constexpr int kw = decltype(kw_tag)::value;
            const dim3 grid((unsigned) ne01, (unsigned) nchannels_dst, (unsigned) ne3);
            const dim3 block(32, kw, 1);
            const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm86_planar_i4_ksplit<n, kw>, lp,
                src0->data, src1_q8_1_ptr, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                (uint32_t) s13, (uint32_t) s3);
        };
        auto launch_sm86_fused = [&](auto n_tag, auto nw_tag) {
            constexpr int n  = decltype(n_tag)::value;
            constexpr int nw = decltype(nw_tag)::value;
            const int nblocks = (ne01 + nw - 1) / nw;
            const dim3 grid(nblocks, (unsigned) nchannels_dst, (unsigned) ne3);
            const dim3 block(32, nw, 1);
            const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm86_planar_i4_fused<n, nw>, lp,
                src0->data, src1_q8_1_ptr, fusion_local, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                (uint32_t) s13, (uint32_t) s3);
        };
        auto launch_sm86_fused_ksplit = [&](auto n_tag, auto kw_tag) {
            constexpr int n  = decltype(n_tag)::value;
            constexpr int kw = decltype(kw_tag)::value;
            const dim3 grid((unsigned) ne01, (unsigned) nchannels_dst, (unsigned) ne3);
            const dim3 block(32, kw, 1);
            const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm86_planar_i4_fused_ksplit<n, kw>, lp,
                src0->data, src1_q8_1_ptr, fusion_local, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                (uint32_t) s13, (uint32_t) s3);
        };
        const int64_t nb_q8_sm86 = ne00 / QK8_0;
        auto dispatch_sm86 = [&](auto n_tag) {
            constexpr int n = decltype(n_tag)::value;
            if (fusion != nullptr) {
                if constexpr (n <= MMVQ_MAX_BATCH_SIZE) {
                    if ((sm86_planar_v2 & 2) && ne01 <= 512 && nb_q8_sm86 >= 64) {
                        if (nb_q8_sm86 >= 256) {
                            launch_sm86_fused_ksplit(n_tag, std::integral_constant<int, 8>{});
                        } else {
                            launch_sm86_fused_ksplit(n_tag, std::integral_constant<int, 4>{});
                        }
                        return;
                    }
                    if (ne01 >= 2048) {
                        launch_sm86_fused(n_tag, std::integral_constant<int, 4>{});
                    } else {
                        launch_sm86_fused(n_tag, std::integral_constant<int, 2>{});
                    }
                }
                return;
            }
            if ((sm86_planar_v2 & 1) && nb_q8_sm86 == 8) {
                launch_sm86_k256(n_tag, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
                return;
            }
            if ((sm86_planar_v2 & 2) && ne01 <= 512 && nb_q8_sm86 >= 64) {
                if (nb_q8_sm86 >= 256) {
                    launch_sm86_ksplit(n_tag, std::integral_constant<int, 8>{});
                } else {
                    launch_sm86_ksplit(n_tag, std::integral_constant<int, 4>{});
                }
                return;
            }
            if ((sm86_planar_v2 & 4) && ne01 <= 2048 && nb_q8_sm86 >= 128) {
                launch_sm86_ksplit(n_tag, std::integral_constant<int, 4>{});
                return;
            }
            if (ne01 < 1024) {
                launch_sm86_unfused(n_tag, std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{}, std::false_type{});
            } else if constexpr (n == 1) {
                if ((sm86_planar_v2 & 8) && nb_q8_sm86 == 16) {
                    launch_sm86_unfused(n_tag, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::false_type{});
                } else if ((sm86_planar_v2 & 8) && nb_q8_sm86 >= 32) {
                    launch_sm86_unfused(n_tag, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{}, std::true_type{});
                } else {
                    launch_sm86_unfused(n_tag, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{}, std::false_type{});
                }
            } else {
                launch_sm86_unfused(n_tag, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::false_type{});
            }
        };
        switch (ncols_dst) {
            case 1: dispatch_sm86(std::integral_constant<int, 1>{}); return;
            case 2: dispatch_sm86(std::integral_constant<int, 2>{}); return;
            case 3: dispatch_sm86(std::integral_constant<int, 3>{}); return;
            case 4: dispatch_sm86(std::integral_constant<int, 4>{}); return;
            case 5: dispatch_sm86(std::integral_constant<int, 5>{}); return;
            case 6: dispatch_sm86(std::integral_constant<int, 6>{}); return;
            case 7: dispatch_sm86(std::integral_constant<int, 7>{}); return;
            case 8: dispatch_sm86(std::integral_constant<int, 8>{}); return;
            default: break;
        }
    }

    // Maxwell sm_52 optimized MoE (MUL_MAT_ID) dispatch for Q4_K, Q5_K, Q6_K, and IQ4_XS (n=1..8, unfused & fused).
    if (ids && ne03 == 1 && ne3 == 1 && ncols_dst >= 1 && ncols_dst <= 8 &&
        (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K ||
         (src0->type == GGML_TYPE_IQ4_XS && get_sm52_moe_iq4xs_mode() >= 1)) &&
        (!fusion || (!fusion->x_scale && !fusion->gate_scale &&
                     (!fusion->shared_up || (shared_is_q8_0 && (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_IQ4_XS))))) &&
        (src0->type != GGML_TYPE_Q6_K || !fusion) &&
        s01 == ne00 / QK_K &&
        get_sm52_moe_opt_mode() >= 1) {
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA) {
            const uint3 nchannels_y_fd = init_fastdiv_values((uint32_t) nchannels_y);
            const bool has_f = fusion != nullptr;
            const unsigned nch_grid = (unsigned) nchannels_dst + (shared_is_q8_0 ? 1u : 0u);
            const int nb_k = (int) (ne00 / QK_K);
            const int grp_mode = get_sm52_moe_grouped_mode();
            if (ncols_dst >= 2 && nchannels_dst >= 1 && nchannels_dst <= 255 &&
                src0->ne[2] <= 65534 &&
                ncols_dst * nchannels_dst <= SM52_MOE_SORT_MAX_SLOTS &&
                grp_mode >= 1) {
                ggml_cuda_pool_alloc<uint32_t> sorted_slots_pool(ctx.pool());
                uint32_t * sorted_slots_d = nullptr;
                bool reuse_sort = false;
                ggml_cuda_q8_1_cache * sort_cache =
                    (ctx.curr_stream_no == 0 && ggml_cuda_q8_1_cache::enabled())
                        ? ggml_cuda_get_q8_1_cache(&ctx)
                        : nullptr;
                uint32_t * ctx_slots_d = sort_cache ? sort_cache->ensure_moe_sort(ctx.device, stream) : nullptr;
                if (ctx_slots_d != nullptr) {
                    sorted_slots_d = ctx_slots_d;
                    if (nchannels_y > 1 && !has_f) {
                        reuse_sort = sort_cache->consume_moe_sort(ids, stream, ncols_dst, nchannels_dst, ids_stride);
                    }
                    if (!reuse_sort) {
                        const ggml_cuda_kernel_launch_params lp_sort(dim3(1, 1, 1), dim3(32, 1, 1), 0, stream);
                        ggml_cuda_kernel_launch(sm52_moe_sort_ids_kernel, lp_sort,
                            ids_d, (uint32_t) ncols_dst, (uint32_t) nchannels_dst, (uint32_t) ids_stride,
                            sorted_slots_d);
                        if (nchannels_y == 1) {
                            sort_cache->record_moe_sort(ids, stream, ncols_dst, nchannels_dst, ids_stride);
                        } else {
                            sort_cache->clear_moe_sort();
                        }
                    }
                } else {
                    if (sort_cache) {
                        sort_cache->clear_moe_sort();
                    }
                    sorted_slots_pool.alloc(SM52_MOE_SORT_BUF_ELEMS);
                    sorted_slots_d = sorted_slots_pool.get();
                    const ggml_cuda_kernel_launch_params lp_sort(dim3(1, 1, 1), dim3(32, 1, 1), 0, stream);
                    ggml_cuda_kernel_launch(sm52_moe_sort_ids_kernel, lp_sort,
                        ids_d, (uint32_t) ncols_dst, (uint32_t) nchannels_dst, (uint32_t) ids_stride,
                        sorted_slots_d);
                }
                if (src0->type == GGML_TYPE_Q4_K) {
                    constexpr int rpw = 2;
                    const int nblocks = (ne01 + rpw - 1) / rpw;
                    const ggml_cuda_kernel_launch_params lp(dim3(nblocks, nch_grid), dim3(32, (unsigned) ncols_dst, 1), 0, stream);
                    if (has_f) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q45_k_sm52_moe_sorted<GGML_TYPE_Q4_K, rpw, true, 0>, lp,
                            src0->data, src1_q8_1_ptr, sorted_slots_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst);
                    } else {
                        ggml_cuda_kernel_launch(mul_mat_vec_q45_k_sm52_moe_sorted<GGML_TYPE_Q4_K, rpw, false, 0>, lp,
                            src0->data, src1_q8_1_ptr, sorted_slots_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst);
                    }
                    return;
                }
                if (src0->type == GGML_TYPE_IQ4_XS) {
                    constexpr int rpw = 2;
                    const int nblocks = (ne01 + rpw - 1) / rpw;
                    const ggml_cuda_kernel_launch_params lp(dim3(nblocks, nch_grid), dim3(32, (unsigned) ncols_dst, 1), 0, stream);
                    if (has_f) {
                        ggml_cuda_kernel_launch(mul_mat_vec_iq4_xs_sm52_moe_sorted<rpw, true>, lp,
                            src0->data, src1_q8_1_ptr, sorted_slots_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst);
                    } else {
                        ggml_cuda_kernel_launch(mul_mat_vec_iq4_xs_sm52_moe_sorted<rpw, false>, lp,
                            src0->data, src1_q8_1_ptr, sorted_slots_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst);
                    }
                    return;
                }
                if (src0->type == GGML_TYPE_Q5_K) {
                    if (!has_f && nb_k == 2) {
                        constexpr int rpw = 4;
                        const int nblocks = (ne01 + rpw - 1) / rpw;
                        const ggml_cuda_kernel_launch_params lp(dim3(nblocks, (unsigned) nchannels_dst), dim3(32, (unsigned) ncols_dst, 1), 0, stream);
                        ggml_cuda_kernel_launch(mul_mat_vec_q45_k_sm52_moe_sorted<GGML_TYPE_Q5_K, rpw, false, 2>, lp,
                            src0->data, src1_q8_1_ptr, sorted_slots_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst);
                        return;
                    }
                    constexpr int rpw = 2;
                    const int nblocks = (ne01 + rpw - 1) / rpw;
                    const ggml_cuda_kernel_launch_params lp(dim3(nblocks, (unsigned) nchannels_dst), dim3(32, (unsigned) ncols_dst, 1), 0, stream);
                    if (has_f) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q45_k_sm52_moe_sorted<GGML_TYPE_Q5_K, rpw, true, 0>, lp,
                            src0->data, src1_q8_1_ptr, sorted_slots_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst);
                    } else {
                        ggml_cuda_kernel_launch(mul_mat_vec_q45_k_sm52_moe_sorted<GGML_TYPE_Q5_K, rpw, false, 0>, lp,
                            src0->data, src1_q8_1_ptr, sorted_slots_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst);
                    }
                    return;
                }
                if (src0->type == GGML_TYPE_Q6_K) {
                    const bool use_planar4 = ggml_cuda_planar_q6k4_maybe_repack(src0, ctx.device, stream);
                    if (use_planar4) {
                        constexpr int rpw = 4;
                        const int nblocks = (ne01 + rpw - 1) / rpw;
                        const ggml_cuda_kernel_launch_params lp(dim3(nblocks, (unsigned) nchannels_dst), dim3(32, (unsigned) ncols_dst, 1), 0, stream);
                        if (nb_k == 2) {
                            ggml_cuda_kernel_launch(mul_mat_vec_q6_k_sm52_moe_sorted<rpw, true, 2>, lp,
                                src0->data, src1_q8_1_ptr, sorted_slots_d, dst_d,
                                (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                                (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                                (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                                (uint32_t) ncols_dst);
                        } else {
                            ggml_cuda_kernel_launch(mul_mat_vec_q6_k_sm52_moe_sorted<rpw, true, 0>, lp,
                                src0->data, src1_q8_1_ptr, sorted_slots_d, dst_d,
                                (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                                (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                                (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                                (uint32_t) ncols_dst);
                        }
                        return;
                    }
                    constexpr int rpw = 2;
                    const int nblocks = (ne01 + rpw - 1) / rpw;
                    const ggml_cuda_kernel_launch_params lp(dim3(nblocks, (unsigned) nchannels_dst), dim3(32, (unsigned) ncols_dst, 1), 0, stream);
                    if (nb_k == 2) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q6_k_sm52_moe_sorted<rpw, false, 2>, lp,
                            src0->data, src1_q8_1_ptr, sorted_slots_d, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst);
                    } else {
                        ggml_cuda_kernel_launch(mul_mat_vec_q6_k_sm52_moe_sorted<rpw, false, 0>, lp,
                            src0->data, src1_q8_1_ptr, sorted_slots_d, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst);
                    }
                    return;
                }
            }
            if (src0->type == GGML_TYPE_Q4_K) {
                constexpr int rpw = 2;
                if (ncols_dst == 1) {
                    const int nblocks = (ne01 + 4 * rpw - 1) / (4 * rpw);
                    const dim3 grid(nblocks, nch_grid);
                    const dim3 block(32, 4, 1);
                    const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                    if (has_f) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q45_k_sm52_moe<GGML_TYPE_Q4_K, rpw, true, true, 0>, lp,
                            src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst, (uint32_t) ids_stride);
                    } else {
                        ggml_cuda_kernel_launch(mul_mat_vec_q45_k_sm52_moe<GGML_TYPE_Q4_K, rpw, false, true, 0>, lp,
                            src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst, (uint32_t) ids_stride);
                    }
                } else {
                    const int nblocks = (ne01 + rpw - 1) / rpw;
                    const dim3 grid(nblocks, nch_grid);
                    const dim3 block(32, (unsigned) ncols_dst, 1);
                    const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                    if (has_f) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q45_k_sm52_moe<GGML_TYPE_Q4_K, rpw, true, false, 0>, lp,
                            src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst, (uint32_t) ids_stride);
                    } else {
                        ggml_cuda_kernel_launch(mul_mat_vec_q45_k_sm52_moe<GGML_TYPE_Q4_K, rpw, false, false, 0>, lp,
                            src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst, (uint32_t) ids_stride);
                    }
                }
                return;
            }
            if (src0->type == GGML_TYPE_IQ4_XS) {
                constexpr int rpw = 2;
                if (ncols_dst == 1) {
                    const int nblocks = (ne01 + 4 * rpw - 1) / (4 * rpw);
                    const dim3 grid(nblocks, nch_grid);
                    const dim3 block(32, 4, 1);
                    const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                    if (has_f) {
                        ggml_cuda_kernel_launch(mul_mat_vec_iq4_xs_sm52_moe<rpw, true, true>, lp,
                            src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst, (uint32_t) ids_stride);
                    } else {
                        ggml_cuda_kernel_launch(mul_mat_vec_iq4_xs_sm52_moe<rpw, false, true>, lp,
                            src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst, (uint32_t) ids_stride);
                    }
                } else {
                    const int nblocks = (ne01 + rpw - 1) / rpw;
                    const dim3 grid(nblocks, nch_grid);
                    const dim3 block(32, (unsigned) ncols_dst, 1);
                    const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                    if (has_f) {
                        ggml_cuda_kernel_launch(mul_mat_vec_iq4_xs_sm52_moe<rpw, true, false>, lp,
                            src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst, (uint32_t) ids_stride);
                    } else {
                        ggml_cuda_kernel_launch(mul_mat_vec_iq4_xs_sm52_moe<rpw, false, false>, lp,
                            src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst, (uint32_t) ids_stride);
                    }
                }
                return;
            }
            if (src0->type == GGML_TYPE_Q5_K) {
                if (!has_f && nb_k == 2) {
                    constexpr int rpw = 4;
                    if (ncols_dst == 1) {
                        const int nblocks = (ne01 + 4 * rpw - 1) / (4 * rpw);
                        const dim3 grid(nblocks, (unsigned) nchannels_dst);
                        const dim3 block(32, 4, 1);
                        const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                        ggml_cuda_kernel_launch(mul_mat_vec_q45_k_sm52_moe<GGML_TYPE_Q5_K, rpw, false, true, 2>, lp,
                            src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst, (uint32_t) ids_stride);
                    } else {
                        const int nblocks = (ne01 + rpw - 1) / rpw;
                        const dim3 grid(nblocks, (unsigned) nchannels_dst);
                        const dim3 block(32, (unsigned) ncols_dst, 1);
                        const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                        ggml_cuda_kernel_launch(mul_mat_vec_q45_k_sm52_moe<GGML_TYPE_Q5_K, rpw, false, false, 2>, lp,
                            src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst, (uint32_t) ids_stride);
                    }
                    return;
                }
                constexpr int rpw = 2;
                if (ncols_dst == 1) {
                    const int nblocks = (ne01 + 4 * rpw - 1) / (4 * rpw);
                    const dim3 grid(nblocks, (unsigned) nchannels_dst);
                    const dim3 block(32, 4, 1);
                    const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                    if (has_f) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q45_k_sm52_moe<GGML_TYPE_Q5_K, rpw, true, true, 0>, lp,
                            src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst, (uint32_t) ids_stride);
                    } else {
                        ggml_cuda_kernel_launch(mul_mat_vec_q45_k_sm52_moe<GGML_TYPE_Q5_K, rpw, false, true, 0>, lp,
                            src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst, (uint32_t) ids_stride);
                    }
                } else {
                    const int nblocks = (ne01 + rpw - 1) / rpw;
                    const dim3 grid(nblocks, (unsigned) nchannels_dst);
                    const dim3 block(32, (unsigned) ncols_dst, 1);
                    const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                    if (has_f) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q45_k_sm52_moe<GGML_TYPE_Q5_K, rpw, true, false, 0>, lp,
                            src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst, (uint32_t) ids_stride);
                    } else {
                        ggml_cuda_kernel_launch(mul_mat_vec_q45_k_sm52_moe<GGML_TYPE_Q5_K, rpw, false, false, 0>, lp,
                            src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst, (uint32_t) ids_stride);
                    }
                }
                return;
            }
            if (src0->type == GGML_TYPE_Q6_K) {
                const bool use_planar4 = ggml_cuda_planar_q6k4_maybe_repack(src0, ctx.device, stream);
                if (use_planar4) {
                    constexpr int rpw = 4;
                    if (ncols_dst == 1) {
                        const int nblocks = (ne01 + 4 * rpw - 1) / (4 * rpw);
                        const dim3 grid(nblocks, (unsigned) nchannels_dst);
                        const dim3 block(32, 4, 1);
                        const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                        if (nb_k == 2) {
                            ggml_cuda_kernel_launch(mul_mat_vec_q6_k_sm52_moe<rpw, true, true, 2>, lp,
                                src0->data, src1_q8_1_ptr, ids_d, dst_d,
                                (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                                (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                                (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                                (uint32_t) ncols_dst, (uint32_t) ids_stride);
                        } else {
                            ggml_cuda_kernel_launch(mul_mat_vec_q6_k_sm52_moe<rpw, true, true, 0>, lp,
                                src0->data, src1_q8_1_ptr, ids_d, dst_d,
                                (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                                (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                                (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                                (uint32_t) ncols_dst, (uint32_t) ids_stride);
                        }
                    } else {
                        const int nblocks = (ne01 + rpw - 1) / rpw;
                        const dim3 grid(nblocks, (unsigned) nchannels_dst);
                        const dim3 block(32, (unsigned) ncols_dst, 1);
                        const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                        if (nb_k == 2) {
                            ggml_cuda_kernel_launch(mul_mat_vec_q6_k_sm52_moe<rpw, true, false, 2>, lp,
                                src0->data, src1_q8_1_ptr, ids_d, dst_d,
                                (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                                (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                                (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                                (uint32_t) ncols_dst, (uint32_t) ids_stride);
                        } else {
                            ggml_cuda_kernel_launch(mul_mat_vec_q6_k_sm52_moe<rpw, true, false, 0>, lp,
                                src0->data, src1_q8_1_ptr, ids_d, dst_d,
                                (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                                (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                                (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                                (uint32_t) ncols_dst, (uint32_t) ids_stride);
                        }
                    }
                    return;
                }
                constexpr int rpw = 2;
                if (ncols_dst == 1) {
                    const int nblocks = (ne01 + 4 * rpw - 1) / (4 * rpw);
                    const dim3 grid(nblocks, (unsigned) nchannels_dst);
                    const dim3 block(32, 4, 1);
                    const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                    if (nb_k == 2) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q6_k_sm52_moe<rpw, false, true, 2>, lp,
                            src0->data, src1_q8_1_ptr, ids_d, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst, (uint32_t) ids_stride);
                    } else {
                        ggml_cuda_kernel_launch(mul_mat_vec_q6_k_sm52_moe<rpw, false, true, 0>, lp,
                            src0->data, src1_q8_1_ptr, ids_d, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst, (uint32_t) ids_stride);
                    }
                } else {
                    const int nblocks = (ne01 + rpw - 1) / rpw;
                    const dim3 grid(nblocks, (unsigned) nchannels_dst);
                    const dim3 block(32, (unsigned) ncols_dst, 1);
                    const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                    if (nb_k == 2) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q6_k_sm52_moe<rpw, false, false, 2>, lp,
                            src0->data, src1_q8_1_ptr, ids_d, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst, (uint32_t) ids_stride);
                    } else {
                        ggml_cuda_kernel_launch(mul_mat_vec_q6_k_sm52_moe<rpw, false, false, 0>, lp,
                            src0->data, src1_q8_1_ptr, ids_d, dst_d,
                            (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                            (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                            (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                            (uint32_t) ncols_dst, (uint32_t) ids_stride);
                    }
                }
                return;
            }
        }
    }

    // Native Turing/Ampere+ (sm_86) 128-bit (int4) Planar Q8_0 MoE (MUL_MAT_ID) for ncols_dst == 1.
    if (ids && src0->type == GGML_TYPE_Q8_0 &&
        ne03 == 1 && ne3 == 1 && ncols_dst == 1 &&
        GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[ctx.device].cc) &&
        ggml_cuda_info().devices[ctx.device].cc >= GGML_CUDA_CC_TURING &&
        (!fusion || (!fusion->shared_up && !fusion->x_scale && !fusion->gate_scale)) &&
        ggml_cuda_planar_q8_0_eligible(src0, ctx.device) &&
        (!fusion || !fusion->gate || ggml_cuda_planar_q8_0_eligible(fusion->gate, ctx.device)) &&
        ggml_cuda_planar_q8_0_maybe_repack(src0, ctx.device, stream) &&
        (!fusion || !fusion->gate || ggml_cuda_planar_q8_0_maybe_repack(fusion->gate, ctx.device, stream))) {
        const uint3 nchannels_y_fd = init_fastdiv_values((uint32_t) nchannels_y);
        const bool has_f = fusion != nullptr;
        constexpr int nw = 4;
        if (has_f) {
            constexpr int rpw = 2;
            const int nblocks = (ne01 + nw * rpw - 1) / (nw * rpw);
            const dim3 grid(nblocks, (unsigned) nchannels_dst);
            const dim3 block(32, nw, 1);
            const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm86_planar_moe<rpw, true, true>, lp,
                src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                (uint32_t) ncols_dst, (uint32_t) ids_stride, (const uint32_t *) nullptr);
        } else {
            constexpr int rpw = 4;
            const int nblocks = (ne01 + nw * rpw - 1) / (nw * rpw);
            const dim3 grid(nblocks, (unsigned) nchannels_dst);
            const dim3 block(32, nw, 1);
            const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm86_planar_moe<rpw, false, true>, lp,
                src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                (uint32_t) ncols_dst, (uint32_t) ids_stride, (const uint32_t *) nullptr);
        }
        return;
    }

    // Native dp4a (Volta+ / sm_86) bitonic-sorted L1/L2 co-scheduled MoE (MUL_MAT_ID) for n=2..8.
    // Reuses the exact context-owned moe_sort cache and dispatches stock mul_mat_vec_q_moe (0-bit-diff).
    if (ids && ne03 == 1 && ne3 == 1 && ncols_dst >= 2 && ncols_dst <= MMVQ_MAX_BATCH_SIZE &&
        nchannels_dst >= 1 && nchannels_dst <= 255 &&
        src0->ne[2] <= 65534 &&
        ncols_dst * nchannels_dst <= SM52_MOE_SORT_MAX_SLOTS &&
        (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K ||
         src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q8_0 ||
         src0->type == GGML_TYPE_IQ4_XS)) {
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        static const bool sm86_moe_sorted = []() {
            const char * v = std::getenv("GGML_CUDA_SM86_MOE_SORTED");
            if (!v || v[0] == '\0') {
                return true;
            }
            return std::atoi(v) != 0;
        }();
        static const bool sm86_moe_sorted_iq4xs = []() {
            const char * v = std::getenv("GGML_CUDA_SM86_MOE_SORTED_IQ4XS");
            if (!v || v[0] == '\0') {
                return false;
            }
            return std::atoi(v) != 0;
        }();
        const int sm86_moe_grouped_mode = []() {
            const char * v = std::getenv("GGML_CUDA_SM86_MOE_GROUPED");
            return (v && v[0] != '\0') ? std::atoi(v) : 0;
        }();
        if (sm86_moe_sorted && (src0->type != GGML_TYPE_IQ4_XS || sm86_moe_sorted_iq4xs || sm86_moe_grouped_mode != 0) &&
            GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA) {
            const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
            const uint3 nchannels_y_fd = init_fastdiv_values((uint32_t) nchannels_y);
            const bool has_f = fusion != nullptr;
            ggml_cuda_pool_alloc<uint32_t> sorted_slots_pool(ctx.pool());
            uint32_t * sorted_slots_d = nullptr;
            bool reuse_sort = false;
            ggml_cuda_q8_1_cache * sort_cache =
                (ctx.curr_stream_no == 0 && ggml_cuda_q8_1_cache::enabled())
                    ? ggml_cuda_get_q8_1_cache(&ctx)
                    : nullptr;
            uint32_t * ctx_slots_d = sort_cache ? sort_cache->ensure_moe_sort(ctx.device, stream) : nullptr;
            if (ctx_slots_d != nullptr) {
                sorted_slots_d = ctx_slots_d;
                if (nchannels_y > 1 && !has_f) {
                    reuse_sort = sort_cache->consume_moe_sort(ids, stream, ncols_dst, nchannels_dst, ids_stride);
                }
                if (!reuse_sort) {
                    const ggml_cuda_kernel_launch_params lp_sort(dim3(1, 1, 1), dim3(32, 1, 1), 0, stream);
                    ggml_cuda_kernel_launch(sm52_moe_sort_ids_kernel, lp_sort,
                        ids_d, (uint32_t) ncols_dst, (uint32_t) nchannels_dst, (uint32_t) ids_stride,
                        sorted_slots_d);
                    if (nchannels_y == 1) {
                        sort_cache->record_moe_sort(ids, stream, ncols_dst, nchannels_dst, ids_stride);
                    } else {
                        sort_cache->clear_moe_sort();
                    }
                }
            } else {
                if (sort_cache) {
                    sort_cache->clear_moe_sort();
                }
                sorted_slots_pool.alloc(SM52_MOE_SORT_BUF_ELEMS);
                sorted_slots_d = sorted_slots_pool.get();
                const ggml_cuda_kernel_launch_params lp_sort(dim3(1, 1, 1), dim3(32, 1, 1), 0, stream);
                ggml_cuda_kernel_launch(sm52_moe_sort_ids_kernel, lp_sort,
                    ids_d, (uint32_t) ncols_dst, (uint32_t) nchannels_dst, (uint32_t) ids_stride,
                    sorted_slots_d);
            }
            const size_t lds_smem = 4u * (size_t) (ne00 / QK8_1) * sizeof(block_q8_1);
            const bool lds_base_ok = sm86_moe_grouped_mode != 0 && warp_size == 32 &&
                (ne00 % QK_K) == 0 && lds_smem <= 32768u &&
                !fusion_local.shared_up && !fusion_local.x_scale && !fusion_local.gate_scale;
            const bool lds_use_down = lds_base_ok && !has_f && (sm86_moe_grouped_mode == 1 || sm86_moe_grouped_mode == 2 || sm86_moe_grouped_mode == 4);
            const bool lds_use_gu   = lds_base_ok && fusion_local.gate != nullptr && (sm86_moe_grouped_mode == 3 || sm86_moe_grouped_mode == 4);
            auto try_launch_lds = [&](auto type_tag) -> bool {
                constexpr ggml_type T = decltype(type_tag)::value;
                const uint32_t n_slots = (uint32_t) (ncols_dst * nchannels_dst);
                if (lds_use_down) {
                    const uint32_t nblocks_rows = (uint32_t) ((ne01 + 63) / 64);
                    const ggml_cuda_kernel_launch_params lp(dim3(nblocks_rows, n_slots), dim3(512, 1, 1), lds_smem, stream);
                    ggml_cuda_kernel_launch(mul_mat_vec_q_moe_sm86_lds_down<T>, lp,
                        src0->data, src1_q8_1_ptr, dst_d,
                        (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                        (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                        (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                        sorted_slots_d);
                    return true;
                }
                if (lds_use_gu) {
                    const uint32_t nblocks_rows = (uint32_t) ((ne01 + 31) / 32);
                    const ggml_cuda_kernel_launch_params lp(dim3(nblocks_rows, n_slots), dim3(512, 1, 1), lds_smem, stream);
                    ggml_cuda_kernel_launch(mul_mat_vec_q_moe_sm86_lds_gu<T>, lp,
                        src0->data, src1_q8_1_ptr, fusion_local, dst_d,
                        (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                        (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                        (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                        sorted_slots_d);
                    return true;
                }
                return false;
            };
            switch (src0->type) {
                case GGML_TYPE_Q4_K:
                    if (try_launch_lds(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{})) { return; }
                    mul_mat_vec_q_moe_launch<GGML_TYPE_Q4_K>(
                        src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                        (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                        (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                        (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                        (uint32_t) ncols_dst, (uint32_t) ids_stride, warp_size, (int) nchannels_dst, stream, sorted_slots_d, shared_is_q8_0);
                    return;
                case GGML_TYPE_Q5_K:
                    if (try_launch_lds(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{})) { return; }
                    mul_mat_vec_q_moe_launch<GGML_TYPE_Q5_K>(
                        src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                        (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                        (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                        (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                        (uint32_t) ncols_dst, (uint32_t) ids_stride, warp_size, (int) nchannels_dst, stream, sorted_slots_d);
                    return;
                case GGML_TYPE_Q6_K:
                    if (try_launch_lds(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{})) { return; }
                    mul_mat_vec_q_moe_launch<GGML_TYPE_Q6_K>(
                        src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                        (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                        (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                        (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                        (uint32_t) ncols_dst, (uint32_t) ids_stride, warp_size, (int) nchannels_dst, stream, sorted_slots_d);
                    return;
                case GGML_TYPE_Q8_0:
                    if (cc >= GGML_CUDA_CC_TURING &&
                        (!fusion || (!fusion->shared_up && !fusion->x_scale && !fusion->gate_scale)) &&
                        ggml_cuda_planar_q8_0_eligible(src0, ctx.device) &&
                        (!fusion || !fusion->gate || ggml_cuda_planar_q8_0_eligible(fusion->gate, ctx.device)) &&
                        ggml_cuda_planar_q8_0_maybe_repack(src0, ctx.device, stream) &&
                        (!fusion || !fusion->gate || ggml_cuda_planar_q8_0_maybe_repack(fusion->gate, ctx.device, stream))) {
                        if (has_f) {
                            constexpr int rpw = 2;
                            const int nblocks = (ne01 + rpw - 1) / rpw;
                            const dim3 grid(nblocks, (unsigned) nchannels_dst);
                            const dim3 block(32, (unsigned) ncols_dst, 1);
                            const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                            ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm86_planar_moe<rpw, true, false>, lp,
                                src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                                (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                                (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                                (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                                (uint32_t) ncols_dst, (uint32_t) ids_stride, (const uint32_t *) sorted_slots_d);
                        } else {
                            constexpr int rpw = 4;
                            const int nblocks = (ne01 + rpw - 1) / rpw;
                            const dim3 grid(nblocks, (unsigned) nchannels_dst);
                            const dim3 block(32, (unsigned) ncols_dst, 1);
                            const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                            ggml_cuda_kernel_launch(mul_mat_vec_q8_0_sm86_planar_moe<rpw, false, false>, lp,
                                src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                                (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                                (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                                (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                                (uint32_t) ncols_dst, (uint32_t) ids_stride, (const uint32_t *) sorted_slots_d);
                        }
                        return;
                    }
                    ggml_cuda_planar_unrepack_and_exclude(src0, ctx.device, stream);
                    if (fusion) {
                        if (fusion->gate)        ggml_cuda_planar_unrepack_and_exclude(fusion->gate, ctx.device, stream);
                        if (fusion->shared_up)   ggml_cuda_planar_unrepack_and_exclude(fusion->shared_up, ctx.device, stream);
                        if (fusion->shared_gate) ggml_cuda_planar_unrepack_and_exclude(fusion->shared_gate, ctx.device, stream);
                    }
                    mul_mat_vec_q_moe_launch<GGML_TYPE_Q8_0>(
                        src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                        (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                        (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                        (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                        (uint32_t) ncols_dst, (uint32_t) ids_stride, warp_size, (int) nchannels_dst, stream, sorted_slots_d);
                    return;
                case GGML_TYPE_IQ4_XS:
                    if (try_launch_lds(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{})) { return; }
                    mul_mat_vec_q_moe_launch<GGML_TYPE_IQ4_XS>(
                        src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                        (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                        (uint32_t) s01, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
                        (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                        (uint32_t) ncols_dst, (uint32_t) ids_stride, warp_size, (int) nchannels_dst, stream, sorted_slots_d, shared_is_q8_0);
                    return;
                default:
                    break;
            }
        }
    }

    // Safety net: ensure standard MMVQ kernels never read an already-repacked planar tensor.
    if (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q6_K) {
        ggml_cuda_planar_unrepack_and_exclude(src0, ctx.device, stream);
        if (fusion) {
            if (fusion->gate)        ggml_cuda_planar_unrepack_and_exclude(fusion->gate, ctx.device, stream);
            if (fusion->shared_up)   ggml_cuda_planar_unrepack_and_exclude(fusion->shared_up, ctx.device, stream);
            if (fusion->shared_gate) ggml_cuda_planar_unrepack_and_exclude(fusion->shared_gate, ctx.device, stream);
        }
    }

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_ptr, ids_d, fusion_local, dst_d, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream, shared_is_q8_0);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
