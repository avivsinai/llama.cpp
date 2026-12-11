#pragma once

#include "common.cuh"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

// Per-context single-entry Q8_1 activation cache (100% bit-exact with quantize_row_q8_1_cuda).
// Eliminates redundant quantize_row_q8_1_cuda launches across shared-input projections
// (wqkv/wqkv_gate/ssm_beta/ssm_alpha, wq/wk/wv, routed+shared MoE) AND fuses bit-exact
// Q8_1 emission directly into RMSNorm+MUL when ncols % MATRIX_ROW_PADDING == 0.
struct ggml_cuda_q8_1_cache {
    static constexpr size_t MAX_CACHE_BYTES = 256 * 1024;

    void *       buf          = nullptr;
    size_t       cap          = 0;
    const void * src_data     = nullptr;
    size_t       src_nbytes   = 0;
    ggml_type    src_type     = GGML_TYPE_COUNT;
    int64_t      ne0          = 0;
    int64_t      ne1          = 0;
    int64_t      ne2          = 0;
    int64_t      ne3          = 0;
    int64_t      s1           = 0;
    int64_t      s2           = 0;
    int64_t      s3           = 0;
    int64_t      ne0_padded   = 0;
    int64_t      gen          = 0;
    int64_t      producer_gen = -1;
    bool         valid        = false;
    uint64_t     hits         = 0;
    uint64_t     misses       = 0;
    uint64_t     rms_fills    = 0;

    static bool enabled() {
        static const bool val = []() {
            const char * env = std::getenv("GGML_CUDA_Q8_1_CACHE");
            if (env != nullptr) {
                return std::atoi(env) != 0;
            }
            return true;
        }();
        return val;
    }

    static bool rms_fuse_enabled() {
        static const bool val = []() {
            const char * env = std::getenv("GGML_CUDA_Q8_1_RMS_FUSE");
            if (env != nullptr) {
                return std::atoi(env) != 0;
            }
            return true;
        }();
        return val;
    }

    void invalidate() {
        valid = false;
    }

    void invalidate_if_overlaps(const void * dst_data, size_t dst_nbytes, bool is_contig) {
        if (!valid) {
            return;
        }
        if (!is_contig || dst_data == nullptr || dst_nbytes == 0) {
            valid = false;
            return;
        }
        const uintptr_t a0 = (uintptr_t) src_data;
        const uintptr_t a1 = a0 + src_nbytes;
        const uintptr_t b0 = (uintptr_t) dst_data;
        const uintptr_t b1 = b0 + dst_nbytes;
        if (a0 < b1 && b0 < a1) {
            valid = false;
        }
    }

    void invalidate_for_node(const ggml_tensor * node) {
        if (!valid || node == nullptr) {
            return;
        }
        if (node->op == GGML_OP_CPY || node->op == GGML_OP_SET_ROWS || node->op == GGML_OP_CONT) {
            valid = false;
            return;
        }
        invalidate_if_overlaps(node->data, ggml_nbytes(node), ggml_is_contiguous(node));
    }

    bool matches(const ggml_tensor * src1, int64_t s11, int64_t s12, int64_t s13, int64_t ne10_padded) const {
        return valid &&
               buf != nullptr &&
               src_data == src1->data &&
               src_type == src1->type &&
               ne0 == src1->ne[0] &&
               ne1 == src1->ne[1] &&
               ne2 == src1->ne[2] &&
               ne3 == src1->ne[3] &&
               s1 == s11 &&
               s2 == s12 &&
               s3 == s13 &&
               ne0_padded == ne10_padded;
    }

    void * ensure(int device, size_t nbytes, cudaStream_t stream) {
        if (nbytes == 0 || nbytes > MAX_CACHE_BYTES) {
            return nullptr;
        }
        if (buf != nullptr && cap >= nbytes) {
            return buf;
        }
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        ggml_cuda_set_device(device);
        if (buf != nullptr) {
            CUDA_CHECK(cudaFree(buf));
            buf = nullptr;
            cap = 0;
        }
        const size_t alloc_bytes = nbytes < 65536 ? 65536 : nbytes;
        CUDA_CHECK(cudaMalloc(&buf, alloc_bytes));
        cap = alloc_bytes;
        return buf;
    }

    void record(const ggml_tensor * src1, int64_t s11, int64_t s12, int64_t s13, int64_t ne10_padded) {
        src_data     = src1->data;
        src_nbytes   = ggml_nbytes(src1);
        src_type     = src1->type;
        ne0          = src1->ne[0];
        ne1          = src1->ne[1];
        ne2          = src1->ne[2];
        ne3          = src1->ne[3];
        s1           = s11;
        s2           = s12;
        s3           = s13;
        ne0_padded   = ne10_padded;
        producer_gen = gen;
        valid        = true;
    }
};

ggml_cuda_q8_1_cache * ggml_cuda_get_q8_1_cache(const ggml_backend_cuda_context * ctx);
void                   ggml_cuda_free_q8_1_cache(const ggml_backend_cuda_context * ctx, int device);
