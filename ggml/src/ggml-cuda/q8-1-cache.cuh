#pragma once

#include "common.cuh"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

// Per-context 4-slot LRU Q8_1 activation cache (100% bit-exact with quantize_row_q8_1_cuda).
// Eliminates redundant quantize_row_q8_1_cuda launches across shared-input projections
// (wqkv/wqkv_gate/ssm_beta/ssm_alpha, wq/wk/wv, routed+shared MoE even across RESHAPE/VIEW
// and intervening ffn_down_exps) AND fuses bit-exact Q8_1 emission directly into RMSNorm+MUL
// and dsv4_hc_pre when ncols % MATRIX_ROW_PADDING == 0.
struct ggml_cuda_q8_1_cache {
    static constexpr size_t MAX_CACHE_BYTES = 256 * 1024;
    static constexpr int    NUM_SLOTS       = 4;

    struct slot_t {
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
        int64_t      total_rows   = 0;
        bool         is_contig    = false;
        int64_t      producer_gen = -1;
        uint64_t     lru          = 0;
        bool         valid        = false;
    };

    slot_t   slots[NUM_SLOTS];
    void *   buf          = nullptr; // populated on matches() hit
    int      pending_slot = 0;
    int64_t  gen          = 0;
    uint64_t lru_clock    = 0;
    uint64_t hits         = 0;
    uint64_t misses       = 0;
    uint64_t rms_fills    = 0;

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

    void free_all(int device) {
        for (int i = 0; i < NUM_SLOTS; ++i) {
            if (slots[i].buf != nullptr) {
                ggml_cuda_set_device(device);
                CUDA_CHECK(cudaFree(slots[i].buf));
                slots[i].buf = nullptr;
                slots[i].cap = 0;
            }
            slots[i].valid = false;
        }
        buf = nullptr;
    }

    void invalidate() {
        for (int i = 0; i < NUM_SLOTS; ++i) {
            slots[i].valid = false;
        }
        buf = nullptr;
    }

    void invalidate_if_overlaps(const void * dst_data, size_t dst_nbytes, bool is_contig) {
        if (dst_data == nullptr || dst_nbytes == 0 || !is_contig) {
            invalidate();
            return;
        }
        const uintptr_t b0 = (uintptr_t) dst_data;
        const uintptr_t b1 = b0 + dst_nbytes;
        for (int i = 0; i < NUM_SLOTS; ++i) {
            if (!slots[i].valid) {
                continue;
            }
            const uintptr_t a0 = (uintptr_t) slots[i].src_data;
            const uintptr_t a1 = a0 + slots[i].src_nbytes;
            if (a0 < b1 && b0 < a1) {
                slots[i].valid = false;
            }
        }
    }

    void invalidate_for_node(const ggml_tensor * node) {
        if (node == nullptr) {
            return;
        }
        // Metadata-only views/reshapes/permutes do not modify device memory.
        if (ggml_op_is_empty(node->op)) {
            return;
        }
        if (node->op == GGML_OP_CPY || node->op == GGML_OP_SET_ROWS || node->op == GGML_OP_CONT) {
            invalidate();
            return;
        }
        invalidate_if_overlaps(node->data, ggml_nbytes(node), ggml_is_contiguous(node));
    }

    void invalidate_for_fused_node(const ggml_tensor * fk) {
        if (fk == nullptr || ggml_op_is_empty(fk->op)) {
            return;
        }
        for (int i = 0; i < NUM_SLOTS; ++i) {
            if (slots[i].valid && slots[i].producer_gen == gen && fk->data == slots[i].src_data) {
                return;
            }
        }
        invalidate_for_node(fk);
    }

    static bool tensor_strides_contig(const ggml_tensor * t, int64_t s1, int64_t s2, int64_t s3) {
        if (t->ne[1] > 1 && s1 != t->ne[0]) {
            return false;
        }
        if (t->ne[2] > 1 && s2 != t->ne[0] * t->ne[1]) {
            return false;
        }
        if (t->ne[3] > 1 && s3 != t->ne[0] * t->ne[1] * t->ne[2]) {
            return false;
        }
        return true;
    }

    bool matches(const ggml_tensor * src1, int64_t s11, int64_t s12, int64_t s13, int64_t ne10_padded) {
        const bool q_contig = tensor_strides_contig(src1, s11, s12, s13);
        const int64_t q_rows = src1->ne[1] * src1->ne[2] * src1->ne[3];
        for (int i = 0; i < NUM_SLOTS; ++i) {
            slot_t & s = slots[i];
            if (!s.valid || s.buf == nullptr ||
                s.src_data != src1->data || s.src_type != src1->type) {
                continue;
            }
            const bool same_ne0 = (s.ne0 == src1->ne[0] && s.ne0_padded == ne10_padded);
            const bool exact = same_ne0 &&
                s.ne1 == src1->ne[1] && s.ne2 == src1->ne[2] && s.ne3 == src1->ne[3] &&
                s.s1 == s11 && s.s2 == s12 && s.s3 == s13;
            const bool contig_reshape = same_ne0 && s.is_contig && q_contig && s.total_rows == q_rows;
            const bool flat_unpadded =
                s.is_contig && q_contig &&
                s.ne0_padded == s.ne0 && ne10_padded == src1->ne[0] &&
                (s.ne0 % QK8_1) == 0 && (src1->ne[0] % QK8_1) == 0 &&
                s.ne0 * s.total_rows == src1->ne[0] * q_rows;
            if (exact || contig_reshape || flat_unpadded) {
                s.lru = ++lru_clock;
                buf = s.buf;
                return true;
            }
        }
        return false;
    }

    void * ensure(int device, size_t nbytes, cudaStream_t stream) {
        if (nbytes == 0 || nbytes > MAX_CACHE_BYTES) {
            return nullptr;
        }
        // Pick an invalid slot (preferring one with enough capacity), else LRU slot.
        int pick = -1;
        for (int i = 0; i < NUM_SLOTS; ++i) {
            if (!slots[i].valid && slots[i].buf != nullptr && slots[i].cap >= nbytes) {
                pick = i;
                break;
            }
        }
        if (pick < 0) {
            for (int i = 0; i < NUM_SLOTS; ++i) {
                if (!slots[i].valid) {
                    pick = i;
                    break;
                }
            }
        }
        if (pick < 0) {
            pick = 0;
            for (int i = 1; i < NUM_SLOTS; ++i) {
                if (slots[i].lru < slots[pick].lru) {
                    pick = i;
                }
            }
        }
        slot_t & s = slots[pick];
        s.valid = false; // about to be overwritten
        if (s.buf != nullptr && s.cap >= nbytes) {
            pending_slot = pick;
            return s.buf;
        }
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        ggml_cuda_set_device(device);
        if (s.buf != nullptr) {
            CUDA_CHECK(cudaFree(s.buf));
            s.buf = nullptr;
            s.cap = 0;
        }
        const size_t alloc_bytes = nbytes < 65536 ? 65536 : nbytes;
        CUDA_CHECK(cudaMalloc(&s.buf, alloc_bytes));
        s.cap = alloc_bytes;
        pending_slot = pick;
        return s.buf;
    }

    void record(const ggml_tensor * src1, int64_t s11, int64_t s12, int64_t s13, int64_t ne10_padded) {
        slot_t & s   = slots[pending_slot];
        s.src_data     = src1->data;
        s.src_nbytes   = ggml_nbytes(src1);
        s.src_type     = src1->type;
        s.ne0          = src1->ne[0];
        s.ne1          = src1->ne[1];
        s.ne2          = src1->ne[2];
        s.ne3          = src1->ne[3];
        s.s1           = s11;
        s.s2           = s12;
        s.s3           = s13;
        s.ne0_padded   = ne10_padded;
        s.total_rows   = src1->ne[1] * src1->ne[2] * src1->ne[3];
        s.is_contig    = tensor_strides_contig(src1, s11, s12, s13);
        s.producer_gen = gen;
        s.lru          = ++lru_clock;
        s.valid        = true;
        buf            = s.buf;
    }
};

ggml_cuda_q8_1_cache * ggml_cuda_get_q8_1_cache(const ggml_backend_cuda_context * ctx);
void                   ggml_cuda_free_q8_1_cache(const ggml_backend_cuda_context * ctx, int device);
