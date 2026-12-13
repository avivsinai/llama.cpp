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
    static constexpr size_t MAX_CACHE_BYTES = 2 * 1024 * 1024;
    static constexpr int    NUM_SLOTS       = 6;

    static constexpr uint8_t FMT_ROW_Q8_1     = 0;
    static constexpr uint8_t FMT_MMQ_FEW_Q8_1 = 1;
    static constexpr uint8_t FMT_MMQ_Q8_1     = 2;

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
        int          ds_layout    = 0;
        uint8_t      fmt          = FMT_ROW_Q8_1;
        bool         fp4_order    = false;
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

    // Context-owned intra-graph MoE bitonic-sort slot cache (cleared on graph boundary,
    // concurrent streams, or any write overlapping ids->data; bypassed during CUDA graph capture).
    static constexpr int MOE_SORT_MAX_SLOTS = 64;
    static constexpr int MOE_SORT_BUF_ELEMS = 2 * MOE_SORT_MAX_SLOTS + 4;
    uint32_t *          moe_sort_buf        = nullptr;
    const ggml_tensor * moe_sort_ids        = nullptr;
    const void *        moe_sort_ids_data   = nullptr;
    size_t              moe_sort_ids_nbytes = 0;
    cudaStream_t        moe_sort_stream     = nullptr;
    int64_t             moe_sort_ncols      = 0;
    int64_t             moe_sort_nch        = 0;
    int64_t             moe_sort_stride     = 0;
    bool                moe_sort_valid      = false;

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

    static bool mmq_cache_enabled() {
        static const bool val = []() {
            const char * env = std::getenv("GGML_CUDA_MMQ_Q8_1_CACHE");
            if (env != nullptr) {
                return std::atoi(env) != 0;
            }
            return true;
        }();
        return val && enabled();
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
        if (moe_sort_buf != nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaFree(moe_sort_buf));
            moe_sort_buf = nullptr;
        }
        moe_sort_valid = false;
        moe_sort_ids = nullptr;
        moe_sort_ids_data = nullptr;
        buf = nullptr;
    }

    void invalidate() {
        for (int i = 0; i < NUM_SLOTS; ++i) {
            slots[i].valid = false;
        }
        moe_sort_valid = false;
        moe_sort_ids = nullptr;
        moe_sort_ids_data = nullptr;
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
        if (moe_sort_valid) {
            const uintptr_t m0 = (uintptr_t) moe_sort_ids_data;
            const uintptr_t m1 = m0 + moe_sort_ids_nbytes;
            if (m0 < b1 && b0 < m1) {
                moe_sort_valid = false;
                moe_sort_ids = nullptr;
                moe_sort_ids_data = nullptr;
            }
        }
    }

    static bool precise_inv_enabled() {
        static const bool val = []() {
            const char * env = std::getenv("GGML_CUDA_Q8_1_PRECISE_INV");
            if (env != nullptr) {
                return std::atoi(env) != 0;
            }
            return true;
        }();
        return val;
    }

    static bool resolve_write_range(const ggml_tensor * t, const void *& ptr, size_t & nbytes) {
        if (t == nullptr) {
            return false;
        }
        // GGML_OP_CPY writes into src[1]; other ops write into t (or its view_src backing buffer).
        const ggml_tensor * w = (t->op == GGML_OP_CPY && t->src[1] != nullptr) ? t->src[1] : t;
        while (w->view_src != nullptr) {
            w = w->view_src;
        }
        if (w->data == nullptr || ggml_nbytes(w) == 0 || !ggml_is_contiguous(w)) {
            return false;
        }
        ptr    = w->data;
        nbytes = ggml_nbytes(w);
        return true;
    }

    void invalidate_for_node(const ggml_tensor * node) {
        if (node == nullptr) {
            return;
        }
        // Metadata-only views/reshapes/permutes do not modify device memory.
        if (ggml_op_is_empty(node->op)) {
            return;
        }
        if (precise_inv_enabled()) {
            const void * wptr = nullptr;
            size_t wnbytes = 0;
            if (resolve_write_range(node, wptr, wnbytes)) {
                invalidate_if_overlaps(wptr, wnbytes, true);
                return;
            }
            invalidate();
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
        const void * wptr = nullptr;
        size_t wnbytes = 0;
        bool has_range = false;
        if (precise_inv_enabled()) {
            has_range = resolve_write_range(fk, wptr, wnbytes);
        } else if (fk->data != nullptr && ggml_nbytes(fk) > 0 && ggml_is_contiguous(fk) &&
                   fk->op != GGML_OP_CPY && fk->op != GGML_OP_SET_ROWS && fk->op != GGML_OP_CONT) {
            wptr = fk->data;
            wnbytes = ggml_nbytes(fk);
            has_range = true;
        }
        if (!has_range) {
            for (int i = 0; i < NUM_SLOTS; ++i) {
                if (slots[i].valid && slots[i].producer_gen != gen) {
                    slots[i].valid = false;
                }
            }
            moe_sort_valid = false;
            moe_sort_ids = nullptr;
            moe_sort_ids_data = nullptr;
            return;
        }
        const uintptr_t b0 = (uintptr_t) wptr;
        const uintptr_t b1 = b0 + wnbytes;
        for (int i = 0; i < NUM_SLOTS; ++i) {
            if (!slots[i].valid || slots[i].producer_gen == gen) {
                continue;
            }
            const uintptr_t a0 = (uintptr_t) slots[i].src_data;
            const uintptr_t a1 = a0 + slots[i].src_nbytes;
            if (a0 < b1 && b0 < a1) {
                slots[i].valid = false;
            }
        }
        if (moe_sort_valid) {
            const uintptr_t m0 = (uintptr_t) moe_sort_ids_data;
            const uintptr_t m1 = m0 + moe_sort_ids_nbytes;
            if (m0 < b1 && b0 < m1) {
                moe_sort_valid = false;
                moe_sort_ids = nullptr;
                moe_sort_ids_data = nullptr;
            }
        }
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
            if (!s.valid || s.buf == nullptr || s.fmt != FMT_ROW_Q8_1 ||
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
        // Never cudaFree/reallocate a slot buffer at runtime: captured CUDA graphs
        // bake s.buf device pointers directly into graph kernel arguments, so freeing
        // a smaller slot during a later larger prompt causes UAF / illegal memory access
        // when the captured graph replays. Allocate fixed MAX_CACHE_BYTES once per slot.
        if (s.buf != nullptr) {
            return nullptr;
        }
        ggml_cuda_set_device(device);
        const size_t alloc_bytes = MAX_CACHE_BYTES;
        CUDA_CHECK(cudaMalloc(&s.buf, alloc_bytes));
        s.cap = alloc_bytes;
        pending_slot = pick;
        return s.buf;
    }

    bool matches_mmq_few(const ggml_tensor * src1, int64_t s11, int64_t s12, int64_t s13,
                         int ds_layout, bool fp4_order, size_t needed_bytes) {
        for (int i = 0; i < NUM_SLOTS; ++i) {
            slot_t & s = slots[i];
            if (!s.valid || s.buf == nullptr || s.fmt != FMT_MMQ_FEW_Q8_1 ||
                s.cap < needed_bytes || s.ds_layout != ds_layout || s.fp4_order != fp4_order ||
                s.src_data != src1->data || s.src_type != src1->type) {
                continue;
            }
            if (s.ne0 == src1->ne[0] && s.ne1 == src1->ne[1] &&
                s.ne2 == src1->ne[2] && s.ne3 == src1->ne[3] &&
                s.s1 == s11 && s.s2 == s12 && s.s3 == s13) {
                s.lru = ++lru_clock;
                buf = s.buf;
                return true;
            }
        }
        return false;
    }

    bool matches_mmq(const ggml_tensor * src1, int64_t s11, int64_t s12, int64_t s13,
                     int64_t ne10_padded, int ds_layout, size_t needed_bytes) {
        for (int i = 0; i < NUM_SLOTS; ++i) {
            slot_t & s = slots[i];
            if (!s.valid || s.buf == nullptr || s.fmt != FMT_MMQ_Q8_1 ||
                s.cap < needed_bytes || s.ds_layout != ds_layout || s.ne0_padded != ne10_padded ||
                s.src_data != src1->data || s.src_type != src1->type) {
                continue;
            }
            if (s.ne0 == src1->ne[0] && s.ne1 == src1->ne[1] &&
                s.ne2 == src1->ne[2] && s.ne3 == src1->ne[3] &&
                s.s1 == s11 && s.s2 == s12 && s.s3 == s13) {
                s.lru = ++lru_clock;
                buf = s.buf;
                return true;
            }
        }
        return false;
    }

    void prealloc_for_capture(int device, size_t min_slot_bytes = MAX_CACHE_BYTES) {
        const size_t alloc_bytes = min_slot_bytes < MAX_CACHE_BYTES ? MAX_CACHE_BYTES : min_slot_bytes;
        for (int i = 0; i < NUM_SLOTS; ++i) {
            if (slots[i].buf == nullptr) {
                ggml_cuda_set_device(device);
                CUDA_CHECK(cudaMalloc(&slots[i].buf, alloc_bytes));
                slots[i].cap = alloc_bytes;
                slots[i].valid = false;
            }
        }
        if (moe_sort_buf == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaMalloc(&moe_sort_buf, MOE_SORT_BUF_ELEMS * sizeof(uint32_t)));
        }
    }

    void record(const ggml_tensor * src1, int64_t s11, int64_t s12, int64_t s13, int64_t ne10_padded,
                uint8_t fmt = FMT_ROW_Q8_1, int ds_layout = 0, bool fp4_order = false) {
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
        s.ds_layout    = ds_layout;
        s.fmt          = fmt;
        s.fp4_order    = fp4_order;
        s.is_contig    = tensor_strides_contig(src1, s11, s12, s13);
        s.producer_gen = gen;
        s.lru          = ++lru_clock;
        s.valid        = true;
        buf            = s.buf;
    }

    uint32_t * ensure_moe_sort(int device, cudaStream_t stream) {
        if (moe_sort_buf != nullptr) {
            return moe_sort_buf;
        }
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaMalloc(&moe_sort_buf, MOE_SORT_BUF_ELEMS * sizeof(uint32_t)));
        return moe_sort_buf;
    }

    bool consume_moe_sort(const ggml_tensor * ids, cudaStream_t stream,
                          int64_t ncols_dst, int64_t nchannels_dst, int64_t ids_stride) {
        const bool hit = moe_sort_valid &&
                         moe_sort_buf != nullptr &&
                         ids != nullptr &&
                         ids == moe_sort_ids &&
                         ids->data == moe_sort_ids_data &&
                         stream == moe_sort_stream &&
                         ncols_dst == moe_sort_ncols &&
                         nchannels_dst == moe_sort_nch &&
                         ids_stride == moe_sort_stride;
        moe_sort_valid = false;
        moe_sort_ids = nullptr;
        moe_sort_ids_data = nullptr;
        return hit;
    }

    void record_moe_sort(const ggml_tensor * ids, cudaStream_t stream,
                         int64_t ncols_dst, int64_t nchannels_dst, int64_t ids_stride) {
        moe_sort_ids        = ids;
        moe_sort_ids_data   = ids ? ids->data : nullptr;
        moe_sort_ids_nbytes = ids ? ggml_nbytes(ids) : 0;
        moe_sort_stream     = stream;
        moe_sort_ncols      = ncols_dst;
        moe_sort_nch        = nchannels_dst;
        moe_sort_stride     = ids_stride;
        moe_sort_valid      = (ids != nullptr && ids->data != nullptr && moe_sort_buf != nullptr);
    }

    void clear_moe_sort() {
        moe_sort_valid = false;
        moe_sort_ids = nullptr;
        moe_sort_ids_data = nullptr;
    }
};

ggml_cuda_q8_1_cache * ggml_cuda_get_q8_1_cache(const ggml_backend_cuda_context * ctx);
void                   ggml_cuda_free_q8_1_cache(const ggml_backend_cuda_context * ctx, int device);
