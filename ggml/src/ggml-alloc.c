#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml.h"
#include "ggml-impl.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MAX_FREE_BLOCKS 256

//#define GGML_ALLOCATOR_DEBUG

//#define AT_PRINTF(...) GGML_LOG_DEBUG(__VA_ARGS__)
#define AT_PRINTF(...)

// ops that return true for this function must not use restrict pointers for their backend implementations
bool ggml_op_can_inplace(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FILL:
        case GGML_OP_SCALE:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_UNARY:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_SILU_BACK:
        case GGML_OP_SIGMOID_BACK:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_CLAMP:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_SOFT_MAX_BACK:
            return true;

        default:
            return false;
    }
}

static size_t aligned_offset(const void * buffer, size_t offset, size_t alignment) {
    assert(alignment && !(alignment & (alignment - 1))); // power of 2
    size_t align = (alignment - (((uintptr_t)buffer + offset) % alignment)) % alignment;
    return offset + align;
}

// tallocr

struct ggml_tallocr ggml_tallocr_new(ggml_backend_buffer_t buffer) {
    void * base = ggml_backend_buffer_get_base(buffer);
    size_t align = ggml_backend_buffer_get_alignment(buffer);

    assert(align && !(align & (align - 1))); // power of 2

    struct ggml_tallocr talloc = (struct ggml_tallocr) {
        /*.buffer    = */ buffer,
        /*.base      = */ base,
        /*.alignment = */ align,
        /*.offset    = */ aligned_offset(base, 0, align),
    };
    return talloc;
}

enum ggml_status ggml_tallocr_alloc(struct ggml_tallocr * talloc, struct ggml_tensor * tensor) {
    size_t size = ggml_backend_buffer_get_alloc_size(talloc->buffer, tensor);
    size = GGML_PAD(size, talloc->alignment);

    if (talloc->offset + size > ggml_backend_buffer_get_size(talloc->buffer)) {
        GGML_LOG_ERROR("%s: not enough space in the buffer to allocate %s (needed %zu, available %zu)\n",
                __func__, tensor->name, size, ggml_backend_buffer_get_size(talloc->buffer) - talloc->offset);
        GGML_ABORT("not enough space in the buffer");
    }

    void * addr = (char *)ggml_backend_buffer_get_base(talloc->buffer) + talloc->offset;
    talloc->offset += size;

    assert(((uintptr_t)addr % talloc->alignment) == 0);

    return ggml_backend_tensor_alloc(talloc->buffer, tensor, addr);
}

// dynamic tensor allocator

#define GGML_VBUFFER_MAX_CHUNKS 16

// relative memory address within an allocation that can be split into multiple buffers (chunks)
struct buffer_address {
    int chunk;     // index of a backend buffer
    size_t offset; // local memory offset within the buffer
};

static const struct buffer_address GGML_BUFFER_ADDRESS_INVALID = { -1, SIZE_MAX };

static bool ggml_buffer_address_less(struct buffer_address a, struct buffer_address b) {
    return a.chunk != b.chunk ? a.chunk < b.chunk : a.offset < b.offset;
}

struct free_block {
    size_t offset;
    size_t size;
};

struct tallocr_chunk {
    struct free_block free_blocks[MAX_FREE_BLOCKS];
    int n_free_blocks;
    size_t max_size;
};

struct ggml_dyn_tallocr {
    size_t alignment;
    size_t max_chunk_size;
    struct tallocr_chunk * chunks[GGML_VBUFFER_MAX_CHUNKS];
    int n_chunks;

#ifdef GGML_ALLOCATOR_DEBUG
    struct {
        const struct ggml_tensor * tensor;
        struct buffer_address addr;
    } allocated_tensors[1024];
#endif
};

static void ggml_dyn_tallocr_insert_block(struct tallocr_chunk * chunk, size_t offset, size_t size) {
    GGML_ASSERT(chunk->n_free_blocks < MAX_FREE_BLOCKS && "out of free blocks");
    // insert the new block in the correct position to keep the array sorted by address (to make merging blocks faster)
    int insert_pos = 0;
    while (insert_pos < chunk->n_free_blocks && chunk->free_blocks[insert_pos].offset < offset) {
        insert_pos++;
    }
    // shift all blocks from insert_pos onward to make room for the new block
    for (int i = chunk->n_free_blocks; i > insert_pos; i--) {
        chunk->free_blocks[i] = chunk->free_blocks[i-1];
    }
    // insert the new block
    chunk->free_blocks[insert_pos].offset = offset;
    chunk->free_blocks[insert_pos].size = size;
    chunk->n_free_blocks++;
}

static void ggml_dyn_tallocr_remove_block(struct tallocr_chunk * chunk, int idx) {
    // shift all elements after idx by 1 to the left, overwriting the element at idx
    for (int i = idx; i < chunk->n_free_blocks - 1; i++) {
        chunk->free_blocks[i] = chunk->free_blocks[i+1];
    }
    chunk->n_free_blocks--;
}

static int ggml_dyn_tallocr_new_chunk(struct ggml_dyn_tallocr * alloc, size_t min_size) {
    if (alloc->n_chunks >= GGML_VBUFFER_MAX_CHUNKS) {
        return -1;
    }
    struct tallocr_chunk * chunk = calloc(1, sizeof(struct tallocr_chunk));
    chunk->n_free_blocks = 1;
    chunk->free_blocks[0].offset = 0;
    // available space in a chunk is limited to max_chunk_size, but can be higher if:
    // 1. a single tensor exceeds the maximum, and cannot fit any other way
    // 2. we are running out of chunks
    // backends will either manage to allocate the larger size, or report an error.
    chunk->free_blocks[0].size = MAX(min_size, alloc->max_chunk_size);
    if (alloc->n_chunks == GGML_VBUFFER_MAX_CHUNKS - 1) {
        chunk->free_blocks[0].size = SIZE_MAX/2;
    }
    alloc->chunks[alloc->n_chunks] = chunk;
    alloc->n_chunks++;
    return alloc->n_chunks - 1;
}

#ifdef GGML_ALLOCATOR_DEBUG
static void add_allocated_tensor(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, const struct ggml_tensor * tensor) {
    for (int i = 0; i < 1024; i++) {
        if (alloc->allocated_tensors[i].tensor == NULL) {
            alloc->allocated_tensors[i].tensor = tensor;
            alloc->allocated_tensors[i].addr = addr;
            return;
        }
    }
    GGML_ABORT("out of allocated_tensors");
}
static void remove_allocated_tensor(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, const struct ggml_tensor * tensor) {
    for (int i = 0; i < 1024; i++) {
        if (alloc->allocated_tensors[i].addr.chunk == addr.chunk && alloc->allocated_tensors[i].addr.offset == addr.offset) {
            alloc->allocated_tensors[i].tensor = NULL;
            return;
        }
    }
    GGML_ABORT("tried to free tensor %s not found\n", tensor->name);
}
#endif

static struct buffer_address ggml_dyn_tallocr_alloc(struct ggml_dyn_tallocr * alloc, size_t size, const struct ggml_tensor * tensor) {
    size = aligned_offset(NULL, size, alloc->alignment);

    AT_PRINTF("%s: allocating %s (%zu bytes) - ", __func__, tensor->name, size);

    int best_fit_chunk = -1;
    int best_fit_block = -1;
    size_t max_avail = 0;

    // find the best fitting free block besides the last block, within any chunk
    for (int c = 0; c < alloc->n_chunks; ++c) {
        struct tallocr_chunk * chunk = alloc->chunks[c];
        size_t best_fit_size = SIZE_MAX;
        for (int i = 0; i < chunk->n_free_blocks - 1; i++) {
            struct free_block * block = &chunk->free_blocks[i];
            max_avail = MAX(max_avail, block->size);
            if (block->size >= size && block->size <= best_fit_size) {
                best_fit_chunk = c;
                best_fit_block = i;
                best_fit_size = block->size;
            }
        }
    }

    if (best_fit_block == -1) {
        // no suitable block found, try the last block (this may grow a chunks size)
        int64_t best_reuse = INT64_MIN;
        for (int c = 0; c < alloc->n_chunks; ++c) {
            struct tallocr_chunk * chunk = alloc->chunks[c];
            if (chunk->n_free_blocks > 0) {
                struct free_block * block = &chunk->free_blocks[chunk->n_free_blocks - 1];
                max_avail = MAX(max_avail, block->size);
                int64_t reuse_factor = chunk->max_size - block->offset - size;
                // reuse_factor < 0 : amount of extra memory that needs to be allocated
                // reuse_factor = 0 : allocated free space exactly matches tensor size
                // reuse_factor > 0 : superfluous memory that will remain unused
                bool better_reuse = best_reuse < 0 && reuse_factor > best_reuse;
                bool better_fit = reuse_factor >= 0 && reuse_factor < best_reuse;
                if (block->size >= size && (better_reuse || better_fit)) {
                    best_fit_chunk = c;
                    best_fit_block = chunk->n_free_blocks - 1;
                    best_reuse = reuse_factor;
                }
            }
        }
    }

    if (best_fit_block == -1) {
        // none of the existing chunks have enough space left
        best_fit_chunk = ggml_dyn_tallocr_new_chunk(alloc, size);
        best_fit_block = 0;
    }
    if (best_fit_chunk == -1) {
        // since the last chunk always has virtually endless memory, this should never happen
        GGML_LOG_ERROR("%s: not enough space in the buffer to allocate %zu bytes, largest block available %zu bytes\n",
            __func__, size, max_avail);
        GGML_ABORT("graph allocation: failed to reserve memory");
    }

    struct tallocr_chunk * chunk = alloc->chunks[best_fit_chunk];
    struct free_block    * block = &chunk->free_blocks[best_fit_block];
    struct buffer_address  addr  = {.chunk = best_fit_chunk, .offset = block->offset };
    block->offset += size;
    block->size -= size;
    if (block->size == 0) {
        // remove block if empty
        ggml_dyn_tallocr_remove_block(chunk, best_fit_block);
    }

    AT_PRINTF("block %d, offset %zu, chunk %d\n", best_fit_block, addr.offset, addr.chunk);

#ifdef GGML_ALLOCATOR_DEBUG
    add_allocated_tensor(alloc, addr, tensor);
    size_t cur_max = addr.offset + size;
    if (cur_max > chunk->max_size) {
        // sort allocated_tensors by chunk/offset
        for (int i = 0; i < 1024; i++) {
            for (int j = i + 1; j < 1024; j++) {
                if (ggml_buffer_address_less(alloc->allocated_tensors[j].addr, alloc->allocated_tensors[i].addr)) {
                    const struct ggml_tensor * tmp_tensor = alloc->allocated_tensors[i].tensor;
                    struct buffer_address tmp_addr = alloc->allocated_tensors[i].addr;
                    alloc->allocated_tensors[i].tensor = alloc->allocated_tensors[j].tensor;
                    alloc->allocated_tensors[i].addr = alloc->allocated_tensors[j].addr;
                    alloc->allocated_tensors[j].tensor = tmp_tensor;
                    alloc->allocated_tensors[j].addr = tmp_addr;
                }
            }
        }
        GGML_LOG_DEBUG("max_size[%d] = %.2f MB: tensors: ", addr.chunk, cur_max / 1024.0 / 1024.0);
        for (int i = 0; i < 1024; i++) {
            if (alloc->allocated_tensors[i].tensor) {
                GGML_LOG_DEBUG("%s [%d: %zx-%zx] (%.2f MB) ", alloc->allocated_tensors[i].tensor->name,
                    alloc->allocated_tensors[i].addr.chunk,
                    alloc->allocated_tensors[i].addr.offset,
                    alloc->allocated_tensors[i].addr.offset + ggml_nbytes(alloc->allocated_tensors[i].tensor),
                    ggml_nbytes(alloc->allocated_tensors[i].tensor) / 1024.0 / 1024.0);
            }
        }
        GGML_LOG_DEBUG("\n");
    }
#endif

    chunk->max_size = MAX(chunk->max_size, addr.offset + size);

    return addr;

    GGML_UNUSED(tensor);
}

// this is a very naive implementation, but for our case the number of free blocks should be very small
static void ggml_dyn_tallocr_free_bytes(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, size_t size) {
    size = aligned_offset(NULL, size, alloc->alignment);

    struct tallocr_chunk * chunk = alloc->chunks[addr.chunk];

    // see if we can merge with an existing block
    for (int i = 0; i < chunk->n_free_blocks; i++) {
        struct free_block * block = &chunk->free_blocks[i];
        // check if ptr is at the end of the block
        if (block->offset + block->size == addr.offset) {
            block->size += size;
            // check if we can merge with the next block
            if (i < chunk->n_free_blocks - 1) {
                struct free_block * next = &chunk->free_blocks[i+1];
                if (block->offset + block->size == next->offset) {
                    block->size += next->size;
                    ggml_dyn_tallocr_remove_block(chunk, i+1);
                }
            }
            return;
        }
        // check if ptr is at the beginning of the block
        if (addr.offset + size == block->offset) {
            block->offset = addr.offset;
            block->size += size;
            // check if we can merge with the previous block
            if (i > 0) {
                struct free_block * prev = &chunk->free_blocks[i-1];
                if (prev->offset + prev->size == block->offset) {
                    prev->size += block->size;
                    ggml_dyn_tallocr_remove_block(chunk, i);
                }
            }
            return;
        }
    }
    // otherwise, add a new block
    ggml_dyn_tallocr_insert_block(chunk, addr.offset, size);
}

static void ggml_dyn_tallocr_reset(struct ggml_dyn_tallocr * alloc) {
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS; i++) {
        free(alloc->chunks[i]);
        alloc->chunks[i] = NULL;
    }
    alloc->n_chunks = 0;

#ifdef GGML_ALLOCATOR_DEBUG
    for (int i = 0; i < 1024; i++) {
        alloc->allocated_tensors[i].tensor = NULL;
    }
#endif
}

static struct ggml_dyn_tallocr * ggml_dyn_tallocr_new(size_t alignment, size_t max_buffer_size) {
    struct ggml_dyn_tallocr * alloc = (struct ggml_dyn_tallocr *)malloc(sizeof(struct ggml_dyn_tallocr));

    *alloc = (struct ggml_dyn_tallocr) {
        /*.alignment      = */ alignment,
        /*.max_chunk_size = */ MIN(max_buffer_size, SIZE_MAX/2), // clamp to avoid overflows
        /*.chunks         = */ {NULL},
        /*.n_chunks       = */ 0,
#ifdef GGML_ALLOCATOR_DEBUG
        /*.allocated_tensors = */ {{0}},
#endif
    };

    ggml_dyn_tallocr_reset(alloc);

    return alloc;
}

static void ggml_dyn_tallocr_free(struct ggml_dyn_tallocr * alloc) {
    for (int i = 0; i < alloc->n_chunks; ++i) {
        free(alloc->chunks[i]);
    }
    free(alloc);
}

static size_t ggml_dyn_tallocr_max_size(struct ggml_dyn_tallocr * alloc, int chunk) {
    return chunk < alloc->n_chunks ? alloc->chunks[chunk]->max_size : 0;
}


// virtual buffer with contiguous memory range, split into multiple backend buffers (chunks)

struct vbuffer {
    ggml_backend_buffer_t chunks[GGML_VBUFFER_MAX_CHUNKS];
};

static void ggml_vbuffer_free(struct vbuffer * buf) {
    if (buf == NULL) {
        return;
    }
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS; ++i) {
        ggml_backend_buffer_free(buf->chunks[i]);
    }
    free(buf);
}

static size_t ggml_vbuffer_chunk_size(struct vbuffer * buf, int chunk) {
    return buf->chunks[chunk] ? ggml_backend_buffer_get_size(buf->chunks[chunk]) : 0;
}

static size_t ggml_vbuffer_size(struct vbuffer * buf) {
    size_t size = 0;
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        size += ggml_backend_buffer_get_size(buf->chunks[i]);
    }
    return size;
}

static struct vbuffer * ggml_vbuffer_alloc_monotonic(
        ggml_backend_buffer_type_t buft,
        const struct ggml_dyn_tallocr * talloc,
        const struct vbuffer * prev_buf,
        enum ggml_backend_buffer_usage usage) {
    struct vbuffer * buf = (struct vbuffer *)calloc(1, sizeof(struct vbuffer));
    if (buf == NULL) {
        return NULL;
    }

    int prev_n_chunks = 0;
    size_t prev_sizes[GGML_VBUFFER_MAX_CHUNKS] = { 0 };
    if (prev_buf != NULL) {
        for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS && prev_buf->chunks[c] != NULL; ++c) {
            prev_sizes[c] = ggml_backend_buffer_get_size(prev_buf->chunks[c]);
            prev_n_chunks = c + 1;
        }
    }

    const int n_chunks = MAX(talloc->n_chunks, prev_n_chunks);
    for (int n = 0; n < n_chunks; n++) {
        const size_t talloc_size = n < talloc->n_chunks ? talloc->chunks[n]->max_size : 0;
        const size_t chunk_size  = MAX(talloc_size, prev_sizes[n]);
        buf->chunks[n] = ggml_backend_buft_alloc_buffer(buft, chunk_size);
        if (buf->chunks[n] == NULL) {
            ggml_vbuffer_free(buf);
            return NULL;
        }
        ggml_backend_buffer_set_usage(buf->chunks[n], usage);
    }
    return buf;
}

static struct vbuffer * ggml_vbuffer_alloc(ggml_backend_buffer_type_t buft, const struct ggml_dyn_tallocr * talloc, enum ggml_backend_buffer_usage usage) {
    return ggml_vbuffer_alloc_monotonic(buft, talloc, NULL, usage);
}

static void ggml_vbuffer_tensor_alloc(struct vbuffer * buf, struct ggml_tensor * tensor, struct buffer_address buf_addr) {
    void * base = ggml_backend_buffer_get_base(buf->chunks[buf_addr.chunk]);
    void * addr = (char *)base + buf_addr.offset;
    ggml_backend_tensor_alloc(buf->chunks[buf_addr.chunk], tensor, addr);
}

static void ggml_vbuffer_reset(struct vbuffer * buf) {
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        ggml_backend_buffer_reset(buf->chunks[i]);
    }
}


/////////////////////////////////////

// graph allocator

struct hash_node {
    int n_children;
    int n_views;
    int buffer_id;
    struct buffer_address addr;
    bool allocated;
    uint8_t inplace_src_idx1; // 0 = none, 1 + i = reused node->src[i] (or its view_src) in-place
};

struct tensor_alloc {
    int buffer_id;
    struct buffer_address addr;
    size_t size_max; // 0 = pre-allocated, unused, or view
};

struct leaf_alloc {
    struct tensor_alloc leaf;
};

struct node_alloc {
    struct tensor_alloc dst;
    struct tensor_alloc src[GGML_MAX_SRC];
};

struct plan_tensor_sig {
    int32_t  canon_id;          // -1 if NULL, else sequential canonical tensor ID in graph traversal
    int32_t  view_src_id;       // -1 if not a view, else canonical tensor ID of t->view_src
    int32_t  op;                // (int32_t) t->op
    uint32_t flags;             // (uint32_t) t->flags (INPUT, OUTPUT, PARAM, LOSS, ...)
    uint32_t view_src_flags;    // (uint32_t) t->view_src->flags when t->view_src != NULL
    uint8_t  ext_mask;          // bit 0: t->data != NULL, bit 1: t->buffer != NULL
    uint8_t  view_src_ext_mask; // bit 0: view_src->data != NULL, bit 1: view_src->buffer != NULL
    uint8_t  can_inplace;       // ggml_op_can_inplace(t->op) ? 1 : 0
    uint8_t  view_offs_zero;    // (t->view_src != NULL && t->view_offs == 0) ? 1 : 0
    size_t   view_src_size_max; // gallocr size_max of t->view_src if gallocr-owned (0 if external or non-view)
};

struct plan_node_sig {
    struct plan_tensor_sig dst;
    struct plan_tensor_sig src[GGML_MAX_SRC];
    int8_t                 inplace_src_idx; // -1 if dst did not reuse any src[j] (or src[j]->view_src) in-place, else j
    uint8_t                inplace_trimmed; // 1 if inplace_src_idx >= 0 via view parent and dst.size_max < view_src_size_max
};

#define GGML_GALLOCR_MAX_PLANS 4

struct ggml_gallocr_plan {
    struct node_alloc    * node_allocs;
    struct plan_node_sig * node_sigs;
    int                  * node_buf_ids;
    int                    n_nodes;
    int                    cap_nodes;

    struct leaf_alloc      * leaf_allocs;
    struct plan_tensor_sig * leaf_sigs;
    int                    * leaf_buf_ids;
    int                      n_leafs;
    int                      cap_leafs;

    uint64_t            lru;
    bool                valid;
};

struct ggml_gallocr {
    ggml_backend_buffer_type_t * bufts; // [n_buffers]
    struct vbuffer ** buffers; // [n_buffers]
    struct ggml_dyn_tallocr ** buf_tallocs; // [n_buffers]
    int n_buffers;

    struct ggml_hash_set hash_set;
    struct hash_node * hash_values; // [hash_set.size]

    struct ggml_hash_set topo_hash_set;
    int32_t * topo_ids; // [topo_hash_set.size]

    struct node_alloc * node_allocs; // [n_nodes]
    int n_nodes;

    struct leaf_alloc * leaf_allocs; // [n_leafs]
    int n_leafs;

    bool                     plan_cache_enabled;
    int                      active_plan;
    uint64_t                 plan_lru_clock;
    struct ggml_gallocr_plan plans[GGML_GALLOCR_MAX_PLANS];
};

ggml_gallocr_t ggml_gallocr_new_n(ggml_backend_buffer_type_t * bufts, int n_bufs) {
    ggml_gallocr_t galloc = (ggml_gallocr_t)calloc(1, sizeof(struct ggml_gallocr));
    GGML_ASSERT(galloc != NULL);

    const char * env_plan_cache = getenv("GGML_GALLOCR_PLAN_CACHE");
    galloc->plan_cache_enabled = (env_plan_cache != NULL && env_plan_cache[0] != '\0' && atoi(env_plan_cache) != 0);
    galloc->active_plan        = -1;

    galloc->bufts = calloc(n_bufs, sizeof(ggml_backend_buffer_type_t));
    GGML_ASSERT(galloc->bufts != NULL);

    galloc->buffers = calloc(n_bufs, sizeof(struct vbuffer *));
    GGML_ASSERT(galloc->buffers != NULL);

    galloc->buf_tallocs = calloc(n_bufs, sizeof(struct ggml_dyn_tallocr *));
    GGML_ASSERT(galloc->buf_tallocs != NULL);

    for (int i = 0; i < n_bufs; i++) {
        galloc->bufts[i] = bufts[i];
        galloc->buffers[i] = NULL;

        // check if the same buffer type is used multiple times and reuse the same allocator
        for (int j = 0; j < i; j++) {
            if (bufts[i] == bufts[j]) {
                galloc->buf_tallocs[i] = galloc->buf_tallocs[j];
                break;
            }
        }

        if (galloc->buf_tallocs[i] == NULL) {
            size_t alignment = ggml_backend_buft_get_alignment(bufts[i]);
            size_t max_size = ggml_backend_buft_get_max_size(bufts[i]);
            galloc->buf_tallocs[i] = ggml_dyn_tallocr_new(alignment, max_size);
        }
    }
    galloc->n_buffers = n_bufs;

    return galloc;
}

ggml_gallocr_t ggml_gallocr_new(ggml_backend_buffer_type_t buft) {
    return ggml_gallocr_new_n(&buft, 1);
}

void ggml_gallocr_free(ggml_gallocr_t galloc) {
    if (galloc == NULL) {
        return;
    }

    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers != NULL) {
            // skip if already freed
            bool freed = false;
            for (int j = 0; j < i; j++) {
                if (galloc->buffers[j] == galloc->buffers[i]) {
                    freed = true;
                    break;
                }
            }
            if (!freed) {
                ggml_vbuffer_free(galloc->buffers[i]);
            }
        }
        if (galloc->buf_tallocs != NULL) {
            // skip if already freed
            bool freed = false;
            for (int j = 0; j < i; j++) {
                if (galloc->buf_tallocs[j] == galloc->buf_tallocs[i]) {
                    freed = true;
                    break;
                }
            }
            if (!freed) {
                ggml_dyn_tallocr_free(galloc->buf_tallocs[i]);
            }
        }
    }

    ggml_hash_set_free(&galloc->hash_set);
    free(galloc->hash_values);
    ggml_hash_set_free(&galloc->topo_hash_set);
    free(galloc->topo_ids);
    free(galloc->bufts);
    free(galloc->buffers);
    free(galloc->buf_tallocs);
    if (galloc->plan_cache_enabled) {
        for (int p = 0; p < GGML_GALLOCR_MAX_PLANS; ++p) {
            free(galloc->plans[p].node_allocs);
            free(galloc->plans[p].node_sigs);
            free(galloc->plans[p].node_buf_ids);
            free(galloc->plans[p].leaf_allocs);
            free(galloc->plans[p].leaf_sigs);
            free(galloc->plans[p].leaf_buf_ids);
        }
    } else {
        free(galloc->node_allocs);
        free(galloc->leaf_allocs);
    }
    free(galloc);
}

typedef struct ggml_gallocr * ggml_gallocr_t;

static struct hash_node * ggml_gallocr_hash_get(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    size_t i = ggml_hash_find_or_insert(&galloc->hash_set, t);
    return &galloc->hash_values[i];
}

static bool ggml_gallocr_is_own(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    return ggml_gallocr_hash_get(galloc, t)->allocated;
}

static bool ggml_gallocr_is_allocated(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    return t->data != NULL // tensor data already set externally
        || t->buffer // tensor on external buffer (but not yet allocated)
        || ggml_gallocr_is_own(galloc, t); // tensor will be allocated by galloc
}

// free the extra space at the end if the new tensor is smaller
static void ggml_gallocr_free_extra_space(ggml_gallocr_t galloc, struct ggml_tensor * node, struct ggml_tensor * parent) {
    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
    struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);

    size_t parent_size = ggml_backend_buft_get_alloc_size(galloc->bufts[p_hn->buffer_id], parent);
    size_t node_size = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], node);

    GGML_ASSERT(parent_size >= node_size);

    // note: we want after the freeing the chunks to continue to be aligned
    struct ggml_dyn_tallocr * p_alloc = galloc->buf_tallocs[p_hn->buffer_id];
    parent_size = aligned_offset(NULL, parent_size, p_alloc->alignment);
    node_size = aligned_offset(NULL, node_size, p_alloc->alignment);

    if (parent_size > node_size) {
        struct buffer_address p_addr = p_hn->addr;
        p_addr.offset += node_size;
        size_t extra_size = parent_size - node_size;
        AT_PRINTF("freeing extra %zu bytes from parent %s for %s\n", extra_size, parent->name, node->name);
        ggml_dyn_tallocr_free_bytes(p_alloc, p_addr, extra_size);
    }
}

static void ggml_gallocr_allocate_node(ggml_gallocr_t galloc, struct ggml_tensor * node, int buffer_id) {
    GGML_ASSERT(buffer_id >= 0);
    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);

    if (!ggml_gallocr_is_allocated(galloc, node) && !ggml_impl_is_view(node)) {
        hn->allocated = true;
        assert(hn->addr.offset == 0);

        // try to reuse a parent's buffer (inplace)
        if (ggml_op_can_inplace(node->op)) {
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                struct ggml_tensor * parent = node->src[i];
                if (parent == NULL) {
                    continue;
                }

                // if the node's data is external, then we cannot re-use it
                if (!ggml_gallocr_is_own(galloc, parent->view_src ? parent->view_src : parent)) {
                    AT_PRINTF("not reusing parent %s for %s as %p is external\n", parent->name, node->name, parent->data);
                    continue;
                }

                // outputs cannot be reused
                if (parent->flags & GGML_TENSOR_FLAG_OUTPUT || (parent->view_src != NULL && parent->view_src->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    AT_PRINTF("not reusing parent %s for %s as it is an output\n", parent->name, node->name);
                    continue;
                }

                if (!ggml_are_same_layout(node, parent)) {
                    AT_PRINTF("not reusing parent %s for %s as layouts are different\n", parent->name, node->name);
                    continue;
                }

                struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);
                if (p_hn->n_children == 1 && p_hn->n_views == 0) {
                    if (ggml_impl_is_view(parent)) {
                        struct ggml_tensor * view_src = parent->view_src;
                        struct hash_node * view_src_hn = ggml_gallocr_hash_get(galloc, view_src);
                        if (view_src_hn->n_views == 1 && view_src_hn->n_children == 0 && parent->view_offs == 0) {
                            AT_PRINTF("reusing view parent %s (%s) for %s\n", parent->name, view_src->name, node->name);
                            hn->buffer_id = view_src_hn->buffer_id;
                            hn->addr = view_src_hn->addr;
                            hn->inplace_src_idx1 = (uint8_t) (i + 1);
                            view_src_hn->allocated = false; // avoid freeing the parent
                            ggml_gallocr_free_extra_space(galloc, node, view_src);
                            return;
                        }
                    } else {
                        AT_PRINTF("reusing parent %s for %s\n", parent->name, node->name);
                        hn->buffer_id = p_hn->buffer_id;
                        hn->addr = p_hn->addr;
                        hn->inplace_src_idx1 = (uint8_t) (i + 1);
                        p_hn->allocated = false; // avoid freeing the parent
                        ggml_gallocr_free_extra_space(galloc, node, parent);
                        return;
                    }
                }
            }
        }
        // allocate tensor from the buffer
        struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[buffer_id];
        ggml_backend_buffer_type_t buft = galloc->bufts[buffer_id];
        size_t size = ggml_backend_buft_get_alloc_size(buft, node);
        hn->buffer_id = buffer_id;
        hn->addr = ggml_dyn_tallocr_alloc(alloc, size, node);
    }
}

static void ggml_gallocr_free_node(ggml_gallocr_t galloc, struct ggml_tensor * node) {
    // graph outputs are never freed
    if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
        AT_PRINTF("not freeing output %s\n", node->name);
        return;
    }

    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
    int buffer_id = hn->buffer_id;
    struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[buffer_id];
    ggml_backend_buffer_type_t buft = galloc->bufts[buffer_id];
    size_t size = ggml_backend_buft_get_alloc_size(buft, node);

    AT_PRINTF("%s: freeing %s at {chunk=%d, offset=%zu} (%zu bytes) - n_free_blocks = %d\n",
        __func__, node->name, hn->addr.chunk, hn->addr.offset, size, alloc->chunks[hn->addr.chunk]->n_free_blocks);
#ifdef GGML_ALLOCATOR_DEBUG
    remove_allocated_tensor(alloc, hn->addr, node);
#endif

    ggml_dyn_tallocr_free_bytes(alloc, hn->addr, size);
    hn->allocated = false;
}

static int get_node_buffer_id(const int * node_buffer_ids, int i) {
    return node_buffer_ids ? node_buffer_ids[i] : 0;
}

static void ggml_gallocr_alloc_graph_impl(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    // clear hash tables
    ggml_hash_set_reset(&galloc->hash_set);
    memset(galloc->hash_values, 0, sizeof(struct hash_node) * galloc->hash_set.size);

    // allocate leafs
    // these may be tensors that the application is not using in the graph, but may still want to allocate for other purposes
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        ggml_gallocr_allocate_node(galloc, leaf, get_node_buffer_id(leaf_buffer_ids, i));
    }

    // count number of children and views
    // allocate other graph inputs and leafs first to avoid overwriting them
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];

        // TODO: better way to add external dependencies
        // GGML_OP_NONE does not appear normally in the graph nodes, but is used by ggml-backend to add dependencies to
        // control when some tensors are allocated and freed. in this case, the dependencies are in `src`, but the node
        // itself is never used and should not be considered a dependency
        if (ggml_impl_is_view(node) && node->op != GGML_OP_NONE) {
            struct ggml_tensor * view_src = node->view_src;
            ggml_gallocr_hash_get(galloc, view_src)->n_views += 1;
        }

        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            ggml_gallocr_allocate_node(galloc, graph->nodes[i], get_node_buffer_id(node_buffer_ids, i));
        }

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }

            ggml_gallocr_hash_get(galloc, src)->n_children += 1;

            // allocate explicit inputs
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                ggml_gallocr_allocate_node(galloc, src, get_node_buffer_id(node_buffer_ids, i));
            }
        }
    }

    // allocate tensors
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int buffer_id = get_node_buffer_id(node_buffer_ids, i);

        // allocate parents (only leafs need to be allocated at this point)
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            ggml_gallocr_allocate_node(galloc, parent, buffer_id);
        }

        // allocate node
        ggml_gallocr_allocate_node(galloc, node, buffer_id);

        AT_PRINTF("exec: %s (%s) <= ", ggml_op_desc(node), node->name);
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            AT_PRINTF("%s", parent->name);
            if (j < GGML_MAX_SRC - 1 && node->src[j + 1] != NULL) {
                AT_PRINTF(", ");
            }
        }
        AT_PRINTF("\n");

        // update parents
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);
            p_hn->n_children -= 1;

            AT_PRINTF("parent %s: %d children, %d views, allocated: %d\n",
                parent->name, p_hn->n_children, p_hn->n_views, p_hn->allocated);

            if (p_hn->n_children == 0 && p_hn->n_views == 0) {
                if (ggml_impl_is_view(parent)) {
                    struct ggml_tensor * view_src = parent->view_src;
                    struct hash_node * view_src_hn = ggml_gallocr_hash_get(galloc, view_src);
                    view_src_hn->n_views -= 1;
                    AT_PRINTF("view_src %s: %d children, %d views\n",
                        view_src->name, view_src_hn->n_children, view_src_hn->n_views);
                    if (view_src_hn->n_views == 0 && view_src_hn->n_children == 0 && view_src_hn->allocated) {
                        ggml_gallocr_free_node(galloc, view_src);
                    }
                }
                else if (p_hn->allocated) {
                    ggml_gallocr_free_node(galloc, parent);
                }
            }
            AT_PRINTF("\n");
        }
    }
}

static void ggml_gallocr_topo_reset(ggml_gallocr_t galloc, const struct ggml_cgraph * graph) {
    size_t min_topo = 2 * ((size_t) graph->n_leafs + (size_t) graph->n_nodes * (1 + GGML_MAX_SRC)) + 64;
    min_topo += min_topo / 2;
    if (galloc->topo_hash_set.size < min_topo) {
        ggml_hash_set_free(&galloc->topo_hash_set);
        galloc->topo_hash_set = ggml_hash_set_new(min_topo);
        GGML_ASSERT(galloc->topo_hash_set.keys != NULL);
        free(galloc->topo_ids);
        galloc->topo_ids = (int32_t *) malloc(sizeof(int32_t) * galloc->topo_hash_set.size);
        GGML_ASSERT(galloc->topo_ids != NULL);
    }
    ggml_hash_set_reset(&galloc->topo_hash_set);
}

static int32_t ggml_gallocr_topo_id(ggml_gallocr_t galloc, struct ggml_tensor * t, int32_t * next_id) {
    if (t == NULL) {
        return -1;
    }
    if (t->view_src != NULL) {
        (void) ggml_gallocr_topo_id(galloc, t->view_src, next_id);
    }
    const size_t pos = ggml_hash_find(&galloc->topo_hash_set, t);
    GGML_ASSERT(pos != GGML_HASHSET_FULL);
    if (ggml_bitset_get(galloc->topo_hash_set.used, pos)) {
        return galloc->topo_ids[pos];
    }
    ggml_bitset_set(galloc->topo_hash_set.used, pos);
    galloc->topo_hash_set.keys[pos] = t;
    const int32_t id = (*next_id)++;
    galloc->topo_ids[pos] = id;
    return id;
}

static uint8_t ggml_gallocr_tensor_ext_mask(const struct ggml_tensor * t) {
    return (uint8_t) ((t->data != NULL ? 1u : 0u) | (t->buffer != NULL ? 2u : 0u));
}

static size_t ggml_gallocr_view_span_bytes(const struct ggml_tensor * t) {
    if (ggml_nelements(t) == 0) {
        return 0;
    }
    const int64_t blck = ggml_blck_size(t->type);
    const int64_t n0   = blck > 0 ? (t->ne[0] / blck) : t->ne[0];
    size_t max_off = n0 > 1 ? (size_t) (n0 - 1) * t->nb[0] : 0;
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] > 1) {
            max_off += (size_t) (t->ne[d] - 1) * t->nb[d];
        }
    }
    return max_off + ggml_type_size(t->type);
}

static struct plan_tensor_sig ggml_gallocr_build_tensor_sig(
        ggml_gallocr_t galloc,
        struct ggml_tensor * t,
        int32_t * next_id,
        bool include_hash_alloc) {
    struct plan_tensor_sig sig;
    memset(&sig, 0, sizeof(sig));
    if (t == NULL) {
        sig.canon_id    = -1;
        sig.view_src_id = -1;
        return sig;
    }
    sig.view_src_id = t->view_src != NULL ? ggml_gallocr_topo_id(galloc, t->view_src, next_id) : -1;
    sig.canon_id    = ggml_gallocr_topo_id(galloc, t, next_id);
    sig.op          = (int32_t) t->op;
    sig.flags       = (uint32_t) t->flags;
    sig.ext_mask    = ggml_gallocr_tensor_ext_mask(t);
    sig.can_inplace = ggml_op_can_inplace(t->op) ? 1 : 0;
    if (t->view_src != NULL) {
        sig.view_offs_zero    = (t->view_offs == 0) ? 1 : 0;
        sig.view_src_flags    = (uint32_t) t->view_src->flags;
        sig.view_src_ext_mask = ggml_gallocr_tensor_ext_mask(t->view_src);
        if (include_hash_alloc && sig.view_src_ext_mask == 0 && t->view_src->view_src == NULL) {
            struct hash_node * vhn = ggml_gallocr_hash_get(galloc, t->view_src);
            if (vhn->buffer_id >= 0 && vhn->buffer_id < galloc->n_buffers) {
                sig.view_src_size_max = ggml_backend_buft_get_alloc_size(galloc->bufts[vhn->buffer_id], t->view_src);
            }
        }
    }
    return sig;
}

static bool ggml_gallocr_tensor_sig_struct_eq(const struct plan_tensor_sig * a, const struct plan_tensor_sig * b) {
    return a->canon_id          == b->canon_id &&
           a->view_src_id       == b->view_src_id &&
           a->op                == b->op &&
           a->flags             == b->flags &&
           a->view_src_flags    == b->view_src_flags &&
           a->ext_mask          == b->ext_mask &&
           a->view_src_ext_mask == b->view_src_ext_mask &&
           a->can_inplace       == b->can_inplace;
}

static bool ggml_gallocr_plan_struct_matches_graph(
        ggml_gallocr_t galloc,
        const struct ggml_gallocr_plan * plan,
        const struct ggml_cgraph * graph,
        const int * node_buffer_ids,
        const int * leaf_buffer_ids) {
    if (!plan->valid || plan->n_nodes != graph->n_nodes || plan->n_leafs != graph->n_leafs) {
        return false;
    }
    for (int i = 0; i < graph->n_nodes; ++i) {
        if (get_node_buffer_id(node_buffer_ids, i) != plan->node_buf_ids[i]) {
            return false;
        }
    }
    for (int i = 0; i < graph->n_leafs; ++i) {
        if (get_node_buffer_id(leaf_buffer_ids, i) != plan->leaf_buf_ids[i]) {
            return false;
        }
    }
    ggml_gallocr_topo_reset(galloc, graph);
    int32_t next_id = 0;
    for (int i = 0; i < graph->n_leafs; ++i) {
        const struct plan_tensor_sig cur = ggml_gallocr_build_tensor_sig(galloc, graph->leafs[i], &next_id, false);
        if (!ggml_gallocr_tensor_sig_struct_eq(&cur, &plan->leaf_sigs[i])) {
            return false;
        }
    }
    for (int i = 0; i < graph->n_nodes; ++i) {
        struct ggml_tensor * node = graph->nodes[i];
        const struct plan_node_sig * nsig = &plan->node_sigs[i];
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const struct plan_tensor_sig cur_s = ggml_gallocr_build_tensor_sig(galloc, node->src[j], &next_id, false);
            if (!ggml_gallocr_tensor_sig_struct_eq(&cur_s, &nsig->src[j])) {
                return false;
            }
        }
        const struct plan_tensor_sig cur_d = ggml_gallocr_build_tensor_sig(galloc, node, &next_id, false);
        if (!ggml_gallocr_tensor_sig_struct_eq(&cur_d, &nsig->dst)) {
            return false;
        }
        if (nsig->inplace_src_idx >= 0) {
            struct ggml_tensor * parent = node->src[nsig->inplace_src_idx];
            if (parent == NULL || !ggml_are_same_layout(node, parent) ||
                (parent->view_src != NULL && parent->view_offs != 0)) {
                return false;
            }
        }
    }
    return true;
}

static void ggml_gallocr_plan_ensure_capacity(struct ggml_gallocr_plan * plan_slot, int n_nodes, int n_leafs) {
    if (plan_slot->cap_nodes < n_nodes) {
        free(plan_slot->node_allocs);
        free(plan_slot->node_sigs);
        free(plan_slot->node_buf_ids);
        plan_slot->node_allocs  = calloc(n_nodes, sizeof(struct node_alloc));
        plan_slot->node_sigs    = calloc(n_nodes, sizeof(struct plan_node_sig));
        plan_slot->node_buf_ids = calloc(n_nodes, sizeof(int));
        GGML_ASSERT(plan_slot->node_allocs != NULL && plan_slot->node_sigs != NULL && plan_slot->node_buf_ids != NULL);
        plan_slot->cap_nodes = n_nodes;
    }
    if (plan_slot->cap_leafs < n_leafs) {
        free(plan_slot->leaf_allocs);
        free(plan_slot->leaf_sigs);
        free(plan_slot->leaf_buf_ids);
        plan_slot->leaf_allocs  = calloc(n_leafs, sizeof(struct leaf_alloc));
        plan_slot->leaf_sigs    = calloc(n_leafs, sizeof(struct plan_tensor_sig));
        plan_slot->leaf_buf_ids = calloc(n_leafs, sizeof(int));
        GGML_ASSERT(plan_slot->leaf_allocs != NULL && plan_slot->leaf_sigs != NULL && plan_slot->leaf_buf_ids != NULL);
        plan_slot->cap_leafs = n_leafs;
    }
}

static bool ggml_gallocr_reserve_n_impl(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, bool no_alloc) {
    size_t min_hash_size = graph->n_nodes + graph->n_leafs;
    // add 25% margin to avoid hash collisions
    min_hash_size += min_hash_size / 4;

    // initialize hash table
    if (galloc->hash_set.size < min_hash_size) {
        ggml_hash_set_free(&galloc->hash_set);
        galloc->hash_set = ggml_hash_set_new(min_hash_size);
        GGML_ASSERT(galloc->hash_set.keys != NULL);

        free(galloc->hash_values);
        galloc->hash_values = malloc(sizeof(struct hash_node) * galloc->hash_set.size);
        GGML_ASSERT(galloc->hash_values != NULL);
    }

    // reset allocators
    for (int i = 0; i < galloc->n_buffers; i++) {
        ggml_dyn_tallocr_reset(galloc->buf_tallocs[i]);
    }

    // allocate in hash table
    ggml_gallocr_alloc_graph_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids);

    // set the node_allocs from the hash table
    struct ggml_gallocr_plan * plan_slot = NULL;
    int plan_idx = -1;
    if (galloc->plan_cache_enabled && !no_alloc) {
        for (int p = 0; p < GGML_GALLOCR_MAX_PLANS; ++p) {
            if (ggml_gallocr_plan_struct_matches_graph(galloc, &galloc->plans[p], graph, node_buffer_ids, leaf_buffer_ids)) {
                plan_idx = p;
                break;
            }
        }
        if (plan_idx < 0) {
            for (int p = 0; p < GGML_GALLOCR_MAX_PLANS; ++p) {
                if (!galloc->plans[p].valid) {
                    plan_idx = p;
                    break;
                }
            }
        }
        if (plan_idx < 0) {
            plan_idx = 0;
            for (int p = 1; p < GGML_GALLOCR_MAX_PLANS; ++p) {
                if (galloc->plans[p].lru < galloc->plans[plan_idx].lru) {
                    plan_idx = p;
                }
            }
        }
        plan_slot = &galloc->plans[plan_idx];
        ggml_gallocr_plan_ensure_capacity(plan_slot, graph->n_nodes, graph->n_leafs);
        for (int i = 0; i < graph->n_nodes; ++i) {
            plan_slot->node_buf_ids[i] = get_node_buffer_id(node_buffer_ids, i);
        }
        for (int i = 0; i < graph->n_leafs; ++i) {
            plan_slot->leaf_buf_ids[i] = get_node_buffer_id(leaf_buffer_ids, i);
        }
        plan_slot->n_nodes = graph->n_nodes;
        plan_slot->n_leafs = graph->n_leafs;
        plan_slot->lru     = ++galloc->plan_lru_clock;
        plan_slot->valid   = true;

        galloc->active_plan = plan_idx;
        galloc->node_allocs = plan_slot->node_allocs;
        galloc->n_nodes     = plan_slot->n_nodes;
        galloc->leaf_allocs = plan_slot->leaf_allocs;
        galloc->n_leafs     = plan_slot->n_leafs;
    } else if (galloc->plan_cache_enabled && no_alloc) {
        // no_alloc frees vbuffers; invalidate cached plans and write into slot 0 scratch
        for (int p = 0; p < GGML_GALLOCR_MAX_PLANS; ++p) {
            galloc->plans[p].valid = false;
        }
        galloc->active_plan = -1;
        plan_slot = &galloc->plans[0];
        ggml_gallocr_plan_ensure_capacity(plan_slot, graph->n_nodes, graph->n_leafs);
        galloc->node_allocs = plan_slot->node_allocs;
        galloc->n_nodes     = graph->n_nodes;
        galloc->leaf_allocs = plan_slot->leaf_allocs;
        galloc->n_leafs     = graph->n_leafs;
    } else {
        if (galloc->n_nodes < graph->n_nodes) {
            free(galloc->node_allocs);
            galloc->node_allocs = calloc(graph->n_nodes, sizeof(struct node_alloc));
            GGML_ASSERT(galloc->node_allocs != NULL);
        }
        galloc->n_nodes = graph->n_nodes;
    }
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];
        if (node->view_src || node->data) {
            node_alloc->dst.buffer_id = -1;
            node_alloc->dst.addr = GGML_BUFFER_ADDRESS_INVALID;
            node_alloc->dst.size_max = 0;
        } else {
            struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
            node_alloc->dst.buffer_id = hn->buffer_id;
            node_alloc->dst.addr = hn->addr;
            node_alloc->dst.size_max  = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], node);
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (!src || src->view_src || src->data) {
                node_alloc->src[j].buffer_id = -1;
                node_alloc->src[j].addr = GGML_BUFFER_ADDRESS_INVALID;
                node_alloc->src[j].size_max = 0;
            } else {
                struct hash_node * hn = ggml_gallocr_hash_get(galloc, src);
                node_alloc->src[j].buffer_id = hn->buffer_id;
                node_alloc->src[j].addr = hn->addr;
                node_alloc->src[j].size_max = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], src);
            }
        }
    }
    if (!galloc->plan_cache_enabled) {
        if (galloc->n_leafs < graph->n_leafs) {
            free(galloc->leaf_allocs);
            galloc->leaf_allocs = calloc(graph->n_leafs, sizeof(galloc->leaf_allocs[0]));
            GGML_ASSERT(galloc->leaf_allocs != NULL);
        }
        galloc->n_leafs = graph->n_leafs;
    }
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        struct hash_node * hn = ggml_gallocr_hash_get(galloc, leaf);
        if (leaf->view_src || leaf->data) {
            galloc->leaf_allocs[i].leaf.buffer_id = -1;
            galloc->leaf_allocs[i].leaf.addr = GGML_BUFFER_ADDRESS_INVALID;
            galloc->leaf_allocs[i].leaf.size_max = 0;
        } else {
            galloc->leaf_allocs[i].leaf.buffer_id = hn->buffer_id;
            galloc->leaf_allocs[i].leaf.addr = hn->addr;
            galloc->leaf_allocs[i].leaf.size_max = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], leaf);
        }
    }

    if (galloc->plan_cache_enabled && !no_alloc && plan_slot != NULL) {
        ggml_gallocr_topo_reset(galloc, graph);
        int32_t next_id = 0;
        for (int i = 0; i < graph->n_leafs; ++i) {
            plan_slot->leaf_sigs[i] = ggml_gallocr_build_tensor_sig(galloc, graph->leafs[i], &next_id, true);
        }
        for (int i = 0; i < graph->n_nodes; ++i) {
            struct ggml_tensor * node = graph->nodes[i];
            struct plan_node_sig * nsig = &plan_slot->node_sigs[i];
            struct node_alloc * nalloc  = &plan_slot->node_allocs[i];
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                nsig->src[j] = ggml_gallocr_build_tensor_sig(galloc, node->src[j], &next_id, true);
            }
            nsig->dst             = ggml_gallocr_build_tensor_sig(galloc, node, &next_id, true);
            nsig->inplace_src_idx = -1;
            nsig->inplace_trimmed = 0;

            if (node->view_src == NULL && ggml_gallocr_tensor_ext_mask(node) == 0 && nalloc->dst.buffer_id >= 0) {
                struct hash_node * nhn = ggml_gallocr_hash_get(galloc, node);
                if (nhn->inplace_src_idx1 > 0) {
                    const int j = (int) nhn->inplace_src_idx1 - 1;
                    nsig->inplace_src_idx = (int8_t) j;
                    struct ggml_tensor * parent = node->src[j];
                    if (parent != NULL && parent->view_src != NULL && nalloc->dst.size_max < nsig->src[j].view_src_size_max) {
                        nsig->inplace_trimmed = 1;
                    }
                }
            }
        }
    }

    // reallocate buffers if needed
    for (int i = 0; i < galloc->n_buffers; i++) {
        // if the buffer type is used multiple times, we reuse the same buffer
        for (int j = 0; j < i; j++) {
            if (galloc->buf_tallocs[j] == galloc->buf_tallocs[i]) {
                galloc->buffers[i] = galloc->buffers[j];
                break;
            }
        }

        // even if there are no tensors allocated in this buffer, we still need to allocate it to initialize views
        bool realloc = galloc->buffers[i] == NULL;
        size_t new_size = 0;
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            size_t cur_chunk_size = galloc->buffers[i] ? ggml_vbuffer_chunk_size(galloc->buffers[i], c) : 0;
            size_t new_chunk_size = ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c);
            new_size += new_chunk_size;
            if (new_chunk_size > cur_chunk_size) {
                realloc = true;
            }
        }
        if (realloc) {
#ifndef NDEBUG
            {
                size_t cur_size = galloc->buffers[i] ? ggml_vbuffer_size(galloc->buffers[i]) : 0;
                if (cur_size > 0) {
                    GGML_LOG_DEBUG("%s: reallocating %s buffer from size %.02f MiB to %.02f MiB\n",
                        __func__, ggml_backend_buft_name(galloc->bufts[i]), cur_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
                }
            }
#endif
            struct vbuffer * prev_buf = galloc->buffers[i];
            if (no_alloc) {
                ggml_vbuffer_free(prev_buf);
                galloc->buffers[i] = NULL;
            } else {
                struct vbuffer * next_buf = galloc->plan_cache_enabled
                    ? ggml_vbuffer_alloc_monotonic(galloc->bufts[i], galloc->buf_tallocs[i], prev_buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE)
                    : ggml_vbuffer_alloc(galloc->bufts[i], galloc->buf_tallocs[i], GGML_BACKEND_BUFFER_USAGE_COMPUTE);
                ggml_vbuffer_free(prev_buf);
                galloc->buffers[i] = next_buf;
                if (galloc->buffers[i] == NULL) {
                    if (galloc->plan_cache_enabled) {
                        for (int p = 0; p < GGML_GALLOCR_MAX_PLANS; ++p) {
                            galloc->plans[p].valid = false;
                        }
                        galloc->active_plan = -1;
                    }
                    GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(galloc->bufts[i]), new_size);
                    return false;
                }
            }
        }
    }

    return true;
}

void ggml_gallocr_reserve_n_size(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, size_t * sizes) {
    GGML_ASSERT(ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ true));
    for (int i = 0; i < galloc->n_buffers; i++) {
        sizes[i] = 0;
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            sizes[i] += galloc->buf_tallocs[i]->chunks[c]->max_size;
        }
    }
}

bool ggml_gallocr_reserve_n(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    return ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ false);
}

bool ggml_gallocr_reserve(ggml_gallocr_t galloc, struct ggml_cgraph *graph) {
    return ggml_gallocr_reserve_n(galloc, graph, NULL, NULL);
}

static void ggml_gallocr_init_tensor(ggml_gallocr_t galloc, struct ggml_tensor * tensor, struct tensor_alloc * tensor_alloc) {
    int buffer_id = tensor_alloc->buffer_id;
    assert(tensor->data || tensor->view_src || ggml_backend_buft_get_alloc_size(galloc->bufts[buffer_id], tensor) <= tensor_alloc->size_max);

    if (tensor->view_src != NULL) {
        if (tensor->buffer == NULL) {
            assert(tensor_alloc->addr.offset == SIZE_MAX);
            if (tensor->view_src->buffer == NULL) {
                // this tensor was allocated without ggml-backend
                return;
            }
            ggml_backend_view_init(tensor);
        }
    } else {
        if (tensor->data == NULL) {
            assert(tensor_alloc->addr.offset != SIZE_MAX);
            assert(ggml_backend_buft_get_alloc_size(galloc->bufts[buffer_id], tensor) <= tensor_alloc->size_max);
            ggml_vbuffer_tensor_alloc(galloc->buffers[buffer_id], tensor, tensor_alloc->addr);
        } else {
            if (tensor->buffer == NULL) {
                // this tensor was allocated without ggml-backend
                return;
            }
        }
    }
}

static bool ggml_gallocr_node_needs_realloc(ggml_gallocr_t galloc, struct ggml_tensor * node, struct tensor_alloc * talloc) {
    size_t node_size = 0;
    if (!node->data && !node->view_src) {
        // If we previously had data but don't now then reallocate
        if (talloc->buffer_id < 0) {
            return false;
        }
        node_size = ggml_backend_buft_get_alloc_size(galloc->bufts[talloc->buffer_id], node);
    }
    return talloc->size_max >= node_size;
}

static bool ggml_gallocr_needs_realloc(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    if (galloc->n_nodes != graph->n_nodes) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: graph has different number of nodes\n", __func__);
#endif
        return true;
    }

    if (galloc->n_leafs != graph->n_leafs) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: graph has different number of leafs\n", __func__);
#endif
        return true;
    }

    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        struct leaf_alloc * leaf_alloc = &galloc->leaf_allocs[i];

        if (!ggml_gallocr_node_needs_realloc(galloc, leaf, &leaf_alloc->leaf)) {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: leaf %s is not valid\n", __func__, leaf->name);
#endif
            return true;
        }
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];

        if (!ggml_gallocr_node_needs_realloc(galloc, node, &node_alloc->dst)) {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: node %s is not valid\n", __func__, node->name);
#endif
            return true;
        }

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            if (!ggml_gallocr_node_needs_realloc(galloc, src, &node_alloc->src[j])) {
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: src %d (%s) of node %s is not valid\n", __func__, j, src->name, node->name);
#endif
                return true;
            }
        }
    }

    return false;
}

bool ggml_gallocr_plan_cache_is_enabled(ggml_gallocr_t galloc) {
    return galloc != NULL && galloc->plan_cache_enabled;
}

static bool ggml_gallocr_plan_tensor_valid(
        ggml_gallocr_t galloc,
        struct ggml_tensor * t,
        const struct tensor_alloc * talloc,
        const struct plan_tensor_sig * sig,
        int32_t * next_id) {
    if (t == NULL) {
        return sig->canon_id < 0;
    }
    const struct plan_tensor_sig cur = ggml_gallocr_build_tensor_sig(galloc, t, next_id, false);
    if (!ggml_gallocr_tensor_sig_struct_eq(&cur, sig)) {
        return false;
    }

    if (t->view_src != NULL) {
        if (talloc->buffer_id >= 0 || talloc->addr.offset != SIZE_MAX) {
            return false;
        }
        const size_t span = ggml_gallocr_view_span_bytes(t);
        if (span == 0) {
            return true;
        }
        if (t->view_offs > SIZE_MAX - span) {
            return false;
        }
        const size_t view_end = t->view_offs + span;
        size_t cap = sig->view_src_size_max;
        if (sig->view_src_ext_mask != 0) {
            cap = t->view_src->buffer != NULL
                ? ggml_backend_buffer_get_size(t->view_src->buffer)
                : ggml_nbytes(t->view_src);
        }
        return view_end <= cap;
    }

    if ((sig->ext_mask & 1u) != 0) {
        // Pre-allocated t->data != NULL: reserve recorded buffer_id = -1
        return talloc->buffer_id < 0;
    }
    if ((sig->ext_mask & 2u) != 0) {
        // Pre-assigned external buffer with t->data == NULL
        return true;
    }

    if (talloc->buffer_id < 0 || talloc->buffer_id >= galloc->n_buffers || galloc->buffers[talloc->buffer_id] == NULL) {
        return false;
    }
    const size_t node_size = ggml_backend_buft_get_alloc_size(galloc->bufts[talloc->buffer_id], t);
    return talloc->size_max >= node_size;
}

static bool ggml_gallocr_plan_matches_n(
        ggml_gallocr_t galloc,
        const struct ggml_gallocr_plan * plan,
        struct ggml_cgraph * graph,
        const int * node_buffer_ids,
        const int * leaf_buffer_ids) {
    if (!plan->valid || plan->n_nodes != graph->n_nodes || plan->n_leafs != graph->n_leafs) {
        return false;
    }

    for (int i = 0; i < graph->n_nodes; ++i) {
        if (get_node_buffer_id(node_buffer_ids, i) != plan->node_buf_ids[i]) {
            return false;
        }
    }
    for (int i = 0; i < graph->n_leafs; ++i) {
        if (get_node_buffer_id(leaf_buffer_ids, i) != plan->leaf_buf_ids[i]) {
            return false;
        }
    }

    ggml_gallocr_topo_reset(galloc, graph);
    int32_t next_id = 0;

    for (int i = 0; i < graph->n_leafs; ++i) {
        if (!ggml_gallocr_plan_tensor_valid(galloc, graph->leafs[i], &plan->leaf_allocs[i].leaf, &plan->leaf_sigs[i], &next_id)) {
            return false;
        }
    }

    for (int i = 0; i < graph->n_nodes; ++i) {
        struct ggml_tensor * node          = graph->nodes[i];
        const struct node_alloc * nalloc   = &plan->node_allocs[i];
        const struct plan_node_sig * nsig  = &plan->node_sigs[i];

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (!ggml_gallocr_plan_tensor_valid(galloc, node->src[j], &nalloc->src[j], &nsig->src[j], &next_id)) {
                return false;
            }
        }
        if (!ggml_gallocr_plan_tensor_valid(galloc, node, &nalloc->dst, &nsig->dst, &next_id)) {
            return false;
        }

        if (nsig->inplace_src_idx >= 0) {
            struct ggml_tensor * parent = node->src[nsig->inplace_src_idx];
            if (parent == NULL || !ggml_are_same_layout(node, parent)) {
                return false;
            }
            if (parent->view_src != NULL) {
                if (parent->view_offs != 0) {
                    return false;
                }
                ggml_backend_buffer_type_t buft = galloc->bufts[nalloc->dst.buffer_id];
                const size_t node_sz = ggml_backend_buft_get_alloc_size(buft, node);
                const size_t base_sz = ggml_backend_buft_get_alloc_size(buft, parent->view_src);
                if (node_sz > base_sz || base_sz > nsig->src[nsig->inplace_src_idx].view_src_size_max) {
                    return false;
                }
            }
        }
    }

    return true;
}

int ggml_gallocr_find_plan_n(
        ggml_gallocr_t galloc,
        struct ggml_cgraph * graph,
        const int * node_buffer_ids,
        const int * leaf_buffer_ids,
        bool * plan_switched) {
    if (plan_switched != NULL) {
        *plan_switched = false;
    }
    if (galloc == NULL || !galloc->plan_cache_enabled) {
        return -1;
    }

    // Fast path: check currently active plan first
    if (galloc->active_plan >= 0 && galloc->active_plan < GGML_GALLOCR_MAX_PLANS) {
        if (ggml_gallocr_plan_matches_n(galloc, &galloc->plans[galloc->active_plan], graph, node_buffer_ids, leaf_buffer_ids)) {
            return galloc->active_plan;
        }
    }

    for (int p = 0; p < GGML_GALLOCR_MAX_PLANS; ++p) {
        if (p == galloc->active_plan) {
            continue;
        }
        if (ggml_gallocr_plan_matches_n(galloc, &galloc->plans[p], graph, node_buffer_ids, leaf_buffer_ids)) {
            if (plan_switched != NULL) {
                *plan_switched = (galloc->active_plan >= 0);
            }
            return p;
        }
    }

    return -1;
}

bool ggml_gallocr_activate_and_alloc_plan(
        ggml_gallocr_t galloc,
        int plan_idx,
        struct ggml_cgraph * graph) {
    if (galloc == NULL || !galloc->plan_cache_enabled || plan_idx < 0 || plan_idx >= GGML_GALLOCR_MAX_PLANS) {
        return false;
    }
    struct ggml_gallocr_plan * plan = &galloc->plans[plan_idx];
    if (!plan->valid || plan->n_nodes != graph->n_nodes || plan->n_leafs != graph->n_leafs) {
        return false;
    }

    plan->lru           = ++galloc->plan_lru_clock;
    galloc->active_plan = plan_idx;
    galloc->node_allocs = plan->node_allocs;
    galloc->n_nodes     = plan->n_nodes;
    galloc->leaf_allocs = plan->leaf_allocs;
    galloc->n_leafs     = plan->n_leafs;

    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers[i] != NULL) {
            ggml_vbuffer_reset(galloc->buffers[i]);
        }
    }
    for (int i = 0; i < graph->n_leafs; i++) {
        ggml_gallocr_init_tensor(galloc, graph->leafs[i], &galloc->leaf_allocs[i].leaf);
    }
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src != NULL) {
                ggml_gallocr_init_tensor(galloc, src, &node_alloc->src[j]);
            }
        }
        ggml_gallocr_init_tensor(galloc, node, &node_alloc->dst);
    }

    return true;
}

bool ggml_gallocr_alloc_graph(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    if (galloc->plan_cache_enabled) {
        if (galloc->n_buffers == 1) {
            bool switched = false;
            const int plan_idx = ggml_gallocr_find_plan_n(galloc, graph, NULL, NULL, &switched);
            if (plan_idx >= 0) {
                return ggml_gallocr_activate_and_alloc_plan(galloc, plan_idx, graph);
            }
            if (!ggml_gallocr_reserve(galloc, graph)) {
                return false;
            }
            return ggml_gallocr_activate_and_alloc_plan(galloc, galloc->active_plan, graph);
        }
        // Multi-buffer gallocr: validate against active_plan's recorded buffer IDs and fail closed on any miss
        // so callers (e.g. ggml_backend_sched) re-reserve rather than falling through to size-only needs_realloc.
        if (galloc->active_plan >= 0 && galloc->active_plan < GGML_GALLOCR_MAX_PLANS) {
            const struct ggml_gallocr_plan * cur = &galloc->plans[galloc->active_plan];
            if (ggml_gallocr_plan_matches_n(galloc, cur, graph, cur->node_buf_ids, cur->leaf_buf_ids)) {
                return ggml_gallocr_activate_and_alloc_plan(galloc, galloc->active_plan, graph);
            }
        }
        return false;
    }
    if (ggml_gallocr_needs_realloc(galloc, graph)) {
        if (galloc->n_buffers == 1) {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: reallocating buffers automatically\n", __func__);
#endif
            if (!ggml_gallocr_reserve(galloc, graph)) {
                return false;
            }
        } else {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: cannot reallocate multi buffer graph automatically, call reserve\n", __func__);
#endif
            return false;
        }
    }

    // reset buffers
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers[i] != NULL) {
            ggml_vbuffer_reset(galloc->buffers[i]);
        }
    }

    // allocate the graph tensors from the previous assignments
    // leafs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        struct leaf_alloc * leaf_alloc = &galloc->leaf_allocs[i];
        ggml_gallocr_init_tensor(galloc, leaf, &leaf_alloc->leaf);
    }
    // nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            ggml_gallocr_init_tensor(galloc, src, &node_alloc->src[j]);
        }
        ggml_gallocr_init_tensor(galloc, node, &node_alloc->dst);
    }

    return true;
}

size_t ggml_gallocr_get_buffer_size(ggml_gallocr_t galloc, int buffer_id) {
    GGML_ASSERT(buffer_id >= 0 && buffer_id < galloc->n_buffers);

    if (galloc->buffers[buffer_id] == NULL) {
        return 0;
    }

    for (int i = 0; i < buffer_id; i++) {
        if (galloc->buffers[i] == galloc->buffers[buffer_id]) {
            // this buffer is the same as a previous one due to the same buffer type being used multiple times
            // only return the buffer size the first time it appears to avoid double counting
            return 0;
        }
    }

    return ggml_vbuffer_size(galloc->buffers[buffer_id]);
}

// utils

static struct ggml_tensor ** ggml_backend_alloc_ctx_tensors_from_buft_collect(
        struct ggml_context * ctx, int * n_tensors) {
    int n = 0;
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        n++;
    }
    *n_tensors = n;
    if (n == 0) {
        return NULL;
    }

    struct ggml_tensor ** tensors = (struct ggml_tensor **) malloc(n * sizeof(struct ggml_tensor *));
    if (tensors == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, n * sizeof(struct ggml_tensor *));
        return NULL;
    }
    int i = 0;
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        tensors[i++] = t;
    }
    return tensors;
}

ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors_from_buft(struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_get_no_alloc(ctx) == true);

    int n_tensors = 0;
    struct ggml_tensor ** tensors = ggml_backend_alloc_ctx_tensors_from_buft_collect(ctx, &n_tensors);
    if (tensors == NULL) {
        return NULL;
    }

    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer_n(buft, tensors, n_tensors);
    free(tensors);
    return buffer;
}

size_t ggml_backend_alloc_ctx_tensors_from_buft_size(struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_get_no_alloc(ctx) == true);

    int n_tensors = 0;
    struct ggml_tensor ** tensors = ggml_backend_alloc_ctx_tensors_from_buft_collect(ctx, &n_tensors);
    if (tensors == NULL) {
        return 0;
    }

    size_t nbytes_total = ggml_backend_buft_get_alloc_size_n(buft, tensors, n_tensors);
    free(tensors);
    return nbytes_total;
}

ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors(struct ggml_context * ctx, ggml_backend_t backend) {
    return ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(backend));
}
