#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

// Per-row in-place planar Q6_K layout for Maxwell sm_52 (zero extra VRAM, ggml_view_2d safe!).
// For any contiguous 2D Q6_K weight tensor with ne0 % 1024 == 0 (nb = ne0/256, nb % 4 == 0),
// each row has row_bytes = nb * 210 (16-byte multiple) and is repacked in-place as:
//   [ql: nb * 128 B] [qh: nb * 64 B] [scales: nb * 16 B] [d: nb * 2 B]
// Every sub-plane and every row starts on a 16-byte boundary, enabling 64-bit coalesced __ldg
// loads on Maxwell (306 GB/s, +10.5-13.8% bit-exact) while preserving row stride for view slices.

bool ggml_cuda_planar_q6k_enabled();
bool ggml_cuda_planar_q6k_lookup(const void * ptr, int * out_nb = nullptr);
bool ggml_cuda_planar_q6k_maybe_repack(const ggml_tensor * src0, int device, cudaStream_t stream);
void ggml_cuda_planar_q6k_invalidate_buffer(ggml_backend_buffer_t buffer);
void ggml_cuda_planar_q6k_unrepack_for_read(ggml_backend_buffer_t buffer, const void * ptr, size_t size, int device, cudaStream_t stream);
