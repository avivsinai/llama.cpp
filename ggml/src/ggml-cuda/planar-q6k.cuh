#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

// Per-row in-place planar Q6_K and Q8_0 layouts for Maxwell sm_52 (zero extra VRAM, ggml_view_2d safe!).
//
// Q6_K: for any contiguous 2D weight tensor with ne0 % 1024 == 0 (nb = ne0/256, nb % 4 == 0),
// each row has row_bytes = nb * 210 (16-byte multiple) and is repacked in-place as:
//   [ql: nb * 128 B] [qh: nb * 64 B] [scales: nb * 16 B] [d: nb * 2 B]
//
// Q8_0: for any contiguous 2D weight tensor with ne0 % 256 == 0 (nb = ne0/32, nb % 8 == 0),
// each row has row_bytes = nb * 34 (16-byte multiple) and is repacked in-place as:
//   [qs: nb * 32 B] [d: nb * 2 B]
//
// Every sub-plane and every row starts on a 16-byte boundary, enabling 64-bit / 128-bit coalesced
// __ldg loads on Maxwell while preserving exact row stride for view slices.

bool ggml_cuda_planar_q6k_enabled();
bool ggml_cuda_planar_q6k4_enabled();
bool ggml_cuda_planar_q8_0_enabled();
bool ggml_cuda_sm86_planar_q8_0_enabled();
bool ggml_cuda_sm86_planar_q8_0_moe_enabled();

bool ggml_cuda_planar_lookup(const void * ptr, ggml_type * out_type = nullptr, int * out_nb = nullptr);
bool ggml_cuda_planar_q6k_lookup(const void * ptr, int * out_nb = nullptr);
bool ggml_cuda_planar_q6k4_lookup(const void * ptr, int * out_row_nb = nullptr);
bool ggml_cuda_planar_q8_0_lookup(const void * ptr, int * out_nb = nullptr);

bool ggml_cuda_planar_q8_0_eligible(const ggml_tensor * src0, int device);

bool ggml_cuda_planar_q6k_maybe_repack(const ggml_tensor * src0, int device, cudaStream_t stream);
bool ggml_cuda_planar_q6k4_maybe_repack(const ggml_tensor * src0, int device, cudaStream_t stream);
bool ggml_cuda_planar_q8_0_maybe_repack(const ggml_tensor * src0, int device, cudaStream_t stream);

void ggml_cuda_planar_invalidate_buffer(ggml_backend_buffer_t buffer);
void ggml_cuda_planar_unrepack_for_read(ggml_backend_buffer_t buffer, const void * ptr, size_t size, int device, cudaStream_t stream);
void ggml_cuda_planar_unrepack_and_exclude(const ggml_tensor * tensor, int device, cudaStream_t stream);
