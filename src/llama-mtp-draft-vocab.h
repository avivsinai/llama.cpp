#pragma once

#include "llama.h"
#include "ggml-backend.h"

#include <cstring>
#include <vector>

inline void llama_copy_mtp_draft_rows(
        const ggml_tensor * output, ggml_tensor * mtp_out,
        const std::vector<llama_token> & output_mtp_ids, llama_split_mode mode) {
    const size_t row_bytes = ggml_row_size(output->type, output->ne[0]);
    if (mode == LLAMA_SPLIT_MODE_TENSOR && ggml_is_matrix(output) && ggml_is_contiguous(output)) {
        // The vocab axis is split across devices. Meta reads must span a whole
        // matrix, even when the selected rows happen to lie on a single shard.
        std::vector<uint8_t> full(ggml_nbytes(output));
        std::vector<uint8_t> compact(ggml_nbytes(mtp_out));
        ggml_backend_tensor_get(output, full.data(), 0, full.size());
        for (size_t i = 0; i < output_mtp_ids.size(); ++i) {
            std::memcpy(compact.data() + i*row_bytes, full.data() + output_mtp_ids[i]*row_bytes, row_bytes);
        }
        ggml_backend_tensor_set(mtp_out, compact.data(), 0, compact.size());
        return;
    }

    // Other backends can copy contiguous runs through bounded host staging.
    const size_t chunk_rows = 4096;
    std::vector<uint8_t> stage(chunk_rows * row_bytes);

    size_t dst_row = 0;
    while (dst_row < output_mtp_ids.size()) {
        const llama_token src_start = output_mtp_ids[dst_row];
        size_t run = 1;
        while (dst_row + run < output_mtp_ids.size() &&
               run < chunk_rows &&
               output_mtp_ids[dst_row + run] == src_start + (llama_token) run) {
            run++;
        }
        const size_t nbytes = run * row_bytes;
        ggml_backend_tensor_get(output, stage.data(), (size_t) src_start * row_bytes, nbytes);
        ggml_backend_tensor_set(mtp_out, stage.data(), dst_row * row_bytes, nbytes);
        dst_row += run;
    }
}
