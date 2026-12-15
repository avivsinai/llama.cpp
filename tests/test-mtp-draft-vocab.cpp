#include "../src/llama-mtp-draft-vocab.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <cstring>

// Reproduce the model's output.weight split without requiring a GPU.
static ggml_backend_meta_split_state split(const ggml_tensor * t, void *) {
    ggml_backend_meta_split_state state = {};
    state.n_segments = 1;
    state.nr[0] = 1;
    if (std::strcmp(t->name, "output.weight") == 0) {
        state.axis = GGML_BACKEND_SPLIT_AXIS_1;
        state.ne[0] = state.ne[1] = t->ne[1] / 2;
    } else {
        state.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    }
    return state;
}

int main() {
    auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu) {
        return 1;
    }
    ggml_backend_dev_t devices[] = { cpu, cpu };
    auto meta = ggml_backend_meta_device(devices, 2, split, nullptr);
    const std::vector<llama_token> ids = { 0, 1, 7, 127, 128, 129, 222, 255 };
    ggml_context_ptr ctx(ggml_init({ 2*ggml_tensor_overhead(), nullptr, true }));
    auto src = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q6_K, 2048, 256);
    auto dst = ggml_new_tensor_2d(ctx.get(), src->type, src->ne[0], ids.size());
    ggml_set_name(src, "output.weight");
    ggml_set_name(dst, "output_mtp.weight");
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_buffer_type(meta)));
    if (!buf) {
        return 1;
    }
    const size_t row = src->nb[1];
    std::vector<uint8_t> full(ggml_nbytes(src));
    for (size_t i = 0; i < full.size(); ++i) {
        full[i] = uint8_t(i/row + i%row);
    }
    ggml_backend_tensor_set(src, full.data(), 0, full.size());
    llama_copy_mtp_draft_rows(src, dst, ids, LLAMA_SPLIT_MODE_TENSOR);
    std::vector<uint8_t> got(ggml_nbytes(dst));
    ggml_backend_tensor_get(dst, got.data(), 0, got.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        if (std::memcmp(got.data() + i*row, full.data() + ids[i]*row, row) != 0) {
            std::fprintf(stderr, "wrong draft row for token %d\n", ids[i]);
            return 1;
        }
    }
    return 0;
}
