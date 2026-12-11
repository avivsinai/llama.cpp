#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string_view>
#include <vector>

static constexpr ggml_type weight_type = GGML_TYPE_Q6_K;
static constexpr int row_alignment = 64;
static constexpr float sentinel = 12345.0f;

struct output_slice {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor * logits = nullptr;
    int first_row = 0;
};

struct projection {
    ggml_context_ptr ctx;
    std::vector<output_slice> slices;
    ggml_backend_sched_ptr sched;
    ggml_cgraph * graph = nullptr;

    projection(const std::vector<ggml_backend_t> & backends, const uint8_t * weights, const float * input,
            int k, int vocab, int tokens, int shard_count, bool parallel) {
        constexpr int graph_size = 32;
        ctx.reset(ggml_init({6 * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false), nullptr, true}));
        GGML_ASSERT(ctx);
        graph = ggml_new_graph_custom(ctx.get(), graph_size, false);
        const int device_count = backends.size() > 1 ? int(backends.size()) - 1 : 1;
        auto * producer = backends[device_count - 1];
        auto * host_type = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backends.front()));
        std::vector<ggml_backend_buffer_type_t> types;
        for (auto * backend : backends) {
            types.push_back(ggml_backend_get_default_buffer_type(backend));
        }
        if (host_type) {
            types.back() = host_type;
        }
        auto devices = backends;
        sched.reset(ggml_backend_sched_new(devices.data(), types.data(), int(devices.size()), graph_size, parallel, false));
        GGML_ASSERT(sched);

        auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, tokens);
        ggml_set_input(x);
        auto * hidden = ggml_rms_norm(ctx.get(), x, 1e-5f);
        ggml_backend_sched_set_tensor_backend(sched.get(), x, producer);
        ggml_backend_sched_set_tensor_backend(sched.get(), hidden, producer);

        const size_t weight_stride = ggml_row_size(weight_type, k);
        int first_row = 0;
        for (int i = 0; i < shard_count; ++i) {
            auto * backend = shard_count == 1 ? producer : backends[i % device_count];
            const int end = i + 1 == shard_count ? vocab : (vocab * (i + 1) / shard_count) / row_alignment * row_alignment;
            auto & slice = slices.emplace_back();
            slice.ctx.reset(ggml_init({ggml_tensor_overhead(), nullptr, true}));
            GGML_ASSERT(slice.ctx);
            auto * w = ggml_new_tensor_2d(slice.ctx.get(), weight_type, k, end - first_row);
            slice.buffer.reset(ggml_backend_alloc_ctx_tensors(slice.ctx.get(), backend));
            GGML_ASSERT(slice.buffer);
            ggml_backend_buffer_set_usage(slice.buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_set(w, weights + first_row * weight_stride, 0, ggml_nbytes(w));
            slice.first_row = first_row;
            slice.logits = ggml_mul_mat(ctx.get(), w, hidden);
            ggml_set_output(slice.logits);
            ggml_backend_sched_set_tensor_backend(sched.get(), slice.logits, backend);
            ggml_build_forward_expand(graph, slice.logits);
            first_row = end;
        }
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
        ggml_backend_tensor_set(x, input, 0, ggml_nbytes(x));
    }

    double read(float * dst, int vocab, int tokens, int repeats) {
        const auto run = [&] {
            GGML_ASSERT(ggml_backend_sched_graph_compute_async(sched.get(), graph) == GGML_STATUS_SUCCESS);
            for (const auto & slice : slices) {
                auto * backend = ggml_backend_sched_get_tensor_backend(sched.get(), slice.logits);
                const size_t stride = vocab * sizeof(float);
                if (slices.size() == 1) {
                    ggml_backend_tensor_get_async(backend, slice.logits, dst, 0, tokens * stride);
                } else {
                    ggml_backend_tensor_get_2d_async(backend, slice.logits, dst + slice.first_row,
                        0, slice.logits->ne[0] * sizeof(float), tokens, slice.logits->nb[1], stride);
                }
            }
            ggml_backend_sched_synchronize(sched.get());
        };
        if (repeats > 1) {
            run();
        }
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i) {
            run();
        }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / repeats;
    }
};

static float sample(uint32_t & state) {
    state = state * 1664525u + 1013904223u;
    return (int(state >> 16) - 32768) / 32768.0f;
}

static std::vector<uint8_t> make_weights(int k, int vocab) {
    const size_t row_bytes = ggml_row_size(weight_type, k);
    std::vector<uint8_t> weights(vocab * row_bytes);
    std::vector<float> row(k);
    uint32_t state = 123;
    for (int i = 0; i < vocab; ++i) {
        for (float & v : row) {
            v = sample(state);
        }
        ggml_quantize_chunk(weight_type, row.data(), weights.data() + i * row_bytes, 0, 1, k, nullptr);
    }
    return weights;
}

static bool read_weights(const char * path, int & k, int & vocab, std::vector<uint8_t> & weights) {
    gguf_context_ptr gguf(gguf_init_from_file(path, {true, nullptr}));
    const int64_t id = gguf ? gguf_find_tensor(gguf.get(), "output.weight") : -1;
    if (id < 0 || gguf_get_tensor_type(gguf.get(), id) != weight_type) {
        fprintf(stderr, "%s: expected a Q6_K output.weight tensor\n", path);
        return false;
    }
    const int64_t * ne = gguf_get_tensor_ne(gguf.get(), id);
    if (ne[0] <= 0 || ne[0] > INT_MAX / 6 || ne[1] < 4 * row_alignment || ne[1] > INT_MAX / 14 ||
            ne[2] != 1 || ne[3] != 1) {
        fprintf(stderr, "%s: unsupported output.weight shape\n", path);
        return false;
    }
    k = int(ne[0]);
    vocab = int(ne[1]);
    weights.resize(gguf_get_tensor_size(gguf.get(), id));
    std::ifstream file(path, std::ios::binary);
    file.seekg(gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), id));
    if (!file.read(reinterpret_cast<char *>(weights.data()), weights.size())) {
        fprintf(stderr, "%s: failed to read output.weight data\n", path);
        return false;
    }
    return true;
}

static bool test_shards(const std::vector<ggml_backend_t> & backends, int shards, int k, int vocab,
        const std::vector<uint8_t> & weights, int selected_tokens, bool profile, bool parallel) {
    constexpr std::array<int, 3> batch_sizes = {1, 3, 6};
    constexpr int total_rows = 14; // one guard row before, between, and after the ubatches
    const size_t stride = vocab * sizeof(float);
    auto * dev = ggml_backend_get_device(backends.front());
    auto * host_type = ggml_backend_dev_host_buffer_type(dev);
    auto * dest_type = host_type ? host_type : ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_ptr host(ggml_backend_buft_alloc_buffer(dest_type, total_rows * stride));
    ggml_backend_buffer_ptr ref_host(ggml_backend_buft_alloc_buffer(dest_type, total_rows * stride));
    GGML_ASSERT(host && ref_host && ggml_backend_buffer_is_host(host.get()) && ggml_backend_buffer_is_host(ref_host.get()));
    auto * actual   = static_cast<float *>(ggml_backend_buffer_get_base(host.get()));
    auto * expected = static_cast<float *>(ggml_backend_buffer_get_base(ref_host.get()));
    std::fill_n(actual, total_rows * vocab, sentinel);
    std::fill_n(expected, total_rows * vocab, sentinel);
    const bool exact = ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU;
    uint32_t state = 456;
    int batch_offset = 1;
    for (const int tokens : batch_sizes) {
        if (selected_tokens != 0 && tokens != selected_tokens) {
            continue;
        }
        std::vector<float> input(k * tokens);
        for (float & v : input) {
            v = sample(state);
        }
        const int repeats = profile ? 10 : 1;
        double full_ms;
        {
            projection reference(backends, weights.data(), input.data(), k, vocab, tokens, 1, parallel);
            full_ms = reference.read(expected + batch_offset * vocab, vocab, tokens, repeats);
        }
        projection sharded(backends, weights.data(), input.data(), k, vocab, tokens, shards, parallel);
        const int splits = ggml_backend_sched_get_n_splits(sharded.sched.get());
        if (exact && splits != shards + 1) {
            fprintf(stderr, "expected %d scheduler splits, got %d\n", shards + 1, splits);
            return false;
        }
        const double sharded_ms = sharded.read(actual + batch_offset * vocab, vocab, tokens, repeats);
        printf("shards=%d splits=%d tokens=%d host=%s mean_full_ms=%.3f mean_sharded_ms=%.3f\n", shards,
            splits, tokens, ggml_backend_buffer_name(host.get()), full_ms, sharded_ms);
        batch_offset += tokens + 1;
    }

    int first_mismatch = -1;
    float max_diff = 0.0f;
    for (int i = 0; i < total_rows * vocab; ++i) {
        const float diff = std::abs(actual[i] - expected[i]);
        max_diff = std::max(max_diff, std::isfinite(diff) ? diff : std::numeric_limits<float>::infinity());
        const float tolerance = expected[i] == sentinel ? 0.0f : 1e-4f * (1.0f + std::abs(expected[i]));
        const bool matches = exact ? std::memcmp(actual + i, expected + i, sizeof(float)) == 0 : diff <= tolerance;
        if (first_mismatch < 0 && (!matches || !std::isfinite(diff))) {
            first_mismatch = i;
        }
    }
    printf("shards=%d max_abs_diff=%.8g\n", shards, max_diff);
    if (first_mismatch >= 0) {
        fprintf(stderr, "shards=%d row=%d token_id=%d: got %.8g, expected %.8g\n", shards,
            first_mismatch / vocab, first_mismatch % vocab, actual[first_mismatch], expected[first_mismatch]);
    }
    return first_mismatch < 0;
}

int main(int argc, char ** argv) {
    int vocab = 8195;
    int k = 2048;
    int tokens = 0;
    bool parallel = false;
    const char * gguf_path = nullptr;
    std::vector<const char *> names;
    const auto usage = [&] {
        fprintf(stderr, "usage: %s [--gguf PATH | --rows N --width N] [--tokens 1|3|6] [--parallel] [DEVICE DEVICE DEVICE [DEVICE]]\n",
            argv[0]);
        return 1;
    };
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--parallel") {
            parallel = true;
        } else if (arg == "--gguf") {
            if (++i == argc) {
                return usage();
            }
            gguf_path = argv[i];
        } else if (arg == "--rows" || arg == "--width" || arg == "--tokens") {
            if (++i == argc) {
                return usage();
            }
            const std::string_view value = argv[i];
            int & field = arg == "--rows" ? vocab : arg == "--width" ? k : tokens;
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), field);
            if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) {
                return usage();
            }
        } else if (arg.empty() || arg.front() == '-') {
            return usage();
        } else {
            names.push_back(argv[i]);
        }
    }
    const bool profile = argc > 1;
    if ((profile && names.size() != 3 && names.size() != 4) ||
            vocab < 4 * row_alignment || vocab > INT_MAX / 14 || k <= 0 || k > INT_MAX / 6 ||
            k % ggml_blck_size(weight_type) != 0 || (tokens != 0 && tokens != 1 && tokens != 3 && tokens != 6)) {
        return usage();
    }
    ggml_backend_load_all();
    std::vector<ggml_backend_ptr> storage;
    std::vector<ggml_backend_t> backends;
    for (const char * name : names) {
        storage.emplace_back(ggml_backend_init_by_name(name, nullptr));
        if (!storage.back()) {
            fprintf(stderr, "could not initialize backend %s\n", name);
            return 1;
        }
        backends.push_back(storage.back().get());
    }
    storage.emplace_back(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    GGML_ASSERT(storage.back());
    backends.push_back(storage.back().get());

    if (!profile) {
        k = 256;
        vocab = 389;
    }
    std::vector<uint8_t> weights;
    if (gguf_path) {
        if (!read_weights(gguf_path, k, vocab, weights)) {
            return 1;
        }
    } else {
        weights = make_weights(k, vocab);
    }
    printf("Q6_K projection width=%d rows=%d weights=%s producer=%s\n", k, vocab, gguf_path ? gguf_path : "synthetic",
        ggml_backend_name(backends[profile ? backends.size() - 2 : 0]));
    const bool ok = profile
        ? test_shards(backends, int(names.size()), k, vocab, weights, tokens, true, parallel)
        : test_shards(backends, 3, k, vocab, weights, 0, false, false) && test_shards(backends, 4, k, vocab, weights, 0, false, false);
    ggml_quantize_free();
    return ok ? 0 : 1;
}
