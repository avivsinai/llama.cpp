// Unit tests for r28b:
//   1. GGML_GALLOCR_PLAN_CACHE=1 — preserves reserved N_full worst-case graph allocation plan across QSA short-context
//      prefix_mask (N_short) <-> full top-k (N_full) transitions, eliminating cascading same-size graph reallocations.
//   2. LLAMA_MTP_DEV_STAGE=1 — device-resident pending_h + draft_h self-loop staging via h_nextn_dev, async D2D row
//      copies (llama_copy_embeddings_nextn_rows), lazy get_state/set_state sync, and constant ctx_dft graph topology.
//   3. LLAMA_MTP_SKIP_POS0=1 — preserves target-conditioned pos0 KV/kpool state written by draft() step 0 across
//      catch-up process(), including safe fallback when draft-sam handles a round instead of draft-mtp.

#include "common.h"
#include "speculative.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "../src/llama-arch.h"
#include "../src/llama-context.h"
#include "../src/llama-ext.h"
#include "../src/llama-model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

static void set_env_flag(const char * name, const char * val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

struct kv_writer {
    gguf_context * gguf_ctx;
    llm_arch       arch;

    kv_writer(llm_arch a, gguf_context * ctx) : gguf_ctx(ctx), arch(a) {}

    void add_kv(llm_kv key, uint32_t     v) { gguf_set_val_u32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), v); }
    void add_kv(llm_kv key, float        v) { gguf_set_val_f32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), v); }
    void add_kv(llm_kv key, bool         v) { gguf_set_val_bool(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), v); }
    void add_kv(llm_kv key, const char * v) { gguf_set_val_str (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), v); }

    void add_kv(llm_kv key, const std::vector<uint32_t> & v) {
        gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT32, v.data(), v.size());
    }
    void add_kv(llm_kv key, const std::vector<uint64_t> & v) {
        gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT64, v.data(), v.size());
    }
    void add_kv(llm_kv key, const std::vector<float> & v) {
        gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_FLOAT32, v.data(), v.size());
    }
    void add_kv(llm_kv key, const std::vector<std::string> & v) {
        std::vector<const char *> ptrs(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            ptrs[i] = v[i].c_str();
        }
        gguf_set_arr_str(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), ptrs.data(), ptrs.size());
    }
};

static std::vector<float> g_pool;

static void init_pool() {
    if (!g_pool.empty()) {
        return;
    }
    g_pool.resize(1024 * 1024);
    std::mt19937 gen(1337);
    std::normal_distribution<float> dist(0.0f, 0.06f);
    for (float & v : g_pool) {
        v = dist(gen);
    }
}

static void fill_tensor(ggml_tensor * tensor, void * /*userdata*/) {
    const size_t n = (size_t) ggml_nelements(tensor);
    std::vector<float> tmp(n);
    const size_t start = std::hash<std::string>{}(tensor->name) % g_pool.size();
    for (size_t i = 0; i < n; ++i) {
        tmp[i] = g_pool[(start + i) % g_pool.size()];
    }
    if (strstr(tensor->name, "ssm_a") != nullptr) {
        for (float & v : tmp) {
            v = -std::fabs(v) - 0.1f;
        }
    } else if (strstr(tensor->name, "norm") != nullptr) {
        for (float & v : tmp) {
            v = 0.8f + 0.2f * std::fabs(v);
        }
    }
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
}

static bool silent_progress(float, void *) {
    return true;
}

static llama_model_ptr build_synthetic_qwen4exp_mtp_model() {
    init_pool();

    const llm_arch arch       = LLM_ARCH_QWEN4EXP;
    const uint32_t n_vocab    = 64;
    const uint32_t n_ctx      = 1024;
    const uint32_t n_embd     = 64;
    const uint32_t n_head     = 2;
    const uint32_t n_head_kv  = 2;
    const uint32_t n_embd_hd  = n_embd / n_head; // 32
    const uint32_t n_ff       = 64;
    const uint32_t n_layer    = 2; // layer 0 = GDN recurrent, layer 1 = QSA sparse full-attn
    const uint32_t n_nextn    = 1; // layer 2 = MTP QSA layer

    gguf_context_ptr gctx(gguf_init_empty());
    kv_writer ms(arch, gctx.get());

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,          llama_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                    n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,                n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,              n_embd);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,           n_ff);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                   n_layer + n_nextn);
    ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS,          n_nextn);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,       uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,          n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,       n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,   1e-5f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,       std::vector<uint32_t>({ n_embd_hd/4, n_embd_hd/4, n_embd_hd/4, n_embd_hd/4 }));

    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,        uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,     uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,  uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,  n_embd_hd);
    // indexer_top_k = 256 (64 pools of kpool = 4) so < 256 tokens builds N_short (prefix_mask)
    // and >= 256 tokens transitions to N_full (lightning_indexer + top_k), reproducing yedid2's exact transition!
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,       uint32_t(256));
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,     uint32_t(4));

    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, uint32_t(n_ff / 2));
    ms.add_kv(LLM_KV_EXPERT_COUNT,                      uint32_t(4));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,                uint32_t(2));

    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,               uint32_t(4));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,                uint32_t(128));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,                uint32_t(64));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,            uint32_t(2));
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,               uint32_t(2));

    std::vector<std::string> tok_list(n_vocab);
    std::vector<float>       tok_scores(n_vocab, 0.0f);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        tok_list[i] = "t" + std::to_string(i);
    }
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "test");
    ms.add_kv(LLM_KV_TOKENIZER_LIST,   tok_list);
    ms.add_kv(LLM_KV_TOKENIZER_SCORES, tok_scores);

    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    mparams.load_mtp          = true;
    mparams.n_gpu_layers      = 0;

    std::vector<ggml_backend_dev_t> cpu_devs = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    mparams.devices = cpu_devs.data();

    llama_model_ptr model(llama_model_init_from_user(gctx.get(), fill_tensor, nullptr, mparams));
    if (!model) {
        throw std::runtime_error("failed to create synthetic qwen4exp+mtp model");
    }
    return model;
}

static llama_token argmax_logits(const float * logits, int32_t n_vocab) {
    int32_t best = 0;
    float   bv   = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > bv) {
            bv   = logits[i];
            best = i;
        }
    }
    return (llama_token) best;
}

struct mtp_run_result {
    std::vector<llama_token>        emitted;
    std::vector<std::vector<llama_token>> drafts_per_round;
    std::vector<float>              final_logits;
    std::vector<uint8_t>            mid_ckpt_state;
    int32_t                         tgt_reallocs_same_post_short = 0;
    int32_t                         dft_reallocs_diff_post_short = 0;
    int32_t                         tgt_reallocs_same_total      = 0;
    bool                            copy_bounds_rejected         = true;
};

static mtp_run_result run_mtp_session(
        llama_model * model,
        bool plan_cache,
        bool dev_stage,
        bool skip_pos0,
        bool with_sam = false,
        float draft_temp = 0.0f) {
    set_env_flag("GGML_GALLOCR_PLAN_CACHE", plan_cache ? "1" : "0");
    set_env_flag("LLAMA_MTP_DEV_STAGE",     dev_stage  ? "1" : "0");
    set_env_flag("LLAMA_MTP_SKIP_POS0",     skip_pos0  ? "1" : "0");

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_context_params cparams_tgt = llama_context_default_params();
    cparams_tgt.n_ctx           = 1024;
    cparams_tgt.n_batch         = 64;
    cparams_tgt.n_ubatch        = 64;
    cparams_tgt.n_seq_max       = 1;
    cparams_tgt.n_rs_seq        = 5;
    cparams_tgt.n_outputs_max   = 8;
    cparams_tgt.kv_unified      = false;
    cparams_tgt.n_threads       = 2;
    cparams_tgt.n_threads_batch = 2;

    llama_context_ptr ctx_tgt(llama_init_from_model(model, cparams_tgt));
    GGML_ASSERT(ctx_tgt != nullptr);

    llama_context_params cparams_dft = cparams_tgt;
    cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cparams_dft.n_rs_seq = 0;

    llama_context_ptr ctx_dft(llama_init_from_model(model, cparams_dft));
    GGML_ASSERT(ctx_dft != nullptr);

    common_params_speculative sparams;
    if (with_sam) {
        sparams.types = {
            COMMON_SPECULATIVE_TYPE_DRAFT_SAM,
            COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE,
            COMMON_SPECULATIVE_TYPE_DRAFT_MTP,
        };
        sparams.ngram_simple.size_n = 2;
        sparams.ngram_simple.size_m = 3;
    } else {
        sparams.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    }
    sparams.draft.ctx_tgt = ctx_tgt.get();
    sparams.draft.ctx_dft = ctx_dft.get();
    sparams.draft.n_max   = 4;
    sparams.draft.n_min   = 0;
    sparams.draft.p_min   = 0.0f;
    sparams.draft.backend_sampling = false;
    sparams.draft.probabilistic = draft_temp > 0.0f;

    common_speculative_ptr spec(common_speculative_init(sparams, 1));
    GGML_ASSERT(spec != nullptr);

    mtp_run_result out;

    // Negative check on llama_copy_embeddings_nextn_rows bounds & overlap rejection when dev_stage is active
    if (dev_stage) {
        const bool bad_overlap = llama_copy_embeddings_nextn_rows(ctx_tgt.get(), 0, 1, 2);
        const bool bad_oob     = llama_copy_embeddings_nextn_rows(ctx_tgt.get(), -1, 64, 1);
        const bool bad_oob2    = llama_copy_embeddings_nextn_rows(ctx_tgt.get(), 0, 10000, 1);
        out.copy_bounds_rejected = (!bad_overlap && !bad_oob && !bad_oob2);
    }

    // Build deterministic 352-token prompt with a repeated 12-token motif at the end so SAM can also trigger when enabled:
    // ubatches 0..3 (0..255) run N_short (n_pool=64 <= 64), ubatches 4..5 (256..351) cross into N_full (n_pool=128 > 64).
    const int n_prompt = 352;
    llama_tokens history(n_prompt);
    for (int i = 0; i < n_prompt; ++i) {
        history[i] = (llama_token) ((i * 7 + 3) % n_vocab);
    }
    if (with_sam) {
        for (int s = 0; s < n_vocab; ++s) {
            history[4 * s + 0] = 62;
            history[4 * s + 1] = (llama_token) s;
            history[4 * s + 2] = (llama_token) ((s + 1) % 60);
            history[4 * s + 3] = (llama_token) ((s + 2) % 60);
        }
        history[n_prompt - 1] = 62; // guarantees [62, sampled] hits pre-MTP speculator on round 0!
    }

    int32_t reallocs_same_at_256 = 0;
    int32_t dft_diff_at_256      = 0;

    for (int base = 0; base < n_prompt; base += 64) {
        const int chunk = std::min(64, n_prompt - base);
        common_batch b(ctx_tgt.get());
        for (int j = 0; j < chunk; ++j) {
            const bool is_last = (base + j == n_prompt - 1);
            b.add(history[base + j], base + j, 0, is_last);
        }
        GGML_ASSERT(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
        if (base == 256) {
            // Snapshot right AFTER the first N_full ubatch (256..319, n_outputs=0)
            reallocs_same_at_256 = llama_perf_context(ctx_tgt.get()).n_reallocs_same;
        }
        GGML_ASSERT(common_speculative_process(spec.get(), b));
        if (base == 256) {
            dft_diff_at_256 = llama_perf_context(ctx_dft.get()).n_reallocs_diff;
        }
    }

    llama_token sampled = argmax_logits(llama_get_logits_ith(ctx_tgt.get(), -1), n_vocab);
    out.emitted.push_back(sampled);

    common_speculative_begin(spec.get(), 0, history);

    // Save checkpoint state at round 3 and test set_state round-trip
    std::vector<uint8_t> saved_spec_state;

    for (int round = 0; round < 14; ++round) {
        const llama_pos pos0 = (llama_pos) history.size();

        llama_tokens draft;
        std::vector<std::vector<llama_token_data>> candidates;
        auto & dp   = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting  = true;
        dp.n_max     = (round == 2) ? 0 : 4; // round 2 forces 0-draft / 1-token verify batch!
        dp.pos0      = pos0;
        dp.id_last   = sampled;
        dp.prompt    = &history;
        dp.result    = &draft;
        dp.result_q  = draft_temp > 0.0f ? &candidates : nullptr;
        dp.temp      = draft_temp;
        dp.seed      = 218;
        dp.sam_allow = with_sam;

        if (dp.n_max > 0) {
            common_speculative_draft(spec.get());
        } else {
            dp.drafting = false;
        }
        if (draft_temp > 0.0f) {
            GGML_ASSERT(candidates.size() == draft.size());
            for (size_t k = 0; k < draft.size(); ++k) {
                const auto & row = candidates[k];
                GGML_ASSERT(std::any_of(row.begin(), row.end(), [&](const llama_token_data & c) {
                    return c.id == draft[k] && c.p > 0.0f;
                }));
            }
        }
        out.drafts_per_round.push_back(draft);

        // Mirror server-context.cpp trim of ctx_dft
        const bool pos0_ready = common_speculative_dft_pos0_ready(spec.get(), 0, pos0);
        if (with_sam && !draft.empty() && round == 0) {
            // SAM handled round 0 -> draft-mtp did NOT run -> pos0_ready MUST be false!
            GGML_ASSERT(!pos0_ready);
        }
        const llama_pos rm_dft = pos0_ready ? (pos0 + 1) : pos0;
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, rm_dft, -1));

        // Build target verification batch: [sampled @ pos0, draft[0] @ pos0+1, ...]
        common_batch vb(ctx_tgt.get());
        vb.add(sampled, pos0, 0, true);
        for (size_t k = 0; k < draft.size(); ++k) {
            vb.add(draft[k], pos0 + 1 + (llama_pos) k, 0, true);
        }

        GGML_ASSERT(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, vb.get()) == 0);
        GGML_ASSERT(common_speculative_process(spec.get(), vb));

        // Greedy target verification (with forced partial/0 acceptance on rounds 1 & 4 to exercise accept() D2D rollback!)
        uint16_t n_accepted = 0;
        for (size_t k = 0; k < draft.size(); ++k) {
            const llama_token tgt_tok = argmax_logits(llama_get_logits_ith(ctx_tgt.get(), (int32_t) k), n_vocab);
            // Force rejection at k==0 on round 1 and k==1 on round 4 to deterministically test 0-accept and partial-accept rollback
            const bool force_reject = (round == 1 && k == 0) || (round == 4 && k == 1);
            if (!force_reject && tgt_tok == draft[k]) {
                n_accepted++;
            } else {
                break;
            }
        }

        const llama_token next_sampled = (round == 1 && !draft.empty())
            ? (llama_token) ((argmax_logits(llama_get_logits_ith(ctx_tgt.get(), 0), n_vocab) + 1) % n_vocab)
            : ((round == 4 && draft.size() >= 2 && n_accepted == 1)
                ? (llama_token) ((argmax_logits(llama_get_logits_ith(ctx_tgt.get(), 1), n_vocab) + 1) % n_vocab)
                : argmax_logits(llama_get_logits_ith(ctx_tgt.get(), (int32_t) n_accepted), n_vocab));

        common_speculative_accept(spec.get(), 0, n_accepted);

        history.push_back(sampled);
        for (uint16_t k = 0; k < n_accepted; ++k) {
            history.push_back(draft[k]);
            out.emitted.push_back(draft[k]);
        }
        sampled = next_sampled;
        out.emitted.push_back(sampled);

        const llama_pos keep_end = (llama_pos) history.size();
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), 0, keep_end, -1));
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, keep_end, -1));

        if (round == 5) {
            GGML_ASSERT(common_speculative_get_state(spec.get(), 0, saved_spec_state));
            out.mid_ckpt_state = saved_spec_state;
            // Corrupt state and immediately restore via set_state to verify H2D/host round-trip exactness!
            std::vector<uint8_t> zero_state(saved_spec_state.size(), 0);
            common_speculative_set_state(spec.get(), 0, zero_state);
            common_speculative_set_state(spec.get(), 0, saved_spec_state);
        }

        if (round == 13) {
            const float * fl = llama_get_logits_ith(ctx_tgt.get(), (int32_t) n_accepted);
            out.final_logits.assign(fl, fl + n_vocab);
        }
    }

    const auto perf_tgt = llama_perf_context(ctx_tgt.get());
    const auto perf_dft = llama_perf_context(ctx_dft.get());
    out.tgt_reallocs_same_total      = perf_tgt.n_reallocs_same;
    out.tgt_reallocs_same_post_short = perf_tgt.n_reallocs_same - reallocs_same_at_256;
    out.dft_reallocs_diff_post_short = perf_dft.n_reallocs_diff - dft_diff_at_256;

    return out;
}

// Simulated async stream + event queue on CPU device to reproduce the exact multi-stream WAW race:
// delayed async D2D copy_h_nextn_rows (on h_nextn_backend stream) -> immediate host set_state restore
// (on synchronous ggml_backend_tensor_set / cudaStreamPerThread) -> readback.
struct async_cpu_stream_sim {
    std::mutex                        mu;
    std::condition_variable           cv;
    std::queue<std::function<void()>> q;
    uint64_t                          next_ticket = 1;
    uint64_t                          done_ticket = 0;
    bool                              stop        = false;
    std::thread                       worker;

    async_cpu_stream_sim() {
        worker = std::thread([this]() {
            while (true) {
                std::function<void()> fn;
                uint64_t ticket = 0;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&]() { return stop || !q.empty(); });
                    if (stop && q.empty()) {
                        return;
                    }
                    fn = std::move(q.front());
                    q.pop();
                    ticket = done_ticket + 1;
                }
                fn();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    done_ticket = ticket;
                }
                cv.notify_all();
            }
        });
    }

    ~async_cpu_stream_sim() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
    }

    void enqueue(std::function<void()> fn) {
        std::lock_guard<std::mutex> lk(mu);
        q.push(std::move(fn));
        next_ticket++;
        cv.notify_all();
    }

    uint64_t record_ticket() {
        std::lock_guard<std::mutex> lk(mu);
        return next_ticket - 1;
    }

    void wait_ticket(uint64_t t) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&]() { return done_ticket >= t; });
    }
};

struct sim_event_ctx {
    async_cpu_stream_sim * sim    = nullptr;
    uint64_t               ticket = 0;
};

static async_cpu_stream_sim * g_async_sim = nullptr;
static ggml_backend_i         g_orig_be_iface  = {};
static ggml_backend_device_i  g_orig_dev_iface = {};

static ggml_backend_event_t sim_event_new(ggml_backend_dev_t dev) {
    auto * ev   = new ggml_backend_event();
    auto * ectx = new sim_event_ctx();
    ectx->sim   = g_async_sim;
    ev->device  = dev;
    ev->context = ectx;
    return ev;
}

static void sim_event_free(ggml_backend_dev_t /*dev*/, ggml_backend_event_t ev) {
    if (!ev) {
        return;
    }
    delete static_cast<sim_event_ctx *>(ev->context);
    delete ev;
}

static void sim_event_synchronize(ggml_backend_dev_t /*dev*/, ggml_backend_event_t ev) {
    auto * ectx = static_cast<sim_event_ctx *>(ev->context);
    ectx->sim->wait_ticket(ectx->ticket);
}

static void sim_be_event_record(ggml_backend_t /*be*/, ggml_backend_event_t ev) {
    auto * ectx  = static_cast<sim_event_ctx *>(ev->context);
    ectx->ticket = ectx->sim->record_ticket();
}

static void sim_be_event_wait(ggml_backend_t /*be*/, ggml_backend_event_t ev) {
    auto * ectx = static_cast<sim_event_ctx *>(ev->context);
    const uint64_t t = ectx->ticket;
    // Stream-ordered wait: blocks subsequent tasks on this stream until ticket completes
    ectx->sim->enqueue([sim = ectx->sim, t]() {
        // Already serialized on single worker FIFO stream
        (void) sim;
        (void) t;
    });
}

static void sim_be_synchronize(ggml_backend_t be) {
    if (g_orig_be_iface.synchronize) {
        g_orig_be_iface.synchronize(be);
    }
    if (g_async_sim) {
        const uint64_t t = g_async_sim->record_ticket();
        g_async_sim->wait_ticket(t);
    }
}

static bool sim_be_cpy_tensor_async(ggml_backend_t /*b_src*/, ggml_backend_t /*b_dst*/, const ggml_tensor * src, ggml_tensor * dst) {
    const size_t nbytes = ggml_nbytes(src);
    void * src_ptr = src->data;
    void * dst_ptr = dst->data;
    std::vector<uint8_t> snapshot(nbytes);
    std::memcpy(snapshot.data(), src_ptr, nbytes);

    g_async_sim->enqueue([dst_ptr, snapshot = std::move(snapshot)]() {
        // Delay 45 ms to guarantee an unsynchronized host set_h_nextn_rows would finish BEFORE this async D2D write!
        std::this_thread::sleep_for(std::chrono::milliseconds(45));
        std::memcpy(dst_ptr, snapshot.data(), snapshot.size());
    });
    return true;
}

static ggml_backend_t sim_dev_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_t be = g_orig_dev_iface.init_backend(dev, params);
    g_orig_be_iface            = be->iface;
    be->iface.cpy_tensor_async = sim_be_cpy_tensor_async;
    be->iface.event_record     = sim_be_event_record;
    be->iface.event_wait       = sim_be_event_wait;
    be->iface.synchronize      = sim_be_synchronize;
    return be;
}

static void test_delayed_d2d_copy_set_state_race(llama_model * model) {
    set_env_flag("GGML_GALLOCR_PLAN_CACHE", "1");
    set_env_flag("LLAMA_MTP_DEV_STAGE",     "1");
    set_env_flag("LLAMA_MTP_SKIP_POS0",     "0");

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu_dev != nullptr);

    async_cpu_stream_sim sim;
    g_async_sim      = &sim;
    g_orig_dev_iface = cpu_dev->iface;
    cpu_dev->iface.init_backend      = sim_dev_init_backend;
    cpu_dev->iface.event_new         = sim_event_new;
    cpu_dev->iface.event_free        = sim_event_free;
    cpu_dev->iface.event_synchronize = sim_event_synchronize;

    {
        llama_context_params cparams_tgt = llama_context_default_params();
        cparams_tgt.n_ctx         = 256;
        cparams_tgt.n_batch       = 16;
        cparams_tgt.n_ubatch      = 16;
        cparams_tgt.n_seq_max     = 1;
        cparams_tgt.n_rs_seq      = 3;
        cparams_tgt.n_outputs_max = 8;
        cparams_tgt.kv_unified    = false;
        cparams_tgt.n_threads     = 1;

        llama_context_ptr ctx_tgt(llama_init_from_model(model, cparams_tgt));
        GGML_ASSERT(ctx_tgt != nullptr);

        llama_context_params cparams_dft = cparams_tgt;
        cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cparams_dft.n_rs_seq = 0;
        llama_context_ptr ctx_dft(llama_init_from_model(model, cparams_dft));
        GGML_ASSERT(ctx_dft != nullptr);

        common_params_speculative sparams;
        sparams.types                  = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        sparams.draft.ctx_tgt          = ctx_tgt.get();
        sparams.draft.ctx_dft          = ctx_dft.get();
        sparams.draft.n_max            = 2;
        sparams.draft.backend_sampling = false;

        common_speculative_ptr spec(common_speculative_init(sparams, 1));
        GGML_ASSERT(spec != nullptr);

        const int32_t n_embd_out = llama_model_n_embd_out(model);
        std::vector<float> stale_row(n_embd_out, -999.25f);
        std::vector<float> restored_row(n_embd_out);
        for (int32_t i = 0; i < n_embd_out; ++i) {
            restored_row[i] = 100.0f + 0.5f * (float) i;
        }
        std::vector<uint8_t> restored_state(n_embd_out * sizeof(float));
        std::memcpy(restored_state.data(), restored_row.data(), restored_state.size());

        // Seed row 0 with stale_row, launch delayed 45ms async D2D copy row 0 -> pending_h row 16,
        // then IMMEDIATELY restore checkpoint state (+100..+227.5) via set_state -> set_h_nextn_rows,
        // then force device readback via get_h_nextn_rows!
        GGML_ASSERT(llama_set_embeddings_nextn_rows(ctx_tgt.get(), 0, 1, stale_row.data()));
        GGML_ASSERT(llama_copy_embeddings_nextn_rows(ctx_tgt.get(), 0, 16, 1));
        common_speculative_set_state(spec.get(), 0, restored_state);

        // Wait an extra 60ms so any un-waited background D2D copy would definitely have landed, then read device row 16
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        std::vector<float> dev_readback(n_embd_out, 0.0f);
        GGML_ASSERT(llama_get_embeddings_nextn_rows(ctx_tgt.get(), 16, 1, dev_readback.data()));
        GGML_ASSERT(std::memcmp(dev_readback.data(), restored_row.data(), restored_state.size()) == 0);
    }

    cpu_dev->iface = g_orig_dev_iface;
    g_async_sim    = nullptr;
}

// Comprehensive skip_pos0 edge-case matrix:
//   - split ubatches (n_batch=32, n_ubatch=3 -> every prefill & 5-token verify/catch-up batch splits across ubatches!)
//   - 0-accepted and partial-accepted (k=1, k=2) draft rejection
//   - multi-slot sequence reuse (n_seq_max=2, cancelling/reusing seq 0 for a new turn right after draft() set drafted_pos0!)
//   - mid-generation checkpoint restore (set_state clears drafted_pos0 and reproduces clean trajectory bit-for-bit)
struct skip_pos0_edge_result {
    std::vector<llama_token>        seq0_turn1;
    std::vector<llama_token>        seq1_turn1;
    std::vector<llama_token>        seq0_turn2_reused;
    std::vector<llama_token>        seq0_post_restore;
    std::vector<float>              final_logits;
};

static skip_pos0_edge_result run_skip_pos0_edge_session(llama_model * model, bool skip_pos0) {
    set_env_flag("GGML_GALLOCR_PLAN_CACHE", "1");
    set_env_flag("LLAMA_MTP_DEV_STAGE",     "1");
    set_env_flag("LLAMA_MTP_SKIP_POS0",     skip_pos0 ? "1" : "0");

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_context_params cparams_tgt = llama_context_default_params();
    cparams_tgt.n_ctx           = 512;
    cparams_tgt.n_batch         = 32;
    cparams_tgt.n_ubatch        = 8; // splits 11-tok prefill chunks (and >4 n_keep_tail for GDN rs snapshots)
    cparams_tgt.n_seq_max       = 2;
    cparams_tgt.n_rs_seq        = 5;
    cparams_tgt.n_outputs_max   = 12;
    cparams_tgt.kv_unified      = true;
    cparams_tgt.n_threads       = 2;
    cparams_tgt.n_threads_batch = 2;

    llama_context_ptr ctx_tgt(llama_init_from_model(model, cparams_tgt));
    GGML_ASSERT(ctx_tgt != nullptr);

    llama_context_params cparams_dft = cparams_tgt;
    cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cparams_dft.n_rs_seq = 0;
    cparams_dft.n_ubatch = 2; // splits every 4/5-token MTP catch-up batch across multiple ubatches!

    llama_context_ptr ctx_dft(llama_init_from_model(model, cparams_dft));
    GGML_ASSERT(ctx_dft != nullptr);

    common_params_speculative sparams;
    sparams.types                  = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    sparams.draft.ctx_tgt          = ctx_tgt.get();
    sparams.draft.ctx_dft          = ctx_dft.get();
    sparams.draft.n_max            = 4;
    sparams.draft.n_min            = 0;
    sparams.draft.p_min            = 0.0f;
    sparams.draft.backend_sampling = false;

    common_speculative_ptr spec(common_speculative_init(sparams, 2));
    GGML_ASSERT(spec != nullptr);

    skip_pos0_edge_result res;

    auto prefill_seq = [&](llama_seq_id sid, const llama_tokens & prompt) -> llama_token {
        // Feed in 2 split caller chunks (11 + 8 = 19 tokens, each split internally into ubatches of 3!)
        for (int base = 0; base < (int) prompt.size(); base += 11) {
            const int chunk = std::min(11, (int) prompt.size() - base);
            common_batch b(ctx_tgt.get());
            for (int j = 0; j < chunk; ++j) {
                b.add(prompt[base + j], base + j, sid, base + j == (int) prompt.size() - 1);
            }
            GGML_ASSERT(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
            GGML_ASSERT(common_speculative_process(spec.get(), b));
        }
        common_speculative_begin(spec.get(), sid, prompt);
        return argmax_logits(llama_get_logits_ith(ctx_tgt.get(), -1), n_vocab);
    };

    auto step_round = [&](llama_seq_id sid, llama_tokens & hist, llama_token & sampled, int force_reject_at) {
        const llama_pos pos0 = (llama_pos) hist.size();
        llama_tokens draft;
        for (llama_seq_id s = 0; s < 2; ++s) {
            common_speculative_get_draft_params(spec.get(), s).drafting = false;
        }
        auto & dp    = common_speculative_get_draft_params(spec.get(), sid);
        dp.drafting  = true;
        dp.n_max     = 4;
        dp.pos0      = pos0;
        dp.id_last   = sampled;
        dp.prompt    = &hist;
        dp.result    = &draft;
        dp.result_q  = nullptr;
        dp.sam_allow = false;

        common_speculative_draft(spec.get());

        const bool pos0_ready = common_speculative_dft_pos0_ready(spec.get(), sid, pos0);
        if (skip_pos0) {
            GGML_ASSERT(pos0_ready);
        } else {
            GGML_ASSERT(!pos0_ready);
        }
        const llama_pos rm_dft = pos0_ready ? (pos0 + 1) : pos0;
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), sid, rm_dft, -1));

        common_batch vb(ctx_tgt.get());
        vb.add(sampled, pos0, sid, true);
        for (size_t k = 0; k < draft.size(); ++k) {
            vb.add(draft[k], pos0 + 1 + (llama_pos) k, sid, true);
        }
        GGML_ASSERT(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, vb.get()) == 0);
        GGML_ASSERT(common_speculative_process(spec.get(), vb));

        uint16_t n_acc = 0;
        for (size_t k = 0; k < draft.size(); ++k) {
            const llama_token tgt_tok = argmax_logits(llama_get_logits_ith(ctx_tgt.get(), (int32_t) k), n_vocab);
            if ((int) k == force_reject_at) {
                break;
            }
            if (tgt_tok == draft[k]) {
                n_acc++;
            } else {
                break;
            }
        }
        llama_token next_tok = argmax_logits(llama_get_logits_ith(ctx_tgt.get(), (int32_t) n_acc), n_vocab);
        if (force_reject_at >= 0 && (size_t) force_reject_at < draft.size() && (int) n_acc == force_reject_at) {
            next_tok = (llama_token) ((next_tok + 3) % n_vocab);
        }
        common_speculative_accept(spec.get(), sid, n_acc);

        hist.push_back(sampled);
        for (uint16_t k = 0; k < n_acc; ++k) {
            hist.push_back(draft[k]);
        }
        sampled = next_tok;

        const llama_pos keep_end = (llama_pos) hist.size();
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), sid, keep_end, -1));
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), sid, keep_end, -1));
    };

    // 1. Run interleaved multi-slot Turn 1 on seq 0 and seq 1 with forced 0-accept and partial-accept rejections
    llama_tokens h0(19), h1(19);
    for (int i = 0; i < 19; ++i) {
        h0[i] = (llama_token) ((i * 5 + 1) % n_vocab);
        h1[i] = (llama_token) ((i * 9 + 7) % n_vocab);
    }
    llama_token s0 = prefill_seq(0, h0);
    llama_token s1 = prefill_seq(1, h1);

    const int rejects[5] = { -1, 0, 1, 2, -1 }; // full/natural, 0-accept, 1-accept, 2-accept, natural
    for (int r = 0; r < 5; ++r) {
        step_round(0, h0, s0, rejects[r]);
        step_round(1, h1, s1, rejects[4 - r]);
    }
    res.seq0_turn1 = h0;
    res.seq0_turn1.push_back(s0);
    res.seq1_turn1 = h1;
    res.seq1_turn1.push_back(s1);

    // 2. Mid-draft slot cancellation & sequence reuse on seq 0:
    // Run draft() on seq 0 so drafted_pos0[0] becomes active, then IMMEDIATELY abort/clear seq 0 and start Turn 2!
    {
        llama_tokens aborted_draft;
        common_speculative_get_draft_params(spec.get(), 1).drafting = false;
        auto & dp0   = common_speculative_get_draft_params(spec.get(), 0);
        dp0.drafting = true;
        dp0.n_max    = 4;
        dp0.pos0     = (llama_pos) h0.size();
        dp0.id_last  = s0;
        dp0.prompt   = &h0;
        dp0.result   = &aborted_draft;
        dp0.result_q = nullptr;
        common_speculative_draft(spec.get());

        // Clear seq 0 KV/RS completely as server-context does when recycling a slot for a new request
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), 0, -1, -1));
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, -1, -1));
        // Even before begin(), dft_pos0_ready MUST report false because mem_dft no longer holds pos0!
        GGML_ASSERT(!common_speculative_dft_pos0_ready(spec.get(), 0, (llama_pos) h0.size()));
    }

    llama_tokens h0_t2(19);
    for (int i = 0; i < 19; ++i) {
        h0_t2[i] = (llama_token) ((i * 11 + 4) % n_vocab);
    }
    llama_token s0_t2 = prefill_seq(0, h0_t2);
    step_round(0, h0_t2, s0_t2, 0);  // 0-accept on reused slot
    step_round(0, h0_t2, s0_t2, -1); // normal round

    // Save full target + draft + speculative state checkpoint on seq 0 right here!
    const llama_pos ckpt_len  = (llama_pos) h0_t2.size();
    const llama_token ckpt_s0 = s0_t2;
    const llama_tokens ckpt_h = h0_t2;
    std::vector<uint8_t> tgt_seq_state(llama_state_seq_get_size(ctx_tgt.get(), 0));
    GGML_ASSERT(llama_state_seq_get_data(ctx_tgt.get(), tgt_seq_state.data(), tgt_seq_state.size(), 0) == tgt_seq_state.size());
    std::vector<uint8_t> dft_seq_state(llama_state_seq_get_size(ctx_dft.get(), 0));
    GGML_ASSERT(llama_state_seq_get_data(ctx_dft.get(), dft_seq_state.data(), dft_seq_state.size(), 0) == dft_seq_state.size());
    std::vector<uint8_t> spec_ckpt;
    GGML_ASSERT(common_speculative_get_state(spec.get(), 0, spec_ckpt));

    // Advance 3 rounds past checkpoint (and record reference trajectory from ckpt -> +3 rounds)
    for (int r = 0; r < 3; ++r) {
        step_round(0, h0_t2, s0_t2, (r == 1) ? 1 : -1);
    }
    res.seq0_turn2_reused = h0_t2;
    res.seq0_turn2_reused.push_back(s0_t2);

    // Populate drafted_pos0 at the advanced position, then restore checkpoint via set_state!
    {
        llama_tokens tmp_d;
        auto & dp0   = common_speculative_get_draft_params(spec.get(), 0);
        dp0.drafting = true;
        dp0.n_max    = 4;
        dp0.pos0     = (llama_pos) h0_t2.size();
        dp0.id_last  = s0_t2;
        dp0.prompt   = &h0_t2;
        dp0.result   = &tmp_d;
        common_speculative_draft(spec.get());

        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), 0, -1, -1));
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, -1, -1));
        GGML_ASSERT(llama_state_seq_set_data(ctx_tgt.get(), tgt_seq_state.data(), tgt_seq_state.size(), 0) == tgt_seq_state.size());
        GGML_ASSERT(llama_state_seq_set_data(ctx_dft.get(), dft_seq_state.data(), dft_seq_state.size(), 0) == dft_seq_state.size());
        common_speculative_set_state(spec.get(), 0, spec_ckpt);
        // set_state MUST clear drafted_pos0!
        GGML_ASSERT(!common_speculative_dft_pos0_ready(spec.get(), 0, ckpt_len));
        common_speculative_begin(spec.get(), 0, ckpt_h);
    }

    // Re-run the exact 3 rounds from the restored checkpoint — must reproduce seq0_turn2_reused bit-for-bit!
    llama_tokens h0_restored = ckpt_h;
    llama_token  s0_restored = ckpt_s0;
    for (int r = 0; r < 3; ++r) {
        step_round(0, h0_restored, s0_restored, (r == 1) ? 1 : -1);
    }
    res.seq0_post_restore = h0_restored;
    res.seq0_post_restore.push_back(s0_restored);
    GGML_ASSERT(res.seq0_post_restore == res.seq0_turn2_reused);

    const float * fl = llama_get_logits_ith(ctx_tgt.get(), -1);
    res.final_logits.assign(fl, fl + n_vocab);
    return res;
}

} // namespace

int main() {
    llama_backend_init();

    fprintf(stderr, "[test-r28b-mtp] building synthetic qwen4exp+mtp model...\n");
    llama_model_ptr model = build_synthetic_qwen4exp_mtp_model();

    // 1. Baseline run (all r28b flags OFF)
    const mtp_run_result base = run_mtp_session(model.get(), /*plan_cache=*/false, /*dev_stage=*/false, /*skip_pos0=*/false);
    fprintf(stderr, "[test-r28b-mtp] baseline: emitted=%zu, tgt_reallocs_same=%d (post_short=%d), dft_reallocs_diff_post_short=%d\n",
            base.emitted.size(), base.tgt_reallocs_same_total, base.tgt_reallocs_same_post_short, base.dft_reallocs_diff_post_short);

    // Baseline must reproduce the N_short -> N_full same-size realloc cascade (post_short > 0)
    if (base.tgt_reallocs_same_post_short <= 0) {
        fprintf(stderr, "FAIL: baseline did not reproduce N_short->N_full n_reallocs_same cascade (got %d)\n",
                base.tgt_reallocs_same_post_short);
        return 1;
    }

    // 2. GGML_GALLOCR_PLAN_CACHE=1 alone: must eliminate ALL post-short n_reallocs_same and stay 0-bit-diff
    const mtp_run_result cached = run_mtp_session(model.get(), /*plan_cache=*/true, /*dev_stage=*/false, /*skip_pos0=*/false);
    fprintf(stderr, "[test-r28b-mtp] plan_cache=1: tgt_reallocs_same=%d (post_short=%d)\n",
            cached.tgt_reallocs_same_total, cached.tgt_reallocs_same_post_short);
    if (cached.tgt_reallocs_same_post_short != 0) {
        fprintf(stderr, "FAIL: GGML_GALLOCR_PLAN_CACHE=1 had %d post-short same-size reallocs (expected 0)\n",
                cached.tgt_reallocs_same_post_short);
        return 1;
    }
    if (cached.emitted != base.emitted || cached.drafts_per_round != base.drafts_per_round ||
        cached.final_logits.size() != base.final_logits.size() ||
        std::memcmp(cached.final_logits.data(), base.final_logits.data(), base.final_logits.size() * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: GGML_GALLOCR_PLAN_CACHE=1 output differed from baseline\n");
        return 1;
    }

    // 3. GGML_GALLOCR_PLAN_CACHE=1 + LLAMA_MTP_DEV_STAGE=1: 0-bit-diff tokens/drafts/ckpt/logits + 0 dft topology flips
    const mtp_run_result staged = run_mtp_session(model.get(), /*plan_cache=*/true, /*dev_stage=*/true, /*skip_pos0=*/false);
    fprintf(stderr, "[test-r28b-mtp] dev_stage=1: tgt_reallocs_same_post_short=%d, dft_reallocs_diff_post_short=%d\n",
            staged.tgt_reallocs_same_post_short, staged.dft_reallocs_diff_post_short);
    if (!staged.copy_bounds_rejected) {
        fprintf(stderr, "FAIL: llama_copy_embeddings_nextn_rows failed to reject invalid/overlapping ranges\n");
        return 1;
    }
    if (staged.tgt_reallocs_same_post_short != 0 || staged.dft_reallocs_diff_post_short != 0) {
        fprintf(stderr, "FAIL: dev_stage=1 had unexpected reallocs (tgt_same=%d, dft_diff=%d)\n",
                staged.tgt_reallocs_same_post_short, staged.dft_reallocs_diff_post_short);
        return 1;
    }
    if (staged.emitted != base.emitted || staged.drafts_per_round != base.drafts_per_round ||
        staged.mid_ckpt_state != base.mid_ckpt_state ||
        std::memcmp(staged.final_logits.data(), base.final_logits.data(), base.final_logits.size() * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: LLAMA_MTP_DEV_STAGE=1 output/state/logits not bit-exact with baseline\n");
        return 1;
    }

    // 4. GGML_GALLOCR_PLAN_CACHE=1 + LLAMA_MTP_DEV_STAGE=1 + LLAMA_MTP_SKIP_POS0=1: exact parity
    const mtp_run_result skipped = run_mtp_session(model.get(), /*plan_cache=*/true, /*dev_stage=*/true, /*skip_pos0=*/true);
    fprintf(stderr, "[test-r28b-mtp] skip_pos0=1: emitted=%zu, tgt_reallocs_same_post_short=%d, dft_reallocs_diff_post_short=%d\n",
            skipped.emitted.size(), skipped.tgt_reallocs_same_post_short, skipped.dft_reallocs_diff_post_short);
    if (skipped.tgt_reallocs_same_post_short != 0 || skipped.dft_reallocs_diff_post_short != 0) {
        fprintf(stderr, "FAIL: skip_pos0=1 had unexpected reallocs (tgt_same=%d, dft_diff=%d)\n",
                skipped.tgt_reallocs_same_post_short, skipped.dft_reallocs_diff_post_short);
        return 1;
    }
    if (skipped.emitted != base.emitted || skipped.drafts_per_round != base.drafts_per_round ||
        std::memcmp(skipped.final_logits.data(), base.final_logits.data(), base.final_logits.size() * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: LLAMA_MTP_SKIP_POS0=1 output/logits differed from baseline\n");
        return 1;
    }

    // 5. Combined draft-sam,draft-mtp multi-drafter check (verifies SAM hit does NOT skip pos0 catch-up in ctx_dft!)
    const mtp_run_result sam_base = run_mtp_session(model.get(), false, false, false, /*with_sam=*/true);
    const mtp_run_result sam_r28b = run_mtp_session(model.get(), true,  true,  true,  /*with_sam=*/true);
    if (sam_r28b.emitted != sam_base.emitted || sam_r28b.drafts_per_round != sam_base.drafts_per_round ||
        std::memcmp(sam_r28b.final_logits.data(), sam_base.final_logits.data(), sam_base.final_logits.size() * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: draft-sam + draft-mtp multi-drafter parity failed under r28b flags\n");
        return 1;
    }

    // 6. Delayed async D2D copy_h_nextn_rows -> host set_state restore -> readback WAW race regression
    fprintf(stderr, "[test-r28b-mtp] running delayed D2D copy -> set_state WAW race regression...\n");
    test_delayed_d2d_copy_set_state_race(model.get());
    fprintf(stderr, "[test-r28b-mtp] WAW race regression PASSED (restored state won deterministically)!\n");

    // 7. Comprehensive skip_pos0 edge cases: split ubatches (ub=3), 0/partial rejections, 2-slot sequence reuse, ckpt restore
    fprintf(stderr, "[test-r28b-mtp] running skip_pos0 edge-case suite (split ubatch, rejections, slot reuse, set_state)...\n");
    const skip_pos0_edge_result edge_ref  = run_skip_pos0_edge_session(model.get(), /*skip_pos0=*/false);
    const skip_pos0_edge_result edge_skip = run_skip_pos0_edge_session(model.get(), /*skip_pos0=*/true);
    if (edge_skip.seq0_turn1 != edge_ref.seq0_turn1 ||
        edge_skip.seq1_turn1 != edge_ref.seq1_turn1 ||
        edge_skip.seq0_turn2_reused != edge_ref.seq0_turn2_reused ||
        edge_skip.seq0_post_restore != edge_ref.seq0_post_restore ||
        std::memcmp(edge_skip.final_logits.data(), edge_ref.final_logits.data(), edge_ref.final_logits.size() * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: skip_pos0 edge-case suite differed from reference!\n");
        return 1;
    }
    // 8. A draft cut short by the confidence threshold must not leave a rejected candidate row behind.
    set_env_flag("LLAMA_MTP_CUM_P_MIN", "0.04");
    const auto sampled = run_mtp_session(model.get(), true, false, false, false, /*draft_temp=*/1.0f);
    set_env_flag("LLAMA_MTP_CUM_P_MIN", nullptr);
    GGML_ASSERT(std::any_of(sampled.drafts_per_round.begin(), sampled.drafts_per_round.end(), [](const llama_tokens & d) {
        return !d.empty() && d.size() < 4;
    }));

    fprintf(stderr, "[test-r28b-mtp] ALL 8 R28B SUITES PASSED (0-bit-diff, 0 post-short reallocs, WAW-safe)!\n");
    llama_backend_free();
    return 0;
}
