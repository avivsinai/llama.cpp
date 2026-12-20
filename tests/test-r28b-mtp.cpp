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
#include "../src/llama-arch.h"
#include "../src/llama-ext.h"
#include "../src/llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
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
        bool with_sam = false) {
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
        auto & dp   = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting  = true;
        dp.n_max     = (round == 2) ? 0 : 4; // round 2 forces 0-draft / 1-token verify batch!
        dp.pos0      = pos0;
        dp.id_last   = sampled;
        dp.prompt    = &history;
        dp.result    = &draft;
        dp.result_q  = nullptr;
        dp.sam_allow = with_sam;

        if (dp.n_max > 0) {
            common_speculative_draft(spec.get());
        } else {
            dp.drafting = false;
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

    fprintf(stderr, "[test-r28b-mtp] ALL 5 R28B SUITES PASSED (0-bit-diff, 0 post-short reallocs)!\n");
    llama_backend_free();
    return 0;
}
