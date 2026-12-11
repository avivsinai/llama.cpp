// Include "speculative-sam.h" with the other headers in speculative.cpp.
// Include this file after the definition of common_speculative_impl.
//
// Target: 54a0520d502b41c9b77934b1afaff089449486f8 (yedid r19 / r20 base).

struct common_speculative_impl_draft_sam final : public common_speculative_impl {
    struct sequence {
        sam_draft::drafter sam;
        llama_tokens proposal;
        llama_pos anchor_pos = -1;
        llama_token anchor = LLAMA_TOKEN_NULL;
        size_t verified_prefix = 0;
        bool saw_anchor = false;

        explicit sequence(const llama_vocab * vocab)
            : sam(
                [vocab](const std::string & text) { return common_tokenize(vocab, text, false, false); },
                [vocab](const llama_tokens & ids) { return common_detokenize(vocab, ids, false); }) {}

        void clear_proposal() {
            proposal.clear();
            anchor_pos = -1;
            anchor = LLAMA_TOKEN_NULL;
            verified_prefix = 0;
            saw_anchor = false;
        }
    };

    std::vector<sequence> sequences;

    common_speculative_impl_draft_sam(const llama_vocab * vocab, uint32_t n_seq, int32_t n_max)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SAM, n_seq, n_max) {
        GGML_ASSERT(vocab != nullptr);
        sequences.reserve(n_seq);
        for (uint32_t i = 0; i < n_seq; ++i) {
            sequences.emplace_back(vocab);
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & seq = sequences.at(seq_id);
        seq.clear_proposal();
        seq.sam.begin(prompt);
    }

    void on_context_shift(llama_seq_id seq_id, const llama_tokens & prompt) override {
        begin(seq_id, prompt);
    }

    bool process(const common_batch & batch) override {
        for (const auto & token : batch.tokens) {
            if (token.seq_id < 0 || static_cast<size_t>(token.seq_id) >= sequences.size()) {
                continue;
            }

            auto & seq = sequences[token.seq_id];
            if (seq.proposal.empty()) {
                continue;
            }

            // Both initial verification and checkpoint replay decode the anchor.
            // Replay may decode a verifier replacement after its accepted prefix.
            // Only remember the prefix matching the original SAM proposal.
            const auto pos = static_cast<int64_t>(token.pos[0]);
            if (pos == seq.anchor_pos) {
                seq.saw_anchor = token.id == seq.anchor;
                seq.verified_prefix = 0;
                continue;
            }

            if (seq.saw_anchor && seq.verified_prefix < seq.proposal.size() &&
                    pos == static_cast<int64_t>(seq.anchor_pos) + 1 + static_cast<int64_t>(seq.verified_prefix) &&
                    token.id == seq.proposal[seq.verified_prefix]) {
                ++seq.verified_prefix;
            }
        }
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        for (size_t seq_id = 0; seq_id < dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            auto & seq = sequences[seq_id];
            if (!seq.proposal.empty()) {
                seq.sam.cancel();
                seq.clear_proposal();
            }

            const int32_t cap = dp.n_max < 0 ? n_max : std::min(n_max, dp.n_max);
            // This implementation uses token positions in a contiguous text-only prefix.
            if (cap <= 0 || !dp.sam_allow || dp.id_last < 0 || dp.pos0 < 0 ||
                    static_cast<size_t>(dp.pos0) != dp.prompt->size()) {
                seq.sam.cancel();
                continue;
            }

            // The target's previous correction/bonus is id_last. The prefix also
            // catches up plain decoding, MTP rounds, and context shifts.
            *dp.result = seq.sam.draft(*dp.prompt, dp.id_last, static_cast<size_t>(cap));
            if (dp.result->empty()) {
                continue; // preserve drafting and result_q so MTP can try this sequence
            }

            seq.proposal = *dp.result;
            seq.anchor_pos = dp.pos0;
            seq.anchor = dp.id_last;
            if (dp.result_q) {
                dp.result_q->clear(); // SAM supplies token IDs; use the target's sample-and-match verifier
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        auto & seq = sequences.at(seq_id);

        if (is_other || !seq.saw_anchor || seq.proposal.empty()) {
            seq.sam.cancel();
        } else {
            seq.sam.accept(std::min<size_t>(n_accepted, seq.verified_prefix));
        }
        seq.clear_proposal();
    }

    // The canonical prefix and begin() rebuild SAM after slot/cache reuse.
    // Inherit get_state()/set_state() so MTP owns the speculative checkpoint data.
};
