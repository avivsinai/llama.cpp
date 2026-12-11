#pragma once

#include "sam-index.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sam_draft {

enum class source_kind { none, recent, prompt, json, diff_add, diff_context, cursor };

class drafter {
public:
    using tokens = std::vector<int32_t>;
    using tokenizer = std::function<tokens(const std::string &)>;
    using detokenizer = std::function<std::string(const tokens &)>;

    explicit drafter(tokenizer encode = {}, detokenizer decode = {})
        : encode_(std::move(encode)), decode_(std::move(decode)) {}

    // One instance per sequence. Reset on a new request or a context shift.
    void begin(const tokens & prompt) {
        cancel();
        prompt_decoded_ = false;
        decoded_.clear();
        prompt_size_ = prompt.size();
        for (auto & v : views_) {
            v = {};
        }
        const size_t keep = std::min(prompt_size_, prompt_limit);
        views_[0].data.assign(prompt.end() - keep, prompt.end());
    }

    // history is the verified prompt + generation, excluding the current bonus/last token.
    tokens draft(const tokens & history, int32_t last, size_t n_max) {
        const proposal prior = pending_;
        const size_t accepted = accepted_;
        cancel();
        if (n_max == 0 || history.size() < prompt_size_) {
            return {};
        }
        if (accepted >= 3 && accepted == prior.length && prior.view < views_.size() &&
                history.size() > prior.history_size &&
                history.size() - prior.history_size - 1 == accepted) {
            const auto & data = views_[prior.view].data;
            const size_t bonus = prior.start + accepted;
            if (bonus < data.size() && last == data[bonus] &&
                    history[prior.history_size] == prior.last &&
                    std::equal(data.begin() + prior.start, data.begin() + bonus,
                               history.begin() + prior.history_size + 1) &&
                    data.size() - bonus > 1) {
                return emit(prior.view, bonus + 1, std::min(n_max, size_t{5}),
                            history.size(), last, source_kind::cursor);
            }
        }

        std::array<int32_t, 64> context;
        const size_t generated = history.size() - prompt_size_;
        const size_t tail = std::min(generated, context.size() - 1);
        std::copy(history.end() - tail, history.end(), context.begin());
        context[tail] = last;
        if (!views_[0].built) {
            views_[0].index.build(views_[0].data);
            views_[0].built = true;
        }
        const size_t min_m = configured_min_match();
        const size_t count = tail + 1;
        if (count < min_m) {
            return {};
        }
        // The current suffix may overlap a previous occurrence, but never read past
        // confirmed data. The source window (including last) is at most 2,048 tokens.
        const size_t window = std::min(generated, recent_limit - 1);
        const size_t first = history.size() - window;
        size_t best_recent = 0;
        size_t next_recent = 0;
        for (size_t end = history.size(); end - first >= min_m; --end) {
            if (history[end - 1] != last) {
                continue;
            }
            const size_t limit = std::min(count, end - first);
            size_t matched = 1;
            while (matched < limit && history[end - matched - 1] == context[count - matched - 1]) {
                ++matched;
            }
            if (matched >= min_m && matched > best_recent) {
                best_recent = matched;
                next_recent = end;
                if (matched == count) {
                    break;
                }
            }
        }
        if (best_recent != 0) {
            const size_t known = history.size() - next_recent;
            const size_t draft_cap = best_recent >= min_m + 4 ? size_t{5} : size_t{3};
            const size_t n = std::min({n_max, draft_cap, known + 1});
            const size_t from_history = std::min(n, known);
            tokens result(history.begin() + next_recent, history.begin() + next_recent + from_history);
            if (n > from_history) {
                result.push_back(last);
            }
            last_source_ = source_kind::recent;
            return result;
        }

        hit best = views_[0].index.query_longest(context.data(), count);
        size_t winner = 0;
        if (best.length < count && configured_shadow_views() && configured_shadow_limit() != 0 &&
                encode_ && decode_ && !views_[0].data.empty()) {
            // Inspect only committed generated text, never the prompt or tentative draft.
            // The first byte of a clipped tail is not necessarily a line boundary.
            const tokens tail_ids(context.begin(), context.begin() + count);
            const size_t i = shadow_for_tail(decode_(tail_ids), generated < context.size());
            if (i != 0) {
                if (!views_[i].built) {
                    build_shadow(i);
                }
                const hit match = views_[i].index.query_longest(context.data(), count);
                if (match.length > best.length) {
                    best = match;
                    winner = i;
                }
            }
        }
        if (best.length < min_m) {
            return {};
        }
        constexpr source_kind sources[] = {source_kind::prompt, source_kind::json,
                                           source_kind::diff_add, source_kind::diff_context};
        return emit(winner, best.next, std::min(n_max, size_t(best.length >= min_m + 4 ? 5 : 3)),
                    history.size(), last, sources[winner]);
    }

    // The verifier reports only the accepted proposal prefix. The bonus is known
    // at the next call to draft(). The caller supplies one acceptance count per verified proposal.
    void accept(size_t n) {
        accepted_ = n <= pending_.length ? n : 0;
    }

    void cancel() {
        pending_ = {};
        accepted_ = 0;
        last_source_ = source_kind::none;
    }

    source_kind last_source() const { return last_source_; }

private:
    static constexpr size_t prompt_limit = 32768;
    static constexpr size_t recent_limit = 2048;
    static constexpr size_t default_min_match = 16;

    static size_t configured_min_match() {
        static const size_t val = []() -> size_t {
            const char * env = std::getenv("LLAMA_SAM_MIN_MATCH");
            if (env && *env) {
                const long v = std::strtol(env, nullptr, 10);
                if (v >= 4 && v <= 64) {
                    return static_cast<size_t>(v);
                }
            }
            return default_min_match;
        }();
        return val;
    }

    static size_t configured_shadow_limit() {
        static const size_t limit = []() -> size_t {
            const char * env = std::getenv("LLAMA_SAM_SHADOW_LIMIT");
            if (env && *env) {
                char * end = nullptr;
                const long value = std::strtol(env, &end, 10);
                if (*end == '\0' && value >= 0 && value <= static_cast<long>(prompt_limit)) {
                    return static_cast<size_t>(value);
                }
            }
            return 8192;
        }();
        return limit;
    }

    static bool configured_shadow_views() {
        static const bool val = []() -> bool {
            const char * env = std::getenv("LLAMA_SAM_SHADOW");
            return !(env && env[0] == '0' && env[1] == '\0');
        }();
        return val;
    }

    struct view {
        tokens data;
        sam_index index;
        bool built = false;
    };
    struct proposal {
        size_t view = 4;
        size_t start = 0;
        size_t length = 0;
        size_t history_size = 0;
        int32_t last = 0;
    };

    static std::string json_content(const std::string & text) {
        constexpr char hex[] = "0123456789abcdef";
        std::string out;
        out.reserve(text.size());
        for (unsigned char c : text) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        out += "\\u00";
                        out += hex[c >> 4];
                        out += hex[c & 15];
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
        }
        return out;
    }

    static std::string diff_lines(const std::string & text, char prefix) {
        std::string out;
        out.reserve(text.size());
        bool start = true;
        for (char c : text) {
            if (start) {
                out.push_back(prefix);
            }
            out.push_back(c);
            start = c == '\n';
        }
        return out;
    }

    // At most one eligible rendering for the current physical line. A hunk
    // marker or a changed line distinguishes diff context from indentation.
    static size_t shadow_for_tail(const std::string & text, bool starts_at_boundary) {
        size_t start = 0;
        bool diff_body = false;
        for (;;) {
            const size_t nl = text.find('\n', start);
            const bool line_start = start != 0 || starts_at_boundary;
            if (line_start && start < text.size()) {
                // A single leading "+ " or "- " is also an ordinary Markdown
                // bullet. Outside a hunk, only an unambiguous changed line
                // opens diff mode; later indented code lines then inherit it.
                const char sign = text[start];
                const char next = start + 1 < text.size() ? text[start + 1] : '\0';
                const bool body = diff_body || (next != '\0' && next != ' ' && next != '\t' &&
                        next != '\n' && next != '\r' && next != sign && !(next >= '0' && next <= '9'));
                const bool plus = sign == '+' && body && text.compare(start, 4, "+++ ") != 0;
                const bool minus = sign == '-' && body && text.compare(start, 4, "--- ") != 0;
                if (nl == std::string::npos) {
                    if (plus) return 2;
                    if (text[start] == ' ' && diff_body) return 3;
                } else if (text.compare(start, 4, "@@ -") == 0 || plus || minus) {
                    diff_body = true;
                } else if (text[start] != ' ') {
                    diff_body = false;
                }
            }
            if (nl == std::string::npos) break;
            start = nl + 1;
        }

        // A string-valued JSON member can be visible before its first escape.
        // Also recognize escaped fragments when the opening quote fell outside
        // the token window. A closing quote ends that hint.
        bool in_value = false;
        bool escaped_fragment = false;
        for (size_t pos = start; pos < text.size(); ++pos) {
            const char c = text[pos];
            if (c == '\\' && pos + 1 < text.size()) {
                const char escaped = text[++pos];
                if (std::string_view("\"\\/bfnrtu").find(escaped) != std::string_view::npos) {
                    escaped_fragment = true;
                }
            } else if (c == '"') {
                if (in_value) {
                    in_value = false;
                } else {
                    size_t before = text.find_last_not_of(" \t\r", pos == 0 ? 0 : pos - 1);
                    if (before != std::string::npos && before > start && text[before] == ':') {
                        before = text.find_last_not_of(" \t\r", before - 1);
                        in_value = before != std::string::npos && before >= start && text[before] == '"';
                    }
                }
                escaped_fragment = false;
            }
        }
        return in_value || escaped_fragment ? 1 : 0;
    }

    void build_shadow(size_t i) {
        if (!prompt_decoded_) {
            const auto & raw = views_[0].data;
            const size_t keep = std::min(raw.size(), configured_shadow_limit());
            decoded_ = keep == raw.size() ? decode_(raw) : decode_(tokens(raw.end() - keep, raw.end()));
            prompt_decoded_ = true;
        }
        // Separate indexes prevent proposals crossing a view boundary.
        const std::string text = i == 1 ? json_content(decoded_) : diff_lines(decoded_, i == 2 ? '+' : ' ');
        auto & shadow = views_[i];
        shadow.data = encode_(text);
        shadow.index.build(shadow.data);
        shadow.built = true;
        if (views_[1].built && views_[2].built && views_[3].built) {
            std::string{}.swap(decoded_);
        }
    }

    tokens emit(size_t which, size_t start, size_t cap, size_t history_size,
                int32_t last, source_kind kind) {
        const auto & data = views_[which].data;
        const size_t n = std::min(cap, data.size() - start);
        pending_ = {which, start, n, history_size, last};
        last_source_ = kind;
        return {data.begin() + start, data.begin() + start + n};
    }

    tokenizer encode_;
    detokenizer decode_;
    std::array<view, 4> views_;
    size_t prompt_size_ = 0;
    bool prompt_decoded_ = false;
    std::string decoded_;
    proposal pending_{};
    size_t accepted_ = 0;
    source_kind last_source_ = source_kind::none;
};

} // namespace sam_draft
