#include "common/speculative-sam.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using token = int32_t;
using tokens = std::vector<token>;
using sam_draft::drafter;
using sam_draft::sam_index;
using sam_draft::source_kind;

static void require(bool condition, const char * description) {
    if (!condition) {
        std::cerr << "FAIL: " << description << '\n';
        std::exit(1);
    }
}

static tokens tokenize(const std::string & text) {
    return tokens(text.begin(), text.end());
}

static std::string detokenize(const tokens & input) {
    return std::string(input.begin(), input.end());
}

static void append(tokens & destination, const tokens & suffix) {
    destination.insert(destination.end(), suffix.begin(), suffix.end());
}

static tokens predict(drafter & model, tokens prefix, size_t budget) {
    const token last = prefix.back();
    prefix.pop_back();
    return model.draft(prefix, last, budget);
}

static void expect(drafter & model, const std::string & prompt, const std::string & prefix, size_t budget,
                   const std::string & expected, source_kind source, const char * description) {
    tokens sequence = tokenize(prompt + prefix);
    const tokens result = predict(model, std::move(sequence), budget);
    if (result != tokenize(expected) || model.last_source() != source) {
        std::cerr << "FAIL: " << description << " [source=" << static_cast<int>(model.last_source())
                  << ", draft=" << detokenize(result) << "]\n";
        std::exit(1);
    }
}

static void test_index() {
    std::mt19937 random(1701);
    const tokens empty;
    sam_index index;
    index.build(empty);
    const token probe = 42;
    require(index.query_longest(&probe, 1).length == 0, "empty SAM has no match");

    for (size_t trial = 0; trial < 300; ++trial) {
        const size_t size = 1 + random() % 100;
        const size_t alphabet = 2 + random() % 13;
        tokens data(size);
        for (token & id : data) {
            id = static_cast<token>(random() % alphabet) - 3;
        }
        index.build(data);
        for (size_t query_id = 0; query_id < 70; ++query_id) {
            tokens query(1 + random() % 95);
            for (token & id : query) {
                id = static_cast<token>(random() % alphabet) - 3;
            }
            if (query_id % 2 == 0) {
                const size_t end = 1 + random() % size;
                const size_t length = std::min(query.size(), end);
                std::copy_n(data.begin() + end - length, length, query.end() - length);
            }
            size_t best = 0;
            size_t first_next = 0;
            for (size_t next = 1; next < size; ++next) {
                size_t length = 0;
                while (length < next && length < std::min(query.size(), size_t{64}) &&
                       data[next - length - 1] == query[query.size() - length - 1]) {
                    ++length;
                }
                if (length > best) {
                    best = length;
                    first_next = next;
                }
            }
            const auto hit = index.query_longest(query.data(), query.size());
            require(hit.length == best, "SAM longest continuable suffix agrees with brute force");
            if (best != 0) {
                require(hit.next == first_next, "SAM continuation follows the earliest longest match");
            }
        }
    }

    tokens large(32768);
    for (size_t i = 0; i < large.size(); ++i) {
        large[i] = static_cast<token>(2'000'000'000 - i);
    }
    index.build(large);
    const auto first = index.query_longest(large.data(), 17);
    const auto capped = index.query_longest(large.data(), 256);
    const auto tail = index.query_longest(large.data() + large.size() - 18, 17);
    require(first.length == 17 && first.next == 17, "32768-token SAM keeps prompt start");
    require(capped.length == 64 && capped.next == 256, "index query uses only its last 64 tokens");
    require(tail.length == 17 && tail.next == large.size() - 1, "32768-token SAM keeps prompt tail");
    require(index.query_longest(large.data() + large.size() - 1, 1).length == 0,
            "unique final token has no continuation");
}

static void test_match_threshold(size_t minimum) {
    const std::string anchor = "unique_sequence_of_bytes_for_threshold";
    const std::string prompt = anchor + "[123456789]";
    const auto suffix = [&](size_t length) { return anchor.substr(anchor.size() - length); };
    drafter model;
    model.begin(tokenize(prompt));
    expect(model, prompt, "?" + suffix(minimum - 1), 12, "", source_kind::none, "one below minimum skips the draft");
    expect(model, prompt, suffix(minimum), 12, "[12", source_kind::prompt, "minimum match emits three tokens");
    model.accept(3);
    expect(model, prompt, suffix(minimum) + "[123", 12, "45678", source_kind::cursor,
           "full acceptance promotes a three-token draft");
    expect(model, prompt, suffix(minimum + 3), 12, "[12", source_kind::prompt, "minimum plus three emits three tokens");
    expect(model, prompt, suffix(minimum + 4), 12, "[1234", source_kind::prompt, "minimum plus four emits five tokens");
}

static void test_drafter() {
    const std::string raw = "namespace sample {\n  int instantiate_session_decoder";
    const std::string json = "namespace replica {\\n  int decode_status_message";
    const std::string plus = "+namespace worker {\n+  int configured_workspace_sweep";
    const std::string context = "@@ -1 +1 @@\n namespace tracker {\n   int find_workspace_target";
    const std::string no_match = "ZXQ_7781|YKG_6893|FPM_9502|QWV_0021|";
    const std::string prompt =
        "Edit the following files.\n"
        "src/raw.cpp\n" + raw + "(int lhs, int rhs) { return lhs + rhs; }\n" +
        "src/json.cpp\nnamespace replica {\n  int decode_status_message(int code) { return code; }\n"
        "src/worker.cpp\nnamespace worker {\n  int configured_workspace_sweep(float f) { return f > 0; }\n"
        "src/tracker.cpp\nnamespace tracker {\n  int find_workspace_target(char c) { return c; }\n";

    drafter model(tokenize, detokenize);
    model.begin(tokenize(prompt));
    expect(model, prompt, raw, 12, "(int ", source_kind::prompt, "raw file continuation");
    expect(model, prompt, json, 12, "(int ", source_kind::json, "JSON escaped newline continuation");
    expect(model, prompt, plus, 12, "(floa", source_kind::diff_add, "unified-diff additions across lines");
    expect(model, prompt, context, 12, "(char", source_kind::diff_context, "unified-diff context across lines");

    expect(model, prompt, raw, 12, "(int ", source_kind::prompt, "cursor anchor");
    model.accept(5);
    expect(model, prompt, raw + "(int l", 12, "hs, i", source_kind::cursor,
           "cursor continues after five accepted tokens and matching bonus");
    model.cancel();

    expect(model, prompt, raw, 12, "(int ", source_kind::prompt, "cursor anchor before bonus mismatch");
    model.accept(5);
    expect(model, prompt, raw + "(int ?", 12, "", source_kind::none, "mismatching bonus drops cursor");
    expect(model, prompt, json, 12, "(int ", source_kind::json, "source selection resumes after mismatching bonus");

    expect(model, prompt, raw, 12, "(int ", source_kind::prompt, "cursor anchor before altered history");
    model.accept(5);
    const tokens changed = predict(model, tokenize(prompt + raw + "(in? l"), 12);
    require(model.last_source() != source_kind::cursor && changed != tokenize("hs, i"),
            "matching bonus cannot lock a cursor over changed accepted history");

    expect(model, prompt, raw, 12, "(int ", source_kind::prompt, "cursor anchor before short acceptance");
    model.accept(4);
    expect(model, prompt, raw + "(int ", 12, "lhs, ", source_kind::prompt, "four of five accepted tokens leave the cursor unlocked");

    expect(model, prompt, raw, 3, "(in", source_kind::prompt, "three-token cursor anchor");
    model.accept(3);
    expect(model, prompt, raw + "(int", 12, " lhs,", source_kind::cursor, "accepting all three tokens locks the cursor");

    expect(model, prompt, raw, 2, "(i", source_kind::prompt, "two-token cursor anchor");
    model.accept(2);
    expect(model, prompt, raw + "(in", 12, "t lhs", source_kind::prompt, "accepting two tokens leaves the cursor unlocked");

    expect(model, prompt, raw, 12, "(int ", source_kind::prompt, "cursor anchor before explicit cancel");
    model.accept(5);
    model.cancel();
    expect(model, prompt, raw + "(int l", 12, "hs, i", source_kind::prompt, "cancel discards a pending cursor");

    const std::string recent = raw + "(double locally_chosen)\n//next output\n" + raw;
    expect(model, prompt, recent, 12, "(doub", source_kind::recent, "recent committed text wins over prompt SAM");
    expect(model, prompt, recent, 3, "(do", source_kind::recent, "recent draft respects caller budget");
    expect(model, prompt, raw, 0, "", source_kind::none, "zero budget leaves draft empty");
    expect(model, prompt, no_match, 12, "", source_kind::none, "no match leaves draft empty for ordinary decode");
    expect(model, prompt, json, 2, "(i", source_kind::json, "SAM draft respects caller budget");
    const std::string expired_recent = raw + "(double locally_chosen)\n" + std::string(2048, '#') + raw;
    expect(model, prompt, expired_recent, 12, "(int ", source_kind::prompt, "recent does not read outside its token window");

    const std::string final = "static auto exclusively_final_anchor =";
    const std::string final_prompt = final + " 7";
    model.begin(tokenize(final_prompt));
    expect(model, final_prompt, final, 12, " 7", source_kind::prompt, "prompt-relative draft stops at end of source");
    expect(model, final_prompt, final + " 7", 12, "", source_kind::none, "end of source has no speculative continuation");

    model.begin(tokenize(prompt));
    expect(model, prompt, raw, 12, "(int ", source_kind::prompt, "cursor anchor before context replacement");
    model.accept(5);
    model.begin(tokenize(final_prompt));
    expect(model, final_prompt, final, 12, " 7", source_kind::prompt, "begin discards prior request source and pending cursor");

    const std::string oversized = raw + "(int lhs, int rhs)\n" + std::string(32768, '#') + final_prompt;
    model.begin(tokenize(oversized));
    expect(model, oversized, raw, 12, "", source_kind::none, "prompt indexes only its final 32768 tokens");
    expect(model, oversized, final, 12, " 7", source_kind::prompt, "bounded prompt retains its latest tokens");

    drafter raw_only;
    raw_only.begin(tokenize(prompt));
    expect(raw_only, prompt, raw, 12, "(int ", source_kind::prompt, "raw mode does not require callbacks");
    expect(raw_only, prompt, json, 12, "(int ", source_kind::prompt, "raw mode tolerates shorter matches with no shadows");

    const std::string escaped = "const char * const device_path = ";
    const std::string escape_prompt = escaped + R"("C:\\Users";)" + "\n";
    model.begin(tokenize(escape_prompt));
    expect(model, escape_prompt, escaped + R"(\"C:)", 12, R"(\\\\U)", source_kind::json,
           "JSON shadow emits escaped backslashes after an escaped quote");
}

static void test_lazy_shadows(bool disabled) {
    const std::string prompt = "namespace deferred {\n  int calculate_score(int value) { return value; }\n}\n";
    const std::string raw = "namespace deferred {\n  int calculate_score";
    const std::string json = "{\"patch\":\"namespace deferred {\\n  int calculate_score";
    const std::string plus = "+namespace deferred {\n+  int calculate_score";
    const std::string context = "@@ -1,3 +1,3 @@\n namespace deferred {\n   int calculate_score";
    const std::string miss = "XZQ_1946|YKG_6893|";
    const tokens prompt_tokens = tokenize(prompt);
    size_t prompt_decodes = 0;
    size_t tail_decodes = 0;
    std::vector<std::string> retokenized;
    drafter model(
        [&](const std::string & text) {
            retokenized.push_back(text);
            return tokenize(text);
        },
        [&](const tokens & ids) {
            if (ids == prompt_tokens) {
                ++prompt_decodes;
            } else {
                require(ids.size() <= 64, "shadow hints decode at most 64 generated tokens");
                ++tail_decodes;
            }
            return detokenize(ids);
        });

    model.begin(prompt_tokens);
    expect(model, prompt, "int", 12, "", source_kind::none, "insufficient generated context skips shadows");
    expect(model, prompt, raw, 12, "(int ", source_kind::prompt, "full raw match skips shadows");
    require(prompt_decodes == 0 && tail_decodes == 0 && retokenized.empty(),
            "short history and full raw matches skip both callbacks");
    expect(model, prompt, miss, 12, "", source_kind::none, "ordinary prose miss");
    expect(model, prompt, "    " + miss, 12, "", source_kind::none, "indented code miss");
    expect(model, prompt, "prose + " + miss, 12, "", source_kind::none, "mid-line plus is ordinary prose");
    expect(model, prompt, std::string(128, 'X') + "+" + "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ|", 12, "", source_kind::none,
           "clipped generated text does not create a line start");
    expect(model, prompt, R"({"file":"main.cpp","line":123,"dry_run":true})", 12, "", source_kind::none, "simple tool arguments miss");
    expect(model, prompt, "- feature request\n  indented continuation", 12, "", source_kind::none, "Markdown bullet and continuation");
    expect(model, prompt, "+ item with ordinary prose", 12, "", source_kind::none, "Markdown plus bullet");
    require(prompt_decodes == 0 && retokenized.empty(), "ordinary misses do not construct shadows");

    if (disabled) {
        expect(model, prompt, json, 12, "(int ", source_kind::prompt, "disabled JSON shadow falls back to raw");
        expect(model, prompt, plus, 12, "(int ", source_kind::prompt, "disabled diff addition shadow falls back to raw");
        expect(model, prompt, context, 12, "(int ", source_kind::prompt, "disabled diff context shadow falls back to raw");
        require(prompt_decodes == 0 && tail_decodes == 0 && retokenized.empty(),
                "disabled shadows invoke neither callback");
        return;
    }

    expect(model, prompt, plus, 12, "(int ", source_kind::diff_add, "diff addition can build before JSON");
    require(prompt_decodes == 1 && retokenized.size() == 1 && retokenized[0].find(plus) == 0,
            "diff addition builds only its own view");
    expect(model, prompt, context, 12, "(int ", source_kind::diff_context, "hunk context can build before JSON");
    require(prompt_decodes == 1 && retokenized.size() == 2 &&
                retokenized[1].find(" namespace deferred {\n   int calculate_score") == 0,
            "diff context builds independently and reuses the decoded prompt");
    expect(model, prompt, json, 12, "(int ", source_kind::json, "JSON view can build after both diff views");
    require(prompt_decodes == 1 && retokenized.size() == 3 &&
                retokenized[2].find("namespace deferred {\\n  int calculate_score") == 0,
            "JSON builds independently and reuses the decoded prompt");
    expect(model, prompt, plus, 12, "(int ", source_kind::diff_add, "warm diff addition uses its existing view");
    expect(model, prompt, context, 12, "(int ", source_kind::diff_context, "warm diff context uses its existing view");
    expect(model, prompt, "+// updated\n namespace deferred {\n   int calculate_score", 12,
           "(int ", source_kind::diff_context, "an explicit preceding diff line makes context eligible");
    expect(model, prompt, json, 12, "(int ", source_kind::json, "warm JSON uses its existing view");
    require(prompt_decodes == 1 && retokenized.size() == 3, "warm drafts never decode or retokenize the prompt again");

    retokenized.clear();
    model.begin(prompt_tokens);
    expect(model, prompt, R"({"patch":"XZQ_1946|)", 12, "", source_kind::none,
           "an open JSON string value is eligible before it contains an escape");
    require(prompt_decodes == 2 && retokenized.size() == 1 &&
                retokenized[0].find("namespace deferred {\\n  int calculate_score") == 0,
            "a new request with a JSON string value builds only the JSON view");
}

static void test_shadow_window(size_t limit) {
    const std::string old = "unique function_before_limit\nshort";
    const std::string middle = "middle window type declaration\nshort";
    const std::string recent = "final locally defined variable\nshort";
    const std::string prompt = std::string(32768, '~') + old + "(old)\n" + std::string(8192, '#') +
        middle + "(middle)\n" + std::string(512, '%') + recent + "(recent)\n";
    const tokens expected_tail = tokenize(prompt.substr(prompt.size() - limit));
    size_t prompt_decodes = 0;
    size_t encodes = 0;
    drafter model(
        [&](const std::string & text) {
            ++encodes;
            return tokenize(text);
        },
        [&](const tokens & ids) {
            if (ids.size() > 64) {
                require(ids == expected_tail, "shadow decodes exactly the configured prompt tail");
                ++prompt_decodes;
            }
            return detokenize(ids);
        });
    model.begin(tokenize(prompt));
    expect(model, prompt, old, 12, "(old)", source_kind::prompt, "raw SAM can still match outside the default shadow window");

    const auto check_json = [&](const std::string & raw, bool in_window, const std::string & expected, const char * label) {
        std::string json = raw;
        json.replace(json.find('\n'), 1, "\\n");
        expect(model, prompt, json, 12, in_window ? expected : "", in_window ? source_kind::json : source_kind::none, label);
    };
    check_json(old, limit == 32768, "(old)", "old JSON match requires the full raw-sized shadow window");
    check_json(middle, limit >= 8192, "(midd", "middle JSON match requires the default shadow window or larger");
    check_json(recent, limit > 0, "(rece", "recent JSON match only requires a small enabled shadow window");
    require(prompt_decodes == (limit == 0 ? 0 : 1) && encodes == prompt_decodes,
            "each request decodes and encodes its JSON shadow window at most once");
}

static std::string code_prompt(size_t target_size) {
    std::string code;
    for (size_t i = 0; code.size() < target_size; ++i) {
        const std::string id = std::to_string(i);
        code += "// src/unit_" + id + ".cpp\n"
            "namespace unit_" + id + " {\n"
            "  int normalize_record(int status) {\n"
            "    return status == " + id + " ? 0 : status;\n"
            "  }\n}\n"
            "TEST_CASE(normalize_" + id + ") {\n"
            "  CHECK(normalize_record(" + id + ") == 0);\n"
            "}\n";
    }
    code.resize(target_size);
    return code;
}

template<class Operation>
static double elapsed_us(Operation operation) {
    const auto begin = std::chrono::steady_clock::now();
    operation();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count();
}

static void benchmark() {
    constexpr size_t size = 32768;
    const tokens prompt = tokenize(code_prompt(size));
    const tokens json_match = tokenize("namespace unit_130 {\\n  int normalize_record(int status)");
    const tokens json_proposal = tokenize(R"( {\n )");
    tokens json_history = prompt;
    append(json_history, json_match);
    const token json_last = json_history.back();
    json_history.pop_back();

    tokens warm_history = prompt;
    append(warm_history, tokenize(std::string(2048, '~')));
    append(warm_history, json_match);
    warm_history.pop_back();

    tokens miss_history = prompt;
    append(miss_history, tokenize("XZQ_1946"));
    constexpr token miss_last = '|';
    constexpr size_t builds = 20;
    constexpr size_t steps = 50000;
    size_t checksum = 0;

    std::vector<double> raw_builds;
    for (size_t run = 0; run < builds; ++run) {
        sam_index index;
        raw_builds.push_back(elapsed_us([&] { index.build(prompt); }));
        const auto hit = index.query_longest(prompt.data(), 35);
        require(hit.length != 0, "raw SAM benchmark exercised populated index");
        checksum += hit.length;
    }

    std::vector<double> json_builds;
    std::vector<double> miss_builds;
    std::vector<double> warm_steps;
    for (size_t run = 0; run < builds; ++run) {
        size_t retokenizations = 0;
        const auto encode = [&](const std::string & text) {
            ++retokenizations;
            return tokenize(text);
        };
        {
            drafter json_only(encode, detokenize);
            tokens result;
            json_builds.push_back(elapsed_us([&] {
                json_only.begin(prompt);
                result = json_only.draft(json_history, json_last, 12);
            }));
            require(retokenizations == 1 && result == json_proposal && json_only.last_source() == source_kind::json,
                    "cold full JSON match constructs only the JSON shadow");
            checksum += result.size();
        }

        retokenizations = 0;
        drafter model(encode, detokenize);
        tokens result;
        miss_builds.push_back(elapsed_us([&] {
            model.begin(prompt);
            result = model.draft(miss_history, miss_last, 12);
        }));
        require(retokenizations == 0 && result.empty() && model.last_source() == source_kind::none,
                "cold ordinary miss skips all shadows");

        if (run < 5) {
            require(model.draft(warm_history, json_last, 12) == json_proposal && model.last_source() == source_kind::json,
                    "warm benchmark selects a JSON shadow");
            model.cancel();
            warm_steps.push_back(elapsed_us([&] {
                for (size_t step = 0; step < steps; ++step) {
                    checksum += model.draft(warm_history, json_last, 12).size();
                    model.cancel();
                }
            }) / steps);
            require(retokenizations == 1, "warm benchmark reuses the JSON shadow");
        }
    }

    const auto median = [](std::vector<double> samples) {
        std::sort(samples.begin(), samples.end());
        const size_t mid = samples.size() / 2;
        return (samples[mid] + samples[(samples.size() - 1) / 2]) / 2;
    };
    std::cout << "code fixture: " << size << " byte tokens, " << builds << " builds per workload\n"
              << "raw SAM build median: " << median(raw_builds) / 1000 << " ms\n"
              << "cold begin + first JSON hit (one shadow) median: " << median(json_builds) / 1000 << " ms\n"
              << "cold begin + ordinary miss (no shadows) median: " << median(miss_builds) / 1000 << " ms\n"
              << "warm JSON draft + cancel (2048-token recent window) median: " << median(warm_steps) << " us/step"
              << " (5 x " << steps << " steps, checksum " << checksum << ")\n";
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--bench") {
        benchmark();
    } else if (argc == 2 && std::string(argv[1]) == "--no-shadows") {
        require(setenv("LLAMA_SAM_SHADOW", "0", 1) == 0, "disable shadows before constructing drafts");
        test_lazy_shadows(true);
        std::cout << "SAM disabled-shadow test passed\n";
    } else if (argc == 2 && std::string(argv[1]) == "--min-match-8") {
        require(setenv("LLAMA_SAM_MIN_MATCH", "8", 1) == 0, "configure the minimum in a separate process");
        test_match_threshold(8);
        std::cout << "SAM minimum override tests passed\n";
    } else if (argc == 4 && std::string(argv[1]) == "--shadow-limit") {
        require(setenv("LLAMA_SAM_SHADOW_LIMIT", argv[2], 1) == 0, "configure the shadow window in a separate process");
        test_shadow_window(static_cast<size_t>(std::stoul(argv[3])));
        std::cout << "SAM shadow window tests passed\n";
    } else {
        test_index();
        test_match_threshold(16);
        test_shadow_window(8192);
        test_drafter();
        test_lazy_shadows(false);
        std::cout << "SAM oracle and drafter tests passed\n";
    }
}
