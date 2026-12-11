#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sam_draft {

using token = std::int32_t;

struct hit {
    std::size_t length = 0;
    std::size_t next = 0;
};

class sam_index {
public:
    void build(const std::vector<token> & source) {
        if (source.size() > (nil - 1) / 3) {
            throw std::length_error("suffix automaton source is too large");
        }
        source_size_ = static_cast<id>(source.size());
        states_.clear();
        edges_.clear();
        states_.reserve(2 * source.size() + 1);
        edges_.reserve(3 * source.size());
        std::size_t slot_count = 8;
        while (slot_count / 4 < source.size()) {
            slot_count *= 2;
        }
        slots_.assign(slot_count, nil);
        states_.emplace_back();

        id last = 0;
        for (id i = 0; i < source_size_; ++i) {
            last = extend(last, source[i], i);
        }
    }

    // Return the longest matching suffix of the last 64 tokens and the
    // source index of the token immediately following its earliest occurrence.
    hit query_longest(const token * context, std::size_t count) const {
        if (source_size_ < 2 || count == 0) {
            return {};
        }
        id state = 0;
        id length = 0;
        for (std::size_t i = count - std::min(count, std::size_t{64}); i < count; ++i) {
            id next = transition(state, context[i]);
            while (next == nil && state != 0) {
                state = states_[state].link;
                length = states_[state].length;
                next = transition(state, context[i]);
            }
            if (next != nil) {
                state = next;
                ++length;
            }
        }

        // All lengths represented by a state share the same end positions.
        // If even the first occurrence ends at EOF, try its next shorter suffix.
        while (state != 0) {
            const auto & match = states_[state];
            if (match.first_end + 1 < source_size_) {
                return {length, match.first_end + 1};
            }
            state = match.link;
            length = states_[state].length;
        }
        return {};
    }

private:
    using id = std::uint32_t;
    static constexpr id nil = std::numeric_limits<id>::max();

    struct node {
        id head = nil;
        id link = nil;
        id length = 0;
        id first_end = 0;
    };

    struct edge {
        token symbol;
        id from;
        id to;
        id sibling;
    };

    // The hash table points into a single edge array. Each state also has a
    // linked list of its edges so cloning can enumerate just its transitions.
    std::vector<node> states_;
    std::vector<edge> edges_;
    std::vector<id> slots_;
    id source_size_ = 0;

    std::size_t edge_slot(id from, token symbol) const {
        std::uint64_t hash = (std::uint64_t{from} << 32) | static_cast<std::uint32_t>(symbol);
        hash = (hash ^ (hash >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        hash = (hash ^ (hash >> 27)) * UINT64_C(0x94d049bb133111eb);
        hash ^= hash >> 31;
        const std::size_t mask = slots_.size() - 1;
        std::size_t slot = static_cast<std::size_t>(hash) & mask;
        while (slots_[slot] != nil) {
            const auto & candidate = edges_[slots_[slot]];
            if (candidate.from == from && candidate.symbol == symbol) {
                break;
            }
            slot = (slot + 1) & mask;
        }
        return slot;
    }

    id transition(id from, token symbol) const {
        const id head = states_[from].head;
        if (head == nil) {
            return nil;
        }
        const auto & first = edges_[head];
        if (first.symbol == symbol) {
            return first.to;
        }
        if (first.sibling == nil) {
            return nil;
        }
        const id index = slots_[edge_slot(from, symbol)];
        return index == nil ? nil : edges_[index].to;
    }

    void insert_edge(std::size_t slot, id from, token symbol, id to) {
        const auto index = static_cast<id>(edges_.size());
        edges_.push_back({symbol, from, to, states_[from].head});
        states_[from].head = index;
        slots_[slot] = index;
    }

    id extend(id last, token symbol, id end) {
        const auto current = static_cast<id>(states_.size());
        states_.push_back({nil, 0, states_[last].length + 1, end});
        id parent = last;
        std::size_t slot = 0;
        while (parent != nil) {
            slot = edge_slot(parent, symbol);
            if (slots_[slot] != nil) {
                break;
            }
            insert_edge(slot, parent, symbol, current);
            parent = states_[parent].link;
        }
        if (parent == nil) {
            return current;
        }

        const id target = edges_[slots_[slot]].to;
        const id length = states_[parent].length + 1;
        if (length == states_[target].length) {
            states_[current].link = target;
            return current;
        }

        const auto clone = static_cast<id>(states_.size());
        states_.push_back({nil, states_[target].link, length, states_[target].first_end});
        for (id index = states_[target].head; index != nil; index = edges_[index].sibling) {
            const auto copied = edges_[index];
            insert_edge(edge_slot(clone, copied.symbol), clone, copied.symbol, copied.to);
        }
        while (parent != nil) {
            slot = edge_slot(parent, symbol);
            const id index = slots_[slot];
            if (index == nil || edges_[index].to != target) {
                break;
            }
            edges_[index].to = clone;
            parent = states_[parent].link;
        }
        states_[target].link = clone;
        states_[current].link = clone;
        return current;
    }
};

} // namespace sam_draft
