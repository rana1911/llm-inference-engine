#pragma once
// kv_cache.h — the key/value cache that makes generation cost one token per step.
//
// In attention, a new token's query is compared with the KEYS of every earlier token and
// mixes their VALUES. Because attention is causal, a token's k and v never change once
// computed (later tokens can't affect earlier ones). So we compute them once, store them
// here, and every later step reuses them instead of re-running the whole sequence.
//
// Layout: for every layer, one row of C floats per position, heads side by side exactly
// as in the qkv buffer (head h owns floats h*hs .. h*hs+hs-1):
//
//     k: [n_layers, max_tokens, C]        v: [n_layers, max_tokens, C]
//
// Size = 2 * n_layers * max_tokens * C * 4 bytes. GPT-2 small at the full context
// (12 layers, 1024 positions, C = 768): 2 * 12 * 1024 * 768 * 4 = 72 MiB.
//
// `length` = how many positions (0 .. length-1) hold valid k and v. forward() at
// position pos requires pos <= length (it can overwrite the end, never skip ahead) and
// sets length = pos + T afterwards. A new sequence simply starts again at pos 0.
//
// Allocated once (inside RunState) and reused: nothing is allocated per token.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "core/tensor.h"

namespace engine {

class KvCache {
public:
    KvCache() = default;  // empty: no layers (for states of models that don't use one)

    KvCache(int64_t n_layers, int64_t max_tokens, int64_t dim)
        : n_layers_(n_layers), max_tokens_(max_tokens), dim_(dim) {
        if (n_layers <= 0 || max_tokens <= 0 || dim <= 0)
            throw std::invalid_argument(
                "KvCache: n_layers, max_tokens and dim must be positive, got " +
                std::to_string(n_layers) + ", " + std::to_string(max_tokens) + ", " +
                std::to_string(dim));
        k_ = Tensor::zeros({n_layers, max_tokens, dim});
        v_ = Tensor::zeros({n_layers, max_tokens, dim});
    }

    int64_t n_layers() const { return n_layers_; }
    int64_t max_tokens() const { return max_tokens_; }
    int64_t dim() const { return dim_; }
    bool empty() const { return n_layers_ == 0; }

    // Positions 0 .. length()-1 hold valid keys and values.
    int64_t length() const { return length_; }
    void set_length(int64_t n) { length_ = n; }
    void clear() { length_ = 0; }  // start a new sequence (the memory is kept)

    // Start of layer `layer`'s rows: row p (position p) begins at  + p * dim().
    float* k(int64_t layer) { return k_.data<float>() + layer * max_tokens_ * dim_; }
    float* v(int64_t layer) { return v_.data<float>() + layer * max_tokens_ * dim_; }
    const float* k(int64_t layer) const { return k_.data<float>() + layer * max_tokens_ * dim_; }
    const float* v(int64_t layer) const { return v_.data<float>() + layer * max_tokens_ * dim_; }

    size_t bytes() const { return k_.nbytes() + v_.nbytes(); }

private:
    int64_t n_layers_ = 0, max_tokens_ = 0, dim_ = 0;
    int64_t length_ = 0;
    Tensor k_, v_;
};

// Compile-time checks: move-only (it owns tens of MB), with noexcept moves.
static_assert(!std::is_copy_constructible_v<KvCache> && !std::is_copy_assignable_v<KvCache>,
              "KvCache must be move-only");
static_assert(std::is_nothrow_move_constructible_v<KvCache> &&
                  std::is_nothrow_move_assignable_v<KvCache>,
              "KvCache moves must be noexcept");

}  // namespace engine
