#pragma once
// run_state.h — the scratch buffers ("activations") one forward pass works in.
//
// Weights never change; these buffers hold the numbers flowing through the model.
// They are allocated ONCE, sized for the longest input you plan to run, and reused
// by every layer and every call: there is no allocation inside forward().
//
// For T tokens, dim C and MLP size H (GPT-2 small: C = 768, H = 3072):
//
//     x       [T, C]    residual stream: the running hidden state of every token
//     xn      [T, C]    LayerNorm output (input to attention / MLP / logits)
//     qkv     [T, 3C]   queries, keys, values of all heads
//     att     [heads,T] attention scores, one row per head (heads run in parallel)
//     y       [T, C]    attention output, all heads side by side
//     proj    [T, C]    output of a projection, before it's added to x
//     hidden  [T, H]    MLP hidden layer (after c_fc, then GELU in place)
//     kv      KV cache: keys and values of every layer for every position so far
//             (see kv_cache.h); this is what carries a sequence from one call to the next
//
// GPT-2 small at T = 1024: about 8.7M floats = 35 MB of buffers, plus 72 MiB of KV cache.

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <type_traits>

#include "core/tensor.h"
#include "runtime/kv_cache.h"

namespace engine {

struct RunState {
    // n_layers > 0 also allocates a KV cache for max_tokens positions. With n_layers = 0
    // there is none (for models that don't use one, such as the fakes in the tests).
    // n_heads: one row of attention scratch per head, so heads can run in parallel.
    RunState(int64_t max_tokens_, int64_t dim, int64_t hidden_dim, int64_t n_layers = 0,
             int64_t n_heads = 1)
        : max_tokens(max_tokens_),
          x(Tensor::zeros({checked(max_tokens_), dim})),
          xn(Tensor::zeros({max_tokens_, dim})),
          qkv(Tensor::zeros({max_tokens_, 3 * dim})),
          att(Tensor::zeros({n_heads, max_tokens_})),
          y(Tensor::zeros({max_tokens_, dim})),
          proj(Tensor::zeros({max_tokens_, dim})),
          hidden(Tensor::zeros({max_tokens_, hidden_dim})),
          kv(n_layers > 0 ? KvCache(n_layers, max_tokens_, dim) : KvCache()) {}

    int64_t max_tokens;  // the most positions this state can hold (one call, or a whole
                         // sequence built up call by call through the KV cache)
    Tensor x, xn, qkv, att, y, proj, hidden;
    KvCache kv;

    // Optional debugging hook: if set, forward() calls it after every transformer block
    // with the block index and the residual stream x (first T rows are valid). Used by
    // the tests to find the first layer that disagrees with PyTorch. Empty by default.
    std::function<void(int64_t layer, const float* x, int64_t T)> after_layer;

private:
    static int64_t checked(int64_t n) {
        if (n <= 0) throw std::invalid_argument("RunState: max_tokens must be positive");
        return n;
    }
};

// Compile-time checks (fail the build, not a test, if someone breaks them):
//   * RunState is move-only: it owns tens of MB of buffers (copying one by accident would be slow).
//   * Its moves are noexcept: std::vector, when it grows, prefers moves that can't throw
//     (Effective Modern C++, Item 14).
static_assert(!std::is_copy_constructible_v<RunState> && !std::is_copy_assignable_v<RunState>,
              "RunState must be move-only");
static_assert(std::is_nothrow_move_constructible_v<RunState> &&
                  std::is_nothrow_move_assignable_v<RunState>,
              "RunState moves must be noexcept");

}  // namespace engine