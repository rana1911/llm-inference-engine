#pragma once
// gpt2.h — GPT-2 (any size) running on llm-engine's ops.
//
// Loading (constructor), once:
//   1. read config.json                     -> how many layers, dim, heads, ...
//   2. map model.safetensors                -> all weights, zero-copy
//   3. look up every weight by name and check its shape against the config,
//      keeping a raw pointer to each        -> forward() never searches or checks again
//
// forward(tokens, pos, ...), every call, for new tokens t = 0..T-1 at positions pos+t:
//     x = wte[token] + wpe[pos + t]                        embeddings      [T, C]
//     for each of the n_layers blocks:
//         qkv = c_attn( ln_1(x) );  store k, v in the KV cache at pos .. pos+T-1
//         x = x + c_proj( attention(q vs. cached k, v of positions 0 .. pos+t) )
//         x = x + mlp_proj( gelu( c_fc( ln_2(x) ) ) )
//     logits = ln_f(x) @ wte^T                             output layer    [T, V]
// Prefill = the prompt at pos 0; then each generated token alone (T = 1) at its position.
//
// Weight names: the original GPT-2 file uses "h.0.ln_1.weight"; files saved by
// transformers' save_pretrained use "transformer.h.0.ln_1.weight". Both are accepted.
// Unused tensors in the file (e.g. the stored causal masks "h.N.attn.bias") are ignored.

#include <cstdint>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "core/tensor.h"
#include "loader/config.h"
#include "loader/safetensors.h"
#include "model/model.h"
#include "quant/quantize.h"
#include "runtime/run_state.h"
#include "runtime/thread_pool.h"

namespace engine {

class ModelLoadError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class Gpt2 final : public Model {
public:
    // A directory containing config.json and model.safetensors (e.g. "models/gpt2").
    explicit Gpt2(const std::string& model_dir);
    Gpt2(const std::string& config_path, const std::string& weights_path);

    // Move-only (it owns the mapped weights file). Moving keeps every weight pointer
    // valid: the mapping and any owned copies don't change address.
    Gpt2(Gpt2&&) noexcept = default;
    Gpt2& operator=(Gpt2&&) noexcept = default;
    Gpt2(const Gpt2&) = delete;
    Gpt2& operator=(const Gpt2&) = delete;

    const ModelConfig& config() const override { return cfg_; }
    RunState make_run_state(int64_t max_tokens = 0) const override;
    void forward(std::span<const int32_t> tokens, int64_t pos, RunState& state,
                 std::span<float> logits) const override;
    using Model::forward;  // keep forward(tokens, state, logits) visible (= pos 0)

    // Run matmuls and attention heads on this pool's threads (Day 20); nullptr = one
    // thread. The pool must outlive every forward() call. Results are bit-identical
    // for any number of threads.
    void set_thread_pool(ThreadPool* pool) { pool_ = pool; }

    // Store the matmul weights as int8 from now on (Day 27): the 4 per layer, with a scale
    // per output column, and the output layer, with a scale per hidden dimension. Decoding reads every weight once
    // per token, so it then reads about 124 MB instead of 494 MB. Embeddings, biases and
    // LayerNorm stay float. Takes about a second; call it once, before generating.
    void quantize_int8();
    bool is_int8() const { return !q_layers_.empty(); }

    // "" or "transformer." — which naming style the weights file uses.
    const std::string& weight_prefix() const { return prefix_; }
    const SafeTensors& weights_file() const { return file_; }

private:
    // Pointers to one block's weights. Shapes (C = dim, H = hidden_dim):
    struct LayerWeights {
        const float* ln_1_w;       // [C]
        const float* ln_1_b;       // [C]
        const float* c_attn_w;     // [C, 3C]   Q, K, V for all heads
        const float* c_attn_b;     // [3C]
        const float* attn_proj_w;  // [C, C]    attention output projection
        const float* attn_proj_b;  // [C]
        const float* ln_2_w;       // [C]
        const float* ln_2_b;       // [C]
        const float* c_fc_w;       // [C, H]    MLP up
        const float* c_fc_b;       // [H]
        const float* mlp_proj_w;   // [H, C]    MLP down
        const float* mlp_proj_b;   // [C]
    };

    void load_weights();
    // Find a tensor, check its shape, return its data as F32.
    const float* weight(const std::string& name, std::initializer_list<int64_t> shape,
                        bool use_prefix = true);

    ModelConfig cfg_;
    SafeTensors file_;
    std::string prefix_;
    std::vector<Tensor> converted_;  // F32 copies of any F16/BF16 weights (GPT-2: none)

    const float* wte_ = nullptr;      // [V, C]  token embeddings
    const float* wpe_ = nullptr;      // [P, C]  position embeddings
    const float* ln_f_w_ = nullptr;   // [C]
    const float* ln_f_b_ = nullptr;   // [C]
    const float* lm_head_ = nullptr;  // [V, C]  = wte_ when embeddings are tied (GPT-2)
    ThreadPool* pool_ = nullptr;      // not owned
    std::vector<LayerWeights> layers_;

    // int8 copies of the matmul weights, after quantize_int8() (empty before).
    struct LayerInt8 {
        quant::Int8Matrix c_attn, attn_proj, c_fc, mlp_proj;
    };
    std::vector<LayerInt8> q_layers_;
    quant::Int8Matrix q_lm_head_;
};

// Compile-time checks (fail the build, not a test, if someone breaks them):
//   * Gpt2 is move-only: it owns the weights and holds pointers into them.
//   * Its moves are noexcept: std::vector, when it grows, prefers moves that can't throw
//     (Effective Modern C++, Item 14).
static_assert(!std::is_copy_constructible_v<Gpt2> && !std::is_copy_assignable_v<Gpt2>,
              "Gpt2 must be move-only");
static_assert(std::is_nothrow_move_constructible_v<Gpt2> &&
                  std::is_nothrow_move_assignable_v<Gpt2>,
              "Gpt2 moves must be noexcept");

}  // namespace engine