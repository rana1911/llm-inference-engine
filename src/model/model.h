#pragma once
// model.h — the interface every model in llm-engine implements.
//
// The rest of the engine (the generator, the CLI, benchmarks) only talks to a Model,
// so GPT-2 now and the Llama-style SmolLM2 in week 6 plug into the same code.
//
// Usage:
//     Gpt2 model("models/gpt2");
//     RunState state = model.make_run_state(256);          // up to 256 tokens
//     std::vector<float> logits(model.config().vocab_size);
//     model.forward(tokens, state, logits);                 // next-token scores
//
// With the KV cache (Day 17), generation feeds the prompt once and then one token at
// a time, each at its position:
//     model.forward(prompt, 0, state, logits);              // prefill: positions 0..n-1
//     model.forward({next}, n, state, logits);              // decode: position n, and so on

#include <cstdint>
#include <span>

#include "loader/config.h"
#include "runtime/run_state.h"

namespace engine {

class Model {
public:
    virtual ~Model() = default;

protected:
    // Rule of five for a polymorphic base (Effective Modern C++, Item 17). Declaring the
    // virtual destructor stops the compiler from generating move operations, so without
    // these lines a derived class's "move" would quietly call Model's COPY constructor.
    // They are protected so only derived classes use them: code holding a Model& can't
    // copy or move the base part alone (slicing).
    Model() = default;
    Model(const Model&) = default;
    Model& operator=(const Model&) = default;
    Model(Model&&) noexcept = default;
    Model& operator=(Model&&) noexcept = default;

public:

    virtual const ModelConfig& config() const = 0;

    // Scratch buffers for inputs of up to max_tokens tokens
    // (0 = the model's full context length).
    virtual RunState make_run_state(int64_t max_tokens = 0) const = 0;

    // Run the model on tokens[0..T) at positions pos .. pos+T-1.
    // Positions 0 .. pos-1 must already be in state's KV cache (from earlier calls on the
    // same state); this call adds pos .. pos+T-1 to it. pos = 0 starts a new sequence.
    //   logits.size() == vocab_size      -> scores for the token AFTER the last one
    //                                       (all that generation needs)
    //   logits.size() == T * vocab_size  -> scores after every new position, row by row
    //                                       (used by tests and perplexity)
    // const: the model's weights never change; all working memory is in `state`.
    // Throws std::invalid_argument for bad input (empty, too long, unknown token id,
    // wrong logits size, a state from a different model, pos past the cached length).
    virtual void forward(std::span<const int32_t> tokens, int64_t pos, RunState& state,
                         std::span<float> logits) const = 0;

    // The whole sequence from position 0 (no earlier cache needed): forward(tokens, 0, ...).
    void forward(std::span<const int32_t> tokens, RunState& state,
                 std::span<float> logits) const {
        forward(tokens, 0, state, logits);
    }
};

}  // namespace engine