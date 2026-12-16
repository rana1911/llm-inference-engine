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
// Week 3 (KV cache) adds a forward for one new token at a given position.

#include <cstdint>
#include <span>

#include "loader/config.h"
#include "runtime/run_state.h"

namespace engine {

class Model {
public:
    virtual ~Model() = default;

    virtual const ModelConfig& config() const = 0;

    // Scratch buffers for inputs of up to max_tokens tokens
    // (0 = the model's full context length).
    virtual RunState make_run_state(int64_t max_tokens = 0) const = 0;

    // Run the model on tokens[0..T), at positions 0..T-1.
    //   logits.size() == vocab_size      -> scores for the token AFTER the last one
    //                                       (all that generation needs)
    //   logits.size() == T * vocab_size  -> scores after every position, row by row
    //                                       (used by tests and perplexity)
    // const: the model's weights never change; all working memory is in `state`.
    // Throws std::invalid_argument for bad input (empty, too long, unknown token id,
    // wrong logits size, a state from a different model).
    virtual void forward(std::span<const int32_t> tokens, RunState& state,
                         std::span<float> logits) const = 0;
};

}  // namespace engine