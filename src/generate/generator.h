#pragma once
// generator.h — the generation loop: prompt in, text out.
//
//     ids = tokenizer.encode(prompt)
//     repeat until a stop condition:
//         logits = model.forward(ids)          scores for the next token
//         next   = sampler.sample(logits)
//         ids.push_back(next); report its text
//
// Stop conditions: max_new_tokens reached; the model chose <|endoftext|> (which is not
// added to the output); the context is full (1024 tokens for GPT-2); or the on_token
// callback returned false.
//
// There is no KV cache yet, so every step runs the model over the WHOLE sequence again:
// step n costs about as much as a prompt of n tokens, and total work grows with the
// square of the length. Day 17 adds the cache, so each step only processes the new token.

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "generate/sampler.h"
#include "model/model.h"
#include "tokenizer/bpe.h"

namespace engine {

struct GenerateConfig {
    int32_t max_new_tokens = 50;  // must be >= 0
    bool stop_at_eos = true;      // stop when the model chooses <|endoftext|>
    bool use_kv_cache = true;     // false: re-run the whole sequence every step (the
                                  // pre-Day-17 way; kept for benchmarks and tests)
};

enum class StopReason { MaxTokens, EndOfText, ContextFull, Callback };
const char* stop_reason_name(StopReason r);

struct GenerateResult {
    std::vector<int32_t> tokens;  // prompt ids followed by the generated ids
    size_t prompt_tokens = 0;     // how many of `tokens` are the prompt
    std::string text;             // the generated text only (decoded)
    StopReason stop = StopReason::MaxTokens;
    double prompt_ms = 0;         // time to the first new token (prefill: the whole prompt)
    double total_ms = 0;          // time for the whole generation

    size_t generated_tokens() const { return tokens.size() - prompt_tokens; }
    std::span<const int32_t> generated_ids() const {
        return std::span<const int32_t>(tokens).subspan(prompt_tokens);
    }
};

// Called once per generated token, as soon as it is chosen, with its id and its bytes
// (e.g. " John"). Return false to stop. A multi-byte character can be split across
// tokens; printing the bytes as they come still shows it correctly once complete.
using TokenCallback = std::function<bool(int32_t id, std::string_view bytes)>;

class Generator {
public:
    // Keeps references: model and tokenizer must outlive the Generator.
    Generator(const Model& model, const BpeTokenizer& tokenizer);

    // Text prompt. An empty prompt starts from <|endoftext|>, as GPT-2 does for
    // unconditional generation.
    GenerateResult generate(std::string_view prompt, const GenerateConfig& config,
                            Sampler& sampler, const TokenCallback& on_token = {}) const;

    // Same, from token ids (must not be empty).
    GenerateResult generate_ids(std::vector<int32_t> prompt_ids, const GenerateConfig& config,
                                Sampler& sampler, const TokenCallback& on_token = {}) const;

private:
    const Model& model_;
    const BpeTokenizer& tok_;
};

}  // namespace engine