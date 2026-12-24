#include "generate/generator.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace engine {

const char* stop_reason_name(StopReason r) {
    switch (r) {
        case StopReason::MaxTokens: return "max_tokens";
        case StopReason::EndOfText: return "end_of_text";
        case StopReason::ContextFull: return "context_full";
        case StopReason::Callback: return "callback";
    }
    return "unknown";
}

Generator::Generator(const Model& model, const BpeTokenizer& tokenizer)
    : model_(model), tok_(tokenizer) {
    if (model_.config().vocab_size != tok_.vocab_size())
        throw std::invalid_argument(
            "Generator: model vocabulary (" + std::to_string(model_.config().vocab_size) +
            ") and tokenizer vocabulary (" + std::to_string(tok_.vocab_size()) +
            ") differ: they belong to different models");
}

GenerateResult Generator::generate(std::string_view prompt, const GenerateConfig& config,
                                   Sampler& sampler, const TokenCallback& on_token) const {
    std::vector<int32_t> ids = tok_.encode(prompt);
    if (ids.empty()) {
        const auto eos = tok_.eos_id();
        if (!eos) throw std::invalid_argument("Generator: empty prompt and no <|endoftext|> token");
        ids.push_back(*eos);
    }
    return generate_ids(std::move(ids), config, sampler, on_token);
}

GenerateResult Generator::generate_ids(std::vector<int32_t> prompt_ids, const GenerateConfig& config,
                                       Sampler& sampler, const TokenCallback& on_token) const {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    const int64_t ctx = model_.config().max_seq_len;

    if (config.max_new_tokens < 0)
        throw std::invalid_argument("Generator: max_new_tokens must be >= 0");
    if (prompt_ids.empty()) throw std::invalid_argument("Generator: empty prompt");
    if (static_cast<int64_t>(prompt_ids.size()) > ctx)
        throw std::invalid_argument("Generator: prompt is " + std::to_string(prompt_ids.size()) +
                                    " tokens, but the model's context is " + std::to_string(ctx));

    GenerateResult r;
    r.prompt_tokens = prompt_ids.size();
    r.tokens = std::move(prompt_ids);

    // Everything the token loop touches is allocated here, before the loop, so that
    // generating a token never touches the heap (tests/test_no_alloc.cpp proves it):
    // the RunState (scratch buffers + KV cache), the token list, the logits and the
    // sampler's scratch. Sized for the longest sequence this call can reach.
    const int64_t longest =
        std::min<int64_t>(ctx, static_cast<int64_t>(r.tokens.size()) + config.max_new_tokens);
    RunState state = model_.make_run_state(longest);
    // Room for every token this call can produce, so push_back below never reallocates
    // (a reallocation would allocate a new buffer and move all ids into it, per token).
    r.tokens.reserve(static_cast<size_t>(longest));
    std::vector<float> logits(static_cast<size_t>(model_.config().vocab_size));
    sampler.reserve(logits.size());
    const std::optional<int32_t> eos = tok_.eos_id();

    r.stop = StopReason::MaxTokens;
    for (int32_t step = 0; step < config.max_new_tokens; ++step) {
        if (static_cast<int64_t>(r.tokens.size()) >= ctx) {  // no room for another token
            r.stop = StopReason::ContextFull;
            break;
        }
        // Scores after the last token. With the cache: the first step runs the whole
        // prompt (prefill, positions 0..n-1); every later step runs only the newest
        // token at its position, reusing the cached keys and values of all the others.
        // Without it: the whole sequence again, every step.
        if (!config.use_kv_cache || step == 0) {
            model_.forward(r.tokens, 0, state, logits);
        } else {
            const int64_t pos = static_cast<int64_t>(r.tokens.size()) - 1;
            model_.forward(std::span<const int32_t>(&r.tokens.back(), 1), pos, state,
                           logits);
        }
        if (step == 0)
            r.prompt_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();

        const int32_t next = sampler.sample(logits);
        if (config.stop_at_eos && eos && next == *eos) {
            r.stop = StopReason::EndOfText;
            break;
        }
        r.tokens.push_back(next);
        if (on_token && !on_token(next, tok_.token_bytes(next))) {
            r.stop = StopReason::Callback;
            break;
        }
    }

    r.text = tok_.decode(r.generated_ids());
    r.total_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    return r;
}

}  // namespace engine