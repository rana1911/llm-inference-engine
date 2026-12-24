#pragma once
// sampler.h — choose the next token from the model's scores (logits).
//
// The model outputs one score per vocabulary token (50,257 for GPT-2). The sampler
// turns those scores into a choice:
//
//   greedy       temperature == 0: always the highest score. Same output every run;
//                prone to repeating itself.
//   temperature  divide the scores by T, then softmax into probabilities and draw one.
//                T < 1 sharpens (safer, more predictable), T > 1 flattens (more random).
//   top-k        before drawing, keep only the k highest-scoring tokens, so rare
//                nonsense tokens can never be picked. top_k == 0 keeps all of them.
//
// Reproducibility: the same seed gives the same choices, on every compiler. The random
// numbers come from std::mt19937_64 (whose output the C++ standard fixes exactly) and
// are turned into [0, 1) here, not by std::uniform_real_distribution, whose algorithm
// differs between standard libraries.

#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace engine {

struct SamplerConfig {
    float temperature = 1.0f;  // 0 = greedy; must be >= 0 and finite
    int32_t top_k = 0;         // 0 = no limit; must be >= 0
    uint64_t seed = 0;         // same seed -> same choices
};

class Sampler {
public:
    explicit Sampler(SamplerConfig config);

    // Pick a token id from logits (one score per vocabulary token). Not const: each
    // draw advances the random number generator.
    // Throws std::invalid_argument for empty logits or logits containing NaN.
    int32_t sample(std::span<const float> logits);

    // Index of the highest score; the lowest index wins a tie (as torch.argmax does).
    static int32_t argmax(std::span<const float> logits);

    // Preallocate the scratch space for a vocabulary of vocab_size tokens, so that
    // sample() never allocates (the generator calls this once before its token loop).
    // Without it, the first sample() call allocates and later calls reuse that memory.
    void reserve(size_t vocab_size) {
        candidates_.reserve(vocab_size);
        weights_.reserve(vocab_size);
    }

    const SamplerConfig& config() const { return cfg_; }

    // A uniform random number in [0, 1), from the sampler's generator (exposed for tests).
    double next_uniform();

private:
    SamplerConfig cfg_;
    std::mt19937_64 rng_;
    // Scratch reused by every sample() call. clear() and resize() down never free
    // memory, so once reserve() has run, sampling does not touch the heap.
    std::vector<std::pair<float, int32_t>> candidates_;  // (logit, token id)
    std::vector<double> weights_;
};

}  // namespace engine