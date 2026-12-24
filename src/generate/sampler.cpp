#include "generate/sampler.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace engine {

Sampler::Sampler(SamplerConfig config) : cfg_(config), rng_(config.seed) {
    if (!(cfg_.temperature >= 0.0f) || !std::isfinite(cfg_.temperature))
        throw std::invalid_argument("Sampler: temperature must be a finite number >= 0, got " +
                                    std::to_string(cfg_.temperature));
    if (cfg_.top_k < 0)
        throw std::invalid_argument("Sampler: top_k must be >= 0 (0 = no limit), got " +
                                    std::to_string(cfg_.top_k));
}

double Sampler::next_uniform() {
    // The top 53 bits of a 64-bit random number, scaled by 2^-53: every double in
    // [0, 1) that's a multiple of 2^-53 is equally likely, and 1.0 is never returned.
    return static_cast<double>(rng_() >> 11) * 0x1.0p-53;
}

namespace {
void check_logits(std::span<const float> logits) {
    if (logits.empty()) throw std::invalid_argument("Sampler: no logits");
    for (float v : logits)
        if (std::isnan(v)) throw std::invalid_argument("Sampler: logits contain NaN");
}
}  // namespace

int32_t Sampler::argmax(std::span<const float> logits) {
    check_logits(logits);
    size_t best = 0;
    for (size_t i = 1; i < logits.size(); ++i)
        if (logits[i] > logits[best]) best = i;  // strict >: the first maximum wins ties
    return static_cast<int32_t>(best);
}

int32_t Sampler::sample(std::span<const float> logits) {
    check_logits(logits);
    const size_t V = logits.size();
    const size_t k = (cfg_.top_k == 0 || static_cast<size_t>(cfg_.top_k) >= V)
                         ? V
                         : static_cast<size_t>(cfg_.top_k);

    // Greedy: temperature 0, or top-k of 1 (only one candidate can be chosen anyway).
    if (cfg_.temperature == 0.0f || k == 1) return argmax(logits);

    // 1. Candidates: the k best tokens, highest first. Ties are broken by token id so
    //    the result never depends on how the sort happens to order equal scores.
    candidates_.clear();
    candidates_.reserve(V);  // no-op once reserve(V) has run (or after the first call)
    for (size_t i = 0; i < V; ++i) candidates_.emplace_back(logits[i], static_cast<int32_t>(i));
    auto better = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    if (k < V) {
        // Move the k best to the front (O(V)), then order just those (O(k log k)).
        std::nth_element(candidates_.begin(), candidates_.begin() + static_cast<std::ptrdiff_t>(k - 1),
                         candidates_.end(), better);
        candidates_.resize(k);
    }
    std::sort(candidates_.begin(), candidates_.end(), better);
    // An infinite best score (+inf, or every score -inf) would make the softmax below
    // compute inf - inf = NaN. Either way the best candidate is the only sensible pick.
    if (std::isinf(candidates_.front().first)) return candidates_.front().second;

    // 2. Probabilities: softmax(logit / T) over the candidates, in double precision.
    //    Subtracting the largest scaled logit first keeps exp() from overflowing.
    const double inv_t = 1.0 / static_cast<double>(cfg_.temperature);
    const double max_scaled = static_cast<double>(candidates_.front().first) * inv_t;
    weights_.resize(candidates_.size());
    double total = 0.0;
    for (size_t i = 0; i < candidates_.size(); ++i) {
        weights_[i] = std::exp(static_cast<double>(candidates_[i].first) * inv_t - max_scaled);
        total += weights_[i];  // -inf logits give weight 0: never chosen
    }

    // 3. Draw: walk the cumulative probabilities until they pass a uniform random point.
    const double target = next_uniform() * total;
    double cumulative = 0.0;
    for (size_t i = 0; i < candidates_.size(); ++i) {
        cumulative += weights_[i];
        if (target < cumulative) return candidates_[i].second;
    }
    // Rounding can leave `target` a hair above the final sum: take the last candidate
    // that has any probability at all.
    for (size_t i = candidates_.size(); i-- > 0;)
        if (weights_[i] > 0.0) return candidates_[i].second;
    return candidates_.front().second;
}

}  // namespace engine