#pragma once
// softmax.h — softmax for llm-engine.
//
//     softmax(x)_i = exp(x_i) / sum_j exp(x_j)
//
// Turns a list of scores into weights that are all positive and sum to 1. Used for
// attention weights (Day 8) and for turning logits into probabilities when sampling
// (Day 12).
//
// Numerically stable version: subtract the maximum first. exp(1000) overflows a
// float to inf (inf / inf = NaN), but exp(x_i - max) is always <= 1, and the result
// is mathematically identical because the constant cancels:
//     exp(x_i - m) / sum_j exp(x_j - m) = exp(x_i) / sum_j exp(x_j)

#include <cmath>
#include <cstdint>
#include <limits>

#include "ops/matmul.h"  // detail::require helpers

namespace engine::ops {

// In place: x[0..n) becomes softmax(x). At least one value must be finite
// (callers never pass masked -inf entries; the causal loop just skips them).
inline void softmax(float* x, int64_t n) {
    if (n <= 0) return;

    float max_val = -std::numeric_limits<float>::infinity();
    for (int64_t i = 0; i < n; ++i)
        if (x[i] > max_val) max_val = x[i];

    float sum = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - max_val);
        sum += x[i];
    }

    const float inv_sum = 1.0f / sum;  // sum >= 1 (the max element contributes exp(0) = 1)
    for (int64_t i = 0; i < n; ++i) x[i] *= inv_sum;
}

// Tensor wrapper: softmax over the LAST dimension, in place, for every row.
// e.g. logits [V] -> one softmax; scores [T, T] -> T independent softmaxes.
inline void softmax(Tensor& x) {
    detail::require(x.dtype() == DType::F32 && x.ndim() >= 1,
                    "softmax: needs an F32 tensor, got " + x.describe());
    const int64_t cols = x.size(x.ndim() - 1);
    if (cols == 0) return;
    const int64_t rows = x.numel() / cols;
    for (int64_t r = 0; r < rows; ++r) softmax(x.data<float>() + r * cols, cols);
}

}  // namespace engine::ops