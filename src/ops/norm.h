#pragma once
// norm.h — normalization layers for llm-engine.
//
// LayerNorm (GPT-2), applied to each row (token) of x[T, C] independently:
//
//     mean = sum(x) / C
//     var  = sum((x - mean)^2) / C          (biased variance, as PyTorch uses)
//     out  = (x - mean) / sqrt(var + eps) * gamma + beta
//
// gamma ("weight") and beta ("bias") are learned [C] vectors. GPT-2 uses eps = 1e-5.
// RMSNorm (Llama) will be added here in week 6.
//
// Two passes over the row (mean, then variance) instead of the one-pass
// E[x^2] - E[x]^2 formula: the one-pass version subtracts two large, nearly equal
// numbers and loses precision when values are large compared with their spread.

#include <cmath>
#include <cstdint>
#include <string>

#include "ops/matmul.h"  // detail::require helpers

namespace engine::ops {

inline constexpr float kLayerNormEps = 1e-5f;

// out[T, C] = layernorm(x[T, C]) * gamma + beta. out may be the same buffer as x.
inline void layernorm(float* out, const float* x, const float* gamma, const float* beta,
                      int64_t T, int64_t C, float eps = kLayerNormEps) {
    for (int64_t t = 0; t < T; ++t) {
        const float* x_row = x + t * C;
        float* out_row = out + t * C;

        float mean = 0.0f;
        for (int64_t i = 0; i < C; ++i) mean += x_row[i];
        mean /= static_cast<float>(C);

        float var = 0.0f;
        for (int64_t i = 0; i < C; ++i) {
            const float d = x_row[i] - mean;
            var += d * d;
        }
        var /= static_cast<float>(C);

        const float rstd = 1.0f / std::sqrt(var + eps);  // "reciprocal standard deviation"

        // Each x_row[i] is read before out_row[i] is written, so in-place is safe.
        for (int64_t i = 0; i < C; ++i)
            out_row[i] = (x_row[i] - mean) * rstd * gamma[i] + beta[i];
    }
}

// Tensor wrapper: checks shapes, then calls the kernel above.
inline void layernorm(Tensor& out, const Tensor& x, const Tensor& gamma, const Tensor& beta,
                      float eps = kLayerNormEps) {
    detail::require_f32_2d(x, "x");
    detail::require_f32_2d(out, "out");
    const int64_t T = x.size(0), C = x.size(1);
    detail::require(out.size(0) == T && out.size(1) == C,
                    "layernorm: out is " + out.describe() + " but x is " + x.describe());
    for (const Tensor* p : {&gamma, &beta})
        detail::require(p->dtype() == DType::F32 && p->ndim() == 1 && p->size(0) == C,
                        "layernorm: gamma/beta must be F32 [" + std::to_string(C) +
                            "], got " + p->describe());
    layernorm(out.data<float>(), x.data<float>(), gamma.data<float>(), beta.data<float>(),
              T, C, eps);
}

}  // namespace engine::ops