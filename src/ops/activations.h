#pragma once
// activations.h — element-wise activation functions for llm-engine.
//
// GELU, tanh approximation (what GPT-2 was trained with; Hugging Face calls it
// "gelu_new", PyTorch calls it gelu(approximate="tanh")):
//
//     gelu(x) = 0.5 * x * (1 + tanh( sqrt(2/pi) * (x + 0.044715 * x^3) ))
//
// It behaves like ReLU for large |x| (about x for big positive x, about 0 for big
// negative x) but is smooth around 0. Note: this is NOT the "exact" GELU
// x * Phi(x) that uses erf; the two differ by up to about 1e-3, enough to break a
// 1e-4 comparison with PyTorch, so the version must match the model.
// SwiGLU (Llama) will be added here in week 6.

#include <cmath>
#include <cstdint>

#include "ops/matmul.h"  // detail::require helpers

namespace engine::ops {

inline constexpr float kSqrt2OverPi = 0.7978845608028654f;  // sqrt(2 / pi)
inline constexpr float kGeluCoeff = 0.044715f;

inline float gelu_tanh(float x) {
    const float inner = kSqrt2OverPi * (x + kGeluCoeff * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

// out[i] = gelu(x[i]) for n elements. out may be the same buffer as x.
inline void gelu_tanh(float* out, const float* x, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = gelu_tanh(x[i]);
}

// Tensor wrapper: any shape, as long as out and x have the same number of elements.
inline void gelu_tanh(Tensor& out, const Tensor& x) {
    detail::require(x.dtype() == DType::F32 && out.dtype() == DType::F32,
                    "gelu_tanh: tensors must be F32");
    detail::require(out.numel() == x.numel(),
                    "gelu_tanh: out is " + out.describe() + " but x is " + x.describe());
    gelu_tanh(out.data<float>(), x.data<float>(), x.numel());
}

}  // namespace engine::ops