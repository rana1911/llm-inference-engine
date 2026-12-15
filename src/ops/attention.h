#pragma once
// attention.h — causal (masked) multi-head self-attention for llm-engine.
//
// Input is GPT-2's fused qkv = c_attn(ln_1(x)), shape [T, 3C]. Each row holds
//     [ q (C floats) | k (C floats) | v (C floats) ]
// and inside each third, head h owns the hs = C / n_head floats starting at h * hs.
// So for token t and head h:
//     q = qkv + t*3C +       h*hs
//     k = qkv + t*3C +   C + h*hs
//     v = qkv + t*3C + 2*C + h*hs
//
// For every head h and token t:
//     score[s] = (q_t . k_s) / sqrt(hs)     for s = 0..t only (causal: never the future)
//     w        = softmax(score[0..t])
//     out_t    = sum_s w[s] * v_s           written to columns h*hs .. h*hs+hs-1
//
// Writing each head into its own slice of `out` is the "concatenate the heads" step,
// with no copy. The output projection (c_proj) is a separate matmul done by the model.
//
// The mask costs nothing here: scores for s > t are simply never computed. (PyTorch
// computes the full T x T grid and overwrites the future half with -inf.)
//
// This version processes all T tokens at once (the prompt). From Day 17 the model
// will call it for one new token at a time, with k and v coming from the KV cache.

#include <cmath>
#include <cstdint>
#include <string>

#include "ops/matmul.h"   // detail::require helpers
#include "ops/softmax.h"

namespace engine::ops {

// out [T, C] = causal self-attention of qkv [T, 3C] with n_head heads.
// att is scratch space for at least T floats (one row of scores).
// out must not overlap qkv or att.
inline void causal_self_attention(float* out, const float* qkv, float* att, int64_t T,
                                  int64_t C, int64_t n_head) {
    const int64_t hs = C / n_head;   // head size: 64 for GPT-2
    const int64_t C3 = 3 * C;        // row stride of qkv
    const float scale = 1.0f / std::sqrt(static_cast<float>(hs));

    for (int64_t h = 0; h < n_head; ++h) {
        for (int64_t t = 0; t < T; ++t) {
            const float* q = qkv + t * C3 + h * hs;

            // 1. Scores against tokens 0..t (the causal mask = the loop bound).
            for (int64_t s = 0; s <= t; ++s) {
                const float* k = qkv + s * C3 + C + h * hs;
                float dot = 0.0f;
                for (int64_t d = 0; d < hs; ++d) dot += q[d] * k[d];
                att[s] = dot * scale;
            }

            // 2. Scores -> weights that sum to 1.
            softmax(att, t + 1);

            // 3. Weighted sum of the value vectors, into this head's slice of out.
            float* o = out + t * C + h * hs;
            for (int64_t d = 0; d < hs; ++d) o[d] = 0.0f;
            for (int64_t s = 0; s <= t; ++s) {
                const float* v = qkv + s * C3 + 2 * C + h * hs;
                const float w = att[s];
                for (int64_t d = 0; d < hs; ++d) o[d] += w * v[d];
            }
        }
    }
}

// Tensor wrapper: checks shapes, allocates the score scratch, calls the kernel.
inline void causal_self_attention(Tensor& out, const Tensor& qkv, int64_t n_head) {
    detail::require_f32_2d(qkv, "qkv");
    detail::require_f32_2d(out, "out");
    const int64_t T = qkv.size(0);
    detail::require(qkv.size(1) % 3 == 0,
                    "attention: qkv must be [T, 3C], got " + qkv.describe());
    const int64_t C = qkv.size(1) / 3;
    detail::require(n_head > 0 && C % n_head == 0,
                    "attention: C = " + std::to_string(C) + " is not divisible by n_head = " +
                        std::to_string(n_head));
    detail::require(out.size(0) == T && out.size(1) == C,
                    "attention: out is " + out.describe() + ", expected [" +
                        std::to_string(T) + ", " + std::to_string(C) + "]");
    detail::require(out.raw() != qkv.raw(), "attention: out must not alias qkv");
    Tensor att = Tensor::zeros({T > 0 ? T : 1});
    causal_self_attention(out.data<float>(), qkv.data<float>(), att.data<float>(), T, C,
                          n_head);
}

}  // namespace engine::ops