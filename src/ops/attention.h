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
// causal_self_attention processes all T tokens at once with everything in qkv. Since
// Day 17 the model uses attention_with_cache (below), which reads earlier tokens' k and
// v from the KV cache; this version stays as the simple reference the tests compare to.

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

// ---- With a KV cache (Day 17) --------------------------------------------------------
//
// The same attention, for T NEW tokens at positions pos .. pos+T-1, reading the keys and
// values of all earlier positions from the cache instead of from qkv:
//
//     q        = query of new token t           (from qkv row t, as above)
//     k_s, v_s = row s of this layer's cache    (row stride C, head h at offset h*hs)
//     score[s] = (q . k_s) / sqrt(hs)           for s = 0 .. pos+t
//
// The caller must already have written the new tokens' k and v into the cache rows
// pos .. pos+T-1 (Gpt2::forward copies them out of qkv just before calling this).
// With pos = 0 this does exactly the arithmetic of causal_self_attention above, in the
// same order, so the result is bit-identical; tests check that.
//
// Decoding one token (T = 1) costs one score per cached position per head: the work
// grows with the length of the sequence, not with its square.
//
// With a pool, the heads are split across its threads (Day 20): heads are independent,
// each writes its own columns of out, and each gets its own row of scratch, so the
// result is bit-identical to the single-threaded one.
//
// att is scratch for at least n_head * (pos + T) floats (head h uses the h-th block of
// pos + T). out must not overlap qkv, the cache or att.
inline void attention_with_cache(float* out, const float* qkv, const float* k_cache,
                                 const float* v_cache, float* att_all, int64_t T,
                                 int64_t pos, int64_t C, int64_t n_head,
                                 ThreadPool* pool = nullptr) {
    const int64_t hs = C / n_head;
    const int64_t C3 = 3 * C;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hs));

    auto heads = [&](int64_t h_begin, int64_t h_end) {
        for (int64_t h = h_begin; h < h_end; ++h) {
            float* att = att_all + h * (pos + T);  // this head's scratch
            for (int64_t t = 0; t < T; ++t) {
                const int64_t last = pos + t;            // this token attends to 0 .. last
                const float* q = qkv + t * C3 + h * hs;  // its query: still in qkv

                for (int64_t s = 0; s <= last; ++s) {
                    const float* k = k_cache + s * C + h * hs;
                    float dot = 0.0f;
                    for (int64_t d = 0; d < hs; ++d) dot += q[d] * k[d];
                    att[s] = dot * scale;
                }

                softmax(att, last + 1);

                float* o = out + t * C + h * hs;
                for (int64_t d = 0; d < hs; ++d) o[d] = 0.0f;
                for (int64_t s = 0; s <= last; ++s) {
                    const float* v = v_cache + s * C + h * hs;
                    const float w = att[s];
                    for (int64_t d = 0; d < hs; ++d) o[d] += w * v[d];
                }
            }
        }
    };

    if (pool) pool->parallel_for(n_head, heads);
    else heads(0, n_head);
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