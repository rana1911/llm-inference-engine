#pragma once
// matmul.h — matrix multiplication for llm-engine (naive version, week 1).
//
// Two layouts are needed for GPT-2:
//
//   matmul     out[T, OC] = x[T, C] @ W[C, OC] + b[OC]
//              W is stored [in, out]. This is how GPT-2's checkpoint stores every
//              linear layer (Hugging Face "Conv1D": c_attn, c_proj, c_fc).
//
//   matmul_bt  out[T, N]  = x[T, C] @ W[N, C]^T + b[N]
//              W is stored [out, in] ("b transposed"). Used for the final logits,
//              where the token-embedding table wte[vocab, C] is reused as the
//              output layer, so each output is a dot product with one row of wte.
//
// Header-only: these are short loops that run millions of times, and keeping
// them in the header lets the compiler inline them into the caller.
//
// "Naive" means no tiling, threads or SIMD yet (those come in weeks 3-4). The loop
// order is still chosen so that the innermost loop walks memory contiguously.

#include <cstdint>
#include <stdexcept>
#include <string>

#include "core/tensor.h"
#include "runtime/thread_pool.h"

namespace engine::ops {

// ---- Raw-pointer kernels (used in hot paths) -----------------------------------

// out[T, OC] = x[T, C] @ w[C, OC] + bias[OC]. bias may be nullptr.
// out must not overlap x or w.
// Output columns [o_begin, o_end) only: one thread's share (Day 20).
inline void matmul_cols(float* out, const float* x, const float* w, const float* bias,
                        int64_t T, int64_t C, int64_t OC, int64_t o_begin, int64_t o_end) {
    for (int64_t t = 0; t < T; ++t) {
        float* out_row = out + t * OC;
        const float* x_row = x + t * C;

        for (int64_t o = o_begin; o < o_end; ++o) out_row[o] = bias ? bias[o] : 0.0f;

        // Loop order t -> i -> o: for each input feature i, add x[t,i] * (row i of W)
        // to the output row. Row i of W is contiguous because W is [C, OC], so the
        // inner loop reads w and writes out_row sequentially (cache friendly, and
        // easy for the compiler to vectorize later).
        for (int64_t i = 0; i < C; ++i) {
            const float xv = x_row[i];
            const float* w_row = w + i * OC;
            for (int64_t o = o_begin; o < o_end; ++o) out_row[o] += xv * w_row[o];
        }
    }
}

// With a pool, the output columns are split across its threads. Splitting columns (not
// rows) works for decoding too, where T = 1. Every output element is still computed by
// one thread with the same arithmetic in the same order, so the result is bit-identical
// to the single-threaded one.
inline void matmul(float* out, const float* x, const float* w, const float* bias,
                   int64_t T, int64_t C, int64_t OC, ThreadPool* pool = nullptr) {
    if (!pool) return matmul_cols(out, x, w, bias, T, C, OC, 0, OC);
    pool->parallel_for(OC, [&](int64_t b, int64_t e) {
        matmul_cols(out, x, w, bias, T, C, OC, b, e);
    });
}

// out[T, N] = x[T, C] @ w[N, C]^T + bias[N]. bias may be nullptr.
// out must not overlap x or w.
// Outputs [n_begin, n_end) only: one thread's share (Day 20).
inline void matmul_bt_cols(float* out, const float* x, const float* w, const float* bias,
                           int64_t T, int64_t C, int64_t N, int64_t n_begin, int64_t n_end) {
    for (int64_t t = 0; t < T; ++t) {
        const float* x_row = x + t * C;
        for (int64_t n = n_begin; n < n_end; ++n) {
            // Row n of W is contiguous here, so each output is a plain dot product.
            const float* w_row = w + n * C;
            float sum = bias ? bias[n] : 0.0f;
            for (int64_t i = 0; i < C; ++i) sum += x_row[i] * w_row[i];
            out[t * N + n] = sum;
        }
    }
}

// With a pool, the N outputs (the vocabulary, for the logits) are split across threads.
inline void matmul_bt(float* out, const float* x, const float* w, const float* bias,
                      int64_t T, int64_t C, int64_t N, ThreadPool* pool = nullptr) {
    if (!pool) return matmul_bt_cols(out, x, w, bias, T, C, N, 0, N);
    pool->parallel_for(N, [&](int64_t b, int64_t e) {
        matmul_bt_cols(out, x, w, bias, T, C, N, b, e);
    });
}

// ---- Tensor wrappers (check shapes once, then call the kernel) -------------------

namespace detail {
inline void require(bool ok, const std::string& what) {
    if (!ok) throw std::invalid_argument(what);
}
inline void require_f32_2d(const Tensor& t, const char* name) {
    require(t.dtype() == DType::F32, std::string(name) + " must be F32, got " + t.describe());
    require(t.ndim() == 2, std::string(name) + " must be 2-D, got " + t.describe());
}
inline void require_bias(const Tensor* bias, int64_t n) {
    if (!bias) return;
    require(bias->dtype() == DType::F32 && bias->ndim() == 1 && bias->size(0) == n,
            "bias must be F32 [" + std::to_string(n) + "], got " + bias->describe());
}
}  // namespace detail

// out[T, OC] = x[T, C] @ w[C, OC] + bias. Pass bias = nullptr for no bias.
inline void matmul(Tensor& out, const Tensor& x, const Tensor& w, const Tensor* bias) {
    detail::require_f32_2d(x, "x");
    detail::require_f32_2d(w, "w");
    detail::require_f32_2d(out, "out");
    const int64_t T = x.size(0), C = x.size(1), OC = w.size(1);
    detail::require(w.size(0) == C, "matmul: x is " + x.describe() + " but w is " +
                                        w.describe() + " (expected w [" +
                                        std::to_string(C) + ", OC])");
    detail::require(out.size(0) == T && out.size(1) == OC,
                    "matmul: out is " + out.describe() + ", expected [" +
                        std::to_string(T) + ", " + std::to_string(OC) + "]");
    detail::require_bias(bias, OC);
    detail::require(out.raw() != x.raw(), "matmul: out must not alias x");
    matmul(out.data<float>(), x.data<float>(), w.data<float>(),
           bias ? bias->data<float>() : nullptr, T, C, OC);
}

// out[T, N] = x[T, C] @ w[N, C]^T + bias. Pass bias = nullptr for no bias.
inline void matmul_bt(Tensor& out, const Tensor& x, const Tensor& w, const Tensor* bias) {
    detail::require_f32_2d(x, "x");
    detail::require_f32_2d(w, "w");
    detail::require_f32_2d(out, "out");
    const int64_t T = x.size(0), C = x.size(1), N = w.size(0);
    detail::require(w.size(1) == C, "matmul_bt: x is " + x.describe() + " but w is " +
                                        w.describe() + " (expected w [N, " +
                                        std::to_string(C) + "])");
    detail::require(out.size(0) == T && out.size(1) == N,
                    "matmul_bt: out is " + out.describe() + ", expected [" +
                        std::to_string(T) + ", " + std::to_string(N) + "]");
    detail::require_bias(bias, N);
    detail::require(out.raw() != x.raw(), "matmul_bt: out must not alias x");
    matmul_bt(out.data<float>(), x.data<float>(), w.data<float>(),
              bias ? bias->data<float>() : nullptr, T, C, N);
}

}  // namespace engine::ops