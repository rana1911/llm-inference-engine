#pragma once
// matmul.h — matrix multiplication for llm-engine.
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
// The scalar kernels are header-only, so the compiler can inline them into the caller.
// The AVX2 ones are in matmul_avx2.cpp, the one file built with -mavx2 -mfma.
//
// Kernels for the [in, out] layout:
//   matmul_cols        the naive loop (week 1), kept as the reference and for benchmarks
//   matmul_tiled_cols  cache-blocked (Day 23), bit-identical to matmul_cols
//   avx2::matmul_cols  cache-blocked + AVX2/FMA (Day 24, matmul_avx2.h); matmul() uses it
// and for the transposed layout, matmul_bt_cols (scalar) and avx2::matmul_bt_cols, which
// matmul_bt() uses. FMA rounds once per multiply-add instead of twice, so the AVX2
// results differ from the scalar ones in the last bits.

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "core/tensor.h"
#include "ops/matmul_avx2.h"
#include "ops/matmul_int8.h"
#include "quant/quantize.h"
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

// ---- Cache-blocked version (Day 23) -----------------------------------------------
//
// Problem with the naive loop: for every row t of x it streams all of W (C x OC floats,
// 7-9 MB for GPT-2's big layers) through the cache. With T = 128 prompt tokens W is
// read 128 times, mostly from L3, which is several times slower than L1/L2.
//
// Fix: work on one block of W at a time, small enough to stay in L2, and use it for
// every row of x before moving on:
//
//   for each block of kTileCols output columns
//     for each block of kTileDepth input features      <- W block: 128 x 256 floats, 128 KB
//       for each group of 4 rows of x                  <- out block: 4 x 256 floats, 4 KB (L1)
//         for each input feature i in the block
//           out[t..t+3][cols] += x[t..t+3][i] * W[i][cols]
//
// Each W value loaded is used for 4 rows at once (4 multiply-adds per load instead of 1),
// and the W block is reused by all T rows while it is still in L2.
//
// For decoding (T = 1) there is nothing to reuse: every weight is used once per token,
// so decoding keeps the naive loop (see below). It is limited by memory bandwidth (Day 22).
//
// Every output still gets bias, then x[t,0]*W[0,o], x[t,1]*W[1,o], ... added in that
// order (the blocks over i run in increasing order), so the result is bit-identical to
// matmul_cols.

namespace tile {
inline constexpr int64_t kRows = 4;       // rows of x handled together
inline constexpr int64_t kCols = 256;     // output columns per block (1 KB of each W row)
inline constexpr int64_t kDepth = 128;    // input features per block
}  // namespace tile

namespace detail {
// out_r[o] += x_r * w[o] for 4 rows r and o in [0, n). __restrict tells the compiler the
// rows do not overlap each other or w, so it can vectorize without runtime checks.
inline void axpy4(float* __restrict r0, float* __restrict r1, float* __restrict r2,
                  float* __restrict r3, const float* __restrict w, float x0, float x1,
                  float x2, float x3, int64_t n) {
    for (int64_t o = 0; o < n; ++o) {
        const float wv = w[o];
        r0[o] += x0 * wv;
        r1[o] += x1 * wv;
        r2[o] += x2 * wv;
        r3[o] += x3 * wv;
    }
}

}  // namespace detail

// Same contract as matmul_cols: writes output columns [o_begin, o_end) only.
inline void matmul_tiled_cols(float* out, const float* x, const float* w, const float* bias,
                              int64_t T, int64_t C, int64_t OC, int64_t o_begin,
                              int64_t o_end) {
    // Rows that don't fill a group of 4 (all of them when T = 1, i.e. decoding) use the
    // naive loop. With nothing to reuse, it is faster: it reads W front to back, which the
    // hardware prefetcher follows, while the blocked loop jumps between rows of W.
    const int64_t T4 = T - T % tile::kRows;
    if (T4 < T)
        matmul_cols(out + T4 * OC, x + T4 * C, w, bias, T - T4, C, OC, o_begin, o_end);

    for (int64_t t = 0; t < T4; ++t)
        for (int64_t o = o_begin; o < o_end; ++o) out[t * OC + o] = bias ? bias[o] : 0.0f;

    for (int64_t o0 = o_begin; o0 < o_end; o0 += tile::kCols) {
        const int64_t n = std::min(tile::kCols, o_end - o0);
        for (int64_t i0 = 0; i0 < C; i0 += tile::kDepth) {
            const int64_t i1 = std::min(i0 + tile::kDepth, C);
            for (int64_t t = 0; t < T4; t += tile::kRows) {
                float* r = out + t * OC + o0;
                const float* xr = x + t * C;
                for (int64_t i = i0; i < i1; ++i)
                    detail::axpy4(r, r + OC, r + 2 * OC, r + 3 * OC, w + i * OC + o0, xr[i],
                                  xr[C + i], xr[2 * C + i], xr[3 * C + i], n);
            }
        }
    }
}

// With a pool, the output columns are split across its threads. Splitting columns (not
// rows) works for decoding too, where T = 1. Every output element is still computed by
// one thread with the same arithmetic in the same order, so the result is bit-identical
// to the single-threaded one.
inline void matmul(float* out, const float* x, const float* w, const float* bias,
                   int64_t T, int64_t C, int64_t OC, ThreadPool* pool = nullptr) {
    if (!pool) return avx2::matmul_cols(out, x, w, bias, T, C, OC, 0, OC);
    pool->parallel_for(OC, [&](int64_t b, int64_t e) {
        avx2::matmul_cols(out, x, w, bias, T, C, OC, b, e);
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
    if (!pool) return avx2::matmul_bt_cols(out, x, w, bias, T, C, N, 0, N);
    pool->parallel_for(N, [&](int64_t b, int64_t e) {
        avx2::matmul_bt_cols(out, x, w, bias, T, C, N, b, e);
    });
}

// The same two with int8 weights (Day 27): w is [C, OC] with a scale per column for
// matmul_int8, [N, C] with a scale per row for matmul_bt_int8 (quant::quantize with
// Axis::Columns and Axis::Rows). Results equal matmul / matmul_bt on dequantize(w).
inline void matmul_int8(float* out, const float* x, const quant::Int8Matrix& w,
                        const float* bias, int64_t T, ThreadPool* pool = nullptr) {
    const int64_t C = w.rows, OC = w.cols;
    if (!pool) return int8::matmul_cols(out, x, w.q.data(), w.scale.data(), bias, T, C, OC, 0, OC);
    pool->parallel_for(OC, [&](int64_t b, int64_t e) {
        int8::matmul_cols(out, x, w.q.data(), w.scale.data(), bias, T, C, OC, b, e);
    });
}

inline void matmul_bt_int8(float* out, const float* x, const quant::Int8Matrix& w,
                           const float* bias, int64_t T, ThreadPool* pool = nullptr) {
    const int64_t N = w.rows, C = w.cols;
    if (!pool) return int8::matmul_bt_cols(out, x, w.q.data(), w.scale.data(), bias, T, C, N, 0, N);
    pool->parallel_for(N, [&](int64_t b, int64_t e) {
        int8::matmul_bt_cols(out, x, w.q.data(), w.scale.data(), bias, T, C, N, b, e);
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