#pragma once
// matmul_int8.h — AVX2 matmul kernels for int8 weights (Day 27).
//
// The weights are stored as int8 with one float scale per output channel (quantize.h);
// the activations stay float. Each weight is turned back into a float right before its
// multiply-add, in registers: w = float(q) * scale. Decoding reads every weight once per
// token and is limited by memory bandwidth, so reading 1 byte per weight instead of 4 is
// where the speed comes from.
//
// Both kernels give exactly what the float kernels in matmul_avx2.h give on the
// dequantized weights (same products, same order), so everything tested about those
// (thread counts, KV cache) carries over. Same contracts: each writes only its range.
// Built with -mavx2 -mfma, like matmul_avx2.cpp.

#include <cstdint>

namespace engine::ops::int8 {

// out[T, OC] = x[T, C] @ (q[C, OC] * scale[OC]) + bias. scale: one per column.
void matmul_cols(float* out, const float* x, const int8_t* q, const float* scale,
                 const float* bias, int64_t T, int64_t C, int64_t OC, int64_t o_begin,
                 int64_t o_end);

// out[T, N] = x[T, C] @ (q[N, C] * scale[C])^T + bias. scale: one per COLUMN (per input
// feature), not per row: for GPT-2's output layer (wte) that gives each hidden dimension
// its own scale, so the few outlier dimensions don't make every other weight coarse.
void matmul_bt_cols(float* out, const float* x, const int8_t* q, const float* scale,
                    const float* bias, int64_t T, int64_t C, int64_t N, int64_t n_begin,
                    int64_t n_end);

}  // namespace engine::ops::int8
