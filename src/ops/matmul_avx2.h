#pragma once
// matmul_avx2.h — AVX2 + FMA versions of the two matmul kernels (Day 24).
//
// Same contracts as matmul_cols and matmul_bt_cols in matmul.h: each writes only its
// column range [begin, end), which is one thread's share. matmul() and matmul_bt() in
// matmul.h call these.
//
// They live in their own .cpp, the only file built with -mavx2 -mfma, so the rest of the
// engine keeps its exact, unfused float arithmetic.

#include <cstdint>

namespace engine::ops::avx2 {

// out[T, OC] = x[T, C] @ w[C, OC] + bias. Every output is bias, then
// fma(x[t,0], w[0,o], .), fma(x[t,1], w[1,o], .), ... in that order, whichever path
// computes it, so results don't depend on how the columns are split between threads.
void matmul_cols(float* out, const float* x, const float* w, const float* bias, int64_t T,
                 int64_t C, int64_t OC, int64_t o_begin, int64_t o_end);

// Block of W that matmul_cols works on: tile_depth rows x tile_cols columns, reused by
// every group of 4 rows of x while it stays in L2. Chosen with the tile sweep in
// bench_ops (Day 25).
inline constexpr int64_t kTileCols = 256;
inline constexpr int64_t kTileDepth = 128;

// matmul_cols with any block size, for the tile sweep.
void matmul_cols_tiles(float* out, const float* x, const float* w, const float* bias,
                       int64_t T, int64_t C, int64_t OC, int64_t o_begin, int64_t o_end,
                       int64_t tile_cols, int64_t tile_depth);

// out[T, N] = x[T, C] @ w[N, C]^T + bias: one dot product per output, 8 lanes at a time.
void matmul_bt_cols(float* out, const float* x, const float* w, const float* bias, int64_t T,
                    int64_t C, int64_t N, int64_t n_begin, int64_t n_end);

}  // namespace engine::ops::avx2
