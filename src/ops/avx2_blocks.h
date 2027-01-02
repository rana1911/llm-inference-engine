#pragma once
// avx2_blocks.h — register blocks shared by the AVX2 kernels (matmul_avx2.cpp, Day 24, and
// matmul_int8.cpp, Day 27). Include it ONLY from files built with -mavx2 -mfma.

#include <immintrin.h>

#include <cstdint>

namespace engine::ops::avx2 {
namespace {

// Rows of x handled together by the register blocks below.
constexpr int64_t kRows = 4;

// A 4 x 16 block of out: 4 rows, 2 registers of 8 floats each. The 8 sums stay in
// registers for the whole depth block, so each step of i costs 2 loads of W, 4 loads of x
// and 8 FMAs (64 multiply-adds), with no loads or stores of out. Day 23's loop loaded
// and stored out on every step.
inline void block_4x16(float* out, int64_t ldo, const float* x, int64_t ldx, const float* w,
                       int64_t ldw, int64_t i0, int64_t i1) {
    __m256 acc[kRows][2];
    for (int r = 0; r < kRows; ++r) {
        acc[r][0] = _mm256_loadu_ps(out + r * ldo);
        acc[r][1] = _mm256_loadu_ps(out + r * ldo + 8);
    }
    for (int64_t i = i0; i < i1; ++i) {
        const __m256 w0 = _mm256_loadu_ps(w + i * ldw);
        const __m256 w1 = _mm256_loadu_ps(w + i * ldw + 8);
        for (int r = 0; r < kRows; ++r) {
            const __m256 xv = _mm256_broadcast_ss(x + r * ldx + i);  // x[r][i] in all 8 lanes
            acc[r][0] = _mm256_fmadd_ps(xv, w0, acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(xv, w1, acc[r][1]);
        }
    }
    for (int r = 0; r < kRows; ++r) {
        _mm256_storeu_ps(out + r * ldo, acc[r][0]);
        _mm256_storeu_ps(out + r * ldo + 8, acc[r][1]);
    }
}

// Sum of the 8 lanes, always in the same order.
inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

}  // namespace
}  // namespace engine::ops::avx2
