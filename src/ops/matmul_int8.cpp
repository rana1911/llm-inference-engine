// matmul_int8.cpp — AVX2 matmul kernels for int8 weights (Day 27). Built with -mavx2 -mfma.
//
// Same structure as matmul_avx2.cpp. The one new step is turning 8 int8 weights into 8
// floats:
//     _mm_loadl_epi64      load 8 bytes
//     _mm256_cvtepi8_epi32 sign-extend them to 8 int32
//     _mm256_cvtepi32_ps   convert to 8 floats (exact: every int8 is a float)
//     _mm256_mul_ps        times the scales: the dequantized weights, rounded once
// Includes only its own header, avx2_blocks.h and matmul_avx2.h (for the block sizes).

#include "ops/matmul_int8.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "ops/avx2_blocks.h"
#include "ops/matmul_avx2.h"

namespace engine::ops::int8 {
namespace {

using avx2::kRows;

// 8 int8 weights → 8 floats, times their 8 scales.
inline __m256 dequant8(const int8_t* q, __m256 scale) {
    const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q));
    return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)), scale);
}

inline float dequant1(int8_t q, float scale) { return static_cast<float>(q) * scale; }

// 8 and 1 columns at the right edge of a block, reading the int8 weights in place.
inline void block_4x8(float* out, int64_t ldo, const float* x, int64_t ldx, const int8_t* q,
                      const float* scale, int64_t ldq, int64_t i0, int64_t i1) {
    const __m256 s = _mm256_loadu_ps(scale);
    __m256 acc[kRows];
    for (int r = 0; r < kRows; ++r) acc[r] = _mm256_loadu_ps(out + r * ldo);
    for (int64_t i = i0; i < i1; ++i) {
        const __m256 w0 = dequant8(q + i * ldq, s);
        for (int r = 0; r < kRows; ++r)
            acc[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(x + r * ldx + i), w0, acc[r]);
    }
    for (int r = 0; r < kRows; ++r) _mm256_storeu_ps(out + r * ldo, acc[r]);
}

inline void block_4x1(float* out, int64_t ldo, const float* x, int64_t ldx, const int8_t* q,
                      float scale, int64_t ldq, int64_t i0, int64_t i1) {
    for (int r = 0; r < kRows; ++r) {
        float s = out[r * ldo];
        for (int64_t i = i0; i < i1; ++i)
            s = std::fmaf(x[r * ldx + i], dequant1(q[i * ldq], scale), s);
        out[r * ldo] = s;
    }
}

// out[0, n) += xv * (q[0, n) * scale[0, n)): one row of x (decoding).
inline void axpy(float* out, const int8_t* q, const float* scale, float xv, int64_t n) {
    const __m256 xb = _mm256_set1_ps(xv);
    int64_t j = 0;
    for (; j + 8 <= n; j += 8)
        _mm256_storeu_ps(out + j, _mm256_fmadd_ps(xb, dequant8(q + j, _mm256_loadu_ps(scale + j)),
                                                  _mm256_loadu_ps(out + j)));
    for (; j < n; ++j) out[j] = std::fmaf(xv, dequant1(q[j], scale[j]), out[j]);
}

// One dot product's end: the lanes summed, then the last C % 8 elements.
inline float dot_finish(__m256 acc, const float* x, const int8_t* q, float scale, int64_t i,
                        int64_t C) {
    float s = avx2::hsum(acc);
    for (; i < C; ++i) s = std::fmaf(x[i], dequant1(q[i], scale), s);
    return s;
}

}  // namespace

void matmul_cols(float* out, const float* x, const int8_t* q, const float* scale,
                 const float* bias, int64_t T, int64_t C, int64_t OC, int64_t o_begin,
                 int64_t o_end) {
    for (int64_t t = 0; t < T; ++t)
        for (int64_t o = o_begin; o < o_end; ++o) out[t * OC + o] = bias ? bias[o] : 0.0f;

    const int64_t T4 = T - T % kRows;
    for (int64_t t = T4; t < T; ++t)
        for (int64_t i = 0; i < C; ++i)
            axpy(out + t * OC + o_begin, q + i * OC + o_begin, scale + o_begin, x[t * C + i],
                 o_end - o_begin);
    if (T4 == 0) return;

    // As in the float kernel, each block is packed into contiguous 16-column panels, and
    // the weights are dequantized while packing: the block is then plain floats, reused by
    // every group of 4 rows, and the float 4 x 16 block does the rest.
    const int64_t tile_cols = avx2::kTileCols, tile_depth = avx2::kTileDepth;
    thread_local std::vector<float> packed;
    packed.resize(tile_depth * (tile_cols + 16));
    for (int64_t o0 = o_begin; o0 < o_end; o0 += tile_cols) {
        const int64_t o1 = std::min(o0 + tile_cols, o_end);
        const int64_t n16 = (o1 - o0) / 16 * 16;
        for (int64_t i0 = 0; i0 < C; i0 += tile_depth) {
            const int64_t i1 = std::min(i0 + tile_depth, C), d = i1 - i0;
            for (int64_t j = 0; j < n16; j += 16) {
                const __m256 s0 = _mm256_loadu_ps(scale + o0 + j);
                const __m256 s1 = _mm256_loadu_ps(scale + o0 + j + 8);
                for (int64_t i = 0; i < d; ++i) {
                    const int8_t* src = q + (i0 + i) * OC + o0 + j;
                    float* dst = packed.data() + j * d + i * 16;
                    _mm256_storeu_ps(dst, dequant8(src, s0));
                    _mm256_storeu_ps(dst + 8, dequant8(src + 8, s1));
                }
            }
            for (int64_t t = 0; t < T4; t += kRows) {
                float* r = out + t * OC;
                const float* xr = x + t * C;
                for (int64_t j = 0; j < n16; j += 16)
                    avx2::block_4x16(r + o0 + j, OC, xr + i0, C, packed.data() + j * d, 16, 0, d);
                int64_t j = o0 + n16;
                for (; j + 8 <= o1; j += 8)
                    block_4x8(r + j, OC, xr, C, q + j, scale + j, OC, i0, i1);
                for (; j < o1; ++j) block_4x1(r + j, OC, xr, C, q + j, scale[j], OC, i0, i1);
            }
        }
    }
}

void matmul_bt_cols(float* out, const float* x, const int8_t* q, const float* scale,
                    const float* bias, int64_t T, int64_t C, int64_t N, int64_t n_begin,
                    int64_t n_end) {
    const int64_t C8 = C - C % 8;
    for (int64_t t = 0; t < T; ++t) {
        const float* xr = x + t * C;
        int64_t n = n_begin;
        for (; n + 4 <= n_end; n += 4) {  // 4 rows of W per pass, as in the float kernel
            const int8_t* q0 = q + n * C;
            const __m256 s0 = _mm256_set1_ps(scale[n]), s1 = _mm256_set1_ps(scale[n + 1]),
                         s2 = _mm256_set1_ps(scale[n + 2]), s3 = _mm256_set1_ps(scale[n + 3]);
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            for (int64_t i = 0; i < C8; i += 8) {
                const __m256 xv = _mm256_loadu_ps(xr + i);
                a0 = _mm256_fmadd_ps(xv, dequant8(q0 + i, s0), a0);
                a1 = _mm256_fmadd_ps(xv, dequant8(q0 + C + i, s1), a1);
                a2 = _mm256_fmadd_ps(xv, dequant8(q0 + 2 * C + i, s2), a2);
                a3 = _mm256_fmadd_ps(xv, dequant8(q0 + 3 * C + i, s3), a3);
            }
            const __m256 acc[4] = {a0, a1, a2, a3};
            for (int k = 0; k < 4; ++k)
                out[t * N + n + k] = dot_finish(acc[k], xr, q0 + k * C, scale[n + k], C8, C) +
                                     (bias ? bias[n + k] : 0.0f);
        }
        for (; n < n_end; ++n) {
            const int8_t* qr = q + n * C;
            const __m256 s = _mm256_set1_ps(scale[n]);
            __m256 a = _mm256_setzero_ps();
            for (int64_t i = 0; i < C8; i += 8)
                a = _mm256_fmadd_ps(_mm256_loadu_ps(xr + i), dequant8(qr + i, s), a);
            out[t * N + n] = dot_finish(a, xr, qr, scale[n], C8, C) + (bias ? bias[n] : 0.0f);
        }
    }
}

}  // namespace engine::ops::int8
