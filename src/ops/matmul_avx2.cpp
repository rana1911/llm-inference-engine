// matmul_avx2.cpp — AVX2 + FMA matmul kernels (Day 24). Built with -mavx2 -mfma.
//
// Deliberately includes no other engine header: inline functions from a header compiled
// here would get AVX2 and fused multiply-adds, and the linker could use that copy
// everywhere.
//
// FMA: _mm256_fmadd_ps(a, b, c) computes a*b + c for 8 floats with ONE rounding, in one
// instruction. std::fmaf does the same for one float, so the scalar edges below give
// exactly the same result as the vector code.

#include "ops/matmul_avx2.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <vector>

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

// The same for 8 columns, and for single columns at the right edge of a block.
inline void block_4x8(float* out, int64_t ldo, const float* x, int64_t ldx, const float* w,
                      int64_t ldw, int64_t i0, int64_t i1) {
    __m256 acc[kRows];
    for (int r = 0; r < kRows; ++r) acc[r] = _mm256_loadu_ps(out + r * ldo);
    for (int64_t i = i0; i < i1; ++i) {
        const __m256 w0 = _mm256_loadu_ps(w + i * ldw);
        for (int r = 0; r < kRows; ++r)
            acc[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(x + r * ldx + i), w0, acc[r]);
    }
    for (int r = 0; r < kRows; ++r) _mm256_storeu_ps(out + r * ldo, acc[r]);
}

inline void block_4x1(float* out, int64_t ldo, const float* x, int64_t ldx, const float* w,
                      int64_t ldw, int64_t i0, int64_t i1) {
    for (int r = 0; r < kRows; ++r) {
        float s = out[r * ldo];
        for (int64_t i = i0; i < i1; ++i) s = std::fmaf(x[r * ldx + i], w[i * ldw], s);
        out[r * ldo] = s;
    }
}

// out[0, n) += xv * w[0, n): one row of x, streaming W front to back (decoding).
inline void axpy(float* out, const float* w, float xv, int64_t n) {
    const __m256 xb = _mm256_set1_ps(xv);
    int64_t j = 0;
    for (; j + 8 <= n; j += 8)
        _mm256_storeu_ps(out + j, _mm256_fmadd_ps(xb, _mm256_loadu_ps(w + j),
                                                  _mm256_loadu_ps(out + j)));
    for (; j < n; ++j) out[j] = std::fmaf(xv, w[j], out[j]);
}

// Sum of the 8 lanes, always in the same order.
inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// One dot product: 8 lanes, then the lanes summed, then the last C % 8 elements.
inline float dot_finish(__m256 acc, const float* x, const float* w, int64_t i, int64_t C) {
    float s = hsum(acc);
    for (; i < C; ++i) s = std::fmaf(x[i], w[i], s);
    return s;
}

}  // namespace

void matmul_cols_tiles(float* out, const float* x, const float* w, const float* bias,
                       int64_t T, int64_t C, int64_t OC, int64_t o_begin, int64_t o_end,
                       int64_t tile_cols, int64_t tile_depth) {
    for (int64_t t = 0; t < T; ++t)
        for (int64_t o = o_begin; o < o_end; ++o) out[t * OC + o] = bias ? bias[o] : 0.0f;

    // Rows that don't fill a group of 4 (all of them when T = 1): stream W row by row,
    // which the hardware prefetcher follows. Nothing to reuse with one row.
    const int64_t T4 = T - T % kRows;
    for (int64_t t = T4; t < T; ++t)
        for (int64_t i = 0; i < C; ++i)
            axpy(out + t * OC + o_begin, w + i * OC + o_begin, x[t * C + i], o_end - o_begin);

    if (T4 == 0) return;
    // Each block of W is first copied into `packed` as panels of 16 columns, each panel
    // tile_depth rows x 16 floats with no gaps. Rows of W are OC floats apart (3-12 KB);
    // read in place, a 16-column strip of them falls into the same few L1 cache sets and
    // evicts itself. Packed, the strip is one contiguous run. The copy is paid once per
    // block and reused by every group of 4 rows.
    thread_local std::vector<float> packed;
    packed.resize(tile_depth * (tile_cols + 16));
    for (int64_t o0 = o_begin; o0 < o_end; o0 += tile_cols) {
        const int64_t o1 = std::min(o0 + tile_cols, o_end);
        const int64_t n16 = (o1 - o0) / 16 * 16;  // columns covered by 16-wide panels
        for (int64_t i0 = 0; i0 < C; i0 += tile_depth) {
            const int64_t i1 = std::min(i0 + tile_depth, C), d = i1 - i0;
            for (int64_t j = 0; j < n16; j += 16)
                for (int64_t i = 0; i < d; ++i)
                    std::copy_n(w + (i0 + i) * OC + o0 + j, 16, packed.data() + j * d + i * 16);
            for (int64_t t = 0; t < T4; t += kRows) {
                float* r = out + t * OC;
                const float* xr = x + t * C;
                for (int64_t j = 0; j < n16; j += 16)
                    block_4x16(r + o0 + j, OC, xr + i0, C, packed.data() + j * d, 16, 0, d);
                int64_t j = o0 + n16;
                for (; j + 8 <= o1; j += 8) block_4x8(r + j, OC, xr, C, w + j, OC, i0, i1);
                for (; j < o1; ++j) block_4x1(r + j, OC, xr, C, w + j, OC, i0, i1);
            }
        }
    }
}

void matmul_cols(float* out, const float* x, const float* w, const float* bias, int64_t T,
                 int64_t C, int64_t OC, int64_t o_begin, int64_t o_end) {
    matmul_cols_tiles(out, x, w, bias, T, C, OC, o_begin, o_end, kTileCols, kTileDepth);
}

void matmul_bt_cols(float* out, const float* x, const float* w, const float* bias, int64_t T,
                    int64_t C, int64_t N, int64_t n_begin, int64_t n_end) {
    const int64_t C8 = C - C % 8;
    for (int64_t t = 0; t < T; ++t) {
        const float* xr = x + t * C;
        int64_t n = n_begin;
        // 4 rows of W at a time: each load of x is used 4 times, and the 4 independent
        // sums keep the FMA unit busy while each one waits for its previous FMA.
        for (; n + 4 <= n_end; n += 4) {
            const float* w0 = w + n * C;
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            for (int64_t i = 0; i < C8; i += 8) {
                const __m256 xv = _mm256_loadu_ps(xr + i);
                a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w0 + i), a0);
                a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w0 + C + i), a1);
                a2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w0 + 2 * C + i), a2);
                a3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w0 + 3 * C + i), a3);
            }
            const __m256 acc[4] = {a0, a1, a2, a3};
            for (int k = 0; k < 4; ++k)
                out[t * N + n + k] = dot_finish(acc[k], xr, w0 + k * C, C8, C) +
                                     (bias ? bias[n + k] : 0.0f);
        }
        for (; n < n_end; ++n) {  // the last (n_end - n_begin) % 4 rows: same steps, one row
            const float* wr = w + n * C;
            __m256 a = _mm256_setzero_ps();
            for (int64_t i = 0; i < C8; i += 8)
                a = _mm256_fmadd_ps(_mm256_loadu_ps(xr + i), _mm256_loadu_ps(wr + i), a);
            out[t * N + n] = dot_finish(a, xr, wr, C8, C) + (bias ? bias[n] : 0.0f);
        }
    }
}

}  // namespace engine::ops::avx2
