// test_ops.cpp — tests for ops/matmul.h, ops/norm.h, ops/activations.h,
//                ops/softmax.h, ops/attention.h.
//
// Part 1 (always runs): small cases with answers worked out by hand or with a
//         double-precision reference, plus shape-error checks.
// Part 2 (needs files): compares each op with what PyTorch's GPT-2 produced.
//         Create the files first:   python tools/dump_reference.py
//         The tests look in $ENGINE_GPT2_DIR, or <repo>/models/gpt2 by default,
//         and are SKIPPED (not failed) when the files are missing.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "core/tensor.h"
#include "loader/safetensors.h"
#include "ops/activations.h"
#include "ops/attention.h"
#include "ops/matmul.h"
#include "quant/quantize.h"
#include "ops/norm.h"
#include "ops/softmax.h"
#include "runtime/thread_pool.h"

using namespace engine;

namespace {

// Fill a tensor with values in [-1, 1) from a fixed seed (same numbers every run).
void fill_random(Tensor& t, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& v : t.span<float>()) v = dist(rng);
}

// Result of comparing our output with a reference.
struct Diff {
    double max_abs = 0;     // largest |ours - ref|
    int64_t bad = 0;        // elements outside atol + rtol * |ref|
    int64_t first_bad = -1; // index of the first such element
};

Diff compare(std::span<const float> ours, std::span<const float> ref, double atol,
             double rtol) {
    Diff d;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double err = std::fabs(double(ours[i]) - double(ref[i]));
        if (!(err <= atol + rtol * std::fabs(double(ref[i])))) {  // also catches NaN
            if (d.bad++ == 0) d.first_bad = static_cast<int64_t>(i);
        }
        if (err > d.max_abs || std::isnan(err)) d.max_abs = err;
    }
    return d;
}

#define EXPECT_CLOSE(ours, ref, atol, rtol)                                             \
    do {                                                                                \
        auto o_ = (ours);                                                               \
        auto r_ = (ref);                                                                \
        ASSERT_EQ(o_.size(), r_.size());                                                \
        Diff d_ = compare(o_, r_, (atol), (rtol));                                      \
        EXPECT_EQ(d_.bad, 0) << d_.bad << " of " << r_.size()                          \
                             << " elements differ; first at index " << d_.first_bad   \
                             << " (ours " << o_[d_.first_bad] << ", ref "            \
                             << r_[d_.first_bad] << "); max abs error " << d_.max_abs; \
        RecordProperty("max_abs_error", std::to_string(d_.max_abs));                    \
    } while (0)

}  // namespace

// =====================================================================================
// Part 1: hand-checked cases
// =====================================================================================

TEST(Matmul, SmallHandExampleWithBias) {
    // x [2,3] @ w [3,2] + b
    float x[] = {1, 2, 3,
                 4, 5, 6};
    float w[] = {1, 0,
                 0, 1,
                 1, 1};
    float b[] = {10, 20};
    float out[4];
    ops::matmul(out, x, w, b, 2, 3, 2);
    // row 0: [1+3, 2+3] + b = [14, 25];  row 1: [4+6, 5+6] + b = [20, 31]
    EXPECT_FLOAT_EQ(out[0], 14);
    EXPECT_FLOAT_EQ(out[1], 25);
    EXPECT_FLOAT_EQ(out[2], 20);
    EXPECT_FLOAT_EQ(out[3], 31);

    ops::matmul(out, x, w, nullptr, 2, 3, 2);  // no bias
    EXPECT_FLOAT_EQ(out[0], 4);
    EXPECT_FLOAT_EQ(out[3], 11);
}

TEST(Matmul, MatchesDoublePrecisionReferenceOnOddSizes) {
    // Odd sizes catch indexing mistakes that square or power-of-two sizes hide.
    const int64_t T = 7, C = 13, OC = 5;
    Tensor x = Tensor::zeros({T, C}), w = Tensor::zeros({C, OC}), b = Tensor::zeros({OC});
    fill_random(x, 1);
    fill_random(w, 2);
    fill_random(b, 3);
    Tensor out = Tensor::zeros({T, OC});
    ops::matmul(out, x, w, &b);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t o = 0; o < OC; ++o) {
            double ref = b.at(o);
            for (int64_t i = 0; i < C; ++i) ref += double(x.at(t, i)) * w.at(i, o);
            EXPECT_NEAR(out.at(t, o), ref, 1e-5) << "t=" << t << " o=" << o;
        }
}

TEST(Matmul, TransposedVersionAgreesWithPlainVersion) {
    // matmul_bt with W [N, C] must equal matmul with W^T [C, N].
    const int64_t T = 5, C = 11, N = 9;
    Tensor x = Tensor::zeros({T, C}), w_nc = Tensor::zeros({N, C}), b = Tensor::zeros({N});
    fill_random(x, 4);
    fill_random(w_nc, 5);
    fill_random(b, 6);
    Tensor w_cn = Tensor::zeros({C, N});
    for (int64_t n = 0; n < N; ++n)
        for (int64_t i = 0; i < C; ++i) w_cn.at(i, n) = w_nc.at(n, i);

    Tensor a = Tensor::zeros({T, N}), c = Tensor::zeros({T, N});
    ops::matmul_bt(a, x, w_nc, &b);
    ops::matmul(c, x, w_cn, &b);
    EXPECT_CLOSE(a.span<float>(), c.span<float>(), 1e-5, 0);
}

// ---- Cache-blocked matmul (Day 23) ------------------------------------------------------
// The tiled kernel adds the products for each output in the same order as the naive one,
// so they must agree bit for bit. The shapes cross every tile edge: T not a multiple of 4,
// C not a multiple of 128, OC not a multiple of 256, plus GPT-2's real shapes.

TEST(MatmulTiled, BitIdenticalToNaiveAcrossTileEdges) {
    for (const auto& [T, C, OC] : {std::tuple<int64_t, int64_t, int64_t>{1, 768, 2304},
                                   {4, 128, 256}, {7, 300, 600}, {130, 33, 513}, {2, 50, 70},
                                   {3, 1, 1}, {5, 3072, 768}, {9, 768, 3072}}) {
        Tensor x = Tensor::zeros({T, C}), w = Tensor::zeros({C, OC}), b = Tensor::zeros({OC});
        fill_random(x, 30);
        fill_random(w, 31);
        fill_random(b, 32);
        for (const float* bias : std::initializer_list<const float*>{b.data<float>(), nullptr}) {
            std::vector<float> ref(T * OC), out(T * OC, -1.0f);
            ops::matmul_cols(ref.data(), x.data<float>(), w.data<float>(), bias, T, C, OC, 0,
                             OC);
            ops::matmul_tiled_cols(out.data(), x.data<float>(), w.data<float>(), bias, T, C,
                                   OC, 0, OC);
            EXPECT_EQ(out, ref) << "T " << T << " C " << C << " OC " << OC
                                << (bias ? " with bias" : " no bias");
        }
    }
}

TEST(MatmulTiled, WritesOnlyItsColumnRange) {
    // One thread's share: columns [b, e). Columns outside it belong to other threads and
    // must not be touched. The range starts and ends off the tile grid.
    const int64_t T = 6, C = 200, OC = 700, b = 5, e = 517;
    Tensor x = Tensor::zeros({T, C}), w = Tensor::zeros({C, OC}), bias = Tensor::zeros({OC});
    fill_random(x, 33);
    fill_random(w, 34);
    fill_random(bias, 35);
    std::vector<float> ref(T * OC), out(T * OC, -1.0f);
    ops::matmul_cols(ref.data(), x.data<float>(), w.data<float>(), bias.data<float>(), T, C,
                     OC, 0, OC);
    ops::matmul_tiled_cols(out.data(), x.data<float>(), w.data<float>(), bias.data<float>(), T,
                           C, OC, b, e);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t o = 0; o < OC; ++o) {
            const float want = (o >= b && o < e) ? ref[t * OC + o] : -1.0f;
            ASSERT_EQ(out[t * OC + o], want) << "t=" << t << " o=" << o;
        }
}

// ---- AVX2 + FMA kernels (Day 24) ---------------------------------------------------------
// FMA rounds once per multiply-add, so the AVX2 matmul can't equal the scalar loop bit for
// bit. What it must equal exactly is the same sum done with std::fmaf: bias, then
// fma(x[t,i], w[i,o], .) for i = 0, 1, 2, ... Every path in the kernel (4x16, 4x8 and 4x1
// blocks, the single-row loop) follows that order, which is also what keeps the output the
// same for any thread count. The shapes reach every path.

TEST(MatmulAvx2, EqualsFmaReferenceOnEveryPath) {
    for (const auto& [T, C, OC] : {std::tuple<int64_t, int64_t, int64_t>{1, 768, 2304},
                                   {4, 128, 256}, {7, 300, 600}, {130, 33, 513},
                                   {2, 50, 70}, {6, 20, 13}, {3, 1, 1}, {5, 3072, 768},
                                   {9, 768, 3072}}) {
        Tensor x = Tensor::zeros({T, C}), w = Tensor::zeros({C, OC}), b = Tensor::zeros({OC});
        fill_random(x, 40);
        fill_random(w, 41);
        fill_random(b, 42);
        const float* xp = x.data<float>();
        const float* wp = w.data<float>();
        for (const float* bias : std::initializer_list<const float*>{b.data<float>(), nullptr}) {
            std::vector<float> ref(T * OC), out(T * OC, -1.0f);
            for (int64_t t = 0; t < T; ++t)
                for (int64_t o = 0; o < OC; ++o) {
                    float s = bias ? bias[o] : 0.0f;
                    for (int64_t i = 0; i < C; ++i) s = std::fmaf(xp[t * C + i], wp[i * OC + o], s);
                    ref[t * OC + o] = s;
                }
            ops::avx2::matmul_cols(out.data(), xp, wp, bias, T, C, OC, 0, OC);
            EXPECT_EQ(out, ref) << "T " << T << " C " << C << " OC " << OC
                                << (bias ? " with bias" : " no bias");
        }
    }
}

TEST(MatmulAvx2, WritesOnlyItsColumnRange) {
    // One thread's share, columns [5, 517) of 700, starting and ending off every block
    // edge. T = 6: one group of 4 rows plus 2 single rows.
    const int64_t T = 6, C = 200, OC = 700, b = 5, e = 517;
    Tensor x = Tensor::zeros({T, C}), w = Tensor::zeros({C, OC}), bias = Tensor::zeros({OC});
    fill_random(x, 43);
    fill_random(w, 44);
    fill_random(bias, 45);
    std::vector<float> ref(T * OC), out(T * OC, -1.0f);
    ops::avx2::matmul_cols(ref.data(), x.data<float>(), w.data<float>(), bias.data<float>(),
                           T, C, OC, 0, OC);
    ops::avx2::matmul_cols(out.data(), x.data<float>(), w.data<float>(), bias.data<float>(),
                           T, C, OC, b, e);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t o = 0; o < OC; ++o) {
            const float want = (o >= b && o < e) ? ref[t * OC + o] : -1.0f;
            ASSERT_EQ(out[t * OC + o], want) << "t=" << t << " o=" << o;
        }
}

TEST(MatmulBtAvx2, MatchesDoublePrecisionReference) {
    // The dot products sum 8 lanes separately, so the order differs from the scalar loop;
    // compare against double precision instead. C = 13 and 769 leave a scalar tail after
    // the 8-wide part; N = 7 and 9 leave rows after the groups of 4; the range [1, N - 1)
    // checks that only those outputs are written.
    for (const auto& [T, C, N] : {std::tuple<int64_t, int64_t, int64_t>{1, 768, 50},
                                  {3, 13, 7}, {2, 769, 9}, {4, 1, 6}, {1, 8, 4}}) {
        Tensor x = Tensor::zeros({T, C}), w = Tensor::zeros({N, C}), b = Tensor::zeros({N});
        fill_random(x, 46);
        fill_random(w, 47);
        fill_random(b, 48);
        std::vector<float> out(T * N, -1.0f);
        ops::avx2::matmul_bt_cols(out.data(), x.data<float>(), w.data<float>(), b.data<float>(),
                                  T, C, N, 1, N - 1);
        for (int64_t t = 0; t < T; ++t)
            for (int64_t n = 0; n < N; ++n) {
                if (n < 1 || n >= N - 1) {
                    ASSERT_EQ(out[t * N + n], -1.0f) << "wrote outside its range, n=" << n;
                    continue;
                }
                double ref = b.at(n);
                for (int64_t i = 0; i < C; ++i) ref += double(x.at(t, i)) * w.at(n, i);
                EXPECT_NEAR(out[t * N + n], ref, 1e-4) << "T " << T << " C " << C
                                                       << " t=" << t << " n=" << n;
            }
    }
}

// ---- int8 weights (Day 27) ---------------------------------------------------------------
// The int8 kernels turn each weight back into q * scale in registers and then do exactly
// what the float AVX2 kernels do, so on the dequantized weights they must match those
// kernels bit for bit, on every path (4x16 / 4x8 / 4x1 blocks, single rows, dot-product
// tails). Everything already tested about the float kernels then holds for int8 too.

TEST(MatmulInt8, EqualsFloatKernelOnDequantizedWeights) {
    for (const auto& [T, C, OC] : {std::tuple<int64_t, int64_t, int64_t>{1, 768, 2304},
                                   {4, 128, 256}, {7, 300, 600}, {130, 33, 513},
                                   {2, 50, 70}, {6, 20, 13}, {3, 1, 1}, {5, 3072, 768}}) {
        Tensor x = Tensor::zeros({T, C}), w = Tensor::zeros({C, OC}), b = Tensor::zeros({OC});
        fill_random(x, 50);
        fill_random(w, 51);
        fill_random(b, 52);
        const quant::Int8Matrix q = quant::quantize(w.data<float>(), C, OC, quant::Axis::Columns);
        const std::vector<float> wd = quant::dequantize(q);
        for (const float* bias : std::initializer_list<const float*>{b.data<float>(), nullptr}) {
            std::vector<float> ref(T * OC), out(T * OC, -1.0f);
            ops::avx2::matmul_cols(ref.data(), x.data<float>(), wd.data(), bias, T, C, OC, 0, OC);
            ops::matmul_int8(out.data(), x.data<float>(), q, bias, T);
            EXPECT_EQ(out, ref) << "T " << T << " C " << C << " OC " << OC
                                << (bias ? " with bias" : " no bias");
        }
    }
}

TEST(MatmulInt8, WritesOnlyItsColumnRange) {
    const int64_t T = 6, C = 200, OC = 700, b = 5, e = 517;
    Tensor x = Tensor::zeros({T, C}), w = Tensor::zeros({C, OC});
    fill_random(x, 53);
    fill_random(w, 54);
    const quant::Int8Matrix q = quant::quantize(w.data<float>(), C, OC, quant::Axis::Columns);
    std::vector<float> ref(T * OC), out(T * OC, -1.0f);
    ops::int8::matmul_cols(ref.data(), x.data<float>(), q.q.data(), q.scale.data(), nullptr, T,
                           C, OC, 0, OC);
    ops::int8::matmul_cols(out.data(), x.data<float>(), q.q.data(), q.scale.data(), nullptr, T,
                           C, OC, b, e);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t o = 0; o < OC; ++o) {
            const float want = (o >= b && o < e) ? ref[t * OC + o] : -1.0f;
            ASSERT_EQ(out[t * OC + o], want) << "t=" << t << " o=" << o;
        }
}

TEST(MatmulBtInt8, EqualsFloatKernelOnDequantizedWeights) {
    // C = 13 and 769 leave a tail after the 8-wide part; N = 7 and 9 leave rows after the
    // groups of 4; the range [1, N - 1) must be the only part written.
    for (const auto& [T, C, N] : {std::tuple<int64_t, int64_t, int64_t>{1, 768, 50},
                                  {3, 13, 7}, {2, 769, 9}, {4, 1, 6}, {1, 8, 4}}) {
        Tensor x = Tensor::zeros({T, C}), w = Tensor::zeros({N, C}), b = Tensor::zeros({N});
        fill_random(x, 55);
        fill_random(w, 56);
        fill_random(b, 57);
        const quant::Int8Matrix q = quant::quantize(w.data<float>(), N, C, quant::Axis::Columns);
        const std::vector<float> wd = quant::dequantize(q);
        std::vector<float> ref(T * N, -1.0f), out(T * N, -1.0f);
        ops::avx2::matmul_bt_cols(ref.data(), x.data<float>(), wd.data(), b.data<float>(), T, C,
                                  N, 1, N - 1);
        ops::int8::matmul_bt_cols(out.data(), x.data<float>(), q.q.data(), q.scale.data(),
                                  b.data<float>(), T, C, N, 1, N - 1);
        EXPECT_EQ(out, ref) << "T " << T << " C " << C << " N " << N;
    }
}

TEST(MatmulInt8, ThreadsGiveBitIdenticalResults) {
    const int64_t T = 9, C = 200, OC = 600, N = 37;
    Tensor x = Tensor::zeros({T, C}), w = Tensor::zeros({C, OC}), wt = Tensor::zeros({N, C});
    fill_random(x, 58);
    fill_random(w, 59);
    fill_random(wt, 60);
    const quant::Int8Matrix q = quant::quantize(w.data<float>(), C, OC, quant::Axis::Columns);
    const quant::Int8Matrix qt = quant::quantize(wt.data<float>(), N, C, quant::Axis::Columns);
    std::vector<float> ref(T * OC), ref_bt(T * N);
    ops::matmul_int8(ref.data(), x.data<float>(), q, nullptr, T);
    ops::matmul_bt_int8(ref_bt.data(), x.data<float>(), qt, nullptr, T);
    for (int threads : {2, 3, 8}) {
        ThreadPool pool(threads);
        std::vector<float> out(T * OC), out_bt(T * N);
        ops::matmul_int8(out.data(), x.data<float>(), q, nullptr, T, &pool);
        ops::matmul_bt_int8(out_bt.data(), x.data<float>(), qt, nullptr, T, &pool);
        EXPECT_EQ(out, ref) << threads << " threads";
        EXPECT_EQ(out_bt, ref_bt) << threads << " threads";
    }
}

TEST(Matmul, RejectsWrongShapes) {
    Tensor x = Tensor::zeros({2, 3}), w = Tensor::zeros({4, 5}), out = Tensor::zeros({2, 5});
    EXPECT_THROW(ops::matmul(out, x, w, nullptr), std::invalid_argument);  // 3 != 4
    Tensor w_ok = Tensor::zeros({3, 5}), bad_out = Tensor::zeros({2, 4});
    EXPECT_THROW(ops::matmul(bad_out, x, w_ok, nullptr), std::invalid_argument);
    Tensor bad_bias = Tensor::zeros({4});
    EXPECT_THROW(ops::matmul(out, x, w_ok, &bad_bias), std::invalid_argument);
    EXPECT_NO_THROW(ops::matmul(out, x, w_ok, nullptr));
}

TEST(LayerNorm, HandExample) {
    // x = [1,2,3,4]: mean 2.5, variance (2.25+0.25+0.25+2.25)/4 = 1.25
    float x[] = {1, 2, 3, 4};
    float gamma[] = {1, 1, 1, 1}, beta[] = {0, 0, 0, 0};
    float out[4];
    ops::layernorm(out, x, gamma, beta, 1, 4);
    const double rstd = 1.0 / std::sqrt(1.25 + 1e-5);
    EXPECT_NEAR(out[0], -1.5 * rstd, 1e-6);
    EXPECT_NEAR(out[1], -0.5 * rstd, 1e-6);
    EXPECT_NEAR(out[2], 0.5 * rstd, 1e-6);
    EXPECT_NEAR(out[3], 1.5 * rstd, 1e-6);

    // gamma scales and beta shifts each feature.
    float gamma2[] = {2, 2, 2, 2}, beta2[] = {1, 1, 1, 1};
    ops::layernorm(out, x, gamma2, beta2, 1, 4);
    EXPECT_NEAR(out[0], 2 * -1.5 * rstd + 1, 1e-6);
}

TEST(LayerNorm, EachRowGetsMeanZeroVarianceOne) {
    const int64_t T = 3, C = 768;
    Tensor x = Tensor::zeros({T, C}), out = Tensor::zeros({T, C});
    fill_random(x, 7);
    for (int64_t i = 0; i < C; ++i) x.at(1, i) = x.at(1, i) * 100 + 500;  // big offset
    Tensor gamma = Tensor::zeros({C}), beta = Tensor::zeros({C});
    for (float& g : gamma.span<float>()) g = 1;
    ops::layernorm(out, x, gamma, beta);
    for (int64_t t = 0; t < T; ++t) {
        double mean = 0, var = 0;
        for (float v : out.row(t)) mean += v;
        mean /= C;
        for (float v : out.row(t)) var += (v - mean) * (v - mean);
        var /= C;
        EXPECT_NEAR(mean, 0.0, 1e-5) << "row " << t;
        EXPECT_NEAR(var, 1.0, 1e-3) << "row " << t;
    }
}

TEST(LayerNorm, ConstantRowGivesBetaNotNaN) {
    // Variance 0: without eps this would divide by zero.
    float x[] = {5, 5, 5}, gamma[] = {1, 1, 1}, beta[] = {0.1f, 0.2f, 0.3f};
    float out[3];
    ops::layernorm(out, x, gamma, beta, 1, 3);
    EXPECT_FLOAT_EQ(out[0], 0.1f);
    EXPECT_FLOAT_EQ(out[1], 0.2f);
    EXPECT_FLOAT_EQ(out[2], 0.3f);
}

TEST(LayerNorm, InPlaceMatchesOutOfPlace) {
    const int64_t T = 4, C = 32;
    Tensor x = Tensor::zeros({T, C}), gamma = Tensor::zeros({C}), beta = Tensor::zeros({C});
    fill_random(x, 8);
    fill_random(gamma, 9);
    fill_random(beta, 10);
    Tensor out = Tensor::zeros({T, C});
    ops::layernorm(out, x, gamma, beta);
    ops::layernorm(x, x, gamma, beta);  // in place
    EXPECT_CLOSE(x.span<float>(), out.span<float>(), 0, 0);  // bit-identical
}

TEST(LayerNorm, RejectsWrongShapes) {
    Tensor x = Tensor::zeros({2, 4}), out = Tensor::zeros({2, 4});
    Tensor g = Tensor::zeros({3}), b = Tensor::zeros({4});
    EXPECT_THROW(ops::layernorm(out, x, g, b), std::invalid_argument);
}

TEST(Gelu, KnownValues) {
    // Values from the tanh formula, computed in double precision.
    EXPECT_FLOAT_EQ(ops::gelu_tanh(0.0f), 0.0f);
    EXPECT_NEAR(ops::gelu_tanh(1.0f), 0.8411920, 1e-6);
    EXPECT_NEAR(ops::gelu_tanh(-1.0f), -0.1588080, 1e-6);
    EXPECT_NEAR(ops::gelu_tanh(0.5f), 0.3457140, 1e-6);
    EXPECT_NEAR(ops::gelu_tanh(3.0f), 2.9963626, 1e-6);
    EXPECT_NEAR(ops::gelu_tanh(-3.0f), -0.0036374, 1e-6);
}

TEST(Gelu, BehavesLikeReluFarFromZeroAndNeverNaN) {
    EXPECT_FLOAT_EQ(ops::gelu_tanh(10.0f), 10.0f);
    EXPECT_NEAR(ops::gelu_tanh(-10.0f), 0.0f, 1e-6);
    for (float v : {100.0f, -100.0f, 1e4f, -1e4f}) EXPECT_FALSE(std::isnan(ops::gelu_tanh(v))) << v;
}

TEST(Gelu, TensorVersionWorksInPlace) {
    Tensor x = Tensor::zeros({2, 3});
    fill_random(x, 11);
    std::vector<float> expected;
    for (float v : x.span<float>()) expected.push_back(ops::gelu_tanh(v));
    ops::gelu_tanh(x, x);
    EXPECT_CLOSE(x.span<float>(), std::span<const float>(expected), 0, 0);
    Tensor wrong = Tensor::zeros({4});
    EXPECT_THROW(ops::gelu_tanh(wrong, x), std::invalid_argument);
}

TEST(Softmax, HandExample) {
    float x[] = {1, 2, 3};
    ops::softmax(x, 3);
    // e^1, e^2, e^3 divided by their sum
    const double z = std::exp(1.0) + std::exp(2.0) + std::exp(3.0);
    EXPECT_NEAR(x[0], std::exp(1.0) / z, 1e-7);  // 0.0900306
    EXPECT_NEAR(x[1], std::exp(2.0) / z, 1e-7);  // 0.2447285
    EXPECT_NEAR(x[2], std::exp(3.0) / z, 1e-7);  // 0.6652410
}

TEST(Softmax, LargeValuesDontOverflow) {
    // Without subtracting the max, exp(1000) = inf and the result is NaN.
    float big[] = {1000, 1001, 1002}, small[] = {-1000, -999, -998}, ref[] = {1, 2, 3};
    ops::softmax(big, 3);
    ops::softmax(small, 3);
    ops::softmax(ref, 3);
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(big[i], ref[i], 1e-6) << i;
        EXPECT_NEAR(small[i], ref[i], 1e-6) << i;
    }
}

TEST(Softmax, SumsToOneAndKeepsOrder) {
    Tensor x = Tensor::zeros({1000});
    fill_random(x, 12);
    for (float& v : x.span<float>()) v *= 20;  // spread out, like real attention scores
    std::vector<float> before(x.span<float>().begin(), x.span<float>().end());
    ops::softmax(x);
    double sum = 0;
    for (float v : x.span<float>()) {
        EXPECT_GT(v, 0.0f);
        sum += v;
    }
    EXPECT_NEAR(sum, 1.0, 1e-5);
    for (int i = 1; i < 1000; ++i)  // bigger score -> bigger weight
        EXPECT_EQ(before[i] > before[i - 1], x.at(i) > x.at(i - 1)) << i;
}

TEST(Softmax, SingleElementAndEmpty) {
    float one[] = {-123.0f};
    ops::softmax(one, 1);
    EXPECT_FLOAT_EQ(one[0], 1.0f);
    ops::softmax(one, 0);  // no-op, must not crash
}

TEST(Softmax, TensorVersionWorksPerRow) {
    Tensor x = Tensor::zeros({2, 3});
    x.at(0, 0) = 1; x.at(0, 1) = 2; x.at(0, 2) = 3;
    x.at(1, 0) = 0; x.at(1, 1) = 0; x.at(1, 2) = 0;
    ops::softmax(x);
    EXPECT_NEAR(x.at(0, 0) + x.at(0, 1) + x.at(0, 2), 1.0f, 1e-6);
    for (int j = 0; j < 3; ++j) EXPECT_NEAR(x.at(1, j), 1.0f / 3, 1e-7);  // row 1 untouched by row 0
}

namespace {
// Plain double-precision attention: builds the full T x T score matrix, writes -inf
// into the future half (exactly what PyTorch does), softmaxes each row. Deliberately
// written differently from ops/attention.h so the two can't share a bug.
std::vector<double> reference_attention(const Tensor& qkv, int64_t n_head) {
    const int64_t T = qkv.size(0), C = qkv.size(1) / 3, hs = C / n_head;
    std::vector<double> out(T * C, 0.0);
    for (int64_t h = 0; h < n_head; ++h) {
        std::vector<double> w(T * T);
        for (int64_t t = 0; t < T; ++t)
            for (int64_t s = 0; s < T; ++s) {
                double dot = 0;
                for (int64_t d = 0; d < hs; ++d)
                    dot += double(qkv.at(t, h * hs + d)) * qkv.at(s, C + h * hs + d);
                w[t * T + s] = s <= t ? dot / std::sqrt(double(hs))
                                      : -std::numeric_limits<double>::infinity();
            }
        for (int64_t t = 0; t < T; ++t) {
            double m = -std::numeric_limits<double>::infinity(), z = 0;
            for (int64_t s = 0; s < T; ++s) m = std::max(m, w[t * T + s]);
            for (int64_t s = 0; s < T; ++s) z += (w[t * T + s] = std::exp(w[t * T + s] - m));
            for (int64_t s = 0; s < T; ++s)
                for (int64_t d = 0; d < hs; ++d)
                    out[t * C + h * hs + d] += w[t * T + s] / z * qkv.at(s, 2 * C + h * hs + d);
        }
    }
    return out;
}
}  // namespace

TEST(Attention, HandExampleTwoTokensOneHead) {
    // C = 2, one head, rows are [q | k | v].
    Tensor qkv = Tensor::zeros({2, 6});
    float rows[2][6] = {{1, 0, /*k*/ 1, 0, /*v*/ 1, 2},
                        {0, 1, /*k*/ 0, 2, /*v*/ 3, 4}};
    for (int t = 0; t < 2; ++t)
        for (int j = 0; j < 6; ++j) qkv.at(t, j) = rows[t][j];
    Tensor out = Tensor::zeros({2, 2});
    ops::causal_self_attention(out, qkv, 1);

    // Token 0 can only see itself: its output is exactly v0.
    EXPECT_FLOAT_EQ(out.at(0, 0), 1);
    EXPECT_FLOAT_EQ(out.at(0, 1), 2);
    // Token 1: scores q1.k0 = 0 and q1.k1 = 2, scaled by 1/sqrt(2).
    const double s1 = 2 / std::sqrt(2.0);
    const double w1 = std::exp(s1) / (1 + std::exp(s1)), w0 = 1 - w1;  // 0.1956, 0.8044
    EXPECT_NEAR(out.at(1, 0), w0 * 1 + w1 * 3, 1e-6);  // 2.6089
    EXPECT_NEAR(out.at(1, 1), w0 * 2 + w1 * 4, 1e-6);  // 3.6089
}

TEST(Attention, FirstTokenOutputIsItsOwnValueInEveryHead) {
    const int64_t T = 4, C = 12, nh = 3;
    Tensor qkv = Tensor::zeros({T, 3 * C}), out = Tensor::zeros({T, C});
    fill_random(qkv, 13);
    ops::causal_self_attention(out, qkv, nh);
    for (int64_t i = 0; i < C; ++i) EXPECT_FLOAT_EQ(out.at(0, i), qkv.at(0, 2 * C + i));
}

TEST(Attention, MatchesFullMatrixReferenceWithSeveralHeads) {
    const int64_t T = 9, C = 24, nh = 4;  // head size 6
    Tensor qkv = Tensor::zeros({T, 3 * C}), out = Tensor::zeros({T, C});
    fill_random(qkv, 14);
    for (float& v : qkv.span<float>()) v *= 3;  // larger scores -> peakier softmax
    ops::causal_self_attention(out, qkv, nh);
    const std::vector<double> ref = reference_attention(qkv, nh);
    for (int64_t i = 0; i < T * C; ++i) EXPECT_NEAR(out.data<float>()[i], ref[i], 1e-5) << i;
}

TEST(Attention, IsCausalFutureTokensChangeNothingBefore) {
    const int64_t T = 6, C = 8, nh = 2;
    Tensor qkv = Tensor::zeros({T, 3 * C}), a = Tensor::zeros({T, C}), b = Tensor::zeros({T, C});
    fill_random(qkv, 15);
    ops::causal_self_attention(a, qkv, nh);
    for (int64_t j = 0; j < 3 * C; ++j) qkv.at(T - 1, j) += 5.0f;  // change ONLY the last token
    ops::causal_self_attention(b, qkv, nh);
    for (int64_t t = 0; t < T - 1; ++t)
        for (int64_t i = 0; i < C; ++i) EXPECT_EQ(a.at(t, i), b.at(t, i)) << "t=" << t;
    bool last_changed = false;
    for (int64_t i = 0; i < C; ++i) last_changed |= a.at(T - 1, i) != b.at(T - 1, i);
    EXPECT_TRUE(last_changed);
}

TEST(Attention, RejectsWrongShapes) {
    Tensor qkv = Tensor::zeros({3, 3 * 8}), out = Tensor::zeros({3, 8});
    EXPECT_THROW(ops::causal_self_attention(out, qkv, 3), std::invalid_argument);  // 8 % 3
    Tensor not3 = Tensor::zeros({3, 25});
    EXPECT_THROW(ops::causal_self_attention(out, not3, 1), std::invalid_argument);
    Tensor bad_out = Tensor::zeros({3, 7});
    EXPECT_THROW(ops::causal_self_attention(bad_out, qkv, 2), std::invalid_argument);
    EXPECT_NO_THROW(ops::causal_self_attention(out, qkv, 2));
}

// ---- attention_with_cache (Day 17) ------------------------------------------------------

namespace {
// Copy rows [from, to) of qkv's k and v parts into cache buffers of C floats per row,
// the way Gpt2::forward fills the KV cache.
void fill_cache(const Tensor& qkv, int64_t from, int64_t to, std::vector<float>& k,
                std::vector<float>& v) {
    const int64_t C = qkv.size(1) / 3;
    for (int64_t t = from; t < to; ++t)
        for (int64_t i = 0; i < C; ++i) {
            k[t * C + i] = qkv.at(t, C + i);
            v[t * C + i] = qkv.at(t, 2 * C + i);
        }
}
}  // namespace

TEST(AttentionWithCache, WholeSequenceAtPositionZeroIsBitIdentical) {
    // pos = 0 and all T tokens: the same arithmetic in the same order as
    // causal_self_attention, so the result must match exactly, not just closely.
    const int64_t T = 9, C = 24, nh = 4;
    Tensor qkv = Tensor::zeros({T, 3 * C}), ref = Tensor::zeros({T, C});
    fill_random(qkv, 16);
    ops::causal_self_attention(ref, qkv, nh);
    std::vector<float> k(T * C), v(T * C), att(nh * T), out(T * C);
    fill_cache(qkv, 0, T, k, v);
    ops::attention_with_cache(out.data(), qkv.data<float>(), k.data(), v.data(), att.data(), T,
                              0, C, nh);
    for (int64_t i = 0; i < T * C; ++i) EXPECT_EQ(out[i], ref.data<float>()[i]) << i;
}

TEST(AttentionWithCache, OneTokenAtATimeEqualsFullSequence) {
    // Feed tokens one by one: token t's query sees the cached k, v of tokens 0..t.
    const int64_t T = 7, C = 12, nh = 3;
    Tensor qkv = Tensor::zeros({T, 3 * C}), ref = Tensor::zeros({T, C});
    fill_random(qkv, 17);
    ops::causal_self_attention(ref, qkv, nh);
    std::vector<float> k(T * C), v(T * C), att(nh * T), out(C);
    for (int64_t t = 0; t < T; ++t) {
        fill_cache(qkv, t, t + 1, k, v);  // only the new token's k, v are added
        ops::attention_with_cache(out.data(), qkv.data<float>() + t * 3 * C, k.data(),
                                  v.data(), att.data(), 1, t, C, nh);
        for (int64_t i = 0; i < C; ++i) EXPECT_EQ(out[i], ref.at(t, i)) << "t=" << t;
    }
}

TEST(AttentionWithCache, PrefixFromCacheThenAChunk) {
    // 5 tokens already cached, then 4 new ones in one call (pos = 5, T = 4).
    const int64_t T = 9, C = 24, nh = 4, P = 5;
    Tensor qkv = Tensor::zeros({T, 3 * C}), ref = Tensor::zeros({T, C});
    fill_random(qkv, 18);
    ops::causal_self_attention(ref, qkv, nh);
    std::vector<float> k(T * C), v(T * C), att(nh * T), out((T - P) * C);
    fill_cache(qkv, 0, T, k, v);
    ops::attention_with_cache(out.data(), qkv.data<float>() + P * 3 * C, k.data(), v.data(),
                              att.data(), T - P, P, C, nh);
    for (int64_t t = P; t < T; ++t)
        for (int64_t i = 0; i < C; ++i) EXPECT_EQ(out[(t - P) * C + i], ref.at(t, i));
}

// ---- Multi-threaded (Day 20) -------------------------------------------------------------
// With a thread pool, each output is still computed by one thread with the same
// arithmetic, so the results must be bit-identical to one thread, for any thread count.

TEST(Threaded, MatmulAndMatmulBtEqualSingleThreaded) {
    for (const auto& [T, C, OC] : {std::tuple<int64_t, int64_t, int64_t>{1, 24, 72},
                                   {5, 24, 96}, {3, 64, 7}, {9, 200, 600}}) {
        Tensor x = Tensor::zeros({T, C}), w = Tensor::zeros({C, OC}), wt = Tensor::zeros({OC, C}),
               b = Tensor::zeros({OC});
        fill_random(x, 20);
        fill_random(w, 21);
        fill_random(wt, 22);
        fill_random(b, 23);
        std::vector<float> ref(T * OC), ref_bt(T * OC);
        ops::matmul(ref.data(), x.data<float>(), w.data<float>(), b.data<float>(), T, C, OC);
        ops::matmul_bt(ref_bt.data(), x.data<float>(), wt.data<float>(), b.data<float>(), T, C,
                       OC);
        for (int threads : {2, 3, 8}) {
            ThreadPool pool(threads);
            std::vector<float> out(T * OC, -1.0f), out_bt(T * OC, -1.0f);
            ops::matmul(out.data(), x.data<float>(), w.data<float>(), b.data<float>(), T, C, OC,
                        &pool);
            ops::matmul_bt(out_bt.data(), x.data<float>(), wt.data<float>(), b.data<float>(), T,
                           C, OC, &pool);
            EXPECT_EQ(out, ref) << threads << " threads, T " << T << " OC " << OC;
            EXPECT_EQ(out_bt, ref_bt) << threads << " threads, T " << T << " OC " << OC;
        }
    }
}

TEST(Threaded, AttentionHeadsEqualSingleThreaded) {
    const int64_t T = 4, P = 5, C = 24, nh = 4;  // 4 new tokens after 5 cached ones
    Tensor qkv = Tensor::zeros({P + T, 3 * C});
    fill_random(qkv, 24);
    std::vector<float> k((P + T) * C), v((P + T) * C);
    fill_cache(qkv, 0, P + T, k, v);
    std::vector<float> att(nh * (P + T)), ref(T * C);
    const float* q = qkv.data<float>() + P * 3 * C;
    ops::attention_with_cache(ref.data(), q, k.data(), v.data(), att.data(), T, P, C, nh);
    for (int threads : {2, 3, 8}) {
        ThreadPool pool(threads);
        std::vector<float> out(T * C, -1.0f);
        ops::attention_with_cache(out.data(), q, k.data(), v.data(), att.data(), T, P, C, nh,
                                  &pool);
        EXPECT_EQ(out, ref) << threads << " threads";
    }
}

// =====================================================================================
// Part 2: compare with PyTorch GPT-2 (files from tools/dump_reference.py)
// =====================================================================================

namespace {

// Same tolerance as the plan's checkpoint (1e-4), relative part for large values.
constexpr double kAtol = 1e-4, kRtol = 1e-4;

class Gpt2Reference : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        const char* env = std::getenv("ENGINE_GPT2_DIR");
        dir_ = env ? env : std::string(ENGINE_SOURCE_DIR) + "/models/gpt2";
        const std::string w = dir_ + "/model.safetensors", r = dir_ + "/reference.safetensors";
        if (!std::filesystem::exists(w) || !std::filesystem::exists(r)) return;
        weights_ = std::make_unique<SafeTensors>(w);
        ref_ = std::make_unique<SafeTensors>(r);
    }
    static void TearDownTestSuite() {
        weights_.reset();
        ref_.reset();
    }
    void SetUp() override {
        if (!weights_)
            GTEST_SKIP() << "no model.safetensors + reference.safetensors in " << dir_
                         << " (run: python tools/dump_reference.py)";
    }

    // The original GPT-2 file names weights "h.0.ln_1.weight"; a checkpoint saved by
    // transformers' save_pretrained uses "transformer.h.0.ln_1.weight". Accept both.
    // (const char* rather than std::string: a temporary string argument makes GCC warn
    // that the returned reference might dangle, although it points into the file.)
    static const Tensor& W(const char* name) {
        if (weights_->contains(name)) return weights_->get(name);
        return weights_->get(std::string("transformer.") + name);  // throws if missing
    }
    static const Tensor& R(const char* name) { return ref_->get(name); }
    static bool has_ref(const char* name) { return ref_->contains(name); }
    static int64_t T() { return R("h0.ln_1.in").size(0); }

    static std::string dir_;
    static std::unique_ptr<SafeTensors> weights_, ref_;
};
std::string Gpt2Reference::dir_;
std::unique_ptr<SafeTensors> Gpt2Reference::weights_, Gpt2Reference::ref_;

}  // namespace

TEST_F(Gpt2Reference, LayerNormLn1) {
    const Tensor& in = R("h0.ln_1.in");
    Tensor out = Tensor::zeros({in.size(0), in.size(1)});
    ops::layernorm(out, in, W("h.0.ln_1.weight"), W("h.0.ln_1.bias"));
    EXPECT_CLOSE(out.span<float>(), R("h0.ln_1.out").span<float>(), kAtol, kRtol);
}

TEST_F(Gpt2Reference, MatmulAttentionQkv) {  // [T,768] @ [768,2304]
    const Tensor& w = W("h.0.attn.c_attn.weight");
    Tensor out = Tensor::zeros({T(), w.size(1)});
    ops::matmul(out, R("h0.ln_1.out"), w, &W("h.0.attn.c_attn.bias"));
    EXPECT_CLOSE(out.span<float>(), R("h0.attn.c_attn.out").span<float>(), kAtol, kRtol);
}

TEST_F(Gpt2Reference, LayerNormLn2) {
    const Tensor& in = R("h0.ln_2.in");
    Tensor out = Tensor::zeros({in.size(0), in.size(1)});
    ops::layernorm(out, in, W("h.0.ln_2.weight"), W("h.0.ln_2.bias"));
    EXPECT_CLOSE(out.span<float>(), R("h0.ln_2.out").span<float>(), kAtol, kRtol);
}

TEST_F(Gpt2Reference, MatmulMlpUp) {  // [T,768] @ [768,3072]
    const Tensor& w = W("h.0.mlp.c_fc.weight");
    Tensor out = Tensor::zeros({T(), w.size(1)});
    ops::matmul(out, R("h0.ln_2.out"), w, &W("h.0.mlp.c_fc.bias"));
    EXPECT_CLOSE(out.span<float>(), R("h0.mlp.c_fc.out").span<float>(), kAtol, kRtol);
}

TEST_F(Gpt2Reference, Gelu) {
    const Tensor& in = R("h0.mlp.c_fc.out");
    Tensor out = Tensor::zeros({in.size(0), in.size(1)});
    ops::gelu_tanh(out, in);
    EXPECT_CLOSE(out.span<float>(), R("h0.mlp.act.out").span<float>(), kAtol, kRtol);
}

TEST_F(Gpt2Reference, MatmulMlpDown) {  // [T,3072] @ [3072,768]
    const Tensor& w = W("h.0.mlp.c_proj.weight");
    Tensor out = Tensor::zeros({T(), w.size(1)});
    ops::matmul(out, R("h0.mlp.act.out"), w, &W("h.0.mlp.c_proj.bias"));
    EXPECT_CLOSE(out.span<float>(), R("h0.mlp.c_proj.out").span<float>(), kAtol, kRtol);
}

TEST_F(Gpt2Reference, WholeMlpChainedFromOurOwnOutputs) {
    // ln_2 -> c_fc -> GELU -> c_proj, each step fed by OUR previous output, so small
    // errors accumulate the way they will in the real forward pass.
    const int64_t C = 768;
    const Tensor& fc_w = W("h.0.mlp.c_fc.weight");
    Tensor ln = Tensor::zeros({T(), C}), up = Tensor::zeros({T(), fc_w.size(1)}),
           down = Tensor::zeros({T(), C});
    ops::layernorm(ln, R("h0.ln_2.in"), W("h.0.ln_2.weight"), W("h.0.ln_2.bias"));
    ops::matmul(up, ln, fc_w, &W("h.0.mlp.c_fc.bias"));
    ops::gelu_tanh(up, up);
    ops::matmul(down, up, W("h.0.mlp.c_proj.weight"), &W("h.0.mlp.c_proj.bias"));
    EXPECT_CLOSE(down.span<float>(), R("h0.mlp.c_proj.out").span<float>(), kAtol, kRtol);
}

TEST_F(Gpt2Reference, FinalLayerNorm) {
    const Tensor& in = R("ln_f.in");
    Tensor out = Tensor::zeros({in.size(0), in.size(1)});
    ops::layernorm(out, in, W("ln_f.weight"), W("ln_f.bias"));
    EXPECT_CLOSE(out.span<float>(), R("ln_f.out").span<float>(), kAtol, kRtol);
}

TEST_F(Gpt2Reference, LogitsAndNextTokenPrediction) {
    // logits = ln_f.out @ wte^T: GPT-2 reuses the token-embedding table as its
    // output layer, stored [vocab, 768], hence matmul_bt.
    const Tensor& wte = W("wte.weight");
    const Tensor& ref = R("logits");
    Tensor out = Tensor::zeros({T(), wte.size(0)});
    ops::matmul_bt(out, R("ln_f.out"), wte, nullptr);
    EXPECT_CLOSE(out.span<float>(), ref.span<float>(), kAtol, kRtol);

    // The thing that matters for generation: the same most likely next token.
    for (int64_t t = 0; t < T(); ++t) {
        std::span<const float> ours = out.row(t);
        std::span<const float> theirs = ref.row(t);
        EXPECT_EQ(std::max_element(ours.begin(), ours.end()) - ours.begin(),
                  std::max_element(theirs.begin(), theirs.end()) - theirs.begin())
            << "position " << t;
    }
}

// ---- Day 8: attention and one whole transformer block ------------------------------

#define REQUIRE_REF(name)                                                            \
    if (!has_ref(name))                                                              \
        GTEST_SKIP() << "reference file has no '" << name                           \
                     << "': it's from an older dump_reference.py, run it again"

constexpr int64_t kNumHeads = 12;  // GPT-2 small

TEST_F(Gpt2Reference, AttentionWithOutputProjection) {
    REQUIRE_REF("h0.attn.c_proj.out");
    const int64_t C = 768;
    Tensor y = Tensor::zeros({T(), C}), out = Tensor::zeros({T(), C});
    ops::causal_self_attention(y, R("h0.attn.c_attn.out"), kNumHeads);
    ops::matmul(out, y, W("h.0.attn.c_proj.weight"), &W("h.0.attn.c_proj.bias"));
    EXPECT_CLOSE(out.span<float>(), R("h0.attn.c_proj.out").span<float>(), kAtol, kRtol);
}

TEST_F(Gpt2Reference, FullTransformerBlock) {
    // The Day 8 checkpoint: block 0 computed entirely by our ops, starting from the
    // block's input, each step fed by OUR previous output:
    //     x = x + c_proj(attention(c_attn(ln_1(x))))
    //     x = x + mlp_proj(gelu(c_fc(ln_2(x))))
    REQUIRE_REF("h0.out");
    const int64_t C = 768, T_ = T();
    const Tensor& in = R("h0.ln_1.in");
    Tensor x = Tensor::zeros({T_, C}), xn = Tensor::zeros({T_, C}),
           qkv = Tensor::zeros({T_, 3 * C}), y = Tensor::zeros({T_, C}),
           proj = Tensor::zeros({T_, C}), h = Tensor::zeros({T_, 4 * C});
    std::copy(in.span<float>().begin(), in.span<float>().end(), x.span<float>().begin());

    // attention half
    ops::layernorm(xn, x, W("h.0.ln_1.weight"), W("h.0.ln_1.bias"));
    ops::matmul(qkv, xn, W("h.0.attn.c_attn.weight"), &W("h.0.attn.c_attn.bias"));
    ops::causal_self_attention(y, qkv, kNumHeads);
    ops::matmul(proj, y, W("h.0.attn.c_proj.weight"), &W("h.0.attn.c_proj.bias"));
    for (int64_t i = 0; i < T_ * C; ++i) x.data<float>()[i] += proj.data<float>()[i];

    // MLP half
    ops::layernorm(xn, x, W("h.0.ln_2.weight"), W("h.0.ln_2.bias"));
    ops::matmul(h, xn, W("h.0.mlp.c_fc.weight"), &W("h.0.mlp.c_fc.bias"));
    ops::gelu_tanh(h, h);
    ops::matmul(proj, h, W("h.0.mlp.c_proj.weight"), &W("h.0.mlp.c_proj.bias"));
    for (int64_t i = 0; i < T_ * C; ++i) x.data<float>()[i] += proj.data<float>()[i];

    EXPECT_CLOSE(x.span<float>(), R("h0.out").span<float>(), kAtol, kRtol);
}