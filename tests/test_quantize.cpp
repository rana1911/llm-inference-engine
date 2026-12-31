// test_quantize.cpp — tests for per-channel symmetric int8 quantization (Day 26).
//
// Part 1 needs nothing: hand-checked values, the error bound, edge cases.
// Part 2 quantizes GPT-2's real weight matrices and reports the error.
//         Looks in $ENGINE_GPT2_DIR, or <repo>/models/gpt2 by default; SKIPPED if missing.

#include "quant/quantize.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "loader/safetensors.h"

using namespace engine;
using namespace engine::quant;

namespace {

std::vector<float> random_matrix(int64_t rows, int64_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.02f);  // about GPT-2's weight spread
    std::vector<float> w(rows * cols);
    for (float& v : w) v = dist(rng);
    return w;
}

// Largest |w - dequantized w| divided by the scale of its channel: must be <= 0.5.
double worst_error_in_scales(const std::vector<float>& w, const Int8Matrix& m) {
    const std::vector<float> d = dequantize(m);
    double worst = 0;
    for (int64_t r = 0; r < m.rows; ++r)
        for (int64_t c = 0; c < m.cols; ++c) {
            const float s = m.scale[m.axis == Axis::Columns ? c : r];
            const double err = std::fabs(double(w[r * m.cols + c]) - d[r * m.cols + c]);
            worst = std::max(worst, s > 0 ? err / s : err);
        }
    return worst;
}

}  // namespace

// =====================================================================================
// Part 1: no files needed
// =====================================================================================

TEST(Quantize, HandCheckedColumn) {
    // One column [0.5, -1.0, 0.25]: max |w| = 1, so scale = 1/127.
    // 0.5 * 127 = 63.5 rounds to the even 64; -1.0 → -127; 0.25 * 127 = 31.75 → 32.
    const std::vector<float> w = {0.5f, -1.0f, 0.25f};
    const Int8Matrix m = quantize(w.data(), 3, 1, Axis::Columns);
    ASSERT_EQ(m.scale.size(), 1u);
    EXPECT_FLOAT_EQ(m.scale[0], 1.0f / 127.0f);
    EXPECT_EQ(m.q, (std::vector<int8_t>{64, -127, 32}));
}

TEST(Quantize, OneScalePerOutputChannel) {
    // Columns of very different sizes: each gets its own scale, so the small column keeps
    // its precision (a single scale for the whole matrix would round it all to 0).
    const std::vector<float> w = {100.0f, 0.01f,   //
                                  -40.0f, -0.006f};
    const Int8Matrix m = quantize(w.data(), 2, 2, Axis::Columns);
    EXPECT_FLOAT_EQ(m.scale[0], 100.0f / 127.0f);
    EXPECT_FLOAT_EQ(m.scale[1], 0.01f / 127.0f);
    // -40 / (100/127) = -50.8 → -51; -0.006 / (0.01/127) = -76.2 → -76.
    EXPECT_EQ(m.q, (std::vector<int8_t>{127, 127, -51, -76}));
}

TEST(Quantize, ErrorIsAtMostHalfAScale) {
    for (Axis axis : {Axis::Columns, Axis::Rows}) {
        const std::vector<float> w = random_matrix(300, 70, 1);
        const Int8Matrix m = quantize(w.data(), 300, 70, axis);
        EXPECT_EQ(m.scale.size(), axis == Axis::Columns ? 70u : 300u);
        EXPECT_LE(worst_error_in_scales(w, m), 0.5 + 1e-4);
    }
}

TEST(Quantize, LargestWeightOfEachChannelMapsTo127) {
    const std::vector<float> w = random_matrix(64, 48, 2);
    const Int8Matrix m = quantize(w.data(), 64, 48, Axis::Columns);
    for (int64_t c = 0; c < 48; ++c) {
        int largest = 0;
        for (int64_t r = 0; r < 64; ++r) largest = std::max(largest, std::abs(int(m.q[r * 48 + c])));
        EXPECT_EQ(largest, 127) << "column " << c;
    }
    EXPECT_GE(*std::min_element(m.q.begin(), m.q.end()), -127) << "-128 is never used";
}

TEST(Quantize, RowsOfTheTransposeEqualColumns) {
    // Quantizing W per column must give exactly what quantizing W^T per row gives.
    const int64_t R = 37, C = 23;
    const std::vector<float> w = random_matrix(R, C, 3);
    std::vector<float> wt(C * R);
    for (int64_t r = 0; r < R; ++r)
        for (int64_t c = 0; c < C; ++c) wt[c * R + r] = w[r * C + c];
    const Int8Matrix a = quantize(w.data(), R, C, Axis::Columns);
    const Int8Matrix b = quantize(wt.data(), C, R, Axis::Rows);
    EXPECT_EQ(a.scale, b.scale);
    for (int64_t r = 0; r < R; ++r)
        for (int64_t c = 0; c < C; ++c) ASSERT_EQ(a.q[r * C + c], b.q[c * R + r]);
}

TEST(Quantize, AllZeroChannelStaysZero) {
    const std::vector<float> w = {0.0f, 1.0f,  //
                                  0.0f, -2.0f};
    const Int8Matrix m = quantize(w.data(), 2, 2, Axis::Columns);
    EXPECT_EQ(m.scale[0], 0.0f);
    EXPECT_EQ(m.q[0], 0);
    EXPECT_EQ(m.q[2], 0);
    const std::vector<float> d = dequantize(m);
    EXPECT_EQ(d[0], 0.0f);
    EXPECT_EQ(d[2], 0.0f);
    EXPECT_FALSE(std::isnan(d[0]));
}

// =====================================================================================
// Part 2: GPT-2's real weights
// =====================================================================================

TEST(QuantizeGpt2, EveryMatmulWeightWithinHalfAScale) {
    const char* env = std::getenv("ENGINE_GPT2_DIR");
    const std::string path =
        (env ? std::string(env) : std::string(ENGINE_SOURCE_DIR) + "/models/gpt2") +
        "/model.safetensors";
    if (!std::filesystem::exists(path)) GTEST_SKIP() << "no " << path;
    SafeTensors file(path);

    // The 4 per-layer matmul weights are [in, out]; wte (used for the logits) is [out, in].
    int checked = 0;
    double sum_sq_err = 0, sum_sq = 0;
    for (const std::string& name : file.names()) {
        const bool is_matmul = name.ends_with("c_attn.weight") || name.ends_with("c_proj.weight") ||
                               name.ends_with("c_fc.weight");
        const bool is_wte = name.ends_with("wte.weight");
        if (!is_matmul && !is_wte) continue;
        const Tensor& t = file.get(name);
        ASSERT_EQ(t.ndim(), 2u) << name;
        const int64_t rows = t.size(0), cols = t.size(1);
        const std::vector<float> w(t.data<float>(), t.data<float>() + rows * cols);
        const Int8Matrix m = quantize(w.data(), rows, cols, is_wte ? Axis::Rows : Axis::Columns);
        EXPECT_LE(worst_error_in_scales(w, m), 0.5 + 1e-4) << name;
        const std::vector<float> d = dequantize(m);
        for (size_t i = 0; i < w.size(); ++i) {
            sum_sq_err += double(w[i] - d[i]) * (w[i] - d[i]);
            sum_sq += double(w[i]) * w[i];
        }
        ++checked;
    }
    EXPECT_EQ(checked, 12 * 4 + 1);
    // Relative RMS error over all of them, for the record (int8 typically lands around 1%).
    const double rel = std::sqrt(sum_sq_err / sum_sq);
    std::printf("      int8 relative RMS error over %d matrices: %.3f%%\n", checked, 100 * rel);
    EXPECT_LT(rel, 0.05);
}
