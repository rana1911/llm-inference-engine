// quantize.cpp — per-channel symmetric int8 weight quantization (Day 26).

#include "quant/quantize.h"

#include <algorithm>
#include <cmath>

namespace engine::quant {

Int8Matrix quantize(const float* w, int64_t rows, int64_t cols, Axis axis) {
    Int8Matrix m;
    m.rows = rows;
    m.cols = cols;
    m.axis = axis;
    m.q.resize(rows * cols);
    m.scale.assign(axis == Axis::Columns ? cols : rows, 0.0f);

    // Channel of element (r, c).
    auto channel = [axis](int64_t r, int64_t c) { return axis == Axis::Columns ? c : r; };

    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < cols; ++c) {
            float& s = m.scale[channel(r, c)];
            s = std::max(s, std::fabs(w[r * cols + c]));  // max |w| for now
        }
    for (float& s : m.scale) s /= 127.0f;

    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < cols; ++c) {
            const float s = m.scale[channel(r, c)];
            // An all-zero channel has scale 0: its weights stay 0.
            // std::nearbyint rounds halves to even, like torch.round.
            const float v = s > 0.0f ? std::nearbyint(w[r * cols + c] / s) : 0.0f;
            m.q[r * cols + c] = static_cast<int8_t>(std::clamp(v, -127.0f, 127.0f));
        }
    return m;
}

std::vector<float> dequantize(const Int8Matrix& m) {
    std::vector<float> w(m.rows * m.cols);
    for (int64_t r = 0; r < m.rows; ++r)
        for (int64_t c = 0; c < m.cols; ++c)
            w[r * m.cols + c] =
                m.q[r * m.cols + c] * m.scale[m.axis == Axis::Columns ? c : r];
    return w;
}

}  // namespace engine::quant
