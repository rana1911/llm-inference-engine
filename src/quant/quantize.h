#pragma once
// quantize.h — per-channel symmetric int8 weight quantization (Day 26).
//
// Each weight w is stored as one int8 q with w ≈ q * scale, one scale per output channel:
//
//     scale = max |w| over the channel / 127
//     q     = round(w / scale), in [-127, 127]
//
// Symmetric: zero maps to q = 0 and the range is the same on both sides, so there's no
// zero point to add back. Per channel: each column (or row) gets its own scale, so one
// channel with large weights doesn't cost precision in the others. -128 is never used,
// which keeps the range symmetric.
//
// Every value is off by at most scale / 2 after dequantizing. The bytes to read drop to a
// quarter (1 byte per weight instead of 4), plus one float per channel.

#include <cstdint>
#include <vector>

namespace engine::quant {

// Which way the output channels run.
enum class Axis {
    Columns,  // a scale per column: GPT-2's four per-layer matmuls ([in, out], so one per
              // output), and wte for the logits (one per hidden dimension, Day 27)
    Rows,     // a scale per row: one per output channel of an [out, in] matrix
};

struct Int8Matrix {
    std::vector<int8_t> q;     // rows x cols, same layout as the float matrix
    std::vector<float> scale;  // one per output channel
    int64_t rows = 0, cols = 0;
    Axis axis = Axis::Columns;
};

// w is rows x cols, row-major.
Int8Matrix quantize(const float* w, int64_t rows, int64_t cols, Axis axis);

// Back to float: q * scale. For tests and for checking quality (perplexity, Day 29).
std::vector<float> dequantize(const Int8Matrix& m);

}  // namespace engine::quant
