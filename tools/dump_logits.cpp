// dump_logits.cpp — run our GPT-2 on given token ids and save the logits, so they can
// be compared with PyTorch by hand (see tools/compare_logits.py).
//
// usage: dump_logits <model_dir> <out.bin> <token id> [<token id> ...]
//   e.g. ./build/dump_logits models/gpt2 /tmp/ours.bin 15496 11 616 1438 318
//
// Writes the logits for EVERY position as raw float32, row by row: T x 50257 floats.
// Also prints the 5 most likely next tokens after the last position.

#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#include "model/gpt2.h"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <model_dir> <out.bin> <token id> [<token id> ...]\n", argv[0]);
        return 2;
    }
    try {
        engine::Gpt2 model(argv[1]);
        std::vector<int32_t> tokens;
        for (int i = 3; i < argc; ++i) tokens.push_back(std::stoi(argv[i]));

        const int64_t T = static_cast<int64_t>(tokens.size());
        const int64_t V = model.config().vocab_size;
        engine::RunState state = model.make_run_state(T);
        std::vector<float> logits(T * V);
        model.forward(tokens, state, logits);

        std::ofstream(argv[2], std::ios::binary)
            .write(reinterpret_cast<const char*>(logits.data()),
                   static_cast<std::streamsize>(logits.size() * sizeof(float)));
        std::printf("wrote %lld x %lld logits to %s\n", static_cast<long long>(T),
                    static_cast<long long>(V), argv[2]);

        // Top 5 next tokens after the last position.
        const float* last = logits.data() + (T - 1) * V;
        std::vector<int> idx(static_cast<size_t>(V));
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                          [&](int a, int b) { return last[a] > last[b]; });
        std::printf("top 5 next tokens (id: logit):");
        for (int i = 0; i < 5; ++i) std::printf("  %d: %.4f", idx[i], last[idx[i]]);
        std::printf("\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}