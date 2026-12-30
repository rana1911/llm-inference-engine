// hugepages.cpp — does backing the weights with 2 MB pages make decoding faster? (Day 25)
//
// Decoding reads all of GPT-2's weights (about 500 MB) once per token. With normal 4 KB
// pages that is about 120,000 pages, far more than the TLB (the CPU's cache of page
// addresses) holds, so many loads first wait for a page-table walk. A 2 MB page covers
// 512 times as much memory per TLB entry.
//
// The experiment does the weight reads of one decode step (12 layers x 4 matmuls at
// T = 1, then the logits) on two copies of GPT-2-sized random weights in anonymous
// memory: one with madvise(MADV_HUGEPAGE), one with MADV_NOHUGEPAGE. The model's own
// weights are memory-mapped from the safetensors file, where Linux mostly doesn't use huge
// pages, which is why this copies them into anonymous memory first. Each copy's huge-page
// coverage is read from /proc/self/smaps.
//
//   ./build-release/hugepages [threads=8] [tokens=200]
//
// TLB-miss counts need hardware counters (not available under WSL2):
//   perf stat -e dTLB-load-misses,dTLB-loads ./build-release/hugepages

#include "ops/matmul.h"
#include "runtime/thread_pool.h"

#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace engine;

namespace {

constexpr int64_t kC = 768, kHidden = 3072, kLayers = 12, kVocab = 50257;
constexpr int64_t kLayerFloats = kC * 3 * kC + kC * kC + kC * kHidden + kHidden * kC;
constexpr int64_t kFloats = kLayers * kLayerFloats + kVocab * kC;
constexpr size_t kBytes = kFloats * sizeof(float);
constexpr size_t kHuge = 2 << 20;  // 2 MB

// kBytes of anonymous memory starting on a 2 MB boundary (huge pages need the alignment).
float* map_weights(bool huge) {
    void* raw = mmap(nullptr, kBytes + kHuge, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) std::exit(1);
    auto* p = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(raw) + kHuge - 1) & ~(kHuge - 1));
    madvise(p, kBytes, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
    for (int64_t i = 0; i < kFloats; ++i) p[i] = dist(rng);  // also touches every page
    return p;
}

// kB of [p, p + kBytes) backed by huge pages, summed over smaps entries that overlap it.
long huge_kb(const float* p) {
    const auto lo = reinterpret_cast<uintptr_t>(p), hi = lo + kBytes;
    std::ifstream smaps("/proc/self/smaps");
    std::string line;
    bool inside = false;
    long kb = 0;
    while (std::getline(smaps, line)) {
        uintptr_t a = 0, b = 0;
        if (std::sscanf(line.c_str(), "%lx-%lx ", &a, &b) == 2 && line.find(':') > line.find(' '))
            inside = a < hi && b > lo;
        else if (inside && line.rfind("AnonHugePages:", 0) == 0)
            kb += std::stol(line.substr(14));
    }
    return kb;
}

// The weight reads of one decode step.
void decode_step(const float* w, const float* x, float* out, ThreadPool* pool) {
    const float* p = w;
    for (int64_t l = 0; l < kLayers; ++l) {
        ops::matmul(out, x, p, nullptr, 1, kC, 3 * kC, pool), p += kC * 3 * kC;
        ops::matmul(out, x, p, nullptr, 1, kC, kC, pool), p += kC * kC;
        ops::matmul(out, x, p, nullptr, 1, kC, kHidden, pool), p += kC * kHidden;
        ops::matmul(out, x, p, nullptr, 1, kHidden, kC, pool), p += kHidden * kC;
    }
    ops::matmul_bt(out, x, p, nullptr, 1, kC, kVocab, pool);
}

}  // namespace

int main(int argc, char** argv) {
    const int threads = argc > 1 ? std::atoi(argv[1]) : 8;
    const int tokens = argc > 2 ? std::atoi(argv[2]) : 200;
    ThreadPool pool(threads);
    std::vector<float> x(kHidden, 0.01f), out(kVocab);

    std::printf("%.0f MB of weights, %d threads, %d tokens per run\n\n", kBytes / 1e6, threads,
                tokens);
    std::printf("%-12s %12s %10s %10s\n", "pages", "huge (MB)", "p50 (ms)", "p99 (ms)");
    // Alternate the two modes twice, so neither always runs first.
    for (int round = 0; round < 2; ++round)
        for (bool huge : {false, true}) {
            float* w = map_weights(huge);
            for (int i = 0; i < 5; ++i) decode_step(w, x.data(), out.data(), &pool);  // warm-up
            std::vector<double> ms(tokens);
            for (auto& m : ms) {
                const auto t0 = std::chrono::steady_clock::now();
                decode_step(w, x.data(), out.data(), &pool);
                m = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                        .count();
            }
            std::sort(ms.begin(), ms.end());
            std::printf("%-12s %12.0f %10.2f %10.2f\n", huge ? "2 MB" : "4 KB",
                        huge_kb(w) / 1024.0, ms[tokens / 2], ms[tokens * 99 / 100]);
            munmap(w, kBytes);  // the unaligned head of the mapping stays; it's at most 2 MB
        }
}
