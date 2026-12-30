// peak_fma.cpp — the fastest this CPU can multiply-add, to compare the kernels against
// (Day 25). Built with -mavx2 -mfma, like the kernels.
//
// Theory for one core: 2 FMA units x 8 floats x 2 operations = 32 FLOP per cycle. But
// the clock speed changes with load and temperature, and WSL can't read it, so this
// measures the ceiling instead: 10 independent chains of FMAs on registers, no memory.
// One FMA takes 4 cycles before its result can be used again and 2 can start every cycle,
// so it takes at least 8 independent chains to keep both units busy.

#include <benchmark/benchmark.h>
#include <immintrin.h>

namespace {

void BM_PeakFma(benchmark::State& state) {
    constexpr int kChains = 10;
    constexpr int64_t kSteps = 10000;
    const __m256 a = _mm256_set1_ps(0.999f), b = _mm256_set1_ps(0.001f);
    __m256 acc[kChains];
    for (auto& v : acc) v = _mm256_set1_ps(1.0f);
    for (auto _ : state) {
        for (int64_t s = 0; s < kSteps; ++s)
            for (auto& v : acc) v = _mm256_fmadd_ps(v, a, b);
        for (auto& v : acc) benchmark::DoNotOptimize(v);
    }
    // 8 lanes x 2 operations per FMA.
    state.counters["GFLOP/s"] =
        benchmark::Counter(16.0 * kChains * kSteps * state.iterations() * 1e-9,
                           benchmark::Counter::kIsRate);
}

}  // namespace

BENCHMARK(BM_PeakFma);
