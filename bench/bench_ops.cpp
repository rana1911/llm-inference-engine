// bench_ops.cpp — microbenchmarks for every op, at the shapes GPT-2 small uses.
//
// Build and run (Release only; Debug numbers are meaningless):
//     cmake -B build-release -DCMAKE_BUILD_TYPE=Release -DENGINE_SANITIZE=OFF
//     cmake --build build-release --target bench_ops -j
//     ./build-release/bench_ops
//     ./build-release/bench_ops --benchmark_filter=Matmul          # only some ops
//     ./build-release/bench_ops --benchmark_repetitions=5 --benchmark_report_aggregates_only=true
//                                                                   # mean/median/stddev of 5
//
// Each benchmark runs one op many times on random data and reports the time per call.
// Matmul and attention also report GFLOP/s, the number to watch when the kernels get
// tiled (Day 23) and vectorized (Day 24). The shapes:
//
//   T = 1    one token: what each step costs once the KV cache exists (Day 17)
//   T = 128  a prompt of 128 tokens: what prefill costs
//
//   Matmul/QKV       [T,768]  @ [768,2304]    c_attn (q, k and v for all heads)
//   Matmul/AttnProj  [T,768]  @ [768,768]     attn c_proj
//   Matmul/MlpUp     [T,768]  @ [768,3072]    mlp c_fc
//   Matmul/MlpDown   [T,3072] @ [3072,768]    mlp c_proj
//   MatmulTiled/...  the same four shapes with the Day 23 kernel (no SIMD intrinsics)
//   MatmulNaive/...  the same four shapes with the week-1 loop
//   MatmulBt/Logits  [T,768]  @ wte^T [768,50257]   final logits (T = 1 only: one row
//                                                    is what generation needs)
//   MatmulBtScalar/Logits  the same with the pre-AVX2 dot products
//
// Matmul_* and MatmulBt_* are what the model runs (AVX2 + FMA from Day 24).
//   LayerNorm  [T,768]     Gelu  [T,3072]     Softmax  one row of 50257 (the logits)
//   Attention  12 heads, head size 64, T tokens (the work grows with T^2)
//
// The weights are random: speed does not depend on the values, only on the shapes.

#include <benchmark/benchmark.h>

#include <cstdint>
#include <random>
#include <vector>

#include "ops/activations.h"
#include "ops/attention.h"
#include "ops/matmul.h"
#include "ops/norm.h"
#include "ops/softmax.h"
#include "runtime/thread_pool.h"

namespace {

using namespace engine::ops;

constexpr int64_t kC = 768;       // GPT-2 small model width
constexpr int64_t kHidden = 3072; // MLP width (4 * C)
constexpr int64_t kHeads = 12;
constexpr int64_t kVocab = 50257;

std::vector<float> random_vec(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

// Report GFLOP/s: a multiply and an add count as 2 floating-point operations.
void set_flops(benchmark::State& state, double flops_per_call) {
    state.counters["GFLOP/s"] = benchmark::Counter(
        flops_per_call * static_cast<double>(state.iterations()) / 1e9,
        benchmark::Counter::kIsRate);
}

// ---- matmul: out[T,OC] = x[T,C] @ w[C,OC] + b -------------------------------------

// The model's kernel (AVX2, Day 24) and the two before it, on the same shapes.
enum class Kernel { Avx2, Tiled, Naive };

void run_matmul(benchmark::State& state, int64_t C, int64_t OC, Kernel k = Kernel::Avx2) {
    const int64_t T = state.range(0);
    const auto x = random_vec(T * C, 1);
    const auto w = random_vec(C * OC, 2);
    const auto b = random_vec(OC, 3);
    std::vector<float> out(T * OC);
    for (auto _ : state) {
        if (k == Kernel::Naive)
            matmul_cols(out.data(), x.data(), w.data(), b.data(), T, C, OC, 0, OC);
        else if (k == Kernel::Tiled)
            matmul_tiled_cols(out.data(), x.data(), w.data(), b.data(), T, C, OC, 0, OC);
        else
            matmul(out.data(), x.data(), w.data(), b.data(), T, C, OC);
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    set_flops(state, 2.0 * T * C * OC);
}

void BM_Matmul_QKV(benchmark::State& s) { run_matmul(s, kC, 3 * kC); }
void BM_Matmul_AttnProj(benchmark::State& s) { run_matmul(s, kC, kC); }
void BM_Matmul_MlpUp(benchmark::State& s) { run_matmul(s, kC, kHidden); }
void BM_Matmul_MlpDown(benchmark::State& s) { run_matmul(s, kHidden, kC); }
void BM_MatmulTiled_QKV(benchmark::State& s) { run_matmul(s, kC, 3 * kC, Kernel::Tiled); }
void BM_MatmulTiled_AttnProj(benchmark::State& s) { run_matmul(s, kC, kC, Kernel::Tiled); }
void BM_MatmulTiled_MlpUp(benchmark::State& s) { run_matmul(s, kC, kHidden, Kernel::Tiled); }
void BM_MatmulTiled_MlpDown(benchmark::State& s) { run_matmul(s, kHidden, kC, Kernel::Tiled); }
void BM_MatmulNaive_QKV(benchmark::State& s) { run_matmul(s, kC, 3 * kC, Kernel::Naive); }
void BM_MatmulNaive_AttnProj(benchmark::State& s) { run_matmul(s, kC, kC, Kernel::Naive); }
void BM_MatmulNaive_MlpUp(benchmark::State& s) { run_matmul(s, kC, kHidden, Kernel::Naive); }
void BM_MatmulNaive_MlpDown(benchmark::State& s) { run_matmul(s, kHidden, kC, Kernel::Naive); }

// ---- tile sweep (Day 25) ----------------------------------------------------------
// The AVX2 matmul at T = 128 with different blocks of W: tile_depth rows x tile_cols
// columns. The fastest settings go into kTileCols / kTileDepth in matmul_avx2.h.
// Run it alone (bench_ops --benchmark_filter=TileSweep); it has 100 cases.
void BM_TileSweep(benchmark::State& state) {
    static constexpr struct { const char* name; int64_t C, OC; } kShapes[] = {
        {"QKV", kC, 3 * kC}, {"AttnProj", kC, kC}, {"MlpUp", kC, kHidden}, {"MlpDown", kHidden, kC}};
    const auto& sh = kShapes[state.range(0)];
    const int64_t T = 128, tile_cols = state.range(1), tile_depth = state.range(2);
    const auto x = random_vec(T * sh.C, 1);
    const auto w = random_vec(sh.C * sh.OC, 2);
    const auto b = random_vec(sh.OC, 3);
    std::vector<float> out(T * sh.OC);
    for (auto _ : state) {
        avx2::matmul_cols_tiles(out.data(), x.data(), w.data(), b.data(), T, sh.C, sh.OC, 0,
                                sh.OC, tile_cols, tile_depth);
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    state.SetLabel(sh.name);
    set_flops(state, 2.0 * T * sh.C * sh.OC);
}

// ---- matmul_bt: the final logits against the tied embedding table ---------------

// scalar = true runs the pre-AVX2 dot-product loop, for comparison (Day 24).
void run_matmul_bt(benchmark::State& state, bool scalar) {
    const int64_t T = state.range(0);
    const auto x = random_vec(T * kC, 4);
    const auto wte = random_vec(kVocab * kC, 5);  // [vocab, C], about 154 MB
    std::vector<float> out(T * kVocab);
    for (auto _ : state) {
        if (scalar)
            matmul_bt_cols(out.data(), x.data(), wte.data(), nullptr, T, kC, kVocab, 0, kVocab);
        else
            matmul_bt(out.data(), x.data(), wte.data(), nullptr, T, kC, kVocab);
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    set_flops(state, 2.0 * T * kC * kVocab);
}

void BM_MatmulBt_Logits(benchmark::State& s) { run_matmul_bt(s, false); }
void BM_MatmulBtScalar_Logits(benchmark::State& s) { run_matmul_bt(s, true); }

// ---- layernorm, gelu, softmax ------------------------------------------------------

void BM_LayerNorm(benchmark::State& state) {
    const int64_t T = state.range(0);
    const auto x = random_vec(T * kC, 6);
    const auto gamma = random_vec(kC, 7);
    const auto beta = random_vec(kC, 8);
    std::vector<float> out(T * kC);
    for (auto _ : state) {
        layernorm(out.data(), x.data(), gamma.data(), beta.data(), T, kC);
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * T * kC);
}

void BM_Gelu(benchmark::State& state) {
    const int64_t T = state.range(0);
    const auto x = random_vec(T * kHidden, 9);
    std::vector<float> out(T * kHidden);
    for (auto _ : state) {
        gelu_tanh(out.data(), x.data(), T * kHidden);
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * T * kHidden);
}

void BM_Softmax_Logits(benchmark::State& state) {
    const auto logits = random_vec(kVocab, 10);
    std::vector<float> x(kVocab);
    for (auto _ : state) {
        state.PauseTiming();  // softmax works in place, so restore the input first
        x = logits;
        state.ResumeTiming();
        softmax(x.data(), kVocab);
        benchmark::DoNotOptimize(x.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * kVocab);
}

// ---- causal self-attention -----------------------------------------------------------

void BM_Attention(benchmark::State& state) {
    const int64_t T = state.range(0);
    const auto qkv = random_vec(T * 3 * kC, 11);
    std::vector<float> att(T);
    std::vector<float> out(T * kC);
    for (auto _ : state) {
        causal_self_attention(out.data(), qkv.data(), att.data(), T, kC, kHeads);
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    // For each head and token t: (t+1) scores of 64 multiply-adds, and the same again
    // for the weighted sum of values. Summed over t: T(T+1)/2 pairs.
    const double pairs = static_cast<double>(T) * (T + 1) / 2.0;
    set_flops(state, 2.0 * 2.0 * pairs * static_cast<double>(kC));
}

// ---- thread pool overhead (Day 19) ---------------------------------------------------
// The cost of one parallel_for that does no work: waking the workers and waiting for
// them. From Day 20 the model calls parallel_for about 60 times per token, so this
// number times 60 is the threading overhead per token.

void BM_ThreadPool_EmptyParallelFor(benchmark::State& state) {
    engine::ThreadPool pool(static_cast<int>(state.range(0)));
    for (auto _ : state) {
        pool.parallel_for(1024, [](int64_t b, int64_t e) { benchmark::DoNotOptimize(b + e); });
    }
}

}  // namespace

BENCHMARK(BM_ThreadPool_EmptyParallelFor)->Arg(1)->Arg(2)->Arg(4)->Arg(8)->Unit(benchmark::kMicrosecond)->UseRealTime();
BENCHMARK(BM_Matmul_QKV)->Arg(1)->Arg(128)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Matmul_AttnProj)->Arg(1)->Arg(128)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Matmul_MlpUp)->Arg(1)->Arg(128)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Matmul_MlpDown)->Arg(1)->Arg(128)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_MatmulTiled_QKV)->Arg(1)->Arg(128)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_MatmulTiled_AttnProj)->Arg(1)->Arg(128)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_MatmulTiled_MlpUp)->Arg(1)->Arg(128)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_MatmulTiled_MlpDown)->Arg(1)->Arg(128)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_MatmulNaive_QKV)->Arg(1)->Arg(128)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_MatmulNaive_AttnProj)->Arg(1)->Arg(128)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_MatmulNaive_MlpUp)->Arg(1)->Arg(128)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_MatmulNaive_MlpDown)->Arg(1)->Arg(128)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_TileSweep)
    ->ArgNames({"shape", "cols", "depth"})
    ->ArgsProduct({{0, 1, 2, 3}, {64, 128, 256, 512, 1024}, {64, 128, 256, 512, 768}})
    ->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_MatmulBt_Logits)->Arg(1)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_MatmulBtScalar_Logits)->Arg(1)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_LayerNorm)->Arg(1)->Arg(128)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Gelu)->Arg(1)->Arg(128)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Softmax_Logits)->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Attention)->Arg(32)->Arg(128)->Arg(512)->Unit(benchmark::kMicrosecond);

BENCHMARK_MAIN();