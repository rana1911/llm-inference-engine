# Profiling notes (Day 22)

Where the engine spends its time, measured with `perf` on GPT-2 small, 1 thread, KV cache
on (state of `opt-2-threads`). Conclusion: **matrix multiplication is 94–98% of the time**,
and it is limited by memory traffic, not arithmetic. Everything else together is under
5%, so the next optimizations go into the matmul kernels and nowhere else.

## How it was measured

WSL2 runs in a Hyper-V virtual machine that does not expose hardware counters (`perf
stat -e cycles` reports "not supported"), so these profiles sample with a **timer**
(`cpu-clock`, 999 times per second) instead. That still shows which function was
running at each sample, which is all a hotspot profile needs. Cache-miss, branch-miss
and IPC counts need real hardware and are pending (see the end).

The build has optimizations and debug symbols, so function names show up:

```bash
cmake -B build-profile -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENGINE_SANITIZE=OFF
cmake --build build-profile -j
```

The ops are `inline`, so perf reports them under the thread-pool function that calls
them (`ThreadPool::parallel_for<matmul…>::_FUN`); the call graph (`perf report` without
`-g none`) shows the real function, marked `(inlined)`.

## Profile 1: prefill (long prompts)

```bash
sudo perf record -e cpu-clock -F 999 --call-graph dwarf -o /tmp/llm-perf.data -- \
    ./build-profile/bench_generate
sudo perf report -i /tmp/llm-perf.data --stdio --no-children --sort dso,symbol
```

`bench_generate` with its defaults: prompts of 32, 128 and 512 tokens, 5 runs each.
Almost all the time is the prompts (seconds each) rather than the few decode steps.

| # | Function | Time | Why |
|---|---|---|---|
| 1 | `matmul_cols` (QKV, attention projection, MLP up, MLP down) | **90.9%** | Nearly all of the arithmetic. For each of the T prompt rows it streams the whole weight matrix again, so the 85 MB of per-layer weights are read T times. |
| 2 | `attention_with_cache` | 5.4% | Each token attends to all earlier ones: grows with T², so mostly from the 512-token prompts. |
| 3 | `matmul_bt_cols` (logits) | 1.5% | Prefill needs the logits of the last position only. |
| | `Gpt2::forward` itself (LayerNorm, residual adds, copies), `tanhf` (GELU) | 0.7%, 0.5% | |

(Recording with `--call-graph dwarf` slows the run down, so its timings are not
benchmark numbers; the percentages are what matters.)

## Profile 2: decode (one token at a time)

```bash
sudo perf record -e cpu-clock -F 999 -g -o /tmp/decode.data -- \
    ./build-profile/llm -m ~/models/gpt2 -p "The" -n 300 --greedy -j 1
sudo perf report -i /tmp/decode.data --stdio --no-children --sort symbol -g none
```

A 1-token prompt and 300 generated tokens, so nearly every sample is a decode step.

| # | Function | Time | Why |
|---|---|---|---|
| 1 | `matmul_cols` (the 48 per-layer matmuls) | **61.2%** | With T = 1 every weight is used once per token: 85 MB read from RAM for about 85 M multiply-adds. Memory-bound. |
| 2 | `matmul_bt_cols` (logits) | **33.1%** | One matmul over the 154 MB embedding table, a third of each step. Its inner loop is a single running sum (a dot product), which the compiler does not vectorize because that would change the order of float additions; it ran at 4 GFLOP/s against 18 for the other matmuls in `bench_ops`. |
| 3 | `attention_with_cache` | 3.3% | One query against up to 300 cached keys per head; grows linearly with the context. |
| | kernel `clear_page_erms` | 1.0% | The OS zeroing fresh memory pages the first time the run state and KV cache are touched; once per run. |
| | sampler, GELU, `exp`, everything else | < 0.6% | |

(The text itself was "The\n\nThe\n\n…" repeated: greedy decoding with GPT-2 small often
falls into such a loop after a one-word prompt. That is the model, not a bug.)

## What this means for the next days

| Hotspot | Share | Fix | Day / tag |
|---|---|---|---|
| `matmul_cols`, prefill | 91% | Tiled (cache-blocked) matmul: load a block of weights once and use it for many rows while it is still in cache, instead of streaming the whole matrix again for every row | Day 23, `opt-3-tiled` |
| `matmul_bt_cols`, decode | 33% | AVX2 + FMA: 8 multiply-adds per instruction, with several partial sums so the dot product vectorizes | Day 24, `opt-4-avx2` |
| `matmul_cols`, decode | 61% | Fewer bytes per weight: int8 instead of float32 reads 4x less memory per token | Days 26–27, `opt-5-int8` |
| attention, GELU, LayerNorm, sampler | < 5% together | Nothing for now: even making them free would save under 5% | |

This matches the thread-scaling results in `bench/results.md`: decode stops improving at
4 threads (about 22 ms per token, about 23 GB/s of weights read), which is the memory
limit, and prefill scales only 2.3x at 8 threads because the naive matmul is memory-bound
too.

## Pending: hardware counters

IPC (instructions per cycle), cache-miss rate and branch-miss rate need hardware counters,
which WSL2 does not expose (Intel VTune on Windows fails too while Hyper-V is on). They
will be measured on a Linux live USB, together with the Day 25 experiment, for every
tagged stage in one session (`git worktree` per tag), with:

```bash
perf stat -e cycles,instructions,cache-misses,cache-references,branch-misses,branches \
    ./build-release/bench_generate -m ~/models/gpt2
```