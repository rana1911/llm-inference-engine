# Benchmark results

Every optimization is a git tag, and every row below was measured on the same machine
under the same conditions. Raw output of each run is in [`raw/`](raw/).

## Machine and conditions

| | |
|---|---|
| CPU | 12th Gen Intel Core i7-12650H (16 hardware threads; L2 1.25 MB per core, L3 24 MB shared) |
| OS | Windows, Ubuntu on WSL2 |
| Compiler | GCC 15.2.0 (Ubuntu 15.2.0-16ubuntu1) |
| Build | Release (`-O3`), sanitizers off |
| Threads | 1 until `opt-2-threads`; from then on, the count in the Threads column |
| Model | GPT-2 small (124M), F32 weights (about 500 MB), on the Linux filesystem (`~/models/gpt2`) |
| Method | `bench_generate`: a prompt of L tokens, then 4+1 greedy tokens; median of 5 runs |

## End to end (`bench_generate`)

**Prefill** = time from the start until the first new token (one forward pass over the
L-token prompt). **Decode** = time per new token after the first, with about L tokens
of context.

| Stage | Commit | Context L | Prefill (ms) | Decode (ms/token) | Decode tokens/s |
|---|---|---|---|---|---|
| opt-0-naive | f560024 | 32 | 346.9 | 359.0 | 2.79 |
| opt-0-naive | f560024 | 128 | 1271.1 | 1321.6 | 0.76 |
| opt-0-naive | f560024 | 512 | 5329.4 | 5413.2 | 0.18 |
| opt-1-kvcache | 53c15d3 | 32 | 314.0 | 38.4 | 26.04 |
| opt-1-kvcache | 53c15d3 | 128 | 1193.8 | 38.4 | 26.05 |
| opt-1-kvcache | 53c15d3 | 512 | 4916.4 | 43.1 | 23.22 |
| opt-2-threads (8 threads) | d15597f | 32 | 143.5 | 22.1 | 45.15 |
| opt-2-threads (8 threads) | d15597f | 128 | 498.8 | 22.1 | 45.22 |
| opt-2-threads (8 threads) | d15597f | 512 | 2154.0 | 23.6 | 42.37 |

**opt-0-naive:** no KV cache, so every new token re-runs the whole sequence: decode at
context L costs about as much as a prefill of L tokens, and gets slower as the text
grows.

**opt-1-kvcache:** the prompt runs once (prefill), then each new token runs alone and
reuses the cached keys and values of all earlier tokens. Decode is **9.3x faster at
L = 32, 34x at 128 and 126x at 512**, and nearly flat across lengths; it grows only
slightly at 512, from attention over 512 cached positions in each layer. Output is
bit-identical to the uncached forward. Prefill does the same work as before; its small
change is run-to-run variation, not a speed-up.

(The `opt-1-kvcache` numbers were measured at 53c15d3; the tag sits on 6317b02, which
adds the zero-allocation work. Speed is the same: the 1-thread rows of `opt-2-threads`
below reproduce them.)

About half of each 38 ms decode step is the final logits matmul (19.3 ms in
`bench_ops`, at 4 GFLOP/s); most of the rest is the per-layer matmuls reading 500 MB
of weights from RAM for every token. Those are the targets of the next stages.

**opt-2-threads:** matmuls (split by output column), the logits (split by vocabulary
entry) and attention (split by head) run on a thread pool. Output is bit-identical for
any thread count. Overall, decoding at L = 512 is now **229x faster than opt-0-naive**
(5413 → 23.6 ms per token).

### Thread scaling (`opt-2-threads`, d15597f)

`bench_generate -j 1,2,4,8`. Speed-up = time with 1 thread ÷ time with N threads.

| Threads | Context L | Prefill (ms) | Prefill speed-up | Decode (ms/token) | Decode speed-up | Decode tokens/s |
|---|---|---|---|---|---|---|
| 1 | 32 | 311.2 | 1.00x | 38.0 | 1.00x | 26.33 |
| 1 | 128 | 1188.2 | 1.00x | 36.9 | 1.00x | 27.11 |
| 1 | 512 | 4860.5 | 1.00x | 42.6 | 1.00x | 23.50 |
| 2 | 32 | 220.0 | 1.41x | 27.7 | 1.37x | 36.04 |
| 2 | 128 | 834.6 | 1.42x | 26.7 | 1.38x | 37.40 |
| 2 | 512 | 3450.0 | 1.41x | 29.4 | 1.45x | 34.06 |
| 4 | 32 | 173.6 | 1.79x | 22.0 | 1.73x | 45.54 |
| 4 | 128 | 580.5 | 2.05x | 22.2 | 1.66x | 44.95 |
| 4 | 512 | 2430.8 | 2.00x | 23.7 | 1.80x | 42.28 |
| 8 | 32 | 143.5 | 2.17x | 22.1 | 1.72x | 45.15 |
| 8 | 128 | 498.8 | 2.38x | 22.1 | 1.67x | 45.22 |
| 8 | 512 | 2154.0 | 2.26x | 23.6 | 1.81x | 42.37 |

**Decode stops improving at 4 threads (about 22 ms per token).** Every decode step reads
all 500 MB of weights from RAM: 500 MB in 22 ms is about 23 GB/s, close to what a
laptop's memory delivers in practice. Once memory is the limit, more threads only wait
for it. Making each token read fewer bytes (int8 weights, `opt-5-int8`) is what moves
this number, not more threads.

**Prefill keeps improving to 8 threads, but only 2.3x.** In theory prefill is arithmetic,
not memory: each weight is used for every one of the L tokens. But the naive matmul
reads the whole weight matrix again for each token row, so it is memory-bound too.
Reusing each block of weights for many rows while it is in cache is what the tiled
matmul (`opt-3-tiled`) changes, and threads should scale better after it.

Not perfect scaling even at 2 threads (1.4x) because the parts that stay single-threaded
(LayerNorm, GELU, residual adds, sampling), waking the threads about 60 times per token,
and the CPU's mix of 6 performance and 4 efficiency cores all take a share.

## Ops (`bench_ops`)

Median of 5 (`--benchmark_repetitions=5 --benchmark_report_aggregates_only=true`).
Measured once at `opt-0-naive`. The KV cache changes how many tokens each step
processes, not how fast a kernel is, and `bench_ops` times single-threaded kernels, so
these are re-measured from `opt-3-tiled` on, when the kernels themselves change.
T = tokens processed at once (1 = one decode step, 128 = a 128-token prompt).

| Stage | Op | Shape | Time | GFLOP/s |
|---|---|---|---|---|
| opt-0-naive | Matmul QKV | T=1, 768 → 2304 | 183 µs | 19.4 |
| opt-0-naive | Matmul QKV | T=128 | 22.9 ms | 19.8 |
| opt-0-naive | Matmul attention proj | T=1, 768 → 768 | 63 µs | 18.9 |
| opt-0-naive | Matmul MLP up | T=1, 768 → 3072 | 257 µs | 18.4 |
| opt-0-naive | Matmul MLP down | T=1, 3072 → 768 | 263 µs | 17.9 |
| opt-0-naive | Matmul MLP down | T=128 | 36.1 ms | 16.7 |
| opt-0-naive | MatmulBt logits | T=1, 768 → 50257 | 19.3 ms | 4.0 |
| opt-0-naive | Attention | T=128, 12 heads | 2.57 ms | 9.9 |
| opt-0-naive | Attention | T=512 | 41.1 ms | 9.8 |

LayerNorm (0.9 µs per token), GELU (20 µs per token) and the logits softmax (171 µs)
are under 1 ms per token in total, so they are not tracked here.

## How to reproduce a stage

```bash
git worktree add /tmp/stage opt-0-naive          # a separate checkout of that tag
cmake -S /tmp/stage -B /tmp/stage/build-release -DCMAKE_BUILD_TYPE=Release -DENGINE_SANITIZE=OFF
cmake --build /tmp/stage/build-release --target bench_generate bench_ops -j
/tmp/stage/build-release/bench_generate -m ~/models/gpt2
git worktree remove /tmp/stage
```

From `opt-1-kvcache` on, `bench_generate --no-kv-cache` also reproduces the
opt-0-naive behaviour with the current build.