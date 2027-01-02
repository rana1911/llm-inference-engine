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
| opt-3-tiled (8 threads) | 0781197 | 32 | 84.8 | 22.2 | 45.04 |
| opt-3-tiled (8 threads) | 0781197 | 128 | 273.8 | 24.8 | 40.40 |
| opt-3-tiled (8 threads) | 0781197 | 512 | 1106.3 | 27.2 | 36.80 |
| opt-4-avx2 (8 threads) | 1194166 | 32 | 45.7 | 19.0 | 52.71 |
| opt-4-avx2 (8 threads) | 1194166 | 128 | 137.7 | 20.6 | 48.49 |
| opt-4-avx2 (8 threads) | 1194166 | 512 | 662.3 | 21.5 | 46.43 |
| opt-5-int8 (8 threads) | 95dc91e | 32 | 41.8 | 17.8 | 56.32 |
| opt-5-int8 (8 threads) | 95dc91e | 128 | 115.9 | 14.9 | 67.28 |
| opt-5-int8 (8 threads) | 95dc91e | 512 | 576.0 | 21.6 | 46.20 |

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

**opt-3-tiled:** the four per-layer matmuls work on 128 x 256 blocks of the weights that
stay in L2 and use each block for 4 prompt rows at a time, instead of reading the whole
weight matrix again for every row. Prefill is **1.7x faster at 8 threads** (1.9x against
the Dec 26 numbers above, measured on a different day; the same-session comparison below
is the fair one). Decode is unchanged, as expected: one token gives the blocks nothing to
reuse, so decoding keeps the old loop. Output is bit-identical to opt-2.

**opt-4-avx2:** both matmul kernels use AVX2 and FMA, which does 8 multiply-adds in one
instruction. The per-layer matmul keeps opt-3's blocking and holds a 4 x 16 block of the
output in registers; the logits do their dot products 8 lanes at a time. At 8 threads,
prefill is **1.7-2.0x faster** than opt-3 (1106 → 662 ms at L = 512) and decode 1.2-1.3x
(27.2 → 21.5 ms). With 1 thread the gains are larger: prefill 2.2-3.1x and decode
1.5-1.7x (45.9 → 30.9 ms at L = 512), because the logits alone dropped from 20 to 7 ms.

Decode at 8 threads now reads GPT-2's 500 MB of weights in about 20 ms, roughly 25 GB/s:
it was already limited by memory bandwidth, and faster arithmetic can't move that much
further. Smaller weights can, which is the next stage (int8, a quarter of the bytes).
Decoding at L = 512 is now **252x faster than opt-0-naive** (5413 → 21.5 ms per token).

FMA rounds once per multiply-add instead of twice, so logits change in the last bits;
they still match PyTorch within the same tolerance, and output is still identical for
any thread count and with or without the cache. These rows were measured on Dec 30, a
day after opt-3, so small differences (decode at 8 threads) include day-to-day variation.

| Threads | Context L | opt-3 prefill (ms) | opt-4 prefill (ms) | Prefill speed-up | opt-3 decode (ms/token) | opt-4 decode (ms/token) |
|---|---|---|---|---|---|---|
| 1 | 32 | 258.9 | 118.0 | 2.19x | 43.0 | 28.4 |
| 1 | 128 | 1016.6 | 324.8 | 3.13x | 43.2 | 24.8 |
| 1 | 512 | 4131.0 | 1715.4 | 2.41x | 45.9 | 30.9 |
| 8 | 32 | 84.8 | 45.7 | 1.86x | 22.2 | 19.0 |
| 8 | 128 | 273.8 | 137.7 | 1.99x | 24.8 | 20.6 |
| 8 | 512 | 1106.3 | 662.3 | 1.67x | 27.2 | 21.5 |

**opt-5-int8:** the 4 matmul weights of every layer and the output layer are stored as
int8 (one byte per weight plus one float scale per channel) and turned back into floats in
registers right before each multiply-add. Decoding reads every weight once per token, so
it now reads **124 MB of weights per token instead of 494 MB**. Embeddings, biases,
LayerNorm and the KV cache stay fp32.

Measured on Jan 2 with `bench_generate --int8` right after the same build in fp32
(`bench/raw/opt-5-int8_fp32.txt` and `opt-5-int8_generate.txt`):

| Threads | Context L | fp32 prefill (ms) | int8 prefill (ms) | fp32 decode (ms/token) | int8 decode (ms/token) | Decode speed-up |
|---|---|---|---|---|---|---|
| 1 | 32 | 113.7 | 82.4 | 24.6 | 14.9 | 1.65x |
| 1 | 128 | 387.1 | 314.0 | 28.2 | 12.8 | **2.20x** |
| 1 | 512 | 1809.1 | 1773.0 | 29.4 | 23.1 | 1.27x |
| 8 | 32 | 50.4 | 41.8 | 23.8 | 17.8 | 1.34x |
| 8 | 128 | 123.1 | 115.9 | 23.6 | 14.9 | 1.58x |
| 8 | 512 | 574.8 | 576.0 | 25.4 | 21.6 | 1.18x |

- **Decode** is 1.2-2.2x faster, as expected from a quarter of the weight bytes. The gain
  shrinks with context: at L = 512 attention reads about 38 MB of fp32 keys and values per
  token and does its dot products in scalar code, so it now takes a large share of each
  token. That is the next bottleneck.
- **1 thread beats 8 for int8 decode at L = 128** (12.8 against 14.9 ms): with 4x fewer
  bytes, one core comes close to the memory speed, and 8 threads add about 60 thread-pool
  handoffs per token and wait for the slowest thread, which may be on an efficiency core.
- **Prefill** barely changes: each block of weights is reused by every prompt token, so
  prefill is limited by arithmetic, not by reading weights. Short prompts gain a little
  (113.7 → 82.4 ms at L = 32, 1 thread) because the output layer still reads all of `wte`.
- **Load** goes from 67 to 358 ms: quantizing 124M weights takes about 0.3 s at startup.
- The fp32 rows are faster than the `opt-4-avx2` rows above because of the Day 25 packing
  (prefill at L = 512 with 8 threads: 662 → 575 ms).

**Quality.** `Gpt2VsPyTorch.Int8KeepsPyTorchsPrediction` compares int8's next-token
probabilities with PyTorch's fp32 on the test prompt. The first version, with one scale
per vocabulary row for the output layer, gave KL 0.188 and cut the top token's
probability from 0.436 to 0.184. `tools/int8_check.py` rounded each group of weights on
its own: the 48 per-layer matmuls gave KL 0.0017 and the output layer alone 0.214. A few
of GPT-2's 768 hidden dimensions are outliers in `wte`, and with one scale per row they
made every other weight in the row coarse. With one scale per hidden dimension the output
layer gives KL 0.0019, and the whole int8 model **KL 0.0018**: the same top token with
0.440 (fp32: 0.436) and the same top 4 in the same order.

**Checkpoint (Day 27: 3-5x faster than Dec 21, int8 working).** Against `opt-0-naive`
at L = 512, prefill is **9.3x faster** (5329 → 576 ms with 8 threads) and decode **251x**
(5413 → 21.6 ms per token); the fastest decode, 12.8 ms (78 tokens/s), is int8 on 1 thread
at L = 128.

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

### opt-3-tiled against opt-2-threads, same session

Both builds measured back to back on Dec 29 (`opt-2-threads` checked out in a
`git worktree`), so the laptop's conditions are the same for both. The same build can
vary by 10-30% from one day to another on this laptop (temperature, power, which cores
Windows picks), which is why the stages are compared in one session.

| Threads | Context L | opt-2 prefill (ms) | opt-3 prefill (ms) | Prefill speed-up | opt-2 decode (ms/token) | opt-3 decode (ms/token) |
|---|---|---|---|---|---|---|
| 1 | 32 | 379.0 | 258.9 | 1.46x | 43.3 | 43.0 |
| 1 | 128 | 1250.2 | 1016.6 | 1.23x | 42.3 | 43.2 |
| 1 | 512 | 5745.7 | 4131.0 | 1.39x | 54.9 | 45.9 |
| 8 | 32 | 141.1 | 84.8 | 1.66x | 22.8 | 22.2 |
| 8 | 128 | 462.8 | 273.8 | 1.69x | 24.6 | 24.8 |
| 8 | 512 | 1895.8 | 1106.3 | 1.71x | 26.8 | 27.2 |

Tiling helps more with 8 threads than with 1: the naive loop's threads all stream the
weights through the shared L3 at once, and tiling cuts that shared traffic. The kernel
is still plain C++ that the compiler turns into 4-wide SSE, and each weight it loads
costs 4 loads and 4 stores of output values, so it is limited by L1 traffic. Keeping the
output block in AVX2 registers (`opt-4-avx2`) is the next step. Cache-miss counts need
hardware counters, which WSL2 does not expose; they will be added from a native Linux run.

## Ops (`bench_ops`)

Median of 5 (`--benchmark_repetitions=5 --benchmark_report_aggregates_only=true`).
Measured at `opt-0-naive`, then from `opt-3-tiled` on, when the kernels themselves
change. The KV cache and threads don't change how fast a single-threaded kernel is.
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
| opt-3-tiled | Matmul QKV | T=128 | 17.7 ms | 25.6 |
| opt-3-tiled | Matmul attention proj | T=128 | 5.49 ms | 27.5 |
| opt-3-tiled | Matmul MLP up | T=128 | 23.6 ms | 25.6 |
| opt-3-tiled | Matmul MLP down | T=128 | 21.8 ms | 27.7 |
| opt-4-avx2 | Matmul QKV | T=1 | 209 µs | 16.9 |
| opt-4-avx2 | Matmul QKV | T=128 | 8.91 ms | 50.8 |
| opt-4-avx2 | Matmul attention proj | T=128 | 2.37 ms | 63.8 |
| opt-4-avx2 | Matmul MLP up | T=1 | 204 µs | 23.1 |
| opt-4-avx2 | Matmul MLP up | T=128 | 9.48 ms | 63.7 |
| opt-4-avx2 | Matmul MLP down | T=1 | 216 µs | 21.8 |
| opt-4-avx2 | Matmul MLP down | T=128 | 7.96 ms | 75.8 |
| opt-4-avx2 | MatmulBt logits | T=1 | 7.05 ms | 10.9 |

Tiled against naive in the same `opt-3-tiled` run (`Matmul_*` against `MatmulNaive_*`,
T = 128): QKV 23.0 → 17.7 ms (1.30x), attention proj 7.87 → 5.49 ms (1.43x), MLP up
34.8 → 23.6 ms (1.47x), MLP down 37.0 → 21.8 ms (1.70x). At T = 1 both run the same naive
loop, so their T = 1 rows differ only by run-to-run variation and are not listed.

AVX2 against the earlier kernels in the same `opt-4-avx2` run (`Matmul_*` against
`MatmulTiled_*`, T = 128): QKV 18.9 → 8.91 ms (2.13x), attention proj 5.46 → 2.37 ms
(2.31x), MLP up 25.1 → 9.48 ms (2.65x), MLP down 23.9 → 7.96 ms (3.00x); logits against
the scalar dot products (`MatmulBtScalar_Logits`) 20.1 → 7.05 ms (2.85x). At 64-76
GFLOP/s the prompt matmuls run at about half of one core's peak (2 FMA units x 8 floats
x 2 operations per cycle, about 150 GFLOP/s at full turbo). The T = 1 matmuls gain less
(up to 1.3x, with 5-20% run-to-run variation): one row has to read every weight once,
so memory, not arithmetic, sets their speed.

LayerNorm (0.9 µs per token), GELU (20 µs per token) and the logits softmax (171 µs)
are under 1 ms per token in total, so they are not tracked here.

## Day 25: peak, block sizes and huge pages

Measured on Dec 31 at commit 2b33cee (raw output in `bench/raw/day25_sweep.txt` and
`bench/raw/day25_hugepages.txt`).

**Peak.** `BM_PeakFma` (10 independent chains of AVX2 FMAs on registers) reaches
**115 GFLOP/s on one core**. At 32 FLOP per cycle (2 FMA units x 8 floats x 2) that means
the core ran at about 3.6 GHz.

**Packing.** Rows of W are 3-12 KB apart, so a 16-column strip of a block read in place
falls into the same few L1 cache sets and evicts itself. Since 8dfda99 each block is
copied once into contiguous 16-column panels and then reused by every group of 4 rows.
With the same 256 x 128 blocks the prompt matmuls (T = 128) now reach **85-92 GFLOP/s,
74-80% of the measured peak**, against 51-76 GFLOP/s at `opt-4-avx2` the day before:
QKV 8.91 → 5.35 ms, attention proj 2.37 → 1.64 ms, MLP up 9.48 → 6.66 ms, MLP down
7.96 → 6.57 ms (different days, so these include day-to-day variation).

**Block sizes.** `BM_TileSweep` ran 5 column widths x 5 depths on the four shapes at
T = 128 (GFLOP/s for QKV / attention proj / MLP up / MLP down):

| Block (cols x depth) | QKV | Attn proj | MLP up | MLP down | Total time (ms) |
|---|---|---|---|---|---|
| 512 x 128 (fastest) | 90.9 | 93.4 | 91.8 | 90.6 | 19.8 |
| 64 x 128 | 93.0 | 93.1 | 89.2 | 89.9 | 20.0 |
| 512 x 64 | 87.4 | 89.9 | 89.9 | 93.0 | 20.1 |
| **256 x 128 (current)** | 84.8 | 92.2 | 90.7 | 91.9 | 20.2 |
| 1024 x 512 (slowest) | 68.7 | 72.9 | 64.3 | 76.3 | 26.0 |

Depth 64-128 is clearly best; deeper blocks (512, 768) lose 10-25% because a block no
longer fits in L2 next to the packed panels and the output rows. Among the good settings
column width hardly matters: the fastest is 2% faster than the current 256 x 128, which
is less than the run-to-run variation (3-5%), so the block size stays 256 x 128.

**Huge pages.** `hugepages` reads one decode step's weights (12 layers x 4 matmuls at
T = 1, then the logits; 494 MB) with 8 threads, 200 steps per run, two rounds:

| Pages | Backed by 2 MB pages | p50 (ms) | p99 (ms) |
|---|---|---|---|
| 4 KB | 0 MB | 21.47 | 26.92 |
| 2 MB | 470 MB | 21.01 | 26.97 |
| 4 KB | 0 MB | 22.46 | 35.46 |
| 2 MB | 470 MB | 25.27 | 34.62 |

No measurable difference: the gap between the two rounds is larger than the gap between
4 KB and 2 MB pages. The weights are read front to back, so the hardware prefetcher and
the page-walk caches already hide most TLB misses, and under WSL2 the hypervisor maps the
guest's memory in its own pages as well. The real decode step (21.5 ms at
`opt-4-avx2`) takes the same time as these reads alone, which confirms that decoding is
the cost of streaming the weights from RAM. TLB-miss counts
(`perf stat -e dTLB-load-misses`) wait for a native Linux run.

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