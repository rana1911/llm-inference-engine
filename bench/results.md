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
| Threads | 1 (until `opt-2-threads`) |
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

**opt-0-naive:** no KV cache, so every new token re-runs the whole sequence: decode at
context L costs about as much as a prefill of L tokens, and gets slower as the text
grows.

**opt-1-kvcache:** the prompt runs once (prefill), then each new token runs alone and
reuses the cached keys and values of all earlier tokens. Decode is **9.3x faster at
L = 32, 34x at 128 and 126x at 512**, and nearly flat across lengths; it grows only
slightly at 512, from attention over 512 cached positions in each layer. Output is
bit-identical to the uncached forward. Prefill does the same work as before; its small
change is run-to-run variation, not a speed-up.

About half of each 38 ms decode step is the final logits matmul (19.3 ms in
`bench_ops`, at 4 GFLOP/s); most of the rest is the per-layer matmuls reading 500 MB
of weights from RAM for every token. Those are the targets of the next stages.

## Ops (`bench_ops`)

Median of 5 (`--benchmark_repetitions=5 --benchmark_report_aggregates_only=true`).
Measured once at `opt-0-naive`; the KV cache changes how many tokens each step
processes, not how fast a kernel is, so these are re-measured from `opt-2-threads` on.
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