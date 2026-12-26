# llm-inference-engine

A GPT-2 inference engine written from scratch in C++20. It loads the original
Hugging Face weights, tokenizes text with its own byte-level BPE tokenizer, runs
the transformer forward pass on the CPU and generates text. It does not use any
ML library at runtime: no PyTorch, no ONNX, no BLAS.

Every part is checked against an independent reference. The logits match
PyTorch to within 3e-4, and the tokenizer produces the same token IDs as
Hugging Face's tokenizer on 400 test strings.

Status: **KV cache and threads done.** Generation runs the prompt once, then one token
per step, reusing the keys and values of earlier tokens (`src/runtime/kv_cache.h`). The
matmuls and attention heads are split across a thread pool (`-j N`), with output
bit-identical for any thread count, and generating a token makes no heap allocations
(`tests/test_no_alloc.cpp`). Next: cache-friendly matmul, AVX2 and int8 weights. See
[Roadmap](#roadmap).

## Example

```console
$ ./build-release/llm -p "The meaning of life is" -n 30 --greedy
<paste the output of your own run here>
```

## What is inside

| Part | Files | What it does |
|---|---|---|
| Memory-mapped files | `src/core/mmap_file.*` | RAII wrapper around `mmap`, so a 500 MB weight file is not copied into memory |
| safetensors loader | `src/loader/safetensors.*` | Parses the header, checks every tensor's offsets, shape and dtype, and gives zero-copy views. Tensors that are not aligned are copied once into 64-byte-aligned memory (the original GPT-2 file has such tensors) |
| Model config | `src/loader/config.h` | Reads `config.json` |
| GPT-2 model | `src/model/gpt2.*` | Loads and checks all weights (F16/BF16 are converted to F32), then runs pre-LayerNorm blocks with tied output embeddings |
| Math ops | `src/ops/*.h` | `matmul`, LayerNorm, GELU (tanh), softmax, causal self-attention (also over the KV cache) |
| BPE tokenizer | `src/tokenizer/bpe.*` | GPT-2 byte-level BPE: byte↔Unicode table, the GPT-2 pre-tokenizer regex written by hand with generated Unicode tables, and merges applied by rank |
| Sampler | `src/generate/sampler.*` | Greedy, temperature and top-k sampling, with a seeded RNG that gives the same text on every compiler |
| KV cache | `src/runtime/kv_cache.h` | Keys and values of every layer for every position so far, allocated once (72 MiB for GPT-2 small at 1024 tokens) |
| Thread pool | `src/runtime/thread_pool.*` | Fixed worker threads for `parallel_for`: static split (bit-identical results), the caller does a share, no allocation per call, exceptions passed back to the caller. Splits matmul output columns and attention heads across cores (`Gpt2::set_thread_pool`) |
| Generator | `src/generate/generator.*` | The prompt → tokens → text loop. Stops at end-of-text, at the token limit, when the context is full, or when a callback asks it to |
| CLI | `src/main.cpp` | The `llm` program |

`notes/gpt2-code-walkthrough.md` explains the GPT-2 forward pass step by step.

## Build

Requirements: Linux (or WSL2), CMake ≥ 3.20, and GCC or Clang with C++20
support. CMake downloads GoogleTest and nlohmann/json by itself.

```bash
# Debug build, with AddressSanitizer + UBSan (used for the tests)
cmake -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j

# Release build (use this one for generating text; it is much faster)
cmake -B build-release -DCMAKE_BUILD_TYPE=Release -DENGINE_SANITIZE=OFF
cmake --build build-release -j
```

## Get the weights

The weights are not in the repo. A Python script downloads GPT-2 small (124M)
from Hugging Face and writes everything the engine and the tests need into
`models/gpt2/`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers "tokenizers<1.0" safetensors numpy regex

python tools/dump_reference.py                       # config, weights, vocab, merges, reference activations
python tools/dump_tokenizer_reference.py models/gpt2  # expected token IDs for the tokenizer tests
```

## Run

```bash
./build-release/llm -p "Once upon a time" -n 50                # sampled (temperature 0.8, top-k 40)
./build-release/llm -p "Once upon a time" -n 50 --greedy       # always the most likely token
./build-release/llm -p "Once upon a time" -n 50 -s 42          # fixed seed: same text every run
```

| Option | Default | Meaning |
|---|---|---|
| `-p, --prompt` | (required) | Prompt text. `""` starts from the end-of-text token |
| `-m, --model` | `models/gpt2` | Folder with `config.json`, `model.safetensors`, `vocab.json`, `merges.txt` |
| `-n, --max-tokens` | 50 | Number of new tokens |
| `-t, --temperature` | 0.8 | Higher = more random |
| `-k, --top-k` | 40 | Sample only from the k most likely tokens (0 = all) |
| `-s, --seed` | random | RNG seed; the seed used is printed at the end |
| `--greedy` | off | Always pick the most likely token |
| `--no-stop` | off | Keep going after the end-of-text token |
| `-j, --threads` | half the hardware threads | Threads for matmuls and attention; the text is the same for any number |

The generated text goes to stdout, and timing and stats go to stderr, so
`llm ... > out.txt` saves only the text. Exit code 2 means bad arguments, and
exit code 1 means a runtime error such as a missing model.

## Tests

```bash
python tests/make_safetensors_fixtures.py   # small test files in /tmp/st (rerun after a reboot)
ctest --test-dir build --output-on-failure
```

| Test | Checks |
|---|---|
| `mmap` | The mapping wrapper: zero-copy views, file descriptor closed after mapping, move semantics, error cases |
| `safetensors` | 19 hand-made files, valid and broken: bad headers, overlapping or out-of-range offsets, wrong dtypes, unaligned data |
| `ops` | 38 tests: each op against hand-computed values and against slow reference code |
| `gpt2` | 27 tests: config parsing, loading errors, causality and state reuse on a tiny random model, then the output of every layer and the logits at every position against PyTorch. If they differ, the test names the first layer that went wrong |
| `tokenizer` | 28 tests: pre-tokenizer, merges, round trips, and token IDs for 400 strings against Hugging Face (the expected IDs agree between two independent tokenizers) |
| `generate` | 24 tests: sampler statistics and edge cases, the generation loop with a fake model (with and without the KV cache), and 20 greedy tokens against Hugging Face `generate()` |
| `thread_pool` | 15 tests: every index exactly once, the split, truly concurrent chunks, 10,000 calls in a row, results equal to a serial loop, exceptions, nested calls, several callers at once. Also clean under ThreadSanitizer (`-DENGINE_TSAN=ON`) |
| `no_alloc` | 10 tests: replaces the global `operator new`/`delete` with counting versions and checks that tokens 2..N of generation make zero heap allocations (greedy, top-k, full sampling, with and without the KV cache; tiny model and real GPT-2), and that `parallel_for` doesn't allocate |

The `gpt2`, `tokenizer` and `generate` tests are skipped if `models/gpt2` is
missing. Set `ENGINE_GPT2_DIR` to use a different folder.

The tests themselves were checked too: bugs were planted in the engine on
purpose, one at a time, and each one had to make at least one test fail.

### Check the logits yourself

```bash
./build-release/dump_logits models/gpt2 /tmp/ours.bin 15496 11 616 1438 318
python tools/compare_logits.py models/gpt2 /tmp/ours.bin 15496 11 616 1438 318
```

This runs the same token IDs through this engine and through PyTorch, and
prints the largest difference. On GPT-2 small the largest error is 2.9e-4, for
logits between −130 and −32, and the top tokens are the same.

### Other tools

- `inspect_weights models/gpt2/model.safetensors` prints every tensor's name, shape and dtype.
- `tools/gen_unicode_tables.py` generates `src/tokenizer/unicode_tables.h` from Python's `regex` module.

## Benchmarks

```bash
./build-release/bench_ops                         # every op at GPT-2 shapes (Google Benchmark)
./build-release/bench_generate -m ~/models/gpt2   # prefill and decode speed at context 32/128/512
```

Results for each optimization stage are in [`bench/results.md`](bench/results.md).

## Design notes

### Zero heap allocations per generated token

Generating a token makes no heap allocations (no `new`, no growing `std::vector`, no
`std::string`). An allocation is usually fast, but sometimes the allocator takes a lock
or asks the operating system for memory; inside the token loop that shows up as random
latency spikes. So everything the loop touches is allocated once, before it starts:

| Memory | Where | Sized for |
|---|---|---|
| Activation buffers (`x`, `qkv`, `att`, MLP hidden, ...) | `RunState` (`src/runtime/run_state.h`) | the longest sequence this request can reach |
| KV cache | `RunState::kv` (`src/runtime/kv_cache.h`) | same |
| Token list | `generator.cpp`: `tokens.reserve(longest)` | prompt + all new tokens |
| Logits | `generator.cpp`: one `std::vector<float>` | the vocabulary |
| Sampler scratch (top-k candidates, softmax weights) | `Sampler::reserve` | the vocabulary |

Inside the loop the code only writes into that memory. The one thing that used to
allocate was input validation in `Gpt2::forward`: each check built its error message
with `std::to_string` and `+` before knowing whether the check failed, 14 strings per
token. Each message is now a lambda that runs only when its check fails, so passing
checks cost a comparison and nothing else.

This is measured, not assumed: `tests/test_no_alloc.cpp` replaces the global
`operator new`/`operator delete` with versions that count calls, generates tokens, and
asserts that the count does not change from token 2 to token N (greedy and sampled,
with and without the KV cache, on a tiny model and on GPT-2). It fails if any future
change allocates inside the loop.

## Repository layout

```
src/
  core/        tensor, mmap wrapper
  loader/      safetensors, config.json
  model/       Model interface, GPT-2
  ops/         matmul, layernorm, gelu, softmax, attention
  runtime/     per-request buffers (RunState), KV cache, thread pool
  tokenizer/   byte-level BPE
  generate/    sampler, generation loop
  main.cpp     llm CLI
tests/         GoogleTest tests + fixture script
bench/         benchmarks and results
tools/         reference dumps, logit comparison, weight inspector
notes/         design notes
models/        weights (not committed)
```

## Roadmap

Each optimization gets a git tag (`opt-0-naive`, `opt-1-kvcache`, ...) and a
measured before/after number, so every speed-up can be reproduced.

- [x] Weights, tokenizer, forward pass and sampling, all checked against PyTorch/Hugging Face (v0.1)
- [x] Benchmarks: per-op (Google Benchmark) and end-to-end prefill/decode speed
- [x] Baseline numbers recorded and tagged `opt-0-naive`
- [x] KV cache: prompt once, then one token per step (tested bit-identical to the full forward)
- [x] Zero heap allocations per generated token, proven by a test that counts every `operator new` (tag `opt-1-kvcache`)
- [x] Multi-threaded matmul and attention (`bench_generate -j 1,2,4,8` measures the scaling), tag `opt-2-threads`
- [ ] Cache-blocked matmul, then AVX2 kernels; hardware counters with `perf stat`
- [ ] int8 weight quantization, with the quality loss measured
- [ ] Before/after results table in this README

## References

- Karpathy, [llm.c](https://github.com/karpathy/llm.c) and the GPT-2 videos
- Hugging Face, [safetensors format](https://github.com/huggingface/safetensors)
- OpenAI, [GPT-2 `encoder.py`](https://github.com/openai/gpt-2/blob/master/src/encoder.py) (the original BPE)