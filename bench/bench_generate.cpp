// bench_generate.cpp — end-to-end speed of the whole engine: prefill time and
// tokens per second, at several context lengths.
//
// Build and run (Release only; Debug numbers are meaningless):
//     cmake -B build-release -DCMAKE_BUILD_TYPE=Release -DENGINE_SANITIZE=OFF
//     cmake --build build-release --target bench_generate -j
//     ./build-release/bench_generate                       # models/gpt2, 32/128/512, 5 runs
//     ./build-release/bench_generate -m ~/models/gpt2 --contexts 32,128 --runs 3
//
// What one measurement does, for a context length L:
//     1. take a fixed prompt of L tokens
//     2. generate D+1 new tokens with greedy decoding, ignoring <|endoftext|>
//     3. prefill   = time until the first new token (one forward pass over L tokens)
//        decode    = time per token for the other D tokens
// Each L is measured --runs times (default 5) and the MEDIAN is reported, so one slow
// run (another program, the OS) does not change the result.
//
// Why "at a context length" instead of "generate N tokens from a short prompt": without
// a KV cache, token number L costs a forward pass over all L tokens, so generating 512
// tokens from scratch would take very long and mix every length into one average.
// Measuring the cost of a token at context 32, 128 and 512 shows how the cost grows with
// length, and the same numbers stay comparable after the KV cache (Day 17), where the
// decode cost at context 512 should drop the most.
//
// The KV cache is on by default; --no-kv-cache measures the old way (whole sequence every
// step) with the same binary, so both can be compared on the same build.
//
// The prompt is made of fixed pseudo-random token ids (same every run): the speed does
// not depend on which tokens they are. Before measuring, one forward pass is run and
// thrown away, so the weights are already in memory (the first pass after loading
// reads 500 MB from disk and would distort the first result).
//
// The last lines of output are table rows for bench/results.md.

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "generate/generator.h"
#include "generate/sampler.h"
#include "model/gpt2.h"
#include "runtime/thread_pool.h"
#include "tokenizer/bpe.h"

namespace {

constexpr const char* kUsage =
    "usage: bench_generate [options]\n"
    "  -m, --model DIR        model folder (default: models/gpt2)\n"
    "  -c, --contexts LIST    prompt lengths, comma-separated (default: 32,128,512)\n"
    "  -d, --decode N         tokens timed after the first one (default: 4)\n"
    "  -r, --runs N           runs per length; the median is reported (default: 5)\n"
    "  -j, --threads LIST     thread counts to measure, comma-separated (default: 1)\n"
    "      --no-kv-cache      re-run the whole sequence every step (the opt-0-naive way)\n"
    "      --int8             int8 matmul weights (Day 27)\n"
    "  -h, --help\n";

struct Options {
    std::string model_dir = "models/gpt2";
    std::vector<int> contexts = {32, 128, 512};
    std::vector<int> threads = {1};
    int decode = 4;
    int runs = 5;
    bool kv_cache = true;
    bool int8 = false;
};

int parse_int(std::string_view s, const char* what) {
    int v = 0;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc() || end != s.data() + s.size() || v <= 0)
        throw std::invalid_argument(std::string(what) + " must be a positive integer, got '" +
                                    std::string(s) + "'");
    return v;
}

std::vector<int> parse_list(std::string_view list, const char* what) {
    std::vector<int> out;
    while (!list.empty()) {
        const size_t comma = list.find(',');
        out.push_back(parse_int(list.substr(0, comma), what));
        list = comma == std::string_view::npos ? "" : list.substr(comma + 1);
    }
    if (out.empty()) throw std::invalid_argument(std::string(what) + ": empty list");
    return out;
}

Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        auto value = [&]() -> std::string_view {
            if (i + 1 >= argc) throw std::invalid_argument(std::string(a) + " needs a value");
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            std::fputs(kUsage, stdout);
            std::exit(0);
        } else if (a == "-m" || a == "--model") {
            opt.model_dir = value();
        } else if (a == "-c" || a == "--contexts") {
            opt.contexts = parse_list(value(), "each context length");
        } else if (a == "-j" || a == "--threads") {
            opt.threads = parse_list(value(), "each thread count");
        } else if (a == "-d" || a == "--decode") {
            opt.decode = parse_int(value(), "--decode");
        } else if (a == "-r" || a == "--runs") {
            opt.runs = parse_int(value(), "--runs");
        } else if (a == "--no-kv-cache") {
            opt.kv_cache = false;
        } else if (a == "--int8") {
            opt.int8 = true;
        } else {
            throw std::invalid_argument("unknown option '" + std::string(a) + "'");
        }
    }
    return opt;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

std::string cpu_name() {
    std::ifstream f("/proc/cpuinfo");
    for (std::string line; std::getline(f, line);) {
        if (line.rfind("model name", 0) == 0) {
            const size_t colon = line.find(':');
            if (colon != std::string::npos) return line.substr(colon + 2);
        }
    }
    return "unknown CPU";
}

// L fixed pseudo-random token ids (the same on every run and machine).
std::vector<int32_t> make_prompt(int L, int32_t vocab) {
    std::mt19937 rng(12345);
    std::vector<int32_t> ids(static_cast<size_t>(L));
    for (int32_t& id : ids) id = static_cast<int32_t>(rng() % static_cast<uint32_t>(vocab - 1));
    return ids;  // never 50256 (<|endoftext|>), though it is ignored anyway
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    try {
        opt = parse_args(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "bench_generate: %s\n\n%s", e.what(), kUsage);
        return 2;
    }

    try {
#ifndef NDEBUG
        std::fprintf(stderr, "WARNING: this is a Debug build; the numbers mean nothing. "
                             "Use -DCMAKE_BUILD_TYPE=Release.\n\n");
#endif
        using clock = std::chrono::steady_clock;
        const auto t_load = clock::now();
        engine::Gpt2 model(opt.model_dir);
        if (opt.int8) model.quantize_int8();
        const engine::BpeTokenizer tok = engine::BpeTokenizer::from_dir(opt.model_dir);
        const double load_ms =
            std::chrono::duration<double, std::milli>(clock::now() - t_load).count();

        const auto& cfg = model.config();
        const int64_t ctx = cfg.max_seq_len;
        for (int L : opt.contexts) {
            if (L + opt.decode + 1 > ctx)
                throw std::invalid_argument("context " + std::to_string(L) + " + " +
                                            std::to_string(opt.decode + 1) +
                                            " new tokens is longer than the model's " +
                                            std::to_string(ctx));
        }

        std::printf("model    %s\n", cfg.describe().c_str());
        std::printf("cpu      %s (%u hardware threads)\n",
                    cpu_name().c_str(), std::thread::hardware_concurrency());
        std::printf("load     %.0f ms (config, weights, tokenizer%s)\n", load_ms,
                    opt.int8 ? ", int8 quantization" : "");
        std::printf("weights  %s\n", opt.int8 ? "int8 matmuls, one scale per output channel"
                                              : "fp32");
        std::printf("method   prompt of L tokens, then %d+1 greedy tokens; median of %d runs; "
                    "KV cache %s\n\n",
                    opt.decode, opt.runs, opt.kv_cache ? "on" : "off (--no-kv-cache)");

        const engine::Generator gen(model, tok);
        const engine::GenerateConfig gcfg{opt.decode + 1, /*stop_at_eos=*/false,
                                          /*use_kv_cache=*/opt.kv_cache};
        engine::Sampler sampler(engine::SamplerConfig{/*temperature=*/0.0f, 0, 0});

        // Warm-up: bring the weights into memory, so run 1 is not slower than the rest.
        {
            std::vector<int32_t> warm = make_prompt(8, static_cast<int32_t>(cfg.vocab_size));
            (void)gen.generate_ids(warm, engine::GenerateConfig{1, false}, sampler);
        }

        struct Row {
            int threads, L;
            double prefill_ms, decode_ms;
        };
        std::vector<Row> rows;

        std::printf("%8s %8s %14s %16s %14s\n", "threads", "context", "prefill (ms)",
                    "decode (ms/tok)", "decode tok/s");
        for (int n_threads : opt.threads) {
            engine::ThreadPool pool(n_threads);
            model.set_thread_pool(&pool);
            for (int L : opt.contexts) {
                const std::vector<int32_t> prompt =
                    make_prompt(L, static_cast<int32_t>(cfg.vocab_size));
                std::vector<double> prefill, decode;
                for (int run = 0; run < opt.runs; ++run) {
                    const engine::GenerateResult r = gen.generate_ids(prompt, gcfg, sampler);
                    if (r.generated_tokens() != static_cast<size_t>(opt.decode + 1))
                        throw std::runtime_error(
                            "generated " + std::to_string(r.generated_tokens()) +
                            " tokens, expected " + std::to_string(opt.decode + 1));
                    prefill.push_back(r.prompt_ms);
                    decode.push_back((r.total_ms - r.prompt_ms) / opt.decode);
                }
                const Row row{n_threads, L, median(prefill), median(decode)};
                rows.push_back(row);
                std::printf("%8d %8d %14.1f %16.1f %14.2f\n", row.threads, row.L,
                            row.prefill_ms, row.decode_ms, 1000.0 / row.decode_ms);
                std::fflush(stdout);
            }
            model.set_thread_pool(nullptr);  // the pool is destroyed at the end of this loop
        }

        // Ready to paste into bench/results.md (fill in the stage and commit yourself).
        std::printf("\nFor bench/results.md (stage | commit | threads | context | prefill ms | "
                    "decode ms/tok | tok/s):\n");
        for (const Row& r : rows)
            std::printf("| opt-?  | <commit> | %d | %d | %.1f | %.1f | %.2f |\n", r.threads, r.L,
                        r.prefill_ms, r.decode_ms, 1000.0 / r.decode_ms);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "bench_generate: error: %s\n", e.what());
        return 1;
    }
    return 0;
}