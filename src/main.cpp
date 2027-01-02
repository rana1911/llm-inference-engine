// main.cpp — the llm command: give GPT-2 a prompt, watch it write.
//
//   ./build/llm --prompt "Hello, my name is"
//   ./build/llm --prompt "The meaning of life is" --max-tokens 60 --temperature 0.8 --top-k 40 --seed 42
//   ./build/llm --prompt "Once upon a time" --greedy
//
// Generated text goes to stdout as it's produced; the settings and timing go to stderr,
// so `./build/llm ... > out.txt` saves only the text.

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <random>
#include <string>
#include <string_view>

#include "generate/generator.h"
#include "generate/sampler.h"
#include "model/gpt2.h"
#include "tokenizer/bpe.h"

namespace {

constexpr const char* kUsage = R"(usage: llm --prompt TEXT [options]

  -p, --prompt TEXT       text to continue (may be empty: GPT-2 then starts from scratch)
  -m, --model DIR         folder with config.json, model.safetensors, vocab.json,
                          merges.txt                                (default: models/gpt2)
  -n, --max-tokens N      how many tokens to generate               (default: 50)
  -t, --temperature T     0 = greedy; <1 safer, >1 more random      (default: 0.8)
  -k, --top-k K           only choose among the K likeliest tokens; 0 = all (default: 40)
  -s, --seed S            random seed; the same seed repeats the same text
                          (default: random, printed at the end)
  -j, --threads N         threads for the matmuls and attention
                          (default: half the hardware threads, i.e. about one per core)
      --greedy            always take the likeliest token (same as --temperature 0)
      --int8              store the matmul weights as int8 (4x fewer bytes per token)
      --no-stop           keep going past <|endoftext|>
  -h, --help              show this help
)";

struct Options {
    std::string model_dir = "models/gpt2";
    std::string prompt;
    bool have_prompt = false;
    int32_t max_tokens = 50;
    float temperature = 0.8f;
    int32_t top_k = 40;
    uint64_t seed = 0;
    bool have_seed = false;
    bool stop_at_eos = true;
    int threads = std::max(1, engine::ThreadPool::hardware_threads() / 2);
    bool int8 = false;
};

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

template <typename T>
T parse_number(std::string_view flag, std::string_view text) {
    T value{};
    const char* end = text.data() + text.size();
    auto [ptr, ec] = std::from_chars(text.data(), end, value);
    if (ec != std::errc() || ptr != end)
        throw UsageError(std::string(flag) + ": '" + std::string(text) + "' is not a valid number");
    return value;
}

Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        auto value = [&]() -> std::string_view {
            if (i + 1 >= argc) throw UsageError(std::string(a) + " needs a value");
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            std::fputs(kUsage, stdout);
            std::exit(0);
        } else if (a == "-p" || a == "--prompt") {
            o.prompt = std::string(value());
            o.have_prompt = true;
        } else if (a == "-m" || a == "--model") {
            o.model_dir = std::string(value());
        } else if (a == "-n" || a == "--max-tokens") {
            o.max_tokens = parse_number<int32_t>(a, value());
            if (o.max_tokens < 0) throw UsageError("--max-tokens must be >= 0");
        } else if (a == "-t" || a == "--temperature") {
            o.temperature = parse_number<float>(a, value());
        } else if (a == "-k" || a == "--top-k") {
            o.top_k = parse_number<int32_t>(a, value());
        } else if (a == "-s" || a == "--seed") {
            o.seed = parse_number<uint64_t>(a, value());
            o.have_seed = true;
        } else if (a == "-j" || a == "--threads") {
            o.threads = parse_number<int>(a, value());
            if (o.threads < 1) throw UsageError("--threads must be at least 1");
        } else if (a == "--greedy") {
            o.temperature = 0.0f;
        } else if (a == "--int8") {
            o.int8 = true;
        } else if (a == "--no-stop") {
            o.stop_at_eos = false;
        } else {
            throw UsageError("unknown option '" + std::string(a) + "'");
        }
    }
    if (!o.have_prompt) throw UsageError("--prompt is required (use --prompt \"\" for none)");
    if (!o.have_seed) o.seed = std::random_device{}();
    return o;
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    try {
        opt = parse_args(argc, argv);
    } catch (const UsageError& e) {
        std::fprintf(stderr, "llm: %s\n\n%s", e.what(), kUsage);
        return 2;
    }

    try {
        engine::ThreadPool pool(opt.threads);
        engine::Gpt2 model(opt.model_dir);
        if (opt.int8) model.quantize_int8();
        model.set_thread_pool(&pool);
        const engine::BpeTokenizer tokenizer = engine::BpeTokenizer::from_dir(opt.model_dir);
        engine::Sampler sampler({opt.temperature, opt.top_k, opt.seed});
        const engine::Generator generator(model, tokenizer);

        // Echo the prompt, then stream each new token as soon as it's chosen.
        std::cout << opt.prompt << std::flush;
        const engine::GenerateResult r = generator.generate(
            opt.prompt, {opt.max_tokens, opt.stop_at_eos}, sampler,
            [](int32_t, std::string_view bytes) {
                std::cout << bytes << std::flush;
                return true;
            });
        std::cout << "\n";

        const double gen_s = (r.total_ms - r.prompt_ms) / 1000.0;
        const size_t after_first = r.generated_tokens() > 0 ? r.generated_tokens() - 1 : 0;
        std::fprintf(stderr,
                     "\n[%s | prompt %zu tokens, generated %zu tokens | stop: %s]\n"
                     "[temperature %g, top-k %d, seed %llu, %d threads | first token %.0f ms, then %.2f tokens/s]\n",
                     model.config().describe().c_str(), r.prompt_tokens, r.generated_tokens(),
                     engine::stop_reason_name(r.stop), static_cast<double>(opt.temperature), opt.top_k,
                     static_cast<unsigned long long>(opt.seed), opt.threads, r.prompt_ms,
                     gen_s > 0 ? static_cast<double>(after_first) / gen_s : 0.0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "llm: error: %s\n", e.what());
        return 1;
    }
    return 0;
}