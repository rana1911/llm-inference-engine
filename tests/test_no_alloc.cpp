// test_no_alloc.cpp — proves that generating a token allocates no heap memory (Day 18).
//
// How: this program REPLACES the global operator new / operator delete (every form the
// standard library can call: plain, array, aligned, nothrow, sized) with versions that
// count calls and then use malloc / free. The C++ standard explicitly allows a program
// to do this ("replaceable allocation functions"); the linker then uses these
// everywhere in the program, including inside std::vector, std::string and the engine.
//
// The generator calls a callback after every token. The callback reads the counter, so
//     count at token N  -  count at token 1   =   allocations made by tokens 2 .. N
// and that must be 0. Token 1 is excluded because it includes the prefill (the first
// forward pass over the prompt); everything is allocated before the loop anyway.
//
// Why it matters: in a latency-critical loop, a heap allocation is unpredictable (a
// lock, a page fault, or a system call when the allocator needs more memory) and is a
// classic source of latency spikes. "No allocations in the hot path" is a claim this
// test measures instead of assuming. It catches regressions: e.g. building an error
// message string on every forward() call (the original Gpt2::forward did exactly that).
//
// Run: ./build/test_no_alloc

#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <new>
#include <random>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "generate/generator.h"
#include "generate/sampler.h"
#include "model/gpt2.h"
#include "runtime/thread_pool.h"
#include "tokenizer/bpe.h"

// =====================================================================================
// The counting allocator
// =====================================================================================

namespace {
std::atomic<uint64_t> g_allocations{0};

void* counted_alloc(std::size_t n) {
    g_allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}

void* counted_alloc_aligned(std::size_t n, std::align_val_t al) {
    g_allocations.fetch_add(1, std::memory_order_relaxed);
    const std::size_t a = static_cast<std::size_t>(al);
    const std::size_t size = ((n ? n : 1) + a - 1) / a * a;  // aligned_alloc: multiple of a
    if (void* p = std::aligned_alloc(a, size)) return p;
    throw std::bad_alloc();
}
}  // namespace

uint64_t allocations() { return g_allocations.load(std::memory_order_relaxed); }

// Every replaceable form. new: plain, array, aligned, nothrow. delete: matching forms,
// with and without the size. (Leaving one out would mix our malloc with the default
// allocator's free, which is undefined behaviour.)
void* operator new(std::size_t n) { return counted_alloc(n); }
void* operator new[](std::size_t n) { return counted_alloc(n); }
void* operator new(std::size_t n, std::align_val_t a) { return counted_alloc_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return counted_alloc_aligned(n, a); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    try { return counted_alloc(n); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
    try { return counted_alloc(n); } catch (...) { return nullptr; }
}
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    try { return counted_alloc_aligned(n, a); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    try { return counted_alloc_aligned(n, a); } catch (...) { return nullptr; }
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { std::free(p); }

using namespace engine;
namespace fs = std::filesystem;

// =====================================================================================
// Part 1: the counter itself works (otherwise the other tests prove nothing)
// =====================================================================================

TEST(CountingAllocator, SeesNewVectorStringAndAlignedNew) {
    uint64_t before = allocations();
    // The pointer goes through a volatile variable: otherwise an optimizing compiler
    // may remove a new/delete pair whose memory is never really used (C++ allows that,
    // and Clang does it at -O2).
    int* volatile p_int = new int(7);
    delete p_int;
    EXPECT_EQ(allocations() - before, 1u);

    before = allocations();
    std::vector<int> v(1000);
    EXPECT_GE(allocations() - before, 1u);

    before = allocations();
    std::string s(100, 'x');  // too long for the small-string buffer: heap
    EXPECT_GE(allocations() - before, 1u);

    before = allocations();
    void* p = ::operator new[](256, std::align_val_t{64});  // what Tensor uses
    EXPECT_EQ(reinterpret_cast<uintptr_t>(p) % 64, 0u);
    ::operator delete[](p, std::align_val_t{64});
    EXPECT_EQ(allocations() - before, 1u);

    before = allocations();
    std::string small = "short";  // fits the small-string buffer: no heap
    EXPECT_EQ(allocations() - before, 0u);
}

// =====================================================================================
// Part 2: a tiny GPT-2 written by the test, with a byte-level tokenizer
// =====================================================================================

namespace {

// Vocabulary: the 256 byte tokens, <|endoftext|> = 256, and "ab" = 257 (one merge).
constexpr int64_t kV = 258, kP = 64, kC = 24, kHeads = 3, kLayers = 2;

class TinyModelFiles {
public:
    TinyModelFiles() {
        dir_ = fs::temp_directory_path() / "engine_no_alloc_model";
        fs::create_directories(dir_);
        write_tokenizer();
        write_model();
    }
    ~TinyModelFiles() { fs::remove_all(dir_); }
    std::string dir() const { return dir_.string(); }

private:
    void write_tokenizer() {
        nlohmann::json v = nlohmann::json::object();
        for (int b = 0; b < 256; ++b)
            v[BpeTokenizer::byte_to_string(static_cast<uint8_t>(b))] = b;
        v["<|endoftext|>"] = 256;
        v["ab"] = 257;
        std::ofstream(dir_ / "vocab.json") << v.dump();
        std::ofstream(dir_ / "merges.txt") << "#version: 0.2\na b\n";
    }

    void write_model() {
        nlohmann::json cfg = {{"model_type", "gpt2"}, {"vocab_size", kV},
                              {"n_positions", kP},    {"n_embd", kC},
                              {"n_layer", kLayers},   {"n_head", kHeads},
                              {"n_inner", nullptr},   {"layer_norm_epsilon", 1e-5},
                              {"activation_function", "gelu_new"}};
        std::ofstream(dir_ / "config.json") << cfg.dump(2);

        std::mt19937 rng(7);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        std::map<std::string, std::vector<int64_t>> shapes;
        const int64_t C = kC, H = 4 * kC;
        shapes["wte.weight"] = {kV, C};
        shapes["wpe.weight"] = {kP, C};
        for (int64_t l = 0; l < kLayers; ++l) {
            const std::string p = "h." + std::to_string(l) + ".";
            shapes[p + "ln_1.weight"] = {C};
            shapes[p + "ln_1.bias"] = {C};
            shapes[p + "attn.c_attn.weight"] = {C, 3 * C};
            shapes[p + "attn.c_attn.bias"] = {3 * C};
            shapes[p + "attn.c_proj.weight"] = {C, C};
            shapes[p + "attn.c_proj.bias"] = {C};
            shapes[p + "ln_2.weight"] = {C};
            shapes[p + "ln_2.bias"] = {C};
            shapes[p + "mlp.c_fc.weight"] = {C, H};
            shapes[p + "mlp.c_fc.bias"] = {H};
            shapes[p + "mlp.c_proj.weight"] = {H, C};
            shapes[p + "mlp.c_proj.bias"] = {C};
        }
        shapes["ln_f.weight"] = {C};
        shapes["ln_f.bias"] = {C};

        nlohmann::json header = nlohmann::json::object();
        std::string data;
        for (const auto& [name, shape] : shapes) {
            int64_t n = 1;
            for (int64_t d : shape) n *= d;
            const bool ln_weight = name.find("ln_") != std::string::npos &&
                                   name.find("weight") != std::string::npos;
            std::vector<float> values(static_cast<size_t>(n));
            for (float& x : values) x = ln_weight ? 1.0f + 0.2f * u(rng) : 0.3f * u(rng);
            const size_t begin = data.size();
            data.append(reinterpret_cast<const char*>(values.data()),
                        values.size() * sizeof(float));
            header[name] = {{"dtype", "F32"},
                            {"shape", shape},
                            {"data_offsets", {begin, data.size()}}};
        }
        std::string h = header.dump();
        while (h.size() % 8) h += ' ';
        const uint64_t hn = h.size();
        std::ofstream f(dir_ / "model.safetensors", std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hn), 8);
        f.write(h.data(), static_cast<std::streamsize>(h.size()));
        f.write(data.data(), static_cast<std::streamsize>(data.size()));
    }

    fs::path dir_;
};

// Generate n tokens and return the allocation count seen by the callback at each
// generated token (index 0 = token 1). The vector is sized before generation starts,
// so recording into it does not allocate either.
std::vector<uint64_t> counts_per_token(const Model& model, const BpeTokenizer& tok,
                                       const std::vector<int32_t>& prompt, int32_t n,
                                       SamplerConfig sc, bool use_cache) {
    std::vector<uint64_t> seen(static_cast<size_t>(n), 0);
    size_t i = 0;
    Generator gen(model, tok);
    Sampler sampler(sc);
    const GenerateConfig cfg{n, /*stop_at_eos=*/false, use_cache};
    const GenerateResult r = gen.generate_ids(prompt, cfg, sampler,
                                              [&](int32_t, std::string_view) {
                                                  seen[i++] = allocations();
                                                  return true;
                                              });
    EXPECT_EQ(r.generated_tokens(), static_cast<size_t>(n));
    EXPECT_EQ(i, static_cast<size_t>(n));
    return seen;
}

// Fails with a readable message: which token allocated, and how many times.
void expect_no_allocations_after_first_token(const std::vector<uint64_t>& seen) {
    ASSERT_GE(seen.size(), 2u);
    for (size_t t = 1; t < seen.size(); ++t)
        EXPECT_EQ(seen[t] - seen[t - 1], 0u)
            << "token " << t + 1 << " made " << seen[t] - seen[t - 1] << " heap allocation(s)";
    std::cout << "  tokens 2.." << seen.size() << ": " << seen.back() - seen.front()
              << " allocations\n";
}

class TinyNoAlloc : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        files_ = new TinyModelFiles();
        model_ = new Gpt2(files_->dir());
        tok_ = new BpeTokenizer(BpeTokenizer::from_dir(files_->dir()));
    }
    static void TearDownTestSuite() {
        delete tok_;
        delete model_;
        delete files_;
    }
    static inline TinyModelFiles* files_ = nullptr;
    static inline Gpt2* model_ = nullptr;
    static inline BpeTokenizer* tok_ = nullptr;
    const std::vector<int32_t> prompt_ = {'H', 'e', 'l', 'l', 'o', ' ', 'a', 'b'};
};

}  // namespace

TEST_F(TinyNoAlloc, GreedyWithKvCache) {
    expect_no_allocations_after_first_token(
        counts_per_token(*model_, *tok_, prompt_, 40, {0.0f, 0, 0}, true));
}

TEST_F(TinyNoAlloc, SampledTopKWithKvCache) {
    // Temperature + top-k uses the sampler's scratch vectors (reserved before the loop).
    expect_no_allocations_after_first_token(
        counts_per_token(*model_, *tok_, prompt_, 40, {0.8f, 40, 123}, true));
}

TEST_F(TinyNoAlloc, SampledFullVocabularyWithKvCache) {
    expect_no_allocations_after_first_token(
        counts_per_token(*model_, *tok_, prompt_, 40, {1.0f, 0, 5}, true));
}

TEST_F(TinyNoAlloc, GreedyWithKvCacheAndFourThreads) {
    // Day 20: the matmuls and attention heads run on a thread pool, which must not
    // allocate either.
    ThreadPool pool(4);
    model_->set_thread_pool(&pool);
    expect_no_allocations_after_first_token(
        counts_per_token(*model_, *tok_, prompt_, 40, {0.0f, 0, 0}, true));
    model_->set_thread_pool(nullptr);
}

TEST_F(TinyNoAlloc, WithoutKvCacheToo) {
    // The uncached path (whole sequence every step) must not allocate either.
    expect_no_allocations_after_first_token(
        counts_per_token(*model_, *tok_, prompt_, 20, {0.0f, 0, 0}, false));
}

TEST_F(TinyNoAlloc, ForwardAloneDoesNotAllocate) {
    // Gpt2::forward directly, one token at a time: this is the check that failed before
    // the error messages were made lazy (each call built several std::strings).
    RunState s = model_->make_run_state(32);
    std::vector<float> logits(kV);
    model_->forward(prompt_, 0, s, logits);
    const uint64_t before = allocations();
    for (int64_t pos = static_cast<int64_t>(prompt_.size()); pos < 32; ++pos) {
        const int32_t tok = static_cast<int32_t>(pos % 200);
        model_->forward(std::span<const int32_t>(&tok, 1), pos, s, logits);
    }
    EXPECT_EQ(allocations() - before, 0u);
}

TEST_F(TinyNoAlloc, ErrorsStillHaveFullMessages) {
    // Making the messages lazy must not lose them: a failing check still explains itself.
    RunState s = model_->make_run_state(8);
    std::vector<float> logits(kV);
    const std::vector<int32_t> bad = {1, 999};
    try {
        model_->forward(bad, 0, s, logits);
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("token id 999 at position 1 is outside 0..257"),
                  std::string::npos)
            << e.what();
    }
    const std::vector<int32_t> one = {1};
    try {
        model_->forward(one, 3, s, logits);
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("KV cache only holds"), std::string::npos)
            << e.what();
    }
}

TEST(ThreadPoolNoAlloc, ParallelForDoesNotAllocate) {
    // From Day 20 the model calls parallel_for about 60 times per token, so the pool
    // must not allocate either. The lambda captures several references on purpose:
    // that is what would make a std::function allocate.
    ThreadPool pool(4);
    std::vector<float> out(1000), in(1000, 1.5f);
    float scale = 2.0f, bias = 0.25f;
    int64_t calls = 0;
    auto work = [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) out[i] = in[i] * scale + bias;
    };
    pool.parallel_for(1000, work);  // warm-up
    const uint64_t before = allocations();
    for (int i = 0; i < 1000; ++i) {
        pool.parallel_for(1000, work);
        ++calls;
    }
    EXPECT_EQ(allocations() - before, 0u) << "over " << calls << " calls";
    EXPECT_EQ(out[999], 3.25f);
}

// =====================================================================================
// Part 3: the real GPT-2 (skipped if models/gpt2 is missing)
// =====================================================================================

namespace {
std::string gpt2_dir() {
    if (const char* d = std::getenv("ENGINE_GPT2_DIR")) return d;
    return std::string(ENGINE_SOURCE_DIR) + "/models/gpt2";
}
}  // namespace

TEST(RealGpt2NoAlloc, TwentyTokensGreedyAndSampled) {
    const std::string dir = gpt2_dir();
    if (!fs::exists(fs::path(dir) / "model.safetensors") ||
        !fs::exists(fs::path(dir) / "vocab.json"))
        GTEST_SKIP() << "no GPT-2 in " << dir << " (run: python tools/dump_reference.py)";
    const Gpt2 model(dir);
    const BpeTokenizer tok = BpeTokenizer::from_dir(dir);
    const std::vector<int32_t> prompt = tok.encode("The meaning of life is");
    expect_no_allocations_after_first_token(
        counts_per_token(model, tok, prompt, 20, {0.0f, 0, 0}, true));
    expect_no_allocations_after_first_token(
        counts_per_token(model, tok, prompt, 20, {0.8f, 40, 42}, true));
}

TEST(RealGpt2NoAlloc, Int8TwentyTokensGreedy) {
    const std::string dir = gpt2_dir();
    if (!fs::exists(fs::path(dir) / "model.safetensors") ||
        !fs::exists(fs::path(dir) / "vocab.json"))
        GTEST_SKIP() << "no GPT-2 in " << dir << " (run: python tools/dump_reference.py)";
    Gpt2 model(dir);
    model.quantize_int8();
    const BpeTokenizer tok = BpeTokenizer::from_dir(dir);
    const std::vector<int32_t> prompt = tok.encode("The meaning of life is");
    expect_no_allocations_after_first_token(
        counts_per_token(model, tok, prompt, 20, {0.0f, 0, 0}, true));
}
