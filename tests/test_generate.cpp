// test_generate.cpp — tests for generate/sampler.h and generate/generator.h.
//
// Part 1 (always runs): the sampler (greedy, temperature, top-k, seeds, bad input,
//         and that it draws with the right probabilities), and the generation loop
//         driven by a FAKE model with predictable output, so every stop condition can
//         be tested exactly.
// Part 2 (needs files): the real GPT-2 generating greedily must choose exactly the
//         tokens Hugging Face's generate() chose. Needs config.json, model.safetensors,
//         vocab.json, merges.txt and a reference.safetensors containing "greedy_ids"
//         (python tools/dump_reference.py). Looks in $ENGINE_GPT2_DIR or <repo>/models/gpt2.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "generate/generator.h"
#include "generate/sampler.h"
#include "loader/safetensors.h"
#include "model/gpt2.h"
#include "tokenizer/bpe.h"

using namespace engine;
namespace fs = std::filesystem;

// =====================================================================================
// Part 1a: the sampler
// =====================================================================================

namespace {
std::vector<float> log_of(std::vector<double> weights) {  // logits whose softmax is weights/sum
    std::vector<float> out;
    for (double w : weights) out.push_back(w > 0 ? static_cast<float>(std::log(w))
                                                 : -std::numeric_limits<float>::infinity());
    return out;
}

// How often each token is chosen in n draws, as fractions.
std::vector<double> frequencies(Sampler& s, const std::vector<float>& logits, int n) {
    std::vector<double> f(logits.size(), 0.0);
    for (int i = 0; i < n; ++i) f[static_cast<size_t>(s.sample(logits))] += 1.0 / n;
    return f;
}
}  // namespace

TEST(Sampler, GreedyPicksTheHighestScore) {
    const std::vector<float> logits = {0.1f, 2.5f, -1.0f, 2.4f};
    EXPECT_EQ(Sampler::argmax(logits), 1);
    Sampler greedy({0.0f, 0, 123});
    for (int i = 0; i < 20; ++i) EXPECT_EQ(greedy.sample(logits), 1);  // never random
}

TEST(Sampler, TiesGoToTheLowestId) {
    // Same rule as torch.argmax, so greedy output matches Hugging Face even on ties.
    EXPECT_EQ(Sampler::argmax(std::vector<float>{1, 5, 5, 0}), 1);
    EXPECT_EQ(Sampler::argmax(std::vector<float>{7, 7, 7}), 0);
}

TEST(Sampler, TopKOfOneIsGreedyWhateverTheTemperature) {
    const std::vector<float> logits = {0.0f, 0.1f, 3.0f, 0.2f};
    Sampler s({5.0f, 1, 9});  // very high temperature, but only one candidate allowed
    for (int i = 0; i < 50; ++i) EXPECT_EQ(s.sample(logits), 2);
}

TEST(Sampler, DrawsWithSoftmaxProbabilities) {
    // Logits log(1..4): softmax gives probabilities 0.1, 0.2, 0.3, 0.4.
    Sampler s({1.0f, 0, 2026});
    const auto f = frequencies(s, log_of({1, 2, 3, 4}), 200000);
    for (size_t i = 0; i < 4; ++i) EXPECT_NEAR(f[i], (i + 1) / 10.0, 0.005) << "token " << i;
}

TEST(Sampler, TemperatureFlattensOrSharpens) {
    // Dividing log-weights by T raises the weights to the power 1/T.
    const auto logits = log_of({1, 2, 3, 4});
    auto expected = [](double t) {
        std::vector<double> p;
        double z = 0;
        for (double w : {1.0, 2.0, 3.0, 4.0}) z += std::pow(w, 1 / t);
        for (double w : {1.0, 2.0, 3.0, 4.0}) p.push_back(std::pow(w, 1 / t) / z);
        return p;
    };
    for (float t : {0.5f, 2.0f}) {
        Sampler s({t, 0, 7});
        const auto f = frequencies(s, logits, 200000);
        const auto p = expected(t);
        for (size_t i = 0; i < 4; ++i) EXPECT_NEAR(f[i], p[i], 0.005) << "T=" << t << " token " << i;
    }
}

TEST(Sampler, TopKOnlyChoosesAmongTheBestK) {
    // Weights 1..6: with top-k 2 only tokens 5 and 4 may appear, renormalised 6:5.
    Sampler s({1.0f, 2, 99});
    const auto f = frequencies(s, log_of({1, 2, 3, 4, 5, 6}), 100000);
    for (size_t i = 0; i < 4; ++i) EXPECT_EQ(f[i], 0.0) << "token " << i << " is outside the top 2";
    EXPECT_NEAR(f[5], 6.0 / 11, 0.006);
    EXPECT_NEAR(f[4], 5.0 / 11, 0.006);
}

TEST(Sampler, TopKLargerThanVocabularyMeansNoLimit) {
    Sampler a({1.0f, 1000, 5}), b({1.0f, 0, 5});
    const auto logits = log_of({1, 2, 3});
    for (int i = 0; i < 200; ++i) EXPECT_EQ(a.sample(logits), b.sample(logits));
}

TEST(Sampler, SameSeedSameChoicesDifferentSeedDifferentChoices) {
    const auto logits = log_of({1, 1, 1, 1, 1, 1, 1, 1});
    Sampler a({1.0f, 0, 42}), b({1.0f, 0, 42}), c({1.0f, 0, 43});
    std::vector<int32_t> xa, xb, xc;
    for (int i = 0; i < 64; ++i) {
        xa.push_back(a.sample(logits));
        xb.push_back(b.sample(logits));
        xc.push_back(c.sample(logits));
    }
    EXPECT_EQ(xa, xb);
    EXPECT_NE(xa, xc);
}

TEST(Sampler, RandomNumbersAreTheSameOnEveryCompiler) {
    // std::mt19937_64's output is fixed by the C++ standard (its 10000th number from the
    // default seed is required to be 9981545732273789042), and next_uniform() converts
    // it without std::uniform_real_distribution. So these values are identical with
    // GCC, Clang and MSVC, and so is any text generated with a given --seed.
    std::mt19937_64 standard_check;
    standard_check.discard(9999);
    EXPECT_EQ(standard_check(), 9981545732273789042ull);

    Sampler s({1.0f, 0, 5489});  // 5489 = mt19937_64's default seed
    std::mt19937_64 ref(5489);
    for (int i = 0; i < 5; ++i) {
        const double u = s.next_uniform();
        EXPECT_EQ(u, static_cast<double>(ref() >> 11) * 0x1.0p-53);
        EXPECT_GE(u, 0.0);
        EXPECT_LT(u, 1.0);
    }
}

TEST(Sampler, HugeLogitsDontOverflow) {
    Sampler s({1.0f, 0, 3});
    const std::vector<float> logits = {1000.0f, 1000.0f + std::log(3.0f)};  // probabilities 1:3
    const auto f = frequencies(s, logits, 100000);
    EXPECT_NEAR(f[1], 0.75, 0.006);
}

TEST(Sampler, InfiniteScores) {
    const float inf = std::numeric_limits<float>::infinity();
    Sampler s({1.0f, 0, 1});
    EXPECT_EQ(s.sample(std::vector<float>{0.0f, inf, 1.0f}), 1);    // +inf always wins
    EXPECT_EQ(s.sample(std::vector<float>{-inf, -inf, -inf}), 0);   // nothing possible: first
    for (int i = 0; i < 100; ++i)                                     // -inf is never chosen
        EXPECT_NE(s.sample(std::vector<float>{0.0f, -inf, 0.0f}), 1);
}

TEST(Sampler, RejectsBadSettingsAndBadLogits) {
    EXPECT_THROW(Sampler({-0.5f, 0, 0}), std::invalid_argument);
    EXPECT_THROW(Sampler({std::numeric_limits<float>::quiet_NaN(), 0, 0}), std::invalid_argument);
    EXPECT_THROW(Sampler({std::numeric_limits<float>::infinity(), 0, 0}), std::invalid_argument);
    EXPECT_THROW(Sampler({1.0f, -1, 0}), std::invalid_argument);
    Sampler s({1.0f, 0, 0});
    EXPECT_THROW(s.sample(std::vector<float>{}), std::invalid_argument);
    EXPECT_THROW(s.sample(std::vector<float>{0.0f, std::numeric_limits<float>::quiet_NaN()}),
                 std::invalid_argument);
}

// =====================================================================================
// Part 1b: the generation loop, with a fake model
// =====================================================================================

namespace {

// A tokenizer with the 256 byte tokens (ids = byte values) plus <|endoftext|> = 256.
class ByteTokenizerFiles {
public:
    ByteTokenizerFiles() {
        dir_ = fs::temp_directory_path() / "engine_gen_tok";
        fs::create_directories(dir_);
        nlohmann::json v = nlohmann::json::object();
        for (int b = 0; b < 256; ++b) v[BpeTokenizer::byte_to_string(static_cast<uint8_t>(b))] = b;
        v["<|endoftext|>"] = 256;
        v["ab"] = 257;
        std::ofstream(dir_ / "vocab.json") << v.dump();
        std::ofstream(dir_ / "merges.txt") << "#version: 0.2\na b\n";
    }
    ~ByteTokenizerFiles() { fs::remove_all(dir_); }
    std::string dir() const { return dir_.string(); }

private:
    fs::path dir_;
};

// A stand-in model: its scores always favour (last token + 1), so greedy generation
// counts upward: 'a' 'b' 'c' ... It records every forward call: the tokens it was given
// and the position of the first one.
class FakeModel final : public Model {
public:
    explicit FakeModel(int64_t context) {
        cfg_.model_type = "gpt2";
        cfg_.vocab_size = 258;
        cfg_.max_seq_len = context;
        cfg_.dim = 4;
        cfg_.n_layers = 1;
        cfg_.n_heads = 1;
        cfg_.hidden_dim = 16;
    }
    const ModelConfig& config() const override { return cfg_; }
    RunState make_run_state(int64_t max_tokens) const override {
        state_sizes.push_back(max_tokens);
        return RunState(max_tokens == 0 ? cfg_.max_seq_len : max_tokens, cfg_.dim, cfg_.hidden_dim);
    }
    void forward(std::span<const int32_t> tokens, int64_t pos, RunState& s,
                 std::span<float> logits) const override {
        EXPECT_LE(pos + static_cast<int64_t>(tokens.size()), s.max_tokens);
        EXPECT_EQ(static_cast<int64_t>(logits.size()), cfg_.vocab_size);
        calls.push_back(std::vector<int32_t>(tokens.begin(), tokens.end()));
        positions.push_back(pos);
        for (float& v : logits) v = 0.0f;
        logits[static_cast<size_t>((tokens.back() + 1) % cfg_.vocab_size)] = 10.0f;
    }
    mutable std::vector<std::vector<int32_t>> calls;
    mutable std::vector<int64_t> positions;
    mutable std::vector<int64_t> state_sizes;

private:
    ModelConfig cfg_;
};

class GeneratorTest : public ::testing::Test {
protected:
    ByteTokenizerFiles files_;
    BpeTokenizer tok_ = BpeTokenizer::from_dir(files_.dir());
    Sampler greedy_{{0.0f, 0, 0}};
};

}  // namespace

TEST_F(GeneratorTest, GreedyGenerationFollowsTheModel) {
    FakeModel m(64);
    Generator g(m, tok_);
    const GenerateResult r = g.generate("a", {5, true}, greedy_);
    EXPECT_EQ(r.prompt_tokens, 1u);
    EXPECT_EQ(r.generated_tokens(), 5u);
    EXPECT_EQ(r.text, "bcdef");
    EXPECT_EQ(r.stop, StopReason::MaxTokens);
    EXPECT_EQ(r.tokens, (std::vector<int32_t>{'a', 'b', 'c', 'd', 'e', 'f'}));
}

TEST_F(GeneratorTest, WithKvCacheThePromptRunsOnceThenOneTokenPerStep) {
    // Step 0 = prefill: the whole prompt at position 0. Every later step gives the model
    // only the newest token, at its position; the rest is in the KV cache.
    FakeModel m(64);
    Generator g(m, tok_);
    const GenerateResult r = g.generate("xy", {3, true}, greedy_);
    ASSERT_EQ(m.calls.size(), 3u);
    EXPECT_EQ(m.calls[0], (std::vector<int32_t>{'x', 'y'}));
    EXPECT_EQ(m.calls[1], (std::vector<int32_t>{'z'}));
    EXPECT_EQ(m.calls[2], (std::vector<int32_t>{'{'}));
    EXPECT_EQ(m.positions, (std::vector<int64_t>{0, 2, 3}));
    EXPECT_EQ(m.state_sizes, (std::vector<int64_t>{5}));  // one RunState, sized prompt + 3
    EXPECT_EQ(r.text, "z{|");
}

TEST_F(GeneratorTest, WithoutKvCacheEachStepRunsTheWholeSequence) {
    // use_kv_cache = false: the pre-Day-17 behaviour, kept for benchmarks.
    FakeModel m(64);
    Generator g(m, tok_);
    const GenerateResult r = g.generate("xy", {3, true, /*use_kv_cache=*/false}, greedy_);
    ASSERT_EQ(m.calls.size(), 3u);
    EXPECT_EQ(m.calls[0], (std::vector<int32_t>{'x', 'y'}));
    EXPECT_EQ(m.calls[1], (std::vector<int32_t>{'x', 'y', 'z'}));
    EXPECT_EQ(m.calls[2], (std::vector<int32_t>{'x', 'y', 'z', '{'}));
    EXPECT_EQ(m.positions, (std::vector<int64_t>{0, 0, 0}));
    EXPECT_EQ(r.text, "z{|");  // same result either way
}

TEST_F(GeneratorTest, StopsAtEndOfTextWithoutPrintingIt) {
    FakeModel m(64);
    Generator g(m, tok_);
    // 254 -> 255 -> 256 (<|endoftext|>): generation stops before adding it.
    const GenerateResult r = g.generate_ids({254}, {10, true}, greedy_);
    EXPECT_EQ(r.stop, StopReason::EndOfText);
    EXPECT_EQ(r.generated_tokens(), 1u);  // only 255
    EXPECT_EQ(r.tokens.back(), 255);
    EXPECT_EQ(r.text.find("endoftext"), std::string::npos);
}

TEST_F(GeneratorTest, NoStopKeepsGoingPastEndOfText) {
    FakeModel m(64);
    Generator g(m, tok_);
    const GenerateResult r = g.generate_ids({254}, {4, false}, greedy_);
    EXPECT_EQ(r.stop, StopReason::MaxTokens);
    EXPECT_EQ(r.tokens, (std::vector<int32_t>{254, 255, 256, 257, 0}));  // wraps around
}

TEST_F(GeneratorTest, StopsWhenTheContextIsFull) {
    FakeModel m(6);  // room for 6 tokens
    Generator g(m, tok_);
    const GenerateResult r = g.generate("abcd", {50, true}, greedy_);
    // "abcd" encodes as "ab" (merged) + "c" + "d" = 3 tokens, so 3 more fit.
    EXPECT_EQ(r.prompt_tokens, 3u);
    EXPECT_EQ(r.tokens.size(), 6u);
    EXPECT_EQ(r.stop, StopReason::ContextFull);
    EXPECT_EQ(m.state_sizes, (std::vector<int64_t>{6}));  // never larger than the context
}

TEST_F(GeneratorTest, CallbackSeesEveryTokenAndCanStop) {
    FakeModel m(64);
    Generator g(m, tok_);
    std::string streamed;
    std::vector<int32_t> ids;
    const GenerateResult r = g.generate("a", {10, true}, greedy_,
                                        [&](int32_t id, std::string_view bytes) {
                                            ids.push_back(id);
                                            streamed += bytes;
                                            return ids.size() < 3;  // stop after the 3rd
                                        });
    EXPECT_EQ(r.stop, StopReason::Callback);
    EXPECT_EQ(ids, (std::vector<int32_t>{'b', 'c', 'd'}));
    EXPECT_EQ(streamed, "bcd");
    EXPECT_EQ(r.text, streamed);  // streaming and the final text agree
}

TEST_F(GeneratorTest, EmptyPromptStartsFromEndOfText) {
    FakeModel m(64);
    Generator g(m, tok_);
    const GenerateResult r = g.generate("", {2, false}, greedy_);
    EXPECT_EQ(r.tokens.front(), 256);  // GPT-2's convention for "no prompt"
    EXPECT_EQ(r.prompt_tokens, 1u);
}

TEST_F(GeneratorTest, ZeroNewTokensDoesNothing) {
    FakeModel m(64);
    Generator g(m, tok_);
    const GenerateResult r = g.generate("abc", {0, true}, greedy_);
    EXPECT_EQ(r.generated_tokens(), 0u);
    EXPECT_TRUE(m.calls.empty());
    EXPECT_EQ(r.text, "");
}

TEST_F(GeneratorTest, RejectsBadInput) {
    FakeModel m(4);
    Generator g(m, tok_);
    EXPECT_THROW(g.generate_ids({}, {5, true}, greedy_), std::invalid_argument);
    EXPECT_THROW(g.generate_ids({1, 2, 3, 4, 5}, {5, true}, greedy_), std::invalid_argument);  // > context
    EXPECT_THROW(g.generate("a", {-1, true}, greedy_), std::invalid_argument);

    FakeModel other(64);
    ByteTokenizerFiles f2;  // same files, but a model with a different vocabulary size:
    class BigVocab final : public Model {
    public:
        BigVocab() { c_.vocab_size = 999; c_.max_seq_len = 8; c_.dim = 4; c_.hidden_dim = 16; }
        const ModelConfig& config() const override { return c_; }
        RunState make_run_state(int64_t n) const override { return RunState(n, 4, 16); }
        void forward(std::span<const int32_t>, int64_t, RunState&,
                     std::span<float>) const override {}
    private:
        ModelConfig c_;
    } big;
    EXPECT_THROW(Generator(big, tok_), std::invalid_argument);
}

TEST_F(GeneratorTest, SampledGenerationIsReproducibleWithASeed) {
    FakeModel m(64);
    Generator g(m, tok_);
    // With temperature 1 the fake model's favourite has ~99.99% of the probability, so
    // use a high temperature to make the draws genuinely random.
    Sampler a({50.0f, 0, 11}), b({50.0f, 0, 11}), c({50.0f, 0, 12});
    const auto ra = g.generate("a", {20, false}, a);
    const auto rb = g.generate("a", {20, false}, b);
    const auto rc = g.generate("a", {20, false}, c);
    EXPECT_EQ(ra.tokens, rb.tokens);
    EXPECT_NE(ra.tokens, rc.tokens);
}

// =====================================================================================
// Part 2: the real GPT-2, greedy, vs Hugging Face's generate()
// =====================================================================================

namespace {
class Gpt2Generate : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        const char* env = std::getenv("ENGINE_GPT2_DIR");
        dir_ = env ? env : std::string(ENGINE_SOURCE_DIR) + "/models/gpt2";
        for (const char* f : {"config.json", "model.safetensors", "vocab.json", "merges.txt",
                              "reference.safetensors"})
            if (!fs::exists(fs::path(dir_) / f)) return;
        ref_ = std::make_unique<SafeTensors>(dir_ + "/reference.safetensors");
        if (!ref_->contains("greedy_ids")) return;
        model_ = std::make_unique<Gpt2>(dir_);
        tok_ = std::make_unique<BpeTokenizer>(BpeTokenizer::from_dir(dir_));
    }
    static void TearDownTestSuite() {
        model_.reset();
        tok_.reset();
        ref_.reset();
    }
    void SetUp() override {
        if (!ref_)
            GTEST_SKIP() << "need config.json, model.safetensors, vocab.json, merges.txt and "
                            "reference.safetensors in " << dir_ << " (run: python tools/dump_reference.py)";
        if (!model_)
            GTEST_SKIP() << "reference.safetensors has no 'greedy_ids': it's from an older "
                            "dump_reference.py, run it again";
    }
    static std::vector<int32_t> ids(const char* name) {
        std::vector<int32_t> out;
        for (float f : ref_->get(name).span<float>()) out.push_back(static_cast<int32_t>(f));
        return out;
    }
    static std::string dir_;
    static std::unique_ptr<SafeTensors> ref_;
    static std::unique_ptr<Gpt2> model_;
    static std::unique_ptr<BpeTokenizer> tok_;
};
std::string Gpt2Generate::dir_;
std::unique_ptr<SafeTensors> Gpt2Generate::ref_;
std::unique_ptr<Gpt2> Gpt2Generate::model_;
std::unique_ptr<BpeTokenizer> Gpt2Generate::tok_;
}  // namespace

TEST_F(Gpt2Generate, GreedyMatchesHuggingFaceTokenForToken) {
    // The reference holds Hugging Face's first 20 greedy tokens. Greedy choice is
    // deterministic, so all 20 must come out exactly. This runs with the KV cache
    // (the generator's default): the prompt once, then one token per step, so it also
    // checks that cached decoding gives the same choices as PyTorch's full model.
    // (Before Day 17 every step re-ran the whole sequence and only 8 steps were
    // affordable in a Debug build.)
    constexpr int32_t kSteps = 20;
    std::vector<int32_t> expected = ids("greedy_ids");
    if (expected.size() > kSteps) expected.resize(kSteps);
    // Hugging Face includes <|endoftext|> if it stops there; our generator stops before
    // adding it. Compare up to that point.
    const int32_t eos = *tok_->eos_id();
    const auto cut = std::find(expected.begin(), expected.end(), eos);
    const bool hf_stopped = cut != expected.end();
    expected.erase(cut, expected.end());

    Sampler greedy({0.0f, 0, 0});
    const Generator g(*model_, *tok_);
    const GenerateResult r = g.generate_ids(ids("token_ids"), {kSteps, true}, greedy);
    const std::vector<int32_t> ours(r.generated_ids().begin(), r.generated_ids().end());

    EXPECT_EQ(ours, expected) << "ours:    " << nlohmann::json(ours).dump()
                              << "\nexpected: " << nlohmann::json(expected).dump();
    EXPECT_EQ(r.stop, hf_stopped ? StopReason::EndOfText : StopReason::MaxTokens);
    std::cout << "  prompt: " << nlohmann::json(tok_->decode(ids("token_ids"))).dump() << "\n"
              << "  greedy continuation: " << nlohmann::json(r.text).dump() << "\n"
              << "  " << r.generated_tokens() << " tokens in " << r.total_ms << " ms\n";
}