// test_gpt2.cpp — tests for loader/config.h, runtime/run_state.h and model/gpt2.
//
// Part 1 (always runs): config.json parsing, and a TINY GPT-2 (2 layers, dim 24) that
//         this test writes to disk itself, checked against a separate double-precision
//         implementation, plus input validation and loading errors.
// Part 2 (needs files): the real GPT-2 against PyTorch, layer by layer, then logits.
//         Create the files first:   python tools/dump_reference.py
//         Looks in $ENGINE_GPT2_DIR, or <repo>/models/gpt2 by default; SKIPPED if missing.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "loader/config.h"
#include "loader/safetensors.h"
#include "model/gpt2.h"
#include "runtime/thread_pool.h"

using namespace engine;
using json = nlohmann::json;
namespace fs = std::filesystem;

// =====================================================================================
// Part 1a: config.json
// =====================================================================================

namespace {
json gpt2_small_config() {
    // The fields of openai-community/gpt2's config.json that matter here.
    return json{{"model_type", "gpt2"},         {"vocab_size", 50257},
                {"n_positions", 1024},          {"n_ctx", 1024},
                {"n_embd", 768},                {"n_layer", 12},
                {"n_head", 12},                 {"n_inner", nullptr},
                {"layer_norm_epsilon", 1e-05},  {"activation_function", "gelu_new"}};
}

std::string config_error(const json& j) {
    try {
        parse_config(j, "cfg");
    } catch (const ConfigError& e) {
        return e.what();
    }
    return "(no error)";
}
}  // namespace

TEST(Config, ParsesGpt2Small) {
    ModelConfig c = parse_config(gpt2_small_config());
    EXPECT_EQ(c.model_type, "gpt2");
    EXPECT_EQ(c.vocab_size, 50257);
    EXPECT_EQ(c.max_seq_len, 1024);
    EXPECT_EQ(c.dim, 768);
    EXPECT_EQ(c.n_layers, 12);
    EXPECT_EQ(c.n_heads, 12);
    EXPECT_EQ(c.head_dim(), 64);
    EXPECT_EQ(c.hidden_dim, 3072);  // n_inner: null -> 4 * n_embd
    EXPECT_FLOAT_EQ(c.norm_eps, 1e-5f);
    EXPECT_TRUE(c.tie_embeddings);
    EXPECT_EQ(c.describe(), "gpt2: 12 layers, dim 768, 12 heads, vocab 50257, context 1024");
}

TEST(Config, OptionalFields) {
    json j = gpt2_small_config();
    j["n_inner"] = 1000;
    j["layer_norm_epsilon"] = 1e-6;
    j["tie_word_embeddings"] = false;
    j.erase("model_type");  // very old configs: inferred from "n_embd"
    ModelConfig c = parse_config(j);
    EXPECT_EQ(c.model_type, "gpt2");
    EXPECT_EQ(c.hidden_dim, 1000);
    EXPECT_FLOAT_EQ(c.norm_eps, 1e-6f);
    EXPECT_FALSE(c.tie_embeddings);
}

TEST(Config, ClearErrors) {
    auto with = [](const char* key, json v) {
        json j = gpt2_small_config();
        j[key] = std::move(v);
        return config_error(j);
    };
    json missing = gpt2_small_config();
    missing.erase("n_layer");
    EXPECT_NE(config_error(missing).find("missing \"n_layer\""), std::string::npos);
    EXPECT_NE(with("n_head", 12.5).find("must be an integer"), std::string::npos);
    EXPECT_NE(with("n_embd", -768).find("must be positive"), std::string::npos);
    EXPECT_NE(with("n_head", 7).find("divisible"), std::string::npos);
    EXPECT_NE(with("model_type", "llama").find("unsupported model_type"), std::string::npos);
    EXPECT_NE(with("activation_function", "gelu").find("not supported"), std::string::npos);
    EXPECT_NE(with("layer_norm_epsilon", 0).find("positive number"), std::string::npos);
    EXPECT_NE(config_error(json::array()).find("JSON object"), std::string::npos);
}

TEST(Config, FileErrors) {
    EXPECT_THROW(load_config("/nonexistent/config.json"), ConfigError);
    const std::string p = (fs::temp_directory_path() / "engine_bad_config.json").string();
    std::ofstream(p) << "{ not json";
    try {
        load_config(p);
        FAIL() << "expected ConfigError";
    } catch (const ConfigError& e) {
        EXPECT_NE(std::string(e.what()).find("invalid JSON"), std::string::npos);
    }
}

// =====================================================================================
// Part 1b: a tiny GPT-2 written by the test, vs an independent reference implementation
// =====================================================================================

namespace {

struct TinyDims {
    int64_t V = 37, P = 16, C = 24, nh = 3, L = 2;  // head size 8
    int64_t H() const { return 4 * C; }
};

using Weights = std::map<std::string, std::pair<std::vector<int64_t>, std::vector<float>>>;

// Random weights with GPT-2's names and shapes. LayerNorm weights near 1 and biases
// non-zero so that every part of every op actually matters.
Weights make_tiny_weights(const TinyDims& d, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    Weights w;
    auto add = [&](const std::string& name, std::vector<int64_t> shape, float scale,
                   float offset = 0.0f) {
        int64_t n = 1;
        for (int64_t s : shape) n *= s;
        std::vector<float> v(static_cast<size_t>(n));
        for (float& x : v) x = offset + scale * u(rng);
        w[name] = {std::move(shape), std::move(v)};
    };
    const int64_t C = d.C, H = d.H();
    add("wte.weight", {d.V, C}, 0.5f);
    add("wpe.weight", {d.P, C}, 0.3f);
    for (int64_t l = 0; l < d.L; ++l) {
        const std::string p = "h." + std::to_string(l) + ".";
        add(p + "ln_1.weight", {C}, 0.3f, 1.0f);
        add(p + "ln_1.bias", {C}, 0.1f);
        add(p + "attn.c_attn.weight", {C, 3 * C}, 0.4f);  // big enough for peaky attention
        add(p + "attn.c_attn.bias", {3 * C}, 0.1f);
        add(p + "attn.c_proj.weight", {C, C}, 0.2f);
        add(p + "attn.c_proj.bias", {C}, 0.1f);
        add(p + "ln_2.weight", {C}, 0.3f, 1.0f);
        add(p + "ln_2.bias", {C}, 0.1f);
        add(p + "mlp.c_fc.weight", {C, H}, 0.3f);
        add(p + "mlp.c_fc.bias", {H}, 0.1f);
        add(p + "mlp.c_proj.weight", {H, C}, 0.1f);
        add(p + "mlp.c_proj.bias", {C}, 0.1f);
        add(p + "attn.bias", {1, 1, d.P, d.P}, 0.0f, 1.0f);  // stored mask: must be ignored
    }
    add("ln_f.weight", {C}, 0.3f, 1.0f);
    add("ln_f.bias", {C}, 0.1f);
    return w;
}

// Write config.json + model.safetensors (F32, header padded to 8 bytes) into dir.
void write_tiny_model(const fs::path& dir, const TinyDims& d, const Weights& w,
                      const std::string& prefix = "", json config_overrides = json::object()) {
    fs::create_directories(dir);
    json cfg = {{"model_type", "gpt2"}, {"vocab_size", d.V}, {"n_positions", d.P},
                {"n_embd", d.C},        {"n_layer", d.L},    {"n_head", d.nh},
                {"n_inner", nullptr},   {"layer_norm_epsilon", 1e-5},
                {"activation_function", "gelu_new"}};
    cfg.update(config_overrides);
    std::ofstream(dir / "config.json") << cfg.dump(2);

    json header = json::object();
    std::string data;
    for (const auto& [name, sv] : w) {
        const auto& [shape, values] = sv;
        const size_t begin = data.size();
        data.append(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        const std::string full = (name.rfind("lm_head", 0) == 0 ? "" : prefix) + name;
        header[full] = {{"dtype", "F32"}, {"shape", shape}, {"data_offsets", {begin, data.size()}}};
    }
    std::string h = header.dump();
    while (h.size() % 8) h += ' ';
    const uint64_t n = h.size();
    std::ofstream f(dir / "model.safetensors", std::ios::binary);
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(h.data(), static_cast<std::streamsize>(h.size()));
    f.write(data.data(), static_cast<std::streamsize>(data.size()));
}

// GPT-2 forward pass in double precision, written independently of src/ops: plain
// loops, the full T x T attention matrix with -inf in the masked half (as PyTorch does).
// Returns logits for every position, [T * V].
std::vector<double> reference_forward(const TinyDims& d, const Weights& w,
                                      const std::vector<int32_t>& tokens,
                                      const std::string& lm_head = "wte.weight") {
    const int64_t T = static_cast<int64_t>(tokens.size()), C = d.C, H = d.H(),
                  hs = C / d.nh;
    auto W = [&](const std::string& n) -> const std::vector<float>& { return w.at(n).second; };
    using Mat = std::vector<std::vector<double>>;
    auto layernorm = [&](const Mat& x, const std::string& p) {
        Mat out(x.size(), std::vector<double>(C));
        for (size_t t = 0; t < x.size(); ++t) {
            double mean = 0, var = 0;
            for (double v : x[t]) mean += v;
            mean /= C;
            for (double v : x[t]) var += (v - mean) * (v - mean);
            var /= C;
            for (int64_t i = 0; i < C; ++i)
                out[t][i] = (x[t][i] - mean) / std::sqrt(var + 1e-5) * W(p + ".weight")[i] +
                            W(p + ".bias")[i];
        }
        return out;
    };
    auto linear = [&](const Mat& x, const std::string& p, int64_t in, int64_t outn) {
        Mat out(x.size(), std::vector<double>(outn));
        for (size_t t = 0; t < x.size(); ++t)
            for (int64_t o = 0; o < outn; ++o) {
                double s = W(p + ".bias")[o];
                for (int64_t i = 0; i < in; ++i) s += x[t][i] * W(p + ".weight")[i * outn + o];
                out[t][o] = s;
            }
        return out;
    };

    Mat x(T, std::vector<double>(C));
    for (int64_t t = 0; t < T; ++t)
        for (int64_t i = 0; i < C; ++i)
            x[t][i] = double(W("wte.weight")[tokens[t] * C + i]) + W("wpe.weight")[t * C + i];

    for (int64_t l = 0; l < d.L; ++l) {
        const std::string p = "h." + std::to_string(l) + ".";
        Mat qkv = linear(layernorm(x, p + "ln_1"), p + "attn.c_attn", C, 3 * C);
        Mat y(T, std::vector<double>(C, 0.0));
        for (int64_t h = 0; h < d.nh; ++h)
            for (int64_t t = 0; t < T; ++t) {
                std::vector<double> sc(T);
                for (int64_t s = 0; s < T; ++s) {
                    double dot = 0;
                    for (int64_t k = 0; k < hs; ++k) dot += qkv[t][h * hs + k] * qkv[s][C + h * hs + k];
                    sc[s] = s <= t ? dot / std::sqrt(double(hs))
                                   : -std::numeric_limits<double>::infinity();
                }
                const double m = *std::max_element(sc.begin(), sc.end());
                double z = 0;
                for (double& v : sc) z += (v = std::exp(v - m));
                for (int64_t s = 0; s < T; ++s)
                    for (int64_t k = 0; k < hs; ++k) y[t][h * hs + k] += sc[s] / z * qkv[s][2 * C + h * hs + k];
            }
        Mat a = linear(y, p + "attn.c_proj", C, C);
        for (int64_t t = 0; t < T; ++t)
            for (int64_t i = 0; i < C; ++i) x[t][i] += a[t][i];

        Mat hdn = linear(layernorm(x, p + "ln_2"), p + "mlp.c_fc", C, H);
        for (auto& row : hdn)
            for (double& v : row)
                v = 0.5 * v * (1 + std::tanh(std::sqrt(2 / std::numbers::pi) * (v + 0.044715 * v * v * v)));
        Mat m = linear(hdn, p + "mlp.c_proj", H, C);
        for (int64_t t = 0; t < T; ++t)
            for (int64_t i = 0; i < C; ++i) x[t][i] += m[t][i];
    }

    Mat xf = layernorm(x, "ln_f");
    std::vector<double> logits(T * d.V);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t v = 0; v < d.V; ++v) {
            double s = 0;
            for (int64_t i = 0; i < C; ++i) s += xf[t][i] * W(lm_head)[v * C + i];
            logits[t * d.V + v] = s;
        }
    return logits;
}

class TinyGpt2 : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = fs::temp_directory_path() /
               ("engine_tiny_gpt2_" +
                std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()));
        fs::remove_all(dir_);
        w_ = make_tiny_weights(d_, 42);
        write_tiny_model(dir_, d_, w_);
    }
    void TearDown() override { fs::remove_all(dir_); }

    std::vector<int32_t> tokens(int64_t T, uint32_t seed = 7) const {
        std::mt19937 rng(seed);
        std::vector<int32_t> t(static_cast<size_t>(T));
        for (auto& v : t) v = static_cast<int32_t>(rng() % d_.V);
        return t;
    }

    TinyDims d_;
    Weights w_;
    fs::path dir_;
};

void expect_logits_near(const std::vector<float>& ours, const std::vector<double>& ref,
                        double tol) {
    ASSERT_EQ(ours.size(), ref.size());
    double max_err = 0;
    for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(ours[i] - ref[i]));
    EXPECT_LT(max_err, tol);
}

}  // namespace

TEST_F(TinyGpt2, LoadsAndReportsConfig) {
    Gpt2 m(dir_.string());
    EXPECT_EQ(m.config().n_layers, 2);
    EXPECT_EQ(m.config().hidden_dim, 96);
    EXPECT_EQ(m.weight_prefix(), "");
}

TEST_F(TinyGpt2, AllPositionLogitsMatchDoubleReference) {
    Gpt2 m(dir_.string());
    for (int64_t T : {1, 2, 5, 16}) {  // 16 = the full context
        auto tok = tokens(T, static_cast<uint32_t>(T));
        RunState s = m.make_run_state();
        std::vector<float> logits(T * d_.V);
        m.forward(tok, s, logits);
        SCOPED_TRACE("T = " + std::to_string(T));
        expect_logits_near(logits, reference_forward(d_, w_, tok), 1e-4);
    }
}

TEST_F(TinyGpt2, LastPositionOnlyEqualsLastRowOfAllPositions) {
    Gpt2 m(dir_.string());
    auto tok = tokens(9);
    RunState s = m.make_run_state();
    std::vector<float> all(9 * d_.V), last(d_.V);
    m.forward(tok, s, all);
    m.forward(tok, s, last);
    for (int64_t v = 0; v < d_.V; ++v) EXPECT_EQ(last[v], all[8 * d_.V + v]) << v;  // bit-identical
}

TEST_F(TinyGpt2, ReusedStateGivesSameResultAsFreshState) {
    // Scratch buffers are reused between calls: a long call followed by a short one
    // must not leak stale numbers into the short one.
    Gpt2 m(dir_.string());
    RunState reused = m.make_run_state();
    std::vector<float> a(d_.V), b(d_.V);
    m.forward(tokens(16, 1), reused, a);
    m.forward(tokens(3, 2), reused, a);
    RunState fresh = m.make_run_state();
    m.forward(tokens(3, 2), fresh, b);
    EXPECT_EQ(a, b);
}

TEST_F(TinyGpt2, IsCausalAppendingTokensDoesNotChangeEarlierLogits) {
    Gpt2 m(dir_.string());
    auto tok = tokens(10);
    std::vector<int32_t> prefix(tok.begin(), tok.begin() + 6);
    RunState s = m.make_run_state();
    std::vector<float> full(10 * d_.V), part(6 * d_.V);
    m.forward(tok, s, full);
    m.forward(prefix, s, part);
    for (int64_t i = 0; i < 6 * d_.V; ++i) EXPECT_EQ(full[i], part[i]) << i;
}

TEST_F(TinyGpt2, PrefixedWeightNamesWork) {
    const fs::path dir2 = dir_.string() + "_prefixed";
    write_tiny_model(dir2, d_, w_, "transformer.");
    Gpt2 plain(dir_.string()), prefixed(dir2.string());
    EXPECT_EQ(prefixed.weight_prefix(), "transformer.");
    auto tok = tokens(5);
    RunState s1 = plain.make_run_state(), s2 = prefixed.make_run_state();
    std::vector<float> a(d_.V), b(d_.V);
    plain.forward(tok, s1, a);
    prefixed.forward(tok, s2, b);
    EXPECT_EQ(a, b);
    fs::remove_all(dir2);
}

TEST_F(TinyGpt2, UntiedEmbeddingsUseLmHead) {
    Weights w = w_;
    std::vector<float> head(d_.V * d_.C);
    for (size_t i = 0; i < head.size(); ++i) head[i] = std::sin(0.37f * float(i));
    w["lm_head.weight"] = {{d_.V, d_.C}, head};
    const fs::path dir2 = dir_.string() + "_untied";
    write_tiny_model(dir2, d_, w, "transformer.", {{"tie_word_embeddings", false}});
    Gpt2 m(dir2.string());
    auto tok = tokens(4);
    RunState s = m.make_run_state();
    std::vector<float> logits(4 * d_.V);
    m.forward(tok, s, logits);
    expect_logits_near(logits, reference_forward(d_, w, tok, "lm_head.weight"), 1e-4);
    fs::remove_all(dir2);
}

TEST_F(TinyGpt2, AfterLayerHookSeesEveryLayer) {
    Gpt2 m(dir_.string());
    RunState s = m.make_run_state(4);
    std::vector<int64_t> seen;
    s.after_layer = [&](int64_t layer, const float*, int64_t T) {
        seen.push_back(layer);
        EXPECT_EQ(T, 4);
    };
    std::vector<float> logits(d_.V);
    m.forward(tokens(4), s, logits);
    EXPECT_EQ(seen, (std::vector<int64_t>{0, 1}));
}

TEST_F(TinyGpt2, StillWorksAfterMove) {
    Gpt2 a(dir_.string());
    auto tok = tokens(5);
    RunState s = a.make_run_state();
    std::vector<float> before(d_.V), after(d_.V);
    a.forward(tok, s, before);
    Gpt2 b(std::move(a));  // weight pointers must stay valid
    b.forward(tok, s, after);
    EXPECT_EQ(before, after);
}

TEST_F(TinyGpt2, RejectsBadInput) {
    Gpt2 m(dir_.string());
    RunState s = m.make_run_state(8);
    std::vector<float> logits(d_.V);
    std::vector<int32_t> none, ok = {1, 2, 3}, bad_id = {1, 37}, negative = {-1};
    std::vector<int32_t> too_long(9, 1);  // state holds 8
    EXPECT_THROW(m.forward(none, s, logits), std::invalid_argument);
    EXPECT_THROW(m.forward(bad_id, s, logits), std::invalid_argument);
    EXPECT_THROW(m.forward(negative, s, logits), std::invalid_argument);
    EXPECT_THROW(m.forward(too_long, s, logits), std::invalid_argument);
    std::vector<float> wrong(d_.V + 1);
    EXPECT_THROW(m.forward(ok, s, wrong), std::invalid_argument);
    RunState other(8, d_.C * 2, d_.H());  // a state for a different model
    EXPECT_THROW(m.forward(ok, other, logits), std::invalid_argument);
    EXPECT_THROW(m.make_run_state(17), std::invalid_argument);  // > context of 16
    EXPECT_NO_THROW(m.forward(ok, s, logits));
}

// ---- Part 1c: the KV cache (Day 17) ---------------------------------------------------
// The cache must not change a single bit: feeding tokens one at a time (or in any chunks)
// at their positions must give exactly the logits of one forward over the whole sequence.

namespace {
// Logits for every position of tok, fed in chunks of the given sizes through one state.
std::vector<float> forward_in_chunks(const Gpt2& m, const std::vector<int32_t>& tok,
                                     const std::vector<int64_t>& chunks, int64_t V) {
    RunState s = m.make_run_state(static_cast<int64_t>(tok.size()));
    std::vector<float> all(tok.size() * static_cast<size_t>(V));
    int64_t pos = 0;
    for (int64_t n : chunks) {
        std::span<const int32_t> part(tok.data() + pos, static_cast<size_t>(n));
        m.forward(part, pos, s, std::span<float>(all.data() + pos * V, static_cast<size_t>(n * V)));
        pos += n;
        EXPECT_EQ(s.kv.length(), pos);
    }
    EXPECT_EQ(pos, static_cast<int64_t>(tok.size()));
    return all;
}
}  // namespace

TEST_F(TinyGpt2, KvCacheOneTokenAtATimeEqualsFullSequence) {
    Gpt2 m(dir_.string());
    const auto tok = tokens(16);  // the full context
    RunState s = m.make_run_state();
    std::vector<float> full(16 * d_.V);
    m.forward(tok, s, full);
    const auto stepwise = forward_in_chunks(m, tok, std::vector<int64_t>(16, 1), d_.V);
    EXPECT_EQ(stepwise, full);  // bit-identical, every position
    expect_logits_near(stepwise, reference_forward(d_, w_, tok), 1e-4);
}

TEST_F(TinyGpt2, KvCachePrefillThenDecodeAndAnyChunksEqualFullSequence) {
    Gpt2 m(dir_.string());
    const auto tok = tokens(16, 3);
    RunState s = m.make_run_state();
    std::vector<float> full(16 * d_.V);
    m.forward(tok, s, full);
    // Prefill 5, then 11 single tokens (what the generator does) ...
    std::vector<int64_t> gen = {5};
    gen.resize(12, 1);
    EXPECT_EQ(forward_in_chunks(m, tok, gen, d_.V), full);
    // ... and uneven chunks.
    EXPECT_EQ(forward_in_chunks(m, tok, {3, 4, 1, 8}, d_.V), full);
}

TEST_F(TinyGpt2, KvCacheLastPositionOnlyMatchesTooWhenDecoding) {
    // The generator asks for V logits (last position only) at every step.
    Gpt2 m(dir_.string());
    const auto tok = tokens(10, 5);
    std::vector<float> full(10 * d_.V);
    {
        RunState s = m.make_run_state();
        m.forward(tok, s, full);
    }
    RunState s = m.make_run_state(10);
    std::vector<float> last(d_.V);
    m.forward(std::span<const int32_t>(tok.data(), 4), 0, s, last);
    for (int64_t v = 0; v < d_.V; ++v) EXPECT_EQ(last[v], full[3 * d_.V + v]);
    for (int64_t t = 4; t < 10; ++t) {
        m.forward(std::span<const int32_t>(&tok[t], 1), t, s, last);
        for (int64_t v = 0; v < d_.V; ++v) ASSERT_EQ(last[v], full[t * d_.V + v]) << "t " << t;
    }
}

TEST_F(TinyGpt2, KvCacheStartingAgainAtZeroForgetsTheOldSequence) {
    // Reusing a state for a new sequence: start at position 0 and the old cache contents
    // (longer and different) must have no effect.
    Gpt2 m(dir_.string());
    const auto a = tokens(12, 11), b = tokens(6, 12);
    RunState used = m.make_run_state();
    std::vector<float> scratch(12 * d_.V);
    m.forward(a, used, scratch);
    EXPECT_EQ(used.kv.length(), 12);

    std::vector<float> x(d_.V), y(d_.V);
    m.forward(std::span<const int32_t>(b.data(), 3), 0, used, x);
    EXPECT_EQ(used.kv.length(), 3);  // positions 3.. of the old sequence are now stale
    for (int64_t t = 3; t < 6; ++t) m.forward(std::span<const int32_t>(&b[t], 1), t, used, x);

    RunState fresh = m.make_run_state();
    m.forward(b, fresh, y);
    EXPECT_EQ(x, y);
}

TEST_F(TinyGpt2, KvCacheRejectsBadPositions) {
    Gpt2 m(dir_.string());
    RunState s = m.make_run_state(8);
    std::vector<float> logits(d_.V);
    const std::vector<int32_t> one = {1}, three = {1, 2, 3};
    EXPECT_THROW(m.forward(one, 1, s, logits), std::invalid_argument);   // nothing cached yet
    EXPECT_THROW(m.forward(one, -1, s, logits), std::invalid_argument);  // negative
    m.forward(three, 0, s, logits);
    EXPECT_THROW(m.forward(one, 4, s, logits), std::invalid_argument);   // skips position 3
    EXPECT_NO_THROW(m.forward(one, 3, s, logits));                       // the next position
    EXPECT_NO_THROW(m.forward(one, 2, s, logits));                       // overwrite is fine
    m.forward(three, 0, s, logits);
    m.forward(three, 3, s, logits);                                      // positions 3..5
    EXPECT_THROW(m.forward(three, 6, s, logits), std::invalid_argument); // 6..8 > state's 8
    RunState no_cache(8, d_.C, d_.H());  // right sizes, but made without a KV cache
    EXPECT_THROW(m.forward(three, no_cache, logits), std::invalid_argument);
}

TEST_F(TinyGpt2, KvCacheSize) {
    Gpt2 m(dir_.string());
    RunState s = m.make_run_state(16);
    EXPECT_EQ(s.kv.n_layers(), d_.L);
    EXPECT_EQ(s.kv.max_tokens(), 16);
    EXPECT_EQ(s.kv.length(), 0);
    EXPECT_EQ(s.kv.bytes(), static_cast<size_t>(2 * d_.L * 16 * d_.C) * sizeof(float));
}

// ---- Part 1d: threads (Day 20) ------------------------------------------------------------
// Matmuls and attention heads split across a thread pool must give exactly the same
// logits as one thread, for prefill and for decoding through the KV cache.

TEST_F(TinyGpt2, ThreadsGiveBitIdenticalLogits) {
    Gpt2 m(dir_.string());
    const auto tok = tokens(16, 7);
    std::vector<float> ref(16 * d_.V);
    {
        RunState s = m.make_run_state();
        m.forward(tok, s, ref);
    }
    for (int threads : {2, 3, 4, 8}) {
        ThreadPool pool(threads);
        m.set_thread_pool(&pool);
        std::vector<int64_t> chunks = {5};  // prefill 5, then 11 single tokens
        chunks.resize(12, 1);
        EXPECT_EQ(forward_in_chunks(m, tok, chunks, d_.V), ref) << threads << " threads";
        m.set_thread_pool(nullptr);
    }
}

// ---- int8 weights (Day 27) ---------------------------------------------------------------

TEST_F(TinyGpt2, Int8StaysCloseToFloat) {
    Gpt2 f(dir_.string()), q(dir_.string());
    q.quantize_int8();
    EXPECT_FALSE(f.is_int8());
    EXPECT_TRUE(q.is_int8());
    const auto tok = tokens(16, 9);
    std::vector<float> lf(16 * d_.V), lq(16 * d_.V);
    RunState sf = f.make_run_state(), sq = q.make_run_state();
    f.forward(tok, sf, lf);
    q.forward(tok, sq, lq);
    EXPECT_NE(lq, lf) << "int8 must actually be used";
    double err = 0, size = 0;  // relative RMS difference of the logits
    for (size_t i = 0; i < lf.size(); ++i) {
        err += double(lq[i] - lf[i]) * (lq[i] - lf[i]);
        size += double(lf[i]) * lf[i];
    }
    EXPECT_LT(std::sqrt(err / size), 0.05);
}

TEST_F(TinyGpt2, Int8KvCacheAndThreadsGiveBitIdenticalLogits) {
    Gpt2 m(dir_.string());
    m.quantize_int8();
    const auto tok = tokens(16, 7);
    std::vector<float> ref(16 * d_.V);
    {
        RunState s = m.make_run_state();
        m.forward(tok, s, ref);
    }
    EXPECT_EQ(forward_in_chunks(m, tok, std::vector<int64_t>(16, 1), d_.V), ref) << "cache";
    for (int threads : {2, 3, 8}) {
        ThreadPool pool(threads);
        m.set_thread_pool(&pool);
        std::vector<int64_t> chunks = {5};
        chunks.resize(12, 1);
        EXPECT_EQ(forward_in_chunks(m, tok, chunks, d_.V), ref) << threads << " threads";
        m.set_thread_pool(nullptr);
    }
}

TEST_F(TinyGpt2, LoadErrorsNameTheProblem) {
    auto error_for = [&](Weights w, json cfg = json::object()) {
        const fs::path dir2 = dir_.string() + "_broken";
        fs::remove_all(dir2);
        write_tiny_model(dir2, d_, w, "", cfg);
        std::string msg = "(no error)";
        try {
            Gpt2 m(dir2.string());
        } catch (const std::exception& e) {
            msg = e.what();
        }
        fs::remove_all(dir2);
        return msg;
    };
    Weights missing = w_;
    missing.erase("h.1.mlp.c_fc.bias");
    EXPECT_NE(error_for(missing).find("missing weight 'h.1.mlp.c_fc.bias'"), std::string::npos);

    Weights transposed = w_;  // [3C, C] instead of [C, 3C]
    transposed["h.0.attn.c_attn.weight"].first = {3 * d_.C, d_.C};
    const std::string msg = error_for(transposed);
    EXPECT_NE(msg.find("'h.0.attn.c_attn.weight' is [72, 24] F32, expected [24, 72]"),
              std::string::npos) << msg;

    // config says 3 layers, file has 2
    EXPECT_NE(error_for(w_, {{"n_layer", 3}}).find("missing weight 'h.2."), std::string::npos);

    Weights not_gpt2;
    not_gpt2["model.embed_tokens.weight"] = {{4}, {0, 0, 0, 0}};
    EXPECT_NE(error_for(not_gpt2).find("is this a GPT-2"), std::string::npos);

    EXPECT_THROW(Gpt2((dir_ / "nope").string()), ConfigError);  // no config.json
}

// =====================================================================================
// Part 2: the real GPT-2 vs PyTorch (files from tools/dump_reference.py)
// =====================================================================================

namespace {

constexpr double kAtol = 1e-4, kRtol = 1e-4;  // the plan's 1e-4 checkpoint

struct Compare {
    double max_abs = 0;
    int64_t bad = 0, first_bad = -1;
};
Compare compare(const float* ours, std::span<const float> ref) {
    Compare c;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double err = std::fabs(double(ours[i]) - double(ref[i]));
        if (!(err <= kAtol + kRtol * std::fabs(double(ref[i]))) && c.bad++ == 0)
            c.first_bad = static_cast<int64_t>(i);
        if (!(err <= c.max_abs)) c.max_abs = err;
    }
    return c;
}

class Gpt2VsPyTorch : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        const char* env = std::getenv("ENGINE_GPT2_DIR");
        dir_ = env ? env : std::string(ENGINE_SOURCE_DIR) + "/models/gpt2";
        if (!fs::exists(dir_ + "/model.safetensors") || !fs::exists(dir_ + "/config.json") ||
            !fs::exists(dir_ + "/reference.safetensors"))
            return;
        model_ = std::make_unique<Gpt2>(dir_);
        ref_ = std::make_unique<SafeTensors>(dir_ + "/reference.safetensors");
    }
    static void TearDownTestSuite() {
        model_.reset();
        ref_.reset();
    }
    void SetUp() override {
        if (!model_)
            GTEST_SKIP() << "need config.json, model.safetensors and reference.safetensors in "
                         << dir_ << " (run: python tools/dump_reference.py)";
        if (!ref_->contains("h1.out"))
            GTEST_SKIP() << "reference.safetensors is from an older dump_reference.py: run it again";
    }

    static std::vector<int32_t> tokens() {
        std::vector<int32_t> t;
        for (float f : ref_->get("token_ids").span<float>()) t.push_back(static_cast<int32_t>(f));
        return t;
    }

    static std::string dir_;
    static std::unique_ptr<Gpt2> model_;
    static std::unique_ptr<SafeTensors> ref_;
};
std::string Gpt2VsPyTorch::dir_;
std::unique_ptr<Gpt2> Gpt2VsPyTorch::model_;
std::unique_ptr<SafeTensors> Gpt2VsPyTorch::ref_;

}  // namespace

TEST_F(Gpt2VsPyTorch, ConfigIsGpt2Small) {
    const ModelConfig& c = model_->config();
    EXPECT_EQ(c.n_layers, 12);
    EXPECT_EQ(c.dim, 768);
    EXPECT_EQ(c.n_heads, 12);
    EXPECT_EQ(c.vocab_size, 50257);
    std::cout << "  model: " << c.describe() << ", weight names prefix '"
              << model_->weight_prefix() << "'\n";
}

TEST_F(Gpt2VsPyTorch, EveryLayerMatches) {
    // Compares the residual stream after each block. If something is wrong this names
    // the FIRST layer that disagrees, which is where the bug shows up first.
    const auto tok = tokens();
    const int64_t C = model_->config().dim;
    RunState s = model_->make_run_state(static_cast<int64_t>(tok.size()));
    std::vector<Compare> per_layer;
    s.after_layer = [&](int64_t l, const float* x, int64_t T) {
        const Tensor& r = ref_->get("h" + std::to_string(l) + ".out");
        EXPECT_EQ(r.numel(), T * C);
        per_layer.push_back(compare(x, r.span<float>()));
    };
    std::vector<float> logits(model_->config().vocab_size);
    model_->forward(tok, s, logits);

    ASSERT_EQ(per_layer.size(), 12u);
    for (size_t l = 0; l < per_layer.size(); ++l) {
        std::cout << "  layer " << l << ": max abs error " << per_layer[l].max_abs << "\n";
        if (per_layer[l].bad) {
            ADD_FAILURE() << "first layer that disagrees with PyTorch: " << l << " ("
                          << per_layer[l].bad << " values off, max error " << per_layer[l].max_abs
                          << ")";
            break;
        }
    }
}

TEST_F(Gpt2VsPyTorch, LogitsAtEveryPositionMatch) {
    const auto tok = tokens();
    const int64_t T = static_cast<int64_t>(tok.size()), V = model_->config().vocab_size;
    RunState s = model_->make_run_state(T);
    std::vector<float> logits(T * V);
    model_->forward(tok, s, logits);

    // Final hidden state (input to ln_f) is still in s.x after the forward pass.
    Compare h = compare(s.x.data<float>(), ref_->get("ln_f.in").span<float>());
    EXPECT_EQ(h.bad, 0) << "hidden state before ln_f: max error " << h.max_abs;

    const Tensor& ref = ref_->get("logits");
    ASSERT_EQ(ref.numel(), T * V);
    Compare c = compare(logits.data(), ref.span<float>());
    EXPECT_EQ(c.bad, 0) << c.bad << " logits off; first at position " << c.first_bad / V
                        << ", token " << c.first_bad % V << "; max error " << c.max_abs;
    std::cout << "  logits [" << T << " x " << V << "]: max abs error " << c.max_abs << "\n";

    // What matters for generation: the same most likely next token at every position.
    for (int64_t t = 0; t < T; ++t) {
        const float* ours = logits.data() + t * V;
        const float* theirs = ref.data<float>() + t * V;
        EXPECT_EQ(std::max_element(ours, ours + V) - ours,
                  std::max_element(theirs, theirs + V) - theirs)
            << "position " << t;
    }
}

TEST_F(Gpt2VsPyTorch, KvCacheTokenByTokenMatchesPyTorch) {
    // Real GPT-2 through the KV cache: the first token alone, then every later token
    // alone at its position. Each step's logits must match PyTorch's full-sequence row.
    const auto tok = tokens();
    const int64_t T = static_cast<int64_t>(tok.size()), V = model_->config().vocab_size;
    RunState s = model_->make_run_state(T);
    std::vector<float> logits(V);
    const Tensor& ref = ref_->get("logits");
    double worst = 0;
    for (int64_t t = 0; t < T; ++t) {
        model_->forward(std::span<const int32_t>(&tok[t], 1), t, s, logits);
        Compare c = compare(logits.data(), ref.span<float>().subspan(t * V, V));
        EXPECT_EQ(c.bad, 0) << "position " << t << ": max error " << c.max_abs;
        worst = std::max(worst, c.max_abs);
    }
    std::cout << "  token by token through the KV cache: max abs error " << worst << "\n";
}

TEST_F(Gpt2VsPyTorch, LastPositionLogitsMatch) {
    // The mode generation uses: only the last row goes through ln_f and the output layer.
    const auto tok = tokens();
    const int64_t T = static_cast<int64_t>(tok.size()), V = model_->config().vocab_size;
    RunState s = model_->make_run_state(T);
    std::vector<float> logits(V);
    model_->forward(tok, s, logits);
    const Tensor& ref = ref_->get("logits");
    Compare c = compare(logits.data(), ref.span<float>().subspan((T - 1) * V, V));
    EXPECT_EQ(c.bad, 0) << "max error " << c.max_abs;
}

TEST_F(Gpt2VsPyTorch, Int8KeepsPyTorchsPrediction) {
    // int8 weights can't match PyTorch's fp32 logits to 1e-3, and tokens with nearly equal
    // probabilities (ranks 4-6, say) can swap places. What must hold: the same most likely
    // next token, and nearly the same probabilities. The KL divergence KL(p || q) measures
    // how far int8's probabilities q are from PyTorch's p (0 = identical).
    Gpt2 m(dir_);
    m.quantize_int8();
    const auto tok = tokens();
    const int64_t T = static_cast<int64_t>(tok.size()), V = m.config().vocab_size;
    RunState s = m.make_run_state(T);
    std::vector<float> logits(V);
    m.forward(tok, s, logits);
    const auto ref = ref_->get("logits").span<float>().subspan((T - 1) * V, V);

    auto softmax = [V](const auto& l) {
        double mx = l[0];
        for (int64_t i = 1; i < V; ++i) mx = std::max(mx, double(l[i]));
        std::vector<double> p(V);
        double sum = 0;
        for (int64_t i = 0; i < V; ++i) sum += p[i] = std::exp(double(l[i]) - mx);
        for (double& v : p) v /= sum;
        return p;
    };
    const std::vector<double> p = softmax(ref), q = softmax(logits);
    double kl = 0;
    for (int64_t i = 0; i < V; ++i)
        if (p[i] > 0) kl += p[i] * std::log(p[i] / q[i]);

    auto top5 = [V](const std::vector<double>& pr) {
        std::vector<int64_t> idx(V);
        for (int64_t i = 0; i < V; ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                          [&](int64_t a, int64_t b) { return pr[a] > pr[b]; });
        idx.resize(5);
        return idx;
    };
    const auto theirs = top5(p), ours = top5(q);
    std::printf("      KL(PyTorch fp32 || int8) = %.5f nats\n      top 5   PyTorch fp32         int8\n", kl);
    for (int k = 0; k < 5; ++k)
        std::printf("      %d     %6lld (%.3f)       %6lld (%.3f)\n", k + 1,
                    static_cast<long long>(theirs[k]), p[theirs[k]],
                    static_cast<long long>(ours[k]), q[ours[k]]);
    EXPECT_EQ(ours[0], theirs[0]);
    EXPECT_LT(kl, 0.05);
}
