#pragma once
// config.h — read a model's config.json (the model's "spec sheet").
//
// Every Hugging Face model directory has a config.json next to its weights, e.g.
// GPT-2 small:
//     { "model_type": "gpt2", "vocab_size": 50257, "n_positions": 1024,
//       "n_embd": 768, "n_layer": 12, "n_head": 12,
//       "layer_norm_epsilon": 1e-05, "activation_function": "gelu_new", ... }
//
// ModelConfig uses neutral names (dim, n_layers, ...) because different model families
// spell the same thing differently (GPT-2: "n_embd", Llama: "hidden_size"). Only GPT-2
// is parsed for now; Llama-style keys can be added later.
//
// Header-only: it is small and only runs once, when a model is loaded.

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

namespace engine {

class ConfigError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct ModelConfig {
    std::string model_type;      // "gpt2"
    int64_t vocab_size = 0;      // number of distinct tokens (50257)
    int64_t max_seq_len = 0;     // longest context the position table covers (1024)
    int64_t dim = 0;             // embedding size C (768)
    int64_t n_layers = 0;        // transformer blocks (12)
    int64_t n_heads = 0;         // attention heads (12)
    int64_t hidden_dim = 0;      // MLP inner size (3072 = 4 * dim)
    float norm_eps = 1e-5f;      // LayerNorm epsilon
    std::string activation;      // MLP activation ("gelu_new" = tanh GELU)
    bool tie_embeddings = true;  // output layer reuses the token-embedding table

    int64_t head_dim() const { return dim / n_heads; }  // 64

    // "gpt2: 12 layers, dim 768, 12 heads, vocab 50257, context 1024"
    std::string describe() const {
        return model_type + ": " + std::to_string(n_layers) + " layers, dim " +
               std::to_string(dim) + ", " + std::to_string(n_heads) + " heads, vocab " +
               std::to_string(vocab_size) + ", context " + std::to_string(max_seq_len);
    }
};

namespace detail {

// Read a required, positive integer field. `where` names the file in error messages.
inline int64_t config_int(const nlohmann::json& j, const char* key, const std::string& where) {
    if (!j.contains(key)) throw ConfigError(where + ": missing \"" + key + "\"");
    const auto& v = j.at(key);
    if (!v.is_number_integer())
        throw ConfigError(where + ": \"" + key + "\" must be an integer, got " + v.dump());
    const int64_t n = v.get<int64_t>();
    if (n <= 0) throw ConfigError(where + ": \"" + key + "\" must be positive, got " + v.dump());
    return n;
}

}  // namespace detail

// Build a ModelConfig from parsed config.json contents.
inline ModelConfig parse_config(const nlohmann::json& j, const std::string& where = "config") {
    if (!j.is_object()) throw ConfigError(where + ": expected a JSON object");

    ModelConfig c;
    // Some very old GPT-2 configs have no model_type; they do have "n_embd".
    c.model_type = j.value("model_type", j.contains("n_embd") ? "gpt2" : "");
    if (c.model_type != "gpt2")
        throw ConfigError(where + ": unsupported model_type \"" + c.model_type +
                          "\" (only \"gpt2\" is supported so far)");

    c.vocab_size = detail::config_int(j, "vocab_size", where);
    c.max_seq_len = detail::config_int(j, "n_positions", where);
    c.dim = detail::config_int(j, "n_embd", where);
    c.n_layers = detail::config_int(j, "n_layer", where);
    c.n_heads = detail::config_int(j, "n_head", where);

    // "n_inner": null (or absent) means the GPT-2 default of 4 * n_embd.
    if (j.contains("n_inner") && !j.at("n_inner").is_null())
        c.hidden_dim = detail::config_int(j, "n_inner", where);
    else
        c.hidden_dim = 4 * c.dim;

    if (j.contains("layer_norm_epsilon")) {
        const auto& e = j.at("layer_norm_epsilon");
        if (!e.is_number() || !(e.get<double>() > 0))
            throw ConfigError(where + ": \"layer_norm_epsilon\" must be a positive number");
        c.norm_eps = static_cast<float>(e.get<double>());
    }

    // The activation decides the math, so never guess: an unknown one is an error
    // rather than silently running the wrong function.
    c.activation = j.value("activation_function", std::string("gelu_new"));
    if (c.activation != "gelu_new")
        throw ConfigError(where + ": activation_function \"" + c.activation +
                          "\" is not supported (only \"gelu_new\", the tanh GELU)");

    c.tie_embeddings = j.value("tie_word_embeddings", true);

    if (c.dim % c.n_heads != 0)
        throw ConfigError(where + ": n_embd (" + std::to_string(c.dim) +
                          ") must be divisible by n_head (" + std::to_string(c.n_heads) + ")");
    return c;
}

// Read and parse a config.json file.
inline ModelConfig load_config(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw ConfigError("can't open " + path);
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(f);
    } catch (const nlohmann::json::parse_error& e) {
        throw ConfigError(path + ": invalid JSON: " + e.what());
    }
    return parse_config(j, path);
}

}  // namespace engine