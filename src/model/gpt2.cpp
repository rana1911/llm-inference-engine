#include "model/gpt2.h"

#include <algorithm>
#include <string>

#include "ops/activations.h"
#include "ops/attention.h"
#include "ops/matmul.h"
#include "ops/norm.h"

namespace engine {

namespace {

std::string shape_string(std::initializer_list<int64_t> shape) {
    std::string s = "[";
    bool first = true;
    for (int64_t d : shape) {
        if (!first) s += ", ";
        s += std::to_string(d);
        first = false;
    }
    return s + "]";
}

std::string join_path(const std::string& dir, const char* file) {
    if (dir.empty() || dir.back() == '/') return dir + file;
    return dir + "/" + file;
}

// Throws std::invalid_argument("Gpt2::forward: <message>") when ok is false.
// The message is built by a function that runs ONLY on failure: forward() runs once per
// generated token, and building std::strings for checks that pass would allocate heap
// memory every time (Day 18: zero allocations per token, tests/test_no_alloc.cpp).
template <class MakeMessage>
void require_input(bool ok, MakeMessage&& make_message) {
    if (!ok) [[unlikely]]
        throw std::invalid_argument("Gpt2::forward: " + std::string(make_message()));
}

}  // namespace

// ---- Loading -----------------------------------------------------------------------

Gpt2::Gpt2(const std::string& model_dir)
    : Gpt2(join_path(model_dir, "config.json"), join_path(model_dir, "model.safetensors")) {}

Gpt2::Gpt2(const std::string& config_path, const std::string& weights_path)
    : cfg_(load_config(config_path)), file_(weights_path) {
    load_weights();
}

const float* Gpt2::weight(const std::string& name, std::initializer_list<int64_t> shape,
                          bool use_prefix) {
    const std::string full = (use_prefix ? prefix_ : std::string()) + name;
    if (!file_.contains(full))
        throw ModelLoadError(file_.path() + ": missing weight '" + full + "' (needed by " +
                             cfg_.describe() + ")");
    const Tensor& t = file_.get(full);

    // The shape must match what config.json implies, dimension by dimension. A
    // mismatch means the weights and config belong to different models; catching it
    // here gives a clear message instead of garbage output or a crash in forward().
    bool ok = t.ndim() == shape.size();
    size_t i = 0;
    for (int64_t d : shape) ok = ok && t.size(i++) == d;
    if (!ok)
        throw ModelLoadError(file_.path() + ": weight '" + full + "' is " + t.describe() +
                             ", expected " + shape_string(shape) + " for " + cfg_.describe());

    switch (t.dtype()) {
        case DType::F32:
            return t.data<float>();
        case DType::F16:
        case DType::BF16:
            // Not needed for GPT-2 (stored as F32), but keeps half-precision files usable.
            converted_.push_back(to_f32(t));
            return converted_.back().data<float>();
        case DType::I8:
            break;
    }
    throw ModelLoadError(file_.path() + ": weight '" + full + "' has dtype " +
                         dtype_name(t.dtype()) + ", which can't be used as float weights");
}

void Gpt2::load_weights() {
    // Which naming style does this file use?
    if (file_.contains("wte.weight"))
        prefix_ = "";
    else if (file_.contains("transformer.wte.weight"))
        prefix_ = "transformer.";
    else
        throw ModelLoadError(file_.path() +
                             ": no 'wte.weight' or 'transformer.wte.weight': is this a GPT-2 "
                             "weights file?");

    const int64_t V = cfg_.vocab_size, P = cfg_.max_seq_len, C = cfg_.dim,
                  H = cfg_.hidden_dim;

    wte_ = weight("wte.weight", {V, C});
    wpe_ = weight("wpe.weight", {P, C});

    layers_.reserve(static_cast<size_t>(cfg_.n_layers));
    for (int64_t l = 0; l < cfg_.n_layers; ++l) {
        const std::string p = "h." + std::to_string(l) + ".";
        LayerWeights w{};
        w.ln_1_w = weight(p + "ln_1.weight", {C});
        w.ln_1_b = weight(p + "ln_1.bias", {C});
        w.c_attn_w = weight(p + "attn.c_attn.weight", {C, 3 * C});
        w.c_attn_b = weight(p + "attn.c_attn.bias", {3 * C});
        w.attn_proj_w = weight(p + "attn.c_proj.weight", {C, C});
        w.attn_proj_b = weight(p + "attn.c_proj.bias", {C});
        w.ln_2_w = weight(p + "ln_2.weight", {C});
        w.ln_2_b = weight(p + "ln_2.bias", {C});
        w.c_fc_w = weight(p + "mlp.c_fc.weight", {C, H});
        w.c_fc_b = weight(p + "mlp.c_fc.bias", {H});
        w.mlp_proj_w = weight(p + "mlp.c_proj.weight", {H, C});
        w.mlp_proj_b = weight(p + "mlp.c_proj.bias", {C});
        layers_.push_back(w);
    }

    ln_f_w_ = weight("ln_f.weight", {C});
    ln_f_b_ = weight("ln_f.bias", {C});

    // GPT-2 ties the output layer to the token embeddings: logits = x @ wte^T. A model
    // with untied embeddings stores a separate lm_head.weight (never under the prefix).
    lm_head_ = cfg_.tie_embeddings ? wte_ : weight("lm_head.weight", {V, C}, false);
}

void Gpt2::quantize_int8() {
    if (is_int8()) return;
    const int64_t V = cfg_.vocab_size, C = cfg_.dim, H = cfg_.hidden_dim;
    using quant::Axis;
    std::vector<LayerInt8> q;
    q.reserve(layers_.size());
    for (const LayerWeights& w : layers_)
        q.push_back({quant::quantize(w.c_attn_w, C, 3 * C, Axis::Columns),
                     quant::quantize(w.attn_proj_w, C, C, Axis::Columns),
                     quant::quantize(w.c_fc_w, C, H, Axis::Columns),
                     quant::quantize(w.mlp_proj_w, H, C, Axis::Columns)});
    // A scale per hidden dimension (column), not per vocabulary row: a few of GPT-2's 768
    // hidden dimensions are outliers in wte, and with one scale per row they made every
    // other weight of the row coarse (KL to fp32 0.21 on the test prompt; 0.002 this way).
    q_lm_head_ = quant::quantize(lm_head_, V, C, Axis::Columns);
    q_layers_ = std::move(q);  // last: is_int8() turns true only once everything is ready
}

RunState Gpt2::make_run_state(int64_t max_tokens) const {
    if (max_tokens == 0) max_tokens = cfg_.max_seq_len;
    if (max_tokens < 0 || max_tokens > cfg_.max_seq_len)
        throw std::invalid_argument("Gpt2::make_run_state: max_tokens must be 1.." +
                                    std::to_string(cfg_.max_seq_len) + ", got " +
                                    std::to_string(max_tokens));
    return RunState(max_tokens, cfg_.dim, cfg_.hidden_dim, cfg_.n_layers,  // + KV cache
                    cfg_.n_heads);  // + one attention scratch row per head
}

// ---- Forward pass ------------------------------------------------------------------------

void Gpt2::forward(std::span<const int32_t> tokens, int64_t pos, RunState& s,
                   std::span<float> logits) const {
    const int64_t T = static_cast<int64_t>(tokens.size());
    const int64_t V = cfg_.vocab_size, C = cfg_.dim, H = cfg_.hidden_dim;
    const int64_t end = pos + T;  // one past the last position this call fills

    // ---- Check the input once, up front (cheap compared to the forward pass) ----
    // (Each message is a lambda, so the string is only built if the check fails.)
    require_input(T > 0, [] { return "no tokens"; });
    require_input(pos >= 0, [&] { return "negative position " + std::to_string(pos); });
    require_input(end <= cfg_.max_seq_len, [&] {
        return "positions up to " + std::to_string(end) + ", but the model's context is " +
               std::to_string(cfg_.max_seq_len);
    });
    require_input(end <= s.max_tokens, [&] {
        return "positions up to " + std::to_string(end) +
               ", but the RunState was made for at most " + std::to_string(s.max_tokens);
    });
    require_input(s.x.size(1) == C && s.hidden.size(1) == H &&
                      s.kv.n_layers() == cfg_.n_layers && s.kv.dim() == C &&
                      s.att.size(0) == cfg_.n_heads,
                  [] { return "the RunState was made for a different model"; });
    require_input(pos <= s.kv.length(), [&] {
        return "position " + std::to_string(pos) + ", but the KV cache only holds " +
               std::to_string(s.kv.length()) +
               " positions (feed the earlier tokens first, or start at 0)";
    });
    const bool all_positions = static_cast<int64_t>(logits.size()) == T * V;
    require_input(static_cast<int64_t>(logits.size()) == V || all_positions, [&] {
        return "logits has " + std::to_string(logits.size()) + " floats, expected " +
               std::to_string(V) + " (last position) or " + std::to_string(T * V) +
               " (every position)";
    });
    for (int64_t t = 0; t < T; ++t)
        require_input(tokens[t] >= 0 && tokens[t] < V, [&] {
            return "token id " + std::to_string(tokens[t]) + " at position " +
                   std::to_string(t) + " is outside 0.." + std::to_string(V - 1);
        });

    float* x = s.x.data<float>();
    float* xn = s.xn.data<float>();
    float* qkv = s.qkv.data<float>();
    float* att = s.att.data<float>();
    float* y = s.y.data<float>();
    float* proj = s.proj.data<float>();
    float* hid = s.hidden.data<float>();
    const float eps = cfg_.norm_eps;

    // ---- 1. Embeddings: x[t] = wte[token t] + wpe[pos + t] ----
    for (int64_t t = 0; t < T; ++t) {
        const float* te = wte_ + static_cast<int64_t>(tokens[t]) * C;
        const float* pe = wpe_ + (pos + t) * C;  // the token's position in the sequence
        float* xt = x + t * C;
        for (int64_t i = 0; i < C; ++i) xt[i] = te[i] + pe[i];
    }

    // One matmul with float or, after quantize_int8(), int8 weights.
    auto linear = [&](float* out, const float* in, const float* wf, const quant::Int8Matrix* wq,
                      const float* bias, int64_t in_dim, int64_t out_dim) {
        if (wq)
            ops::matmul_int8(out, in, *wq, bias, T, pool_);
        else
            ops::matmul(out, in, wf, bias, T, in_dim, out_dim, pool_);
    };

    // ---- 2. Transformer blocks ----
    for (int64_t l = 0; l < cfg_.n_layers; ++l) {
        const LayerWeights& w = layers_[static_cast<size_t>(l)];
        const LayerInt8* q = is_int8() ? &q_layers_[static_cast<size_t>(l)] : nullptr;

        // Attention half: x = x + c_proj(attention(c_attn(ln_1(x))))
        ops::layernorm(xn, x, w.ln_1_w, w.ln_1_b, T, C, eps);
        linear(qkv, xn, w.c_attn_w, q ? &q->c_attn : nullptr, w.c_attn_b, C, 3 * C);
        // Save the new tokens' keys and values in the cache (rows pos .. pos+T-1), then
        // attend over every cached position. Earlier positions come from earlier calls.
        float* kc = s.kv.k(l);
        float* vc = s.kv.v(l);
        for (int64_t t = 0; t < T; ++t) {
            const float* row = qkv + t * 3 * C;  // [ q | k | v ]
            std::copy(row + C, row + 2 * C, kc + (pos + t) * C);
            std::copy(row + 2 * C, row + 3 * C, vc + (pos + t) * C);
        }
        ops::attention_with_cache(y, qkv, kc, vc, att, T, pos, C, cfg_.n_heads, pool_);
        linear(proj, y, w.attn_proj_w, q ? &q->attn_proj : nullptr, w.attn_proj_b, C, C);
        for (int64_t i = 0; i < T * C; ++i) x[i] += proj[i];

        // MLP half: x = x + mlp_proj(gelu(c_fc(ln_2(x))))
        ops::layernorm(xn, x, w.ln_2_w, w.ln_2_b, T, C, eps);
        linear(hid, xn, w.c_fc_w, q ? &q->c_fc : nullptr, w.c_fc_b, C, H);
        ops::gelu_tanh(hid, hid, T * H);
        linear(proj, hid, w.mlp_proj_w, q ? &q->mlp_proj : nullptr, w.mlp_proj_b, H, C);
        for (int64_t i = 0; i < T * C; ++i) x[i] += proj[i];

        if (s.after_layer) s.after_layer(l, x, T);
    }

    // ---- 3. Final LayerNorm + output layer ----
    // Generation only needs the scores after the LAST token, so by default only that
    // row goes through ln_f and the [V, C] output matmul (the most expensive single
    // matmul in GPT-2: 50257 x 768).
    const int64_t first = all_positions ? 0 : T - 1;
    const int64_t rows = T - first;
    ops::layernorm(xn + first * C, x + first * C, ln_f_w_, ln_f_b_, rows, C, eps);
    if (is_int8())
        ops::matmul_bt_int8(logits.data(), xn + first * C, q_lm_head_, nullptr, rows, pool_);
    else
        ops::matmul_bt(logits.data(), xn + first * C, lm_head_, nullptr, rows, C, V, pool_);

    // Positions 0 .. end-1 are now valid in the cache (anything after them is stale).
    s.kv.set_length(end);
}

}  // namespace engine