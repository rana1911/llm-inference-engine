#!/usr/bin/env python3
"""Save PyTorch GPT-2 activations so the C++ ops can be checked against them.

Runs GPT-2 on a short prompt and records the input and output of every layer
that the week-1 C++ ops implement:

    h0.ln_1.in / h0.ln_1.out          LayerNorm         (ops/norm.h)
    h0.attn.c_attn.out                matmul [768 -> 2304]  (ops/matmul.h)
    h0.attn.c_proj.out                attention (ops/attention.h) + matmul [768 -> 768]
    h0.ln_2.in / h0.ln_2.out          LayerNorm
    h0.mlp.c_fc.out                   matmul [768 -> 3072]
    h0.mlp.act.out                    GELU, tanh version (ops/activations.h)
    h0.mlp.c_proj.out                 matmul [3072 -> 768]
    h{i}.out  (i = 0 .. n_layer-1)    output of every transformer block (Day 9 tests
                                      use these to find the first layer that disagrees)
    ln_f.in / ln_f.out                final LayerNorm
    logits                            matmul_bt with wte [50257, 768]
    greedy_ids                        Hugging Face generate(): the next 20 tokens chosen
                                      greedily (Day 12 generation test)
    token_ids                         the prompt's token ids (stored as F32)

The batch dimension is dropped, so every activation is [T, features]. The file is
written in safetensors format (not a custom .bin) so the C++ tests can read it with
the loader from src/loader/safetensors.h.

Usage (from the repo root, inside your venv):

    # Real GPT-2: downloads it from Hugging Face the first time and saves
    # config.json, model.safetensors, vocab.json, merges.txt and
    # reference.safetensors in models/gpt2
    python tools/dump_reference.py

    # No internet / quick check: a randomly initialised GPT-2 of the same shape
    python tools/dump_reference.py --random-init --out-dir models/gpt2-random

Then run the C++ tests (they look in models/gpt2 by default):

    ENGINE_GPT2_DIR=models/gpt2 ./build/test_ops
"""

import argparse
import math
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import GPT2Config, GPT2LMHeadModel

DEFAULT_PROMPT = "Hello, my name is Rana and I am building an inference engine in C++"
# Used when no tokenizer is available (--random-init): any valid ids work.
FALLBACK_IDS = [15496, 11, 616, 1438, 318, 371, 2271, 290, 314, 716, 2615, 281]


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """The same formula as ops/activations.h, written out by hand."""
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))


def load_model(args):
    if args.random_init:
        torch.manual_seed(args.seed)
        model = GPT2LMHeadModel(GPT2Config())  # same shapes as GPT-2 small (124M)
        # Fresh LayerNorms have gamma = 1, beta = 0 and fresh linear layers have
        # zero bias, which would leave half of each op untested. Randomise them.
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "ln_" in name and name.endswith("weight"):
                    p.copy_(1.0 + 0.5 * torch.randn_like(p))
                elif name.endswith("bias"):
                    p.copy_(0.1 * torch.randn_like(p))
        return model, None

    model = GPT2LMHeadModel.from_pretrained(args.model)
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model)
    except Exception as e:  # tokenizer is optional for this script
        print(f"warning: no tokenizer ({e}); using fixed token ids")
        tokenizer = None
    return model, tokenizer


def copy_tokenizer_files(model, out_dir):
    """Put GPT-2's vocab.json and merges.txt next to the weights (for the C++ tokenizer)."""
    import shutil
    for name in ("vocab.json", "merges.txt"):
        if Path(model).is_dir():
            src = Path(model) / name
            if not src.exists():
                print(f"warning: {src} not found; the tokenizer tests will be skipped")
                continue
        else:
            from huggingface_hub import hf_hub_download
            src = Path(hf_hub_download(model, name))
        if src.resolve() != (out_dir / name).resolve():
            shutil.copy(src, out_dir / name)
        print(f"copied {name} -> {out_dir / name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="openai-community/gpt2",
                    help="Hugging Face model id or local directory")
    ap.add_argument("--out-dir", default="models/gpt2",
                    help="where to write model + reference files")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--random-init", action="store_true",
                    help="use a randomly initialised GPT-2 (no download)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model(args)
    model.eval()  # turns dropout off
    cfg = model.config
    assert cfg.activation_function == "gelu_new", (
        f"expected the tanh GELU ('gelu_new'), model uses {cfg.activation_function}")

    # Save the weights the C++ side will load (safetensors format, F32).
    model.save_pretrained(out_dir, safe_serialization=True)
    if not args.random_init:
        copy_tokenizer_files(args.model, out_dir)

    ids = tokenizer(args.prompt)["input_ids"] if tokenizer else FALLBACK_IDS
    if not ids:  # e.g. a tokenizer that loaded an empty vocabulary
        print("warning: the tokenizer returned no ids; using fixed token ids")
        ids = FALLBACK_IDS
    input_ids = torch.tensor([ids])

    # Forward hooks record what goes into / comes out of each module.
    captured = {}

    def record(name, want_input=False):
        def hook(_module, inputs, output):
            t = inputs[0] if want_input else output
            captured[name] = t[0].detach().float().contiguous().clone()  # drop batch dim
        return hook

    tf = model.transformer
    block = tf.h[0]
    hooks = [
        block.ln_1.register_forward_hook(record("h0.ln_1.in", want_input=True)),
        block.ln_1.register_forward_hook(record("h0.ln_1.out")),
        block.attn.c_attn.register_forward_hook(record("h0.attn.c_attn.out")),
        block.attn.c_proj.register_forward_hook(record("h0.attn.c_proj.out")),
        block.ln_2.register_forward_hook(record("h0.ln_2.in", want_input=True)),
        block.ln_2.register_forward_hook(record("h0.ln_2.out")),
        block.mlp.c_fc.register_forward_hook(record("h0.mlp.c_fc.out")),
        block.mlp.act.register_forward_hook(record("h0.mlp.act.out")),
        block.mlp.c_proj.register_forward_hook(record("h0.mlp.c_proj.out")),
        tf.ln_f.register_forward_hook(record("ln_f.in", want_input=True)),
        tf.ln_f.register_forward_hook(record("ln_f.out")),
    ]

    # Output of every block. A block returns a tensor or a tuple (tensor, ...)
    # depending on the transformers version; keep the hidden state either way.
    def record_block(i):
        def hook(_module, _inputs, output):
            out = output[0] if isinstance(output, tuple) else output
            captured[f"h{i}.out"] = out[0].detach().float().contiguous().clone()
        return hook
    hooks += [blk.register_forward_hook(record_block(i)) for i, blk in enumerate(tf.h)]
    with torch.no_grad():
        logits = model(input_ids).logits
    for h in hooks:
        h.remove()
    captured["logits"] = logits[0].float().contiguous()
    captured["token_ids"] = torch.tensor(ids, dtype=torch.float32)

    # Greedy generation with Hugging Face's own loop: always the likeliest next token.
    # (If the model chooses <|endoftext|>, generate() stops and includes it.)
    with torch.no_grad():
        out = model.generate(input_ids, attention_mask=torch.ones_like(input_ids),
                             max_new_tokens=20, do_sample=False, num_beams=1,
                             pad_token_id=50256)
    captured["greedy_ids"] = out[0, len(ids):].to(torch.float32).contiguous()

    # Sanity checks: the activation really is the tanh GELU the C++ code implements,
    # and ln_1's input is token embedding + position embedding.
    fc, act = captured["h0.mlp.c_fc.out"], captured["h0.mlp.act.out"]
    assert torch.allclose(gelu_tanh(fc), act, atol=1e-5), "GELU formula mismatch"
    emb = tf.wte.weight[input_ids[0]] + tf.wpe.weight[: len(ids)]
    assert torch.allclose(emb, captured["h0.ln_1.in"], atol=1e-6), "embedding mismatch"
    # A pre-norm block is: x + attn(ln_1(x)), then + mlp(ln_2(...)).
    assert torch.allclose(captured["h0.ln_1.in"] + captured["h0.attn.c_proj.out"],
                          captured["h0.ln_2.in"], atol=1e-5), "attention residual mismatch"
    assert torch.allclose(captured["h0.ln_2.in"] + captured["h0.mlp.c_proj.out"],
                          captured["h0.out"], atol=1e-5), "MLP residual mismatch"
    last = f"h{cfg.n_layer - 1}.out"
    assert torch.equal(captured[last], captured["ln_f.in"]), "last block output != ln_f input"

    T = len(ids)
    meta = {
        "model": "random-init" if args.random_init else args.model,
        "prompt": "" if args.random_init else args.prompt,
        "T": str(T),
        "torch": torch.__version__,
    }
    ref_path = out_dir / "reference.safetensors"
    save_file(captured, str(ref_path), metadata=meta)

    print(f"model:     {meta['model']}  ({cfg.n_layer} layers, d={cfg.n_embd})")
    print(f"tokens:    {T}  {ids}")
    for name, t in captured.items():
        print(f"  {name:22s} {list(t.shape)}")
    print(f"wrote {ref_path} and the model weights to {out_dir}/")
    print(f"next: ENGINE_GPT2_DIR={out_dir.resolve()} ./build/test_ops")


if __name__ == "__main__":
    main()