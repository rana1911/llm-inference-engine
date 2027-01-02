"""Which GPT-2 weights lose the most from int8, and do block scales fix it? (Day 27)

Rounds chosen weights the way the engine does (symmetric int8, scale = max|w| / 127,
round halves to even), runs the normal Hugging Face model on the test prompt and
compares the next-token probabilities with full fp32 by KL divergence. The engine's
int8 kernels give exactly the float result on the rounded weights, so this predicts
what the engine would do.

    source .venv/bin/activate
    python tools/int8_check.py            # uses models/gpt2
"""
import sys

import torch
from safetensors.torch import load_file
from transformers import GPT2LMHeadModel

d = sys.argv[1] if len(sys.argv) > 1 else "models/gpt2"
model = GPT2LMHeadModel.from_pretrained(d).eval()
ids = load_file(f"{d}/reference.safetensors")["token_ids"].long().unsqueeze(0)
orig = {n: p.detach().clone() for n, p in model.named_parameters()}
MATMULS = ["attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight"]


def round_int8(w, dim, block):
    """Round w to int8 with one scale per `block` values along `dim` (None: the whole dim)."""
    w = w.movedim(dim, -1)
    shape = w.shape
    if block:
        w = w.reshape(*shape[:-1], shape[-1] // block, block)
    s = w.abs().amax(-1, keepdim=True) / 127
    q = torch.where(s > 0, torch.round(w / s).clamp(-127, 127) * s, torch.zeros_like(w))
    return q.reshape(shape).movedim(-1, dim)


def logits_with(parts, block):
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in orig:  # lm_head.weight appears once untied below; it's set there
                p.copy_(orig[n])
        for n, p in model.named_parameters():
            if n in orig and any(n.endswith(m) and m in parts for m in MATMULS):
                # Conv1D weights are [in, out]: a scale per output column = along dim 0 (in).
                p.copy_(round_int8(orig[n], 0, block))
        wte = orig["transformer.wte.weight"]
        # The engine keeps fp32 wte for the embedding lookup and uses int8 only for the
        # logits, so the output layer gets its own (rounded) copy: a scale per vocab row.
        if "lm_head_cols" in parts:  # a scale per hidden dimension (column of wte)
            head = round_int8(wte, 0, None)
        elif "lm_head" in parts:
            head = round_int8(wte, 1, block)
        else:
            head = wte
        model.lm_head.weight = torch.nn.Parameter(head.clone())
        return model(ids).logits[0, -1].double()


ref = logits_with([], None)
p = torch.softmax(ref, -1)
top = int(p.argmax())
print(f"fp32: top token {top}, probability {p[top]:.3f}\n")
print(f"{'int8 on':34s} {'scales':14s} {'KL (nats)':>10s} {'top token (prob)':>18s}")
ALL = MATMULS + ["lm_head"]
cases = [("all (engine today)", ALL, None), ("output layer (wte) only", ["lm_head"], None),
         ("4 per-layer matmuls only", MATMULS, None)]
cases += [(f"{m} only", [m], None) for m in MATMULS]
cases += [("all", ALL, b) for b in (128, 64, 32)]
cases += [("output layer only", ["lm_head"], 32),
          ("output layer only, scale per column", ["lm_head_cols"], None),
          ("matmuls + output layer per column", MATMULS + ["lm_head_cols"], None)]
for name, parts, block in cases:
    q = torch.softmax(logits_with(parts, block), -1)
    kl = float((p * (p / q).log()).sum())
    t = int(q.argmax())
    scales = f"per {block} values" if block else "per channel"
    print(f"{name:34s} {scales:14s} {kl:10.4f} {t:>9d} ({q[t]:.3f})")
