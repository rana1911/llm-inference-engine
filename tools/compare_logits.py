#!/usr/bin/env python3
"""Compare our engine's logits with PyTorch's, by hand.

    python tools/compare_logits.py models/gpt2 /tmp/ours.bin 15496 11 616 1438 318

Runs the same token ids through Hugging Face GPT-2 (PyTorch), loads the logits that
tools/dump_logits wrote, and prints how far apart they are. Use the same model
directory for both, so both sides use the same weights.
"""

import sys

import numpy as np
import torch
from transformers import GPT2LMHeadModel

if len(sys.argv) < 4:
    sys.exit(__doc__)
model_dir, ours_path, ids = sys.argv[1], sys.argv[2], [int(t) for t in sys.argv[3:]]

model = GPT2LMHeadModel.from_pretrained(model_dir).eval()
with torch.no_grad():
    theirs = model(torch.tensor([ids])).logits[0].numpy()  # [T, V]

T, V = theirs.shape
ours = np.fromfile(ours_path, dtype=np.float32)
if ours.size != T * V:
    sys.exit(f"size mismatch: {ours_path} has {ours.size} floats, expected {T} x {V}")
ours = ours.reshape(T, V)

diff = np.abs(ours - theirs)
print(f"positions: {T}, vocab: {V}")
print(f"PyTorch logits range: {theirs.min():.3f} .. {theirs.max():.3f}")
print(f"max  |ours - pytorch|: {diff.max():.3e}   (at position {diff.max(axis=1).argmax()})")
print(f"mean |ours - pytorch|: {diff.mean():.3e}")
print(f"within 1e-4 abs + 1e-4 rel: {np.mean(diff <= 1e-4 + 1e-4 * np.abs(theirs)) * 100:.4f}% of values")

same = (ours.argmax(axis=1) == theirs.argmax(axis=1))
print(f"same most-likely next token: {same.sum()} / {T} positions")
print("top 5 after the last token:")
print("  ours:   ", [int(i) for i in np.argsort(-ours[-1])[:5]])
print("  pytorch:", [int(i) for i in np.argsort(-theirs[-1])[:5]])