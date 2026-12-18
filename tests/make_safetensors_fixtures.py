# Writes test .safetensors files into /tmp/st using the official library,
# plus hand-made BF16 and deliberately broken files.
import json, os, struct, numpy as np
from safetensors.numpy import save_file

out = "/tmp/st/"
os.makedirs(out, exist_ok=True)  # create the folder on first run
rng = np.random.default_rng(0)

# 1. GPT-2 small layout: exact Hugging Face names and shapes (F32, random values)
C, V, T, L = 768, 50257, 1024, 12
shapes = {"wte.weight": (V, C), "wpe.weight": (T, C)}
for i in range(L):
    p = f"h.{i}."
    shapes.update({
        p+"ln_1.weight": (C,), p+"ln_1.bias": (C,),
        p+"attn.c_attn.weight": (C, 3*C), p+"attn.c_attn.bias": (3*C,),
        p+"attn.c_proj.weight": (C, C), p+"attn.c_proj.bias": (C,),
        p+"ln_2.weight": (C,), p+"ln_2.bias": (C,),
        p+"mlp.c_fc.weight": (C, 4*C), p+"mlp.c_fc.bias": (4*C,),
        p+"mlp.c_proj.weight": (4*C, C), p+"mlp.c_proj.bias": (C,),
    })
shapes.update({"ln_f.weight": (C,), "ln_f.bias": (C,)})
tensors = {k: rng.standard_normal(s, dtype=np.float32) for k, s in shapes.items()}
save_file(tensors, out+"gpt2_like.safetensors", metadata={"format": "pt", "model": "gpt2-test"})
# Spot-check values for C++: first, last and one middle element (flat index) of each tensor
expect = {}
for k, a in tensors.items():
    f = a.reshape(-1); mid = f.size // 2
    expect[k] = {"shape": list(a.shape), "first": float(f[0]), "mid_index": mid, "mid": float(f[mid]), "last": float(f[-1])}
json.dump({"count": len(tensors), "params": int(sum(a.size for a in tensors.values())), "tensors": expect},
          open(out+"gpt2_like.expect.json", "w"))

# 2. Other dtypes via the library: F16, I8, a scalar
f16 = np.array([[0.0, -0.0, 1.0, -2.5], [65504.0, 6.1035e-05, 5.96e-08, np.inf]], dtype=np.float16)  # max, min normal, min subnormal, inf
i8 = np.array([-128, -1, 0, 1, 127], dtype=np.int8)
save_file({"half": f16, "q": i8, "scalar": np.array(3.5, dtype=np.float32)}, out+"dtypes.safetensors")
half_f32 = [None if np.isinf(v) else float(v) for v in f16.astype(np.float32).reshape(-1)]  # JSON has no Infinity: inf -> null
json.dump({"half_bits": f16.view(np.uint16).reshape(-1).tolist(), "half_f32": half_f32},
          open(out+"dtypes.expect.json", "w"))

# Hand-written file builder (for BF16 and broken files)
def write_raw(name, header_obj, data=b"", header_len_override=None, pad=True):
    h = json.dumps(header_obj, separators=(",", ":")).encode()
    if pad:
        h += b" " * ((8 - len(h) % 8) % 8)
    n = len(h) if header_len_override is None else header_len_override
    with open(out+name, "wb") as fh:
        fh.write(struct.pack("<Q", n)); fh.write(h); fh.write(data)

# 3. BF16 (numpy has no bfloat16): take the top 16 bits of float32 values
vals = np.array([1.0, -2.0, 3.140625, 0.0, 1e-3, -65536.0], dtype=np.float32)
bf16 = (vals.view(np.uint32) >> 16).astype(np.uint16)
write_raw("bf16.safetensors", {"w": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]}}, bf16.tobytes())
json.dump({"bf16_f32": (bf16.astype(np.uint32) << 16).view(np.float32).tolist()}, open(out+"bf16.expect.json", "w"))

# 4. Broken files
four = np.arange(4, dtype=np.float32).tobytes()
open(out+"bad_tiny.safetensors", "wb").write(b"\x01\x02\x03")
write_raw("bad_hdr_too_big.safetensors", {"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}, four, header_len_override=10**6)
write_raw("bad_json.safetensors", {"w": 1}, four); raw = open(out+"bad_json.safetensors","rb").read()
open(out+"bad_json.safetensors","wb").write(raw[:8] + b"{not json" + raw[17:])
write_raw("bad_range.safetensors", {"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 32]}}, four)
write_raw("bad_size.safetensors", {"w": {"dtype": "F32", "shape": [3], "data_offsets": [0, 16]}}, four)
write_raw("bad_dtype.safetensors", {"w": {"dtype": "F64", "shape": [2], "data_offsets": [0, 16]}}, four)
write_raw("bad_5d.safetensors", {"w": {"dtype": "F32", "shape": [1,1,1,1,4], "data_offsets": [0, 16]}}, four)
write_raw("bad_missing.safetensors", {"w": {"dtype": "F32", "shape": [4]}}, four)
write_raw("bad_negative.safetensors", {"w": {"dtype": "F32", "shape": [-4], "data_offsets": [0, 16]}}, four)
# truncated download: valid header, data cut short
src = open(out+"dtypes.safetensors","rb").read(); open(out+"bad_truncated.safetensors","wb").write(src[:-5])

# 5. Unaligned files: these must LOAD (the loader copies such tensors into aligned memory).
# (a) Like the original GPT-2 file: the header length isn't padded, so the whole data
#     section, and therefore every tensor, starts at an address that isn't a multiple of 4.
f32 = np.array([1.5, -2.25, 3.0, 4.75, 1e-8, -7.0], dtype=np.float32)
f16 = np.array([0.5, -1.0, 2.0, 65504.0], dtype=np.float16)
hdr = {"a": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
       "b": {"dtype": "F16", "shape": [4], "data_offsets": [24, 32]},
       "__metadata__": {"pad": ""}}
while (8 + len(json.dumps(hdr, separators=(",", ":")))) % 4 != 1:  # force an odd data start
    hdr["__metadata__"]["pad"] += "x"
write_raw("unaligned_header.safetensors", hdr, f32.tobytes() + f16.tobytes(), pad=False)
# (b) Aligned header, but one tensor placed at an odd offset (and one aligned tensor).
write_raw("unaligned_tensor.safetensors",
          {"ok": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
           "odd": {"dtype": "F32", "shape": [3], "data_offsets": [9, 21]}},
          f32[:2].tobytes() + b"\0" + f32[2:5].tobytes() + b"\0\0\0")
json.dump({"a": f32.tolist(), "b": f16.astype(np.float32).tolist(),
           "ok": f32[:2].tolist(), "odd": f32[2:5].tolist()},
          open(out+"unaligned.expect.json", "w"))

print("fixtures written")