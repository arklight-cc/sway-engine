"""Omni W2V 300M (first 12 layers) -> GGUF for the GGML version (ggml/omni_ggml.cpp).

  python -I scripts/omni_to_gguf.py <out.gguf> [f16|f32]
    f16 (default): matrices and conv kernels in f16, norms/biases/conv0 in f32 (~330 MB)
    f32: everything f32 (~660 MB), for exact checks

The weights are taken from the same model rt_core runs (omni_w2v.load_omni: layers[:12], final
layer_norm = Identity), so the weight-norm of the positional conv is already applied.
Tensor layouts (ggml ne order, i.e. torch shape reversed):
  fe.{i}.w   [K, IC, OC]   conv kernels   fe.{i}.b / fe.{i}.ln_w / fe.{i}.ln_b [OC]
  fp.ln_w/ln_b [512]  fp.w [512, 1024]  fp.b [1024]
  pos.w [128, 64, 1024] (groups of 64 output channels follow each other)  pos.b [1024]
  l{j}.{ln1_w,ln1_b,q_w,q_b,k_w,k_b,v_w,v_b,o_w,o_b,ln2_w,ln2_b,ff1_w,ff1_b,ff2_w,ff2_b}
"""
import os, struct, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omni_w2v import load_omni

out = sys.argv[1]; kind = sys.argv[2] if len(sys.argv) > 2 else "f16"
assert kind in ("f16", "f32")
m = load_omni("cpu").float().eval()
T = {}
def put(name, t, half):
    a = t.detach().float().numpy()
    T[name] = a.astype(np.float16 if (half and kind == "f16") else np.float32)

for i, L in enumerate(m.feature_extractor.conv_layers):
    put(f"fe.{i}.w", L.conv.weight, i > 0); put(f"fe.{i}.b", L.conv.bias, False)
    put(f"fe.{i}.ln_w", L.layer_norm.weight, False); put(f"fe.{i}.ln_b", L.layer_norm.bias, False)
fp = m.feature_projection
put("fp.ln_w", fp.layer_norm.weight, False); put("fp.ln_b", fp.layer_norm.bias, False)
put("fp.w", fp.projection.weight, True); put("fp.b", fp.projection.bias, False)
pc = m.encoder.pos_conv_embed.conv
put("pos.w", pc.weight, True); put("pos.b", pc.bias, False)   # .weight = weight-norm applied
assert len(m.encoder.layers) == 12 and isinstance(m.encoder.layer_norm, torch.nn.Identity)
for j, L in enumerate(m.encoder.layers):
    a = L.attention
    for n, mod in (("q", a.q_proj), ("k", a.k_proj), ("v", a.v_proj), ("o", a.out_proj),
                   ("ff1", L.feed_forward.intermediate_dense), ("ff2", L.feed_forward.output_dense)):
        put(f"l{j}.{n}_w", mod.weight, True); put(f"l{j}.{n}_b", mod.bias, False)
    put(f"l{j}.ln1_w", L.layer_norm.weight, False); put(f"l{j}.ln1_b", L.layer_norm.bias, False)
    put(f"l{j}.ln2_w", L.final_layer_norm.weight, False); put(f"l{j}.ln2_b", L.final_layer_norm.bias, False)

# --- minimal GGUF v3 writer ---
ALIGN = 32
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
kv = [("general.architecture", 8, s("omni-w2v")), ("general.alignment", 4, struct.pack("<I", ALIGN)),
      ("omni.n_layer", 4, struct.pack("<I", 12)), ("omni.n_head", 4, struct.pack("<I", 16)),
      ("omni.eps", 6, struct.pack("<f", 1e-5))]
hdr = b"GGUF" + struct.pack("<IQQ", 3, len(T), len(kv))
for k, ty, v in kv: hdr += s(k) + struct.pack("<I", ty) + v
off = 0; infos = b""; blobs = []
for name, a in T.items():
    ne = a.shape[::-1]
    infos += s(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", d) for d in ne)
    infos += struct.pack("<IQ", 1 if a.dtype == np.float16 else 0, off)
    raw = np.ascontiguousarray(a).tobytes(); pad = (-len(raw)) % ALIGN
    blobs.append(raw + b"\0" * pad); off += len(raw) + pad
head = hdr + infos; head += b"\0" * ((-len(head)) % ALIGN)
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
with open(out, "wb") as f:
    f.write(head)
    for b in blobs: f.write(b)
print(out, len(T), "tensors", round(os.path.getsize(out) / 2 ** 20, 1), "MB")
