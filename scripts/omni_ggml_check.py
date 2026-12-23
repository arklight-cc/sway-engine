"""Check ggml/omni_ggml.exe against torch (omni_w2v.load_omni) on the same windows.

  python -I scripts/omni_ggml_check.py <exe> <model.gguf> <device> [wav] [-b B]
    wav: a 16 kHz-resampled speech file (not from a test split); without it, normal noise.
    Windows of 4.9 s (as rt_core runs), each normalised (x-mean)/std.
Prints max/mean abs diff vs torch CPU fp32 and vs torch CUDA fp16 (what rt_core runs today).
"""
import os, subprocess, sys, tempfile, json
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omni_w2v import load_omni

a = sys.argv[1:]; B = 1
if "-b" in a: i = a.index("-b"); B = int(a[i + 1]); del a[i:i + 2]
exe, gguf, dev = a[:3]; wavp = a[3] if len(a) > 3 else None
N = int(4.9 * 16000)
if wavp:
    import soundfile as sf
    from scipy.signal import resample_poly
    w, sr = sf.read(wavp, dtype="float32"); w = w.mean(1) if w.ndim > 1 else w
    if sr != 16000: w = resample_poly(w, 16000, sr).astype(np.float32)
    X = np.stack([w[int(i * 2.0 * 16000):][:N] for i in range(B)])
    assert X.shape[1] == N, "file too short"
else:
    X = np.random.default_rng(0).standard_normal((B, N)).astype(np.float32)
X = ((X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)).astype(np.float32)

d = tempfile.mkdtemp(); fi = os.path.join(d, "in.f32"); fo = os.path.join(d, "out.f32")
X.tofile(fi)
r = subprocess.run([exe, gguf, dev, fi, fo, "-b", str(B)], capture_output=True, text=True)
print(r.stderr.strip().splitlines()[-1] if r.stderr else "", flush=True)
assert r.returncode == 0, r.stderr
G = np.fromfile(fo, dtype=np.float32).reshape(B, -1, 1024)
with torch.no_grad():
    ref = load_omni("cpu").float().eval()(torch.from_numpy(X)).last_hidden_state.numpy()
    h16 = load_omni("cuda")(torch.from_numpy(X).cuda().half()).last_hidden_state.float().cpu().numpy() if torch.cuda.is_available() else None
assert G.shape == ref.shape, (G.shape, ref.shape)
out = dict(device=dev, gguf=os.path.basename(gguf), B=B, frames=G.shape[1], feat_rms=float(np.sqrt((ref ** 2).mean())),
           vs_torch_fp32=dict(max=float(np.abs(G - ref).max()), mean=float(np.abs(G - ref).mean())))
if h16 is not None:
    out["torch_cuda_fp16_vs_fp32"] = dict(max=float(np.abs(h16 - ref).max()), mean=float(np.abs(h16 - ref).mean()))
print(json.dumps(out))
