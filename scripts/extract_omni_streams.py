"""Omnilingual W2V 300M layer-12 features for per-speaker audio streams, real-time-like protocol:
output blocks of 0.4 s, each computed from a window with 4 s left / 0.5 s right context,
per-window zero-mean/unit-variance input, model truncated to 12 layers (layer-12 output is unaffected by later layers).
Windows of equal length are batched on the GPU (identical maths, faster).
usage: python -I scripts/extract_omni_streams.py seamless <out_dir>          all data/raw*/<id>/<id>.wav (mono, one person each) -> <id>.npy
       python -I scripts/extract_omni_streams.py oto <oto_root> <out_dir>    <oto_root>/sess/<id>/<id>.flac (one voice per channel) -> oto_<id>.s1.npy, .s2.npy
out: <out_dir>/<stream>.npy float16 [n,1024], n = floor(dur/0.08), frame k = [0.08k, 0.08(k+1)) s"""
import sys, os, glob, time, numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
from transformers import Wav2Vec2Model
FR, BLK, LC, RC, SR, LAYER, BATCH = 0.08, 0.4, 4.0, 0.5, 16000, 12, 24
dev = "cuda" if torch.cuda.is_available() else "cpu"; dt = torch.float16 if dev == "cuda" else torch.float32
M = Wav2Vec2Model.from_pretrained("data/models/omni_w2v_300m_hf")
M.encoder.layers = M.encoder.layers[:LAYER]; M.encoder.layer_norm = torch.nn.Identity()  # raw output of layer 12 (= hidden_states[12] of the full model)
M = M.to(dev, dt).eval()


def to_grid(t, Y, n):
    tk = FR * np.arange(n) + FR / 2
    return np.stack([np.interp(tk, t, Y[:, d]) for d in range(Y.shape[1])], 1)


def feats(w, n):
    L = len(w) / SR; wins = []
    for b0 in np.arange(0, n * FR, BLK):
        s = max(0.0, b0 - LC); e = min(L, b0 + BLK + RC); wins.append((b0, int(s * SR), int(e * SR)))
    groups = {}
    for i, (_, a, b) in enumerate(wins): groups.setdefault(b - a, []).append(i)
    res = [None] * len(wins)
    with torch.no_grad():
        for ln, idx in groups.items():
            for k in range(0, len(idx), BATCH):
                ii = idx[k:k + BATCH]; x = np.stack([w[wins[i][1]:wins[i][2]] for i in ii])
                x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-7)
                Y = M(torch.from_numpy(x).to(dev, dt)).last_hidden_state.float().cpu().numpy()
                for j, i in enumerate(ii): res[i] = Y[j]
    outs, ts = [], []
    for (b0, a, _), Y in zip(wins, res):
        t = a / SR + 0.02 * (np.arange(len(Y)) + 0.5); k = (t >= b0) & (t < b0 + BLK); outs.append(Y[k]); ts.append(t[k])
    return to_grid(np.concatenate(ts), np.concatenate(outs), n).astype(np.float16)


def load(path, c=0):
    a, sr = sf.read(path, dtype="float32"); w = a[:, c] if a.ndim > 1 else a
    return (resample_poly(w, SR, sr) if sr != SR else w).astype(np.float32)


out = sys.argv[-1]; os.makedirs(out, exist_ok=True)
def jobs():
    oto = sys.argv[1] == "oto"
    for d in sorted(glob.glob(f"{sys.argv[2]}/sess/*/" if oto else "data/raw*/*/")):
        i = os.path.basename(d.rstrip("/\\"))
        if oto: yield f"{d}{i}.flac", [(0, f"oto_{i}.s1"), (1, f"oto_{i}.s2")]
        elif os.path.exists(f"{d}{i}.wav"): yield f"{d}{i}.wav", [(0, i)]


for path, chans in jobs():
    for c, name in chans:
        if os.path.exists(f"{out}/{name}.npy"): continue
        w = load(path, c); t = time.time(); F = feats(w, int(len(w) / SR / FR))
        np.save(f"{out}/{name}.tmp.npy", F); os.replace(f"{out}/{name}.tmp.npy", f"{out}/{name}.npy")
        print(name, F.shape, "%.1fs" % (time.time() - t), flush=True)
