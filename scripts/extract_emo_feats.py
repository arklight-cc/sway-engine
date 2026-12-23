"""Omnilingual L12 streaming features (same protocol as extract_omni_streams.py: 0.4 s blocks, 4 s left / 0.5 s right context, 80 ms grid)
for the emotional-speech corpora. One .npy [n,1024] fp16 per clip.
usage: python -I scripts/extract_emo_feats.py cremad|jvnv
  cremad: data/dl_cremad/repo/AudioWAV/*.wav  -> data/feats_emo/cremad/<name>.npy
  jvnv:   data/dl_jvnv/x/jvnv_v1/<spk>/<emo>/<sess>/*.wav -> data/feats_emo/jvnv/<name>.npy"""
import sys, os, glob, time, numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
from transformers import Wav2Vec2Model
FR, BLK, LC, RC, SR, LAYER, BATCH = 0.08, 0.4, 4.0, 0.5, 16000, 12, 24
dev = "cuda"; dt = torch.float16
M = Wav2Vec2Model.from_pretrained("data/models/omni_w2v_300m_hf")
M.encoder.layers = M.encoder.layers[:LAYER]; M.encoder.layer_norm = torch.nn.Identity(); M = M.to(dev, dt).eval()
def to_grid(t, Y, n):
    tk = FR * np.arange(n) + FR / 2; return np.stack([np.interp(tk, t, Y[:, d]) for d in range(Y.shape[1])], 1)
@torch.no_grad()
def feats(w, n):
    L = len(w) / SR; wins = []
    for b0 in np.arange(0, n * FR, BLK):
        s = max(0.0, b0 - LC); e = min(L, b0 + BLK + RC); wins.append((b0, int(s * SR), int(e * SR)))
    outs, ts = [], []
    for b0, a, b in wins:
        x = w[a:b]; x = (x - x.mean()) / (x.std() + 1e-7); Y = M(torch.from_numpy(x[None]).to(dev, dt)).last_hidden_state[0].float().cpu().numpy()
        t = a / SR + 0.02 * (np.arange(len(Y)) + 0.5); k = (t >= b0) & (t < b0 + BLK); outs.append(Y[k]); ts.append(t[k])
    return to_grid(np.concatenate(ts), np.concatenate(outs), n).astype(np.float16)
which = sys.argv[1]
fs = sorted(glob.glob("data/dl_cremad/repo/AudioWAV/*.wav")) if which == "cremad" else sorted(glob.glob("data/dl_jvnv/x/jvnv_v1/*/*/*/*.wav"))
out = f"data/feats_emo/{which}"; os.makedirs(out, exist_ok=True); t0 = time.time(); bad = 0
for i, f in enumerate(fs):
    o = f"{out}/{os.path.basename(f)[:-4]}.npy"
    if os.path.exists(o): continue
    try:
        a, sr = sf.read(f, dtype="float32"); a = a if a.ndim == 1 else a.mean(1); w = (resample_poly(a, SR, sr) if sr != SR else a).astype(np.float32)
        n = int(len(w) / SR / FR)
        if n < 3: bad += 1; continue
        np.save(o, feats(w, n))
    except Exception as e: bad += 1; print("ERR", f, e, flush=True)
    if i % 500 == 0: print(which, i, len(fs), f"{time.time() - t0:.0f}s", flush=True)
print("done", which, len(fs), "bad", bad, f"{time.time() - t0:.0f}s")
