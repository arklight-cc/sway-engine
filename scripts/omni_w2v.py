"""Omnilingual W2V 300M, layer 12, at its own 20 ms grid with the engine's streaming windows (0.4 s blocks, 4 s left / 0.5 s right context).
load_omni() -> model cut to 12 layers; omni_native(model, wav16k) -> float16 [n,1024], frame k = [0.02k, 0.02(k+1)) s"""
import numpy as np, torch
from transformers import Wav2Vec2Model

SR, BLK, LC, RC, BATCH = 16000, 0.4, 4.0, 0.5, 24


def omni_native(OM, w, dev="cuda", dt=torch.float16):
    L = len(w) / SR; n = int(L / 0.02); wins = []
    for b0 in np.arange(0, n * 0.02, BLK):
        s = max(0.0, b0 - LC); e = min(L, b0 + BLK + RC); wins.append((b0, int(round(s * SR)), int(round(e * SR))))
    groups = {}
    for i, (_, a, b) in enumerate(wins): groups.setdefault(b - a, []).append(i)
    res = [None] * len(wins)
    with torch.no_grad():
        for ln, idx in groups.items():
            for k in range(0, len(idx), BATCH):
                ii = idx[k:k + BATCH]; x = np.stack([w[wins[i][1]:wins[i][2]] for i in ii])
                x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-7)
                Y = OM(torch.from_numpy(x).to(dev, dt)).last_hidden_state.cpu().numpy()
                for j, i in enumerate(ii): res[i] = Y[j]
    out = np.zeros((n, 1024), np.float16)
    for (b0, a, _), Y in zip(wins, res):
        k0 = int(round(a / SR / 0.02)); t = a / SR + 0.02 * (np.arange(len(Y)) + 0.5); m = (t >= b0) & (t < b0 + BLK)
        kk = k0 + np.nonzero(m)[0]; ok = kk < n; out[kk[ok]] = Y[m][ok]
    return out


def load_omni(dev="cuda"):
    OM = Wav2Vec2Model.from_pretrained("data/models/omni_w2v_300m_hf")
    OM.encoder.layers = OM.encoder.layers[:12]; OM.encoder.layer_norm = torch.nn.Identity()
    return OM.to(dev, torch.float16).eval()
