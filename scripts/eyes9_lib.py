"""Eyes: (1) blink events extracted from tracked EyeOpen; (2) blink hazard model (audio/state/time-since-last -> P(blink onset in 80 ms frame));
(3) eyelid baseline (squint/wide) linear model from smile, gaze, head pitch, brow, state. The shape of each blink comes from blink_gen.py."""
import numpy as np, torch, torch.nn as nn
from scipy.ndimage import median_filter
FS = 37.5
def baseline_of(eye, k=75): return median_filter(eye, size=k, mode="nearest")
def find_blinks(eye, ok):
    """eye [T] at 37.5 Hz (EyeOpen, 1=open). returns list of (onset_idx, depth, waveform d[t]=baseline-eye over event with 2 samples margin)"""
    b = baseline_of(eye); d = b - eye; m = d > 0.3; ev = []; i = 0; T = len(eye)
    while i < T:
        if m[i]:
            j = i
            while j < T and m[j]: j += 1
            if 2 <= j - i <= 15 and ok[max(i - 3, 0):min(j + 3, T)].all() and d[i:j].max() > 0.5: ev.append((i, float(d[i:j].max()), d[max(i - 2, 0):min(j + 2, T)].astype(np.float32)))
            i = j
        else: i += 1
    return ev, b
def frame_feats(sm):
    """per-frame (80 ms) predictors of eyelid baseline from tracked channels: smile, gazeY, |gazeX|, head pitch, brow"""
    n = len(sm["okf"]); x = sm["x"][:n * 3].reshape(n, 3, -1).mean(1); return np.stack([x[:, 10], x[:, 4], np.abs(x[:, 3]), x[:, 1], x[:, 6]], 1)
class Hazard(nn.Module):
    def __init__(self, D=110, h=128):
        super().__init__(); self.inp = nn.Sequential(nn.Linear(4 * D + 2 + 2, h), nn.GELU(), nn.Dropout(0.2)); self.gru = nn.GRU(h, h, 1, batch_first=True); self.out = nn.Linear(h, 1)
    def forward(self, a_s, a_o, a_s2, a_o2, vad, since, h=None):    # a_* [B,T,D] (lag 0 and +3 frames); vad [B,T,2]; since [B,T,2] = (log1p(frames since last blink), 1)
        y, h = self.gru(self.inp(torch.cat([a_s, a_o, a_s2, a_o2, vad, since], -1)), h); return self.out(y)[..., 0], h
def since_feat(onsets, n):
    """log1p(frames since last blink onset) per frame, computed from a binary onset series (causal)"""
    s = np.zeros(n, np.float32); last = -50
    for k in range(n):
        s[k] = np.log1p(k - last); 
        if onsets[k]: last = k
    return s
