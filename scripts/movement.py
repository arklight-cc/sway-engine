"""Seamless Interaction movement features -> tracks at 30 fps (used by build_dataset.py, build_targets2.py, build_targets3.py).
  alignment_head_rotation [pitch, yaw, roll] (rad -> deg, median-centred, soft limit 30) -> yaw (+ = to the person's left), pitch_up (+ = up), roll (+ = tilted to the person's left)
  gaze_encodings [h, v] (median-centred, / p99, -1..1)   -> gaze_x (+ = to the person's left), gaze_y (+ = up)
  FAUValue[23] EyesClosed                                 -> eye_open (1 = open)
  FAUValue[0, 1] brow raisers, [2] brow lowerer           -> brow (-1..1)
Frames with is_valid = 0 are bridged by linear interpolation; gaps longer than 1 s are eased to neutral in the middle."""
import numpy as np
FPS = 30
TRACKS = ["yaw", "pitch_up", "roll", "gaze_x", "gaze_y", "eye_open", "brow"]
def fill(x, ok, neutral, max_gap=FPS):
    x = x.copy(); n = len(x); idx = np.arange(n)
    good = np.flatnonzero(ok)
    if len(good) == 0: return np.tile(neutral, (n, 1))
    out = np.stack([np.interp(idx, good, x[good, c]) for c in range(x.shape[1])], 1)
    # long gaps: ease towards neutral at gap middle
    inv = ~ok; ch = np.flatnonzero(np.diff(np.r_[0, inv.astype(int), 0]))
    for s, e in zip(ch[0::2], ch[1::2]):
        if e - s > max_gap:
            w = np.sin(np.linspace(0, np.pi, e - s))[:, None]  # 0 at edges, 1 at middle
            out[s:e] = out[s:e] * (1 - w) + neutral * w
    return out
def lp(x, a):  # EMA forward + backward (zero phase)
    y = x.copy()
    for i in range(1, len(y)): y[i] = a * y[i] + (1 - a) * y[i - 1]
    for i in range(len(y) - 2, -1, -1): y[i] = a * y[i] + (1 - a) * y[i + 1]
    return y
def convert(d):
    """recording folder -> float32 [T, 7] in the order of TRACKS"""
    m = lambda n: np.load(f"{d}/movement/{n}.npy").astype(np.float64)
    ok = m("is_valid")[:, 0] > 0.5
    # alignment_head_rotation = axis-angle-like (rad) [pitch, yaw, roll]; checked against MediaPipe face pose on video (corr 0.93 / 0.88 / 0.92)
    he, gz, fau = np.degrees(m("alignment_head_rotation")), m("gaze_encodings"), m("FAUValue")
    ctr = lambda a: a - np.median(a[ok], 0)
    head = lp(fill(ctr(he), ok, 0.0), 0.5)
    head = 30 * np.tanh(head / 30)
    gaze = ctr(gz); gaze = gaze / np.percentile(np.abs(gaze[ok]), 99, axis=0)
    gaze = np.clip(lp(fill(gaze, ok, 0.0), 0.6), -1, 1)
    f = fill(fau, ok, np.zeros(fau.shape[1]))
    eyes = 1 - np.clip(f[:, 23] / 1.2, 0, 1)
    brow = np.clip((0.6 * f[:, 0] + 0.4 * f[:, 1] - f[:, 2] + np.median(f[ok, 2]) ) / 1.0, -1, 1)
    brow = lp(brow[:, None], 0.5)[:, 0]
    # raw yaw + = turned to the person's left; raw pitch + = down; raw gaze h + = to the person's right
    return np.array([np.round(a, 3) for a in (head[:, 1], -head[:, 0], head[:, 2], -gaze[:, 0], gaze[:, 1], eyes, brow)], np.float32).T
