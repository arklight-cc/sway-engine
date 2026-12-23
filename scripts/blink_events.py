"""Real blink shapes for the blink-shape generator (scripts/blink_gen.py). Seamless train + train2 (training) and val (held out, never trained on). No test split.
A blink = eyes9_lib.find_blinks (what the blink-time model was trained on), as the closed fraction r[t] = (baseline - openness) / baseline at 37.5 Hz,
from 2 samples before the onset; the end is followed until the eye is open again (r < 0.1), starts to close again, or 20 more samples, so slow reopening is kept. A blink that starts within DOUBLE (19 samples, 0.5 s) of the previous one's onset is part of the same event (double / triple blink):
the engine leaves at least 13 frames (1.04 s) between two blink onsets, so these could never come from the blink-time model.
usage: python -I scripts/blink_events.py -> data/blink_events.npz  (w [n,W] zero padded, len, split 0 train / 1 val, person index, onset sample, stream index)"""
import sys, os, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from eyes9_lib import find_blinks
W, DOUBLE = 64, 19; out = []; nstream = 0; mins = [0.0, 0.0]
for split, tag in (("train", 0), ("train2", 0), ("val", 1)):
    for f in sorted(glob.glob(f"data/tgt2_{split}/*.npz")):
        t = np.load(f); o = np.load(f"data/ds_{split}/{os.path.basename(f)}")
        for s in "AB":
            sub = t[f"{s}_sub"]; x = sub.reshape(-1, sub.shape[-1]); eye = x[:, 5].astype(np.float32); ok = np.repeat(t[f"{s}_ok"], 3)[:len(eye)].astype(bool); eye = eye[:len(ok)]
            if ok.mean() < 0.5: continue
            pid = str(o[s + "_id"]).split("_")[-1]; ev, b = find_blinks(eye, ok); r = (b - eye) / np.maximum(b, 0.3); d = b - eye; T = len(eye); mins[tag] += ok.sum() / 37.5 / 60
            runs = []
            for i, _, w0 in ev:
                j = max(i - 2, 0) + len(w0) - 2; e = j      # j: first sample back under 0.3
                while e < min(T, j + 20) and ok[e] and r[e] >= 0.1 and (e == j or r[e] <= r[j:e].min() + 0.08): e += 1
                if runs and i - runs[-1][2] <= DOUBLE and e + 1 - runs[-1][0] <= W and ok[runs[-1][0]:e].all(): runs[-1][1:] = [e + 1, i, runs[-1][3] + 1]
                else: runs.append([max(i - 2, 0), e + 1, i, 1])
            for a, e, i, m in runs:
                w = r[a:min(e, a + W)]
                if len(w) >= 5: out.append((np.pad(w, (0, W - len(w))), len(w), tag, pid, a + 2, nstream, m))
            nstream += 1
w = np.stack([o[0] for o in out]).astype(np.float32); pid = np.array([o[3] for o in out])
np.savez("data/blink_events.npz", w=w, len=np.array([o[1] for o in out]), split=np.array([o[2] for o in out]), pid=pid, onset=np.array([o[4] for o in out]), stream=np.array([o[5] for o in out]), minutes=np.array(mins), count=np.array([o[6] for o in out]))
sp = np.array([o[2] for o in out]); print("streams", nstream, "minutes", np.round(mins), "events train", (sp == 0).sum(), "val", (sp == 1).sum(), "| people train", len(set(pid[sp == 0])), "val", len(set(pid[sp == 1])), "multi share train %.3f val %.3f" % tuple((np.array([o[6] for o in out])[sp == k] > 1).mean() for k in (0, 1)), "in both", len(set(pid[sp == 0]) & set(pid[sp == 1])))
