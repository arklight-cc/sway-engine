"""Aligned per-pair datasets on the 80 ms (12.5 Hz) grid.
usage: python build_dataset.py <raw_dir> <feat_dir> <out_dir>
Per interaction (two speakers A,B) writes <out>/<interaction>.npz with, for each speaker s in {A,B}:
  s_hand [n,46]  prosody features (extract_handcrafted.py), frame k = [0.08k, 0.08(k+1)) s
  s_vad  [n]  bool  speaking in frame (VAD overlap >= 50%)
  s_sub  [n,3,7] float32  movement tracks (movement.TRACKS) sampled at t = 0.08k + {0, 1/3, 2/3}*0.08 (37.5 Hz, linear interp of the 30 fps track)
  s_sub_valid [n] bool  all 3 sub-samples come from real (is_valid) tracking, not from filled gaps
  s_hold [n] bool  frame lies in a filled gap (<=1 s interpolated/eased) -> do not supervise
Conditioning state is derived at load time: 0 idle, 1 listening (only partner speaks), 2 speaking (self speaks)."""
import sys, os, glob, json, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from movement import convert, TRACKS
raw, feats, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
groups = collections.defaultdict(list)
for d in sorted(glob.glob(raw + "/*/")):
    fid = os.path.basename(d.rstrip("/\\")); groups[fid.rsplit("_P", 1)[0]].append((fid, d.rstrip("/\\")))
for key, members in groups.items():
    if len(members) != 2: print("skip", key); continue
    z = {}; bad = False
    for tag, (fid, d) in zip("AB", members):
        okf = np.load(f"{d}/movement/is_valid.npy")[:, 0] > 0.5
        if okf.mean() < 0.3: print("skip", key, fid, "tracking valid only %.2f" % okf.mean()); bad = True; break
        hand = np.load(f"{feats}/{fid}_hand.npy"); n = len(hand)
        P = convert(d)   # [T30,7]
        ok = np.load(f"{d}/movement/is_valid.npy")[:, 0] > 0.5; T = len(P)
        t30 = np.arange(T) / 30.0; tq = (np.arange(n)[:, None] + np.array([0, 1 / 3, 2 / 3])[None]) * 0.08   # [n,3]
        sub = np.stack([np.interp(tq.ravel(), t30, P[:, c]) for c in range(7)], 1).reshape(n, 3, 7).astype(np.float32)
        # a sub-sample is real only if the two neighbouring 30 fps frames are valid and part of a short gap-free stretch
        idx0 = np.clip(np.floor(tq * 30).astype(int), 0, T - 2); real = ok[idx0] & ok[idx0 + 1]
        # gaps (invalid runs) -> hold flag, regardless of length (filled/eased values are not ground truth)
        sub_valid = real.all(1)
        vad = np.zeros(n, bool); t0 = np.arange(n) * 0.08
        for s in map(json.loads, open(f"{d}/vad.jsonl")):
            ov = np.clip(np.minimum(t0 + 0.08, s["end"]) - np.maximum(t0, s["start"]), 0, None); vad |= ov >= 0.04
        z.update({f"{tag}_hand": hand, f"{tag}_vad": vad, f"{tag}_sub": sub, f"{tag}_sub_valid": sub_valid, f"{tag}_hold": ~sub_valid, f"{tag}_id": np.array(fid)})
    if bad: continue
    m = min(len(z["A_hand"]), len(z["B_hand"]))
    for k in list(z):
        if z[k].ndim and len(z[k]) > m and k[2:] != "id": z[k] = z[k][:m]
    np.savez(f"{out}/{key}.npz", **z, params=np.array(TRACKS)); print(key, "frames", m, {t: (round(float(z[t + "_sub_valid"].mean()), 2), round(float(z[t + "_vad"].mean()), 2)) for t in "AB"})
