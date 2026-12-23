"""Brow channels: tgt2_<split> (11 ch) + 3 brow channels from Seamless FAUValue -> tgt3_<split> (14 ch).
 ch 11 = InnerBrowRaiser (FAU0), 12 = OuterBrowRaiser (FAU1), 13 = BrowLowerer (FAU2); each minus the recording's 10th percentile
 (person's resting level), zero-phase smoothed like the other channels. ch 0-10 unchanged (ch 6 = combined brow, used by the eyelid model).
usage: python -I scripts/build_targets3.py train train2 val"""
import sys, os, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from movement import fill, lp
dirs = {os.path.basename(d.rstrip("/\\")): d.rstrip("/\\") for d in glob.glob("data/raw*/*/")}
for split in sys.argv[1:]:
    out = f"data/tgt3_{split}"; os.makedirs(out, exist_ok=True); st = []
    for f in sorted(glob.glob(f"data/tgt2_{split}/*.npz")):
        z = dict(np.load(f)); m = len(z["A_vad"])
        for t in "AB":
            d = dirs[str(z[t + "_id"])]; ok = np.load(f"{d}/movement/is_valid.npy")[:, 0] > 0.5
            fau = np.load(f"{d}/movement/FAUValue.npy").astype(np.float64)[:, :3]; ff = fill(fau, ok, np.zeros(3))
            B = lp(ff - np.percentile(fau[ok], 10, axis=0)[None], 0.5); T = len(B)
            t30 = np.arange(T) / 30.0; tq = (np.arange(m)[:, None] + np.array([0, 1 / 3, 2 / 3])[None]) * 0.08
            sub = np.stack([np.interp(tq.ravel(), t30, B[:, c]) for c in range(3)], 1).reshape(m, 3, 3).astype(np.float32)
            z[t + "_sub"] = np.concatenate([z[t + "_sub"], sub], -1); st.append(sub.reshape(-1, 3)[np.repeat(z[t + "_ok"], 3)])
        z["params"] = np.array(list(z["params"]) + ["brow_inner_up", "brow_outer_up", "brow_down"]); np.savez(f"{out}/{os.path.basename(f)}", **z)
    S = np.concatenate(st); print(split, len(glob.glob(out + "/*.npz")), "files | inner/outer/down mean", S.mean(0).round(3), "sd", S.std(0).round(3), "p99", np.percentile(S, 99, 0).round(2), flush=True)
