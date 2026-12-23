"""Motion targets (11 ch) aligned to an existing dataset (same pair files / frame grid), written as small npz.
usage: python build_targets2.py <ds_dir> <raw_dir> <out_dir>
Channels: 0-6 = movement.TRACKS (yaw, pitch up, roll, gaze x, gaze y, eye open, brow), but eye open is normalised PER RECORDING
(open baseline = 10th percentile of FAU23 over tracked frames); 7-9 body yaw/pitch/roll deg (spine1*2*3 composed with global_orient dev.,
Euler YXZ: yaw, pitch(forward bend = +), roll; median-centred, soft limit 30); 10 smile (FAU8 lip-corner-puller,
corr 0.90 with MediaPipe mouthSmile; per-recording p10 baseline, /p99, 0..1).
Per speaker: s_sub [n,3,11], s_ok [n] bool (face tracking real), s_ok_b [n] bool (smplh real), s_vad, s_id."""
import sys, os, glob, numpy as np
from scipy.spatial.transform import Rotation as R
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from movement import convert, fill, lp, TRACKS
old, raw, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
NAMES = TRACKS + ["body_yaw", "body_pitch", "body_roll", "smile"]
def body(d, T):
    s = f"{d}/smplh/"; bp = np.load(s + "body_pose.npy")[:T].astype(np.float64); go = np.load(s + "global_orient.npy")[:T].astype(np.float64)
    okb = np.load(s + "is_valid.npy")[:T].astype(bool)
    Rsp = R.from_rotvec(bp[:, 2]) * R.from_rotvec(bp[:, 5]) * R.from_rotvec(bp[:, 8])
    Rg = R.from_rotvec(go); Rg0 = R.from_rotvec(np.median(go[okb], 0)) if okb.any() else R.identity()
    e = (Rg0.inv() * Rg * Rsp).as_euler("YXZ", degrees=True)          # [yaw, pitch, roll]
    e = (e + 180) % 360 - 180; e = e - np.median(e[okb], 0) if okb.any() else e
    e = 30 * np.tanh(e / 30); e = lp(fill(e, okb, 0.0), 0.5)
    return np.stack([e[:, 0], e[:, 1], e[:, 2]], 1), okb
for f in sorted(glob.glob(old + "/*.npz")):
    z = np.load(f); key = os.path.basename(f)[:-4]; o = {}
    m = len(z["A_vad"])
    for t in "AB":
        fid = str(z[t + "_id"]); d = f"{raw}/{fid}"
        P = convert(d)
        T = len(P); ok = np.load(f"{d}/movement/is_valid.npy")[:, 0] > 0.5
        fau = np.load(f"{d}/movement/FAUValue.npy").astype(np.float64); ff = fill(fau, ok, np.zeros(fau.shape[1]))
        b = np.percentile(fau[ok, 23], 10); b = min(b, 0.5)
        P[:, 5] = np.clip(1 - np.clip((ff[:, 23] - b) / (1.2 - b), 0, 1), 0, 1)
        sm = ff[:, 8] - np.percentile(fau[ok, 8], 10); sm = np.clip(sm / max(np.percentile(sm[ok], 99), 1e-3), 0, 1.5)
        sm = lp(sm[:, None], 0.5)[:, 0]
        B, okb = body(d, T)
        X = np.concatenate([P, B.astype(np.float32), sm[:, None].astype(np.float32)], 1)   # [T,11]
        t30 = np.arange(T) / 30.0; tq = (np.arange(m)[:, None] + np.array([0, 1 / 3, 2 / 3])[None]) * 0.08
        sub = np.stack([np.interp(tq.ravel(), t30, X[:, c]) for c in range(X.shape[1])], 1).reshape(m, 3, -1).astype(np.float32)
        idx0 = np.clip(np.floor(tq * 30).astype(int), 0, T - 2)
        o[f"{t}_sub"] = sub; o[f"{t}_ok"] = (ok[idx0] & ok[idx0 + 1]).all(1); o[f"{t}_ok_b"] = (okb[idx0] & okb[idx0 + 1]).all(1)
        o[f"{t}_vad"] = z[f"{t}_vad"]; o[f"{t}_id"] = np.array(fid)
        assert (o[f"{t}_ok"] == z[f"{t}_sub_valid"]).mean() > 0.99, key
    np.savez(f"{out}/{key}.npz", **o, params=np.array(NAMES)); print(key, m, {t: (round(float(o[t+"_ok"].mean()),2), round(float(o[t+"_ok_b"].mean()),2)) for t in "AB"}, flush=True)
