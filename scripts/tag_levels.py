"""Data for the tag feature (all in the units of the motion data, Seamless train+train2; val for checking; test untouched).
(A) emotion -> face level: per stream, own-voice emotion probabilities (emo_track on Omni streaming features) and chunk means (0.96 s, own speech,
    tracked) of head/gaze/smile/brow; stream-centred; least squares y ~ P[non-neutral] -> per-emotion shift for 'fully that emotion' vs neutral.
(B) thinking: silent gaps (own and partner silent, 0.6-3 s) bounded by the person's own speech (mid-turn pause) or between partner speech and own
    reply (answer latency), vs. the same person's own speech: mean shift of each channel, |gaze x| shift, head speed ratio.
-> data/tag_levels.json   usage: python -I scripts/tag_levels.py"""
import glob, json, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from emo_track import emo_track
OM = "data/feats_new/omni12_seamless"; CH = {0: "yaw", 1: "pitch", 2: "roll", 3: "gazeX", 4: "gazeY", 10: "smile", 11: "brow_inner_up", 12: "brow_outer_up", 13: "brow_down"}; C = list(CH)
EM = ["neutral", "anger", "disgust", "fear", "happy", "sad", "surprise"]
def streams(splits):
    for sp in splits:
        for f in sorted(glob.glob(f"data/tgt3_{sp}/*.npz")):
            z = np.load(f)
            for t, o in (("A", "B"), ("B", "A")):
                fid = str(z[t + "_id"]); x = z[t + "_sub"]; n = len(x)
                yield fid, x.mean(1), x, z[t + "_ok"][:n], z[t + "_vad"][:n] > 0.5, z[o + "_vad"][:n] > 0.5
def emo_rows(splits):
    Y, P, G = [], [], []
    for gi, (fid, xm, x, ok, vs, vo) in enumerate(streams(splits)):
        F = np.load(f"{OM}/{fid}.npy"); n = min(len(F), len(xm)); Pe = emo_track(F[:n]); y, p = [], []
        for f0 in range(0, n - 12, 12):
            s = slice(f0, f0 + 12)
            if ok[s].all() and vs[s].mean() > 0.5: y.append(xm[s][:, C].mean(0)); p.append(Pe[s].mean(0))
        if len(y) < 10: continue
        y = np.array(y); Y.append(y - y.mean(0)); P.append(np.array(p)); G += [gi] * len(y)
    return np.concatenate(Y), np.concatenate(P), np.array(G)
Yt, Pt, _ = emo_rows(["train", "train2"]); Yv, Pv, _ = emo_rows(["val"])
Xd = lambda P: np.concatenate([P[:, 1:] - P[:, 1:].mean(0), np.ones((len(P), 1))], 1)
B = np.linalg.solve(Xd(Pt).T @ Xd(Pt) + 1.0 * np.eye(7), Xd(Pt).T @ Yt)
pred = Xd(Pv) @ B; cv = [np.corrcoef(pred[:, j], Yv[:, j])[0, 1] for j in range(len(C))]
print("chunks train", len(Yt), "val", len(Yv), "| mean P", dict(zip(EM, Pt.mean(0).round(3))))
print("val corr (emotion probs -> level):", {CH[c]: round(float(r), 3) for c, r in zip(C, cv)})
emo = {e: {CH[c]: float(B[i, j]) for j, c in enumerate(C)} for i, e in enumerate(EM[1:])}
for e in emo: print(f"{e:9s}", " ".join(f"{k} {v:+.3f}" for k, v in emo[e].items()))
# (B) thinking
D = {"mid_turn_pause": [], "answer_latency": []}; SP = {"mid_turn_pause": [], "answer_latency": []}
for fid, xm, x, ok, vs, vo in streams(["train", "train2"]):
    n = len(xm); sil = ~vs & ~vo; spk = ok & vs; base = xm[spk][:, C]
    if spk.sum() < 100: continue
    mu = base.mean(0); gx0 = np.median(xm[ok, 3]); agx = np.abs(xm[spk, 3] - gx0).mean()
    hs = lambda m: np.abs(np.diff(x[:, :, :3].reshape(-1, 3), axis=0))[np.repeat(m, 3)[:-1]].mean() if m.sum() > 3 else np.nan
    hsb = hs(spk); i = 0
    while i < n:
        if not sil[i]: i += 1; continue
        j = i
        while j < n and sil[j]: j += 1
        L = (j - i) * 0.08
        if 0.6 <= L <= 3 and i >= 3 and j + 3 <= n and vs[j:j + 3].any():
            kind = "mid_turn_pause" if vs[i - 3:i].any() else ("answer_latency" if vo[i - 3:i].any() else None)
            m = np.zeros(n, bool); m[i + 2:j - 1] = True; m &= ok
            if kind and m.sum() >= 3:
                d = xm[m][:, C].mean(0) - mu; D[kind].append(np.concatenate([d, [np.abs(xm[m, 3] - gx0).mean() - agx]])); SP[kind].append(hs(m) / hsb)
        i = j
think = {}
for k, v in D.items():
    v = np.array(v); s = np.array(SP[k]); s = s[np.isfinite(s)]
    think[k] = {**{CH[c]: float(np.mean(v[:, j])) for j, c in enumerate(C)}, "abs_gazeX": float(v[:, -1].mean()), "head_speed_ratio": float(np.median(s)), "n": len(v)}
    print(k, "n", len(v), " ".join(f"{a} {b:+.3f}" for a, b in think[k].items() if a != "n"), "| share of events with gazeY up", round(float((v[:, 4] > 0).mean()), 2), "abs gazeX up", round(float((v[:, -1] > 0).mean()), 2))
json.dump({"_doc": __doc__, "channels": {CH[c]: c for c in C}, "emotion": emo, "emotion_val_corr": {CH[c]: float(r) for c, r in zip(C, cv)}, "thinking": think}, open("data/tag_levels.json", "w"), indent=1)
