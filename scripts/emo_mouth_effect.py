"""Emotion -> mouth-corner frown / pout as EFFECT SIZE (same method as emo_face_effect.py: per person (emotion - acted neutral) / person's
overall frame sd, median over persons, sign agreement >= 0.6 else 0).  CREMA-D (MediaPipe) + BEAT (ARKit).
ARKit mouthFrown ~ LipCornerDepressor (AU15), mouthShrugLower ~ ChinRaiser (AU17), mouthPucker ~ LipPuckerer (AU18), mouthPress ~ LipPressor (AU24).
Converted to Seamless units: x Seamless own-speech sd of the matching FAU (minus the person's p10), and expressed as a fraction of that FAU's p99
(p99 = mouthForm -1).  -> data/emo_mouth_effect.json   usage: python -I scripts/emo_mouth_effect.py"""
import glob, json, os, collections, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from emo_face_effect_lib import eff
K = {"frown": ["mouthFrownLeft", "mouthFrownRight"], "chin": ["mouthShrugLower"], "pucker": ["mouthPucker"], "press": ["mouthPressLeft", "mouthPressRight"]}
FAU = {"frown": 11, "chin": 13, "pucker": 14, "press": 18}
CM = {"ANG": "anger", "DIS": "disgust", "FEA": "fear", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}; pp = collections.defaultdict(lambda: collections.defaultdict(list))
for f in sorted(glob.glob("data/mp_blend_cremad/*.npz")):
    a, _, e, _ = os.path.basename(f)[:-4].split("_"); z = np.load(f); nm = [str(q) for q in z["names"]]; bs = z["bs"]
    if len(bs) < 10 or "mouthFrownLeft" not in nm: continue
    bs = bs[int(len(bs) * .2):int(len(bs) * .8)]; v = np.stack([bs[:, [nm.index(k) for k in ks]].mean(1) for ks in K.values()], 1)
    pp[a][CM[e]].append(v.mean(0)); pp[a]["nf"].append(v)
cr = eff(pp)
D = "data/dl_beat/beat_english_v0.2.1/beat_english_v0.2.1"; pb = collections.defaultdict(lambda: collections.defaultdict(list)); rng = np.random.default_rng(0)
for c in sorted(glob.glob(D + "/*/*.csv")):
    rows = [l.strip().split(",") for l in open(c) if l.strip()]; emo = max(rows, key=lambda r: float(r[3]))[0]
    e = "neutral" if "netural" in emo else {"happiness": "happy", "sadness": "sad"}.get(emo.split("_")[1], emo.split("_")[1])
    if e == "neutral" and rng.random() > 0.2: continue
    j = c[:-4] + ".json"
    if not os.path.exists(j): continue
    d = json.load(open(j)); nm = d["names"]; W = np.array([q["weights"] for q in d["frames"][::6]], np.float32)
    if len(W) < 20: continue
    W = W[int(len(W) * .2):int(len(W) * .8)]; v = np.stack([W[:, [nm.index(k) for k in ks]].mean(1) for ks in K.values()], 1); sp = os.path.basename(c).split("_")[1]
    pb[sp][e].append(v.mean(0)); pb[sp]["nf"].append(v)
be = eff(pb)
# Seamless: own-speech sd and p99 of each FAU minus the recording's p10
dirs = {os.path.basename(d.rstrip("/\\")): d.rstrip("/\\") for d in glob.glob("data/raw*/*/")}; sds, allv = [], []
for f in sorted(glob.glob("data/tgt3_train/*.npz"))[::4]:
    z = np.load(f)
    for t in "AB":
        d = dirs[str(z[t + "_id"])]; ok = np.load(f"{d}/movement/is_valid.npy")[:, 0] > 0.5; fau = np.load(f"{d}/movement/FAUValue.npy")[:, list(FAU.values())].astype(np.float64)
        x = fau[ok] - np.percentile(fau[ok], 10, 0)
        if len(x) > 600: sds.append(x.std(0)); allv.append(x[::10])
ssd = np.median(sds, 0); p99 = np.percentile(np.concatenate(allv), 99, 0); print("Seamless sd", dict(zip(K, ssd.round(3))), "p99", dict(zip(K, p99.round(3))))
out = {"_doc": __doc__, "seamless_sd": dict(zip(K, ssd.tolist())), "seamless_p99": dict(zip(K, p99.tolist())), "effect_size": {}, "agree": {}, "frac_of_p99": {}}
for e in ["anger", "disgust", "fear", "happy", "sad", "surprise", "contempt"]:
    srcs = [(n, r[e]) for n, r in (("cremad", cr), ("beat", be)) if e in r]
    for n, (m, pos, k) in srcs: print(f"{e:9s} {n:7s} n={k:3d} d: " + " ".join(f"{a} {b:+.2f}({p:.0%})" for a, b, p in zip(K, m, pos)))
    m = np.mean([r[0] for _, r in srcs], 0); cons = np.mean([np.where(r[0] > 0, r[1], 1 - r[1]) for _, r in srcs], 0); m = np.where(cons >= 0.6, m, 0.0)
    out["effect_size"][e] = dict(zip(K, m.tolist())); out["agree"][e] = dict(zip(K, cons.tolist())); out["frac_of_p99"][e] = dict(zip(K, (m * ssd / p99).tolist()))
json.dump(out, open("data/emo_mouth_effect.json", "w"), indent=1); print(json.dumps(out["frac_of_p99"], indent=0))
