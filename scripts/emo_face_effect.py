"""Emotion -> face shift as EFFECT SIZE (in units of the same person's neutral-speech spread), from acted corpora, then converted to
the units of the motion data with the Seamless spread of each channel (own speech, per stream).  CREMA-D (MediaPipe blendshapes, per actor) and BEAT
(ARKit json, per speaker, subset).  ARKit/MediaPipe browInnerUp ~ FAU InnerBrowRaiser, browOuterUp ~ OuterBrowRaiser, browDown ~ BrowLowerer,
mouthSmile ~ LipCornerPuller.  -> data/emo_face_effect.json   usage: python -I scripts/emo_face_effect.py"""
import glob, json, os, sys, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from emo_face_effect_lib import eff
K = {"brow_inner_up": ["browInnerUp"], "brow_outer_up": ["browOuterUpLeft", "browOuterUpRight"], "brow_down": ["browDownLeft", "browDownRight"], "smile": ["mouthSmileLeft", "mouthSmileRight"]}
# CREMA-D
CM = {"ANG": "anger", "DIS": "disgust", "FEA": "fear", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}; pp = collections.defaultdict(lambda: collections.defaultdict(list))
for f in sorted(glob.glob("data/mp_blend_cremad/*.npz")):
    a, _, e, _ = os.path.basename(f)[:-4].split("_"); z = np.load(f); nm = [str(q) for q in z["names"]]; bs = z["bs"]
    if len(bs) < 10 or "browInnerUp" not in nm: continue
    bs = bs[int(len(bs) * .2):int(len(bs) * .8)]; v = np.stack([bs[:, [nm.index(k) for k in ks]].mean(1) for ks in K.values()], 1)
    pp[a][CM[e]].append(v.mean(0))
    pp[a]["nf"].append(v)
cr = eff(pp)
# BEAT (all emotion files, 20% of neutral files; every 6th frame = 10 fps; middle 60%)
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
    pb[sp][e].append(v.mean(0))
    pb[sp]["nf"].append(v)
be = eff(pb)
# Seamless spread of each channel during own speech (per stream sd, median over streams)
ch = {"smile": 10, "brow_inner_up": 11, "brow_outer_up": 12, "brow_down": 13}; sds = []
for f in sorted(glob.glob("data/tgt3_train/*.npz")):
    z = np.load(f)
    for t in "AB":
        x = z[t + "_sub"].mean(1); m = z[t + "_ok"] & (z[t + "_vad"] > 0.5)
        if m.sum() > 200: sds.append(x[m][:, list(ch.values())].std(0))
ssd = np.median(sds, 0); print("Seamless own-speech sd", dict(zip(ch, ssd.round(3))))
out = {"_doc": __doc__, "seamless_sd": dict(zip(ch, ssd.tolist())), "effect_size": {}, "shift_v8_units": {}}
for e in ["anger", "disgust", "fear", "happy", "sad", "surprise", "contempt"]:
    srcs = [(n, r[e]) for n, r in (("cremad", cr), ("beat", be)) if e in r]
    for n, (m, pos, k) in srcs: print(f"{e:9s} {n:7s} n={k:3d} d: " + " ".join(f"{a} {b:+.2f}({p:.0%})" for a, b, p in zip(K, m, pos)))
    # smile: BEAT (ARKit depth capture) only -- MediaPipe on CREMA-D reads the stretched mouth of shouting as 'smile' (anger +0.45 d in 98% of actors)
    if "beat" in dict(srcs): srcs = [(n, (np.where(np.arange(4) == 3, dict(srcs)["beat"][0] if n == "cremad" else r[0], r[0]), np.where(np.arange(4) == 3, dict(srcs)["beat"][1] if n == "cremad" else r[1], r[1]), r[2])) for n, r in srcs]
    m = np.mean([r[0] for _, r in srcs], 0); cons = np.mean([np.where(r[0] > 0, r[1], 1 - r[1]) for _, r in srcs], 0)      # share of persons agreeing with the sign
    m = np.where(cons >= 0.6, m, 0.0); out.setdefault("agree", {})[e] = dict(zip(K, cons.tolist())); out["effect_size"][e] = dict(zip(K, m.tolist())); out["shift_v8_units"][e] = dict(zip(K, (m * ssd).tolist()))
json.dump(out, open("data/emo_face_effect.json", "w"), indent=1); print(json.dumps(out["shift_v8_units"], indent=0)[:900])
