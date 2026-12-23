"""BEAT (Apache-2.0) body: per file, from the BVH -> torso (Spine..Spine3 composed), head-on-chest (Neck, Neck1, Head), whole-body yaw (Hips), arms.
Metrics per file; per speaker emotion vs neutral (ratio for amounts/speeds, difference for mean posture), averaged over speakers. usage: python -I scripts/beat_emo_body.py"""
import glob, os, collections, pickle, numpy as np
from scipy.spatial.transform import Rotation as R
D = "data/dl_beat/beat_english_v0.2.1/beat_english_v0.2.1"; rng = np.random.default_rng(0)
def header(f):
    joints, cols, c, nl = [], {}, 0, 0
    with open(f) as fh:
        for nl, l in enumerate(fh):
            s = l.split()
            if not s: continue
            if s[0] in ("ROOT", "JOINT"): joints.append(s[1])
            if s[0] == "CHANNELS": n = int(s[1]); cols[joints[-1]] = (c + n - 3, c + n); c += n
            if s[0] == "Frame" and s[1] == "Time:": return cols, nl + 1, float(s[2])
def rot(A, j, cols): a, b = cols[j]; return R.from_euler("XYZ", A[:, a:b], degrees=True)
def metrics(f):
    cols, skip, dt = header(f); need = ["Hips", "Spine", "Spine1", "Spine2", "Spine3", "Neck", "Neck1", "Head", "RightArm", "RightForeArm", "LeftArm", "LeftForeArm"]
    use = sorted(set(i for j in need for i in range(*cols[j])))
    A0 = np.loadtxt(f, skiprows=skip, usecols=use, dtype=np.float64)
    A = np.zeros((len(A0), max(use) + 1)); A[:, use] = A0; st = max(1, int(round(1 / 30 / dt))); A = A[::st]; fps = 1 / (dt * st)
    torso = rot(A, "Spine", cols) * rot(A, "Spine1", cols) * rot(A, "Spine2", cols) * rot(A, "Spine3", cols)
    head = rot(A, "Neck", cols) * rot(A, "Neck1", cols) * rot(A, "Head", cols); hips = rot(A, "Hips", cols)
    def eul(Rr): e = Rr.as_euler("YXZ", degrees=True); return np.unwrap(np.radians(e), axis=0) * 180 / np.pi
    T, H, Hp = eul(torso), eul(head), eul(hips)
    ang_speed = lambda Rr: np.degrees((Rr[1:] * Rr[:-1].inv()).magnitude()).mean() * fps
    arms = np.mean([ang_speed(rot(A, j, cols)) for j in ("RightArm", "RightForeArm", "LeftArm", "LeftForeArm")])
    return dict(torso_mean=T.mean(0), torso_sd=T.std(0), head_sd=H.std(0), hips_yaw_sd=Hp[:, 0].std(), torso_speed=ang_speed(torso), head_speed=ang_speed(head), arm_speed=arms)
acc = collections.defaultdict(list); cnt = collections.Counter()
for c in sorted(glob.glob(D + "/*/*.csv")):
    rows = [l.strip().split(",") for l in open(c) if l.strip()]; emo = max(rows, key=lambda r: float(r[3]))[0]
    if "netural" in emo and rng.random() > 0.25: continue
    b = c[:-4] + ".bvh"
    if not os.path.exists(b): continue
    try: acc[(os.path.basename(c).split("_")[1], emo)].append(metrics(b)); cnt[emo] += 1
    except Exception as e: print("ERR", b, e, flush=True)
print(dict(cnt), flush=True)
emos = sorted(cnt); neu = [e for e in emos if "netural" in e or "neutral" in e][0]; sps = sorted(set(s for s, _ in acc)); res = {}
def avg(lst, k): return np.mean([np.atleast_1d(x[k]) for x in lst], 0)
keys = ["torso_sd", "head_sd", "hips_yaw_sd", "torso_speed", "head_speed", "arm_speed"]
print(f"{'emotion':13s} | ratio vs neutral (speaker-wise, mean):  torso sd yaw/pitch/roll | head sd yaw/pitch/roll | body turn | torso speed | head speed | arm speed | torso lean change deg (pitch fwd)")
for e in emos:
    if e == neu: continue
    r = {k: [] for k in keys}; lean = []
    for s in sps:
        if not acc.get((s, e)) or not acc.get((s, neu)): continue
        for k in keys: r[k].append(avg(acc[(s, e)], k) / (avg(acc[(s, neu)], k) + 1e-9))
        lean.append(avg(acc[(s, e)], "torso_mean") - avg(acc[(s, neu)], "torso_mean"))
    m = {k: np.mean(v, 0) for k, v in r.items()}; L = np.mean(lean, 0); res[e] = dict(ratio=m, lean=L, n=len(lean))
    f3 = lambda v: "/".join(f"{x:.2f}" for x in v)
    print(f"{e:13s} | {f3(m['torso_sd'])} | {f3(m['head_sd'])} | {m['hips_yaw_sd'][0]:.2f} | {m['torso_speed'][0]:.2f} | {m['head_speed'][0]:.2f} | {m['arm_speed'][0]:.2f} | {L[1]:+.1f} (n={len(lean)})")
pickle.dump(dict(res=res, acc=dict(acc)), open("data/beat_emotion_body.pkl", "wb"))
