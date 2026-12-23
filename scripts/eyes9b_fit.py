"""quantile map for the eyelid baseline: latent (ridge + AR noise) -> real baseline marginal; style groups by per-recording mean openness. Run after eyes9_train.py.
usage: python -I scripts/eyes9b_fit.py -> data/eyes9b.pt"""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from vq8_lib import load_streams; from eyes9_lib import *
EY = torch.load("data/eyes9_omni16.pt", weights_only=False); tr = load_streams("train"); rng = np.random.default_rng(0)
F, Bs, M, Ss = [], [], [], []
for sm in tr:
    eye = sm["x"][:, 5]; ok = np.repeat(sm["okf"], 3)[:len(eye)]
    if ok.mean() < 0.6: continue
    n = len(sm["okf"]); b = baseline_of(eye)[::3][:n]; f = frame_feats(sm)[:n]; st = np.where(sm["vs"], 2, np.where(sm["vo"], 1, 0))[:n]; m = sm["okf"][:n]
    X = np.concatenate([f, np.eye(3)[st]], 1)[m]; p = EY["ridge_coef"] @ ((X - EY["mu"]) / EY["sd"]).T + EY["ridge_icpt"]; F.append(p); Bs.append(b[m]); M.append(b[m].mean()); Ss.append(st[m])
P = np.concatenate(F); lat = P + 0.7 * EY["res_std"] * rng.normal(0, 1, len(P)); q = np.linspace(0, 1, 1001); Lq = np.quantile(lat, q)
mt = np.quantile(M, [1 / 3, 2 / 3]); grp = np.digitize(M, mt); T = {"all": np.quantile(np.concatenate(Bs), q)}
for g, nm in enumerate(("low", "mid", "high")): T[nm] = np.quantile(np.concatenate([Bs[i] for i in range(len(Bs)) if grp[i] == g]), q)
print("style group edges (recording mean openness):", np.round(mt, 2), {k: "share>0.95 %.2f" % (v > .95).mean() for k, v in T.items()})
Sall = np.concatenate(Ss); Ball = np.concatenate(Bs); Lq3, T3 = {}, {}
for s_ in (0, 1, 2):      # per-state map: the global map amplified the (weak) state effect of the latent ~2x
    mm = Sall == s_; Lq3[s_] = np.quantile(lat[mm], q); T3[s_] = np.quantile(Ball[mm], q); print("state", s_, "n", mm.sum(), "real baseline mean %.2f share>0.95 %.2f" % (Ball[mm].mean(), (Ball[mm] > .95).mean()))
torch.save(dict(Lq=Lq, T=T, Lq3=Lq3, T3=T3), "data/eyes9b.pt")
