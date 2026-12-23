"""Smile-level head: ridge from audio windows (own+partner layout of the prior input is NOT used; own stream a[,558] + own VAD) to the chunk-mean smile level.
trained on train+train2 only -> data/smile_level_ridge_omni.pkl ; reports val per-stream corr."""
import os, sys, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from vq8_lib import *
from sklearn.linear_model import Ridge
def smile_feats(a, vs, f0):
    a = a.astype(np.float32); n = len(a); cs = np.concatenate([np.zeros((1, a.shape[1]), np.float32), np.cumsum(a, 0)]); cv = np.concatenate([[0], np.cumsum(vs.astype(np.float32))])
    def m(lo, hi, c=cs):
        i0, i1 = np.clip(f0 + lo, 0, n), np.clip(f0 + hi, 0, n); d = np.maximum(1, i1 - i0); return (c[i1] - c[i0]) / (d[:, None] if c.ndim == 2 else d)
    return np.c_[m(-12, 6), m(-62, 6), m(-125, -12), m(-12, 6, cv)]
if __name__ == "__main__":
    def load(split):
        X, Y = [], []
        for sm in load_streams(split):
            c = chunks(sm, 0); ok = c["vFC"]; X.append(smile_feats(sm["a"], sm["vs"], c["f0"])[ok]); Y.append((c["xs"][:, 10][:, None] + c["traj"][:, :, 10]).mean(1)[ok])
        return X, Y
    X1, Y1 = load("train"); X2, Y2 = load("train2"); A = np.concatenate(X1 + X2); y = np.concatenate(Y1 + Y2); mu, sd = A.mean(0), A.std(0) + 1e-6
    m = Ridge(1e4).fit((A - mu) / sd, y); Xv, Yv = load("val")
    corr = lambda a, b: np.corrcoef(a, b)[0, 1]; pc = [corr(m.predict((x - mu) / sd), t) for x, t in zip(Xv, Yv)]
    pv = np.concatenate([m.predict((x - mu) / sd) for x in Xv]); tv = np.concatenate(Yv)
    print(f"val per-stream corr mean {np.mean(pc):+.3f} median {np.median(pc):+.3f}; pooled corr {corr(pv, tv):.3f}; pred sd {pv.std():.3f} true sd {tv.std():.3f}; pred mean {pv.mean():.3f} true mean {tv.mean():.3f}")
    pickle.dump(dict(coef=m.coef_.astype(np.float32), b=float(m.intercept_), mu=mu.astype(np.float32), sd=sd.astype(np.float32)), open("data/smile_level_ridge_omni.pkl", "wb")); print("saved")
