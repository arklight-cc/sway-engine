"""per-frame (80 ms) emotion probabilities from Omni streaming features: causal 2 s window (pooled mean+std) -> emo_clf_omni.pkl
import:  from emo_track import emo_track ; P = emo_track(F)  # F [n,1024] -> [n,7]"""
import pickle, numpy as np
_M = None
def emo_track(F, step=3):
    global _M
    if _M is None: import os; _M = pickle.load(open(os.environ.get("EMO_CLF", "data/emo_clf_omni.pkl"), "rb"))
    F = F.astype(np.float32); n = len(F); W = _M["WIN"]; ks = list(range(0, n, step)); X = []
    for k in ks:
        s = max(0, k + 1 - W); w = F[s:k + 1] if k + 1 - s >= 5 else F[:max(5, k + 1)]; X.append(np.concatenate([w.mean(0), w.std(0)]))
    P = _M["lr"].predict_proba(_M["pca"].transform((np.array(X) - _M["mu"]) / _M["sd"]))
    return np.stack([np.interp(np.arange(n), ks, P[:, j]) for j in range(P.shape[1])], 1)
