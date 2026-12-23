"""Voice -> emotion (7 classes: neutral anger disgust fear happy sad surprise) from Omnilingual L12 streaming features.
Pooled mean+std over a window -> global z -> PCA 256 -> multinomial logistic regression.
Eval:  (a) CREMA-D, 5-fold by actor (train = other actors + all JVNV)
       (b) JVNV leave-one-speaker-out (train = CREMA-D + other 3 JVNV speakers)   -> Japanese generalisation
       (c) JVNV zero-shot (train = CREMA-D only)
Final model on everything -> data/emo_clf_omni.pkl (env OUT).  usage: python -I scripts/emo_clf.py      env FINAL_ONLY=1 skips (a)-(c)"""
import glob, os, pickle, numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import confusion_matrix
EM = ["neutral", "anger", "disgust", "fear", "happy", "sad", "surprise"]
CR = {"NEU": 0, "ANG": 1, "DIS": 2, "FEA": 3, "HAP": 4, "SAD": 5}
WIN = 25          # 2 s windows (25 x 80 ms): same pooling as at run time
rng = np.random.default_rng(0)
def pool(F):
    F = F.astype(np.float32); return np.concatenate([F.mean(0), F.std(0)])
def windows(F, k=2):
    """whole clip + k random 2 s crops (clips are ~2-10 s)"""
    out = [pool(F)]
    for _ in range(k if len(F) > WIN + 2 else 0):
        s = rng.integers(0, len(F) - WIN); out.append(pool(F[s:s + WIN]))
    return out
X, Y, G, D = [], [], [], []
for f in sorted(glob.glob("data/feats_emo/cremad/*.npy")):
    b = os.path.basename(f)[:-4].split("_"); F = np.load(f)
    for x in windows(F): X.append(x); Y.append(CR[b[2]]); G.append("c" + b[0]); D.append(0)
for f in sorted(glob.glob("data/feats_emo/jvnv/*.npy")):
    b = os.path.basename(f)[:-4].split("_"); F = np.load(f)
    for x in windows(F): X.append(x); Y.append(EM.index(b[1])); G.append("j" + b[0]); D.append(1)
def conv_windows(f, k):
    """2 s speech windows of a natural conversation stream (otoSpeech, English) -> 'neutral' (everyday talk)"""
    o = np.load(f); a = o["a_own"]; h = o["h_own"]; n = len(a); e = h[:, 40]; v = h[:, 43]; thr = np.percentile(e, 60); out = []
    for s in rng.permutation(np.arange(0, n - WIN, WIN))[:k * 4]:
        if v[s:s + WIN].mean() > 0.35 and (e[s:s + WIN] > thr).mean() > 0.5: out.append(pool(a[s:s + WIN]))
        if len(out) >= k: break
    return out, str(o["speaker"])
for f in sorted(glob.glob("data/ds_oto/train/*.npz")):
    ws, sp = conv_windows(f, 30)
    for x in ws: X.append(x); Y.append(0); G.append("o" + sp); D.append(2)
X, Y, G, D = np.array(X), np.array(Y), np.array(G), np.array(D); print(X.shape, np.bincount(Y), "conv windows", (D >= 2).sum(), flush=True)
def fit(tr):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; p = PCA(256, random_state=0).fit((X[tr] - mu) / sd)
    w = len(tr) / (len(EM) * np.maximum(1, np.bincount(Y[tr], minlength=len(EM))))
    m = LogisticRegression(C=0.05, max_iter=3000, class_weight={i: w[i] for i in range(len(EM))}).fit(p.transform((X[tr] - mu) / sd), Y[tr])
    return dict(mu=mu, sd=sd, pca=p, lr=m)
def pred(M, idx): return M["lr"].predict_proba(M["pca"].transform((X[idx] - M["mu"]) / M["sd"]))
def report(name, te, P):
    yp = P.argmax(1); acc = (yp == Y[te]).mean(); labs = sorted(set(Y[te]))
    rec = {EM[l]: (yp[Y[te] == l] == l).mean() for l in labs}; ang = Y[te] == 1
    print(f"{name}: acc {acc:.3f} (chance {1/len(labs):.3f}) | recall " + " ".join(f"{k} {v:.2f}" for k, v in rec.items()) + f" | P(anger) on anger {P[ang,1].mean():.2f} vs others {P[~ang,1].mean():.2f}", flush=True)
    return yp
FINAL_ONLY = os.environ.get("FINAL_ONLY") == "1"
# (a) CREMA-D by actor
if not FINAL_ONLY:
    cr = np.where(D == 0)[0]; Pa = np.zeros((len(X), len(EM)));
    for k, (tr, te) in enumerate(GroupKFold(5).split(cr, groups=G[cr])):
        M = fit(np.r_[cr[tr], np.where(D >= 1)[0]]); Pa[cr[te]] = pred(M, cr[te])
    report("(a) CREMA-D unseen actors", cr, Pa[cr])
    # (b) JVNV leave-one-speaker-out, (c) zero-shot
    jv = np.where(D == 1)[0]; Pb = np.zeros((len(X), len(EM)))
    for s in sorted(set(G[jv])):
        te = jv[G[jv] == s]; M = fit(np.r_[cr, jv[G[jv] != s], np.where(D >= 2)[0]]); Pb[te] = pred(M, te)
    yp = report("(b) JVNV unseen speaker (CREMA-D + other JVNV)", jv, Pb[jv])
    print("confusion (rows true, cols pred):", [EM[i] for i in range(7)]); print(confusion_matrix(Y[jv], yp, labels=range(7)))
    M = fit(cr); report("(c) JVNV zero-shot (CREMA-D only)", jv, pred(M, jv))
M = fit(np.arange(len(X)))
# (d) held-out conversation (otoSpeech val, English): what the model says about everyday talk
V = []
for f in sorted(glob.glob("data/ds_oto/val/*.npz")): V += conv_windows(f, 30)[0]
V = np.array(V); PV = M["lr"].predict_proba(M["pca"].transform((V - M["mu"]) / M["sd"]))
print(f"(d) otoSpeech val everyday talk ({len(V)} windows): argmax share " + " ".join(f"{EM[j]} {(PV.argmax(1) == j).mean():.2f}" for j in range(7)) + f" | mean P(anger) {PV[:, 1].mean():.3f}")
M["EM"] = EM; M["WIN"] = WIN; OUTP = os.environ.get("OUT", "data/emo_clf_omni.pkl"); pickle.dump(M, open(OUTP, "wb")); print("saved", OUTP)
