"""Generated blink shapes against real ones of people never trained on (val), with the training people's own blinks as the yardstick.
usage: python -I scripts/blink_gen_check.py [n 20000] [out.png]     (CPU, about a minute; reads data/blink_events.npz, data/blink_gen.pt)
1 spread: quantiles 1..99% of each measure, and KS distance to val; 'people' = KS between val and random groups of 17 training people (how much groups of people differ anyway)
2 how the measures vary together: Spearman matrices
3 can a classifier tell generated from real?  AUC (0.5 = cannot), against the same number of training blinks
4 copies: distance to the nearest training blink, generated vs real val, matched by blink kind"""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from blink_gen import BlinkGen, sample, W
from scipy.stats import ks_2samp, spearmanr
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000; torch.set_num_threads(4); MS = 1000 / 37.5
z = np.load("data/blink_events.npz"); R = np.clip(z["w"], 0, 1); L = z["len"]; tr = np.where(z["split"] == 0)[0]; va = np.where(z["split"] == 1)[0]; pid = z["pid"]
net = BlinkGen(); net.load_state_dict(torch.load("data/blink_gen.pt", weights_only=True)["sd"]); net.eval()
g = sample(net, N, 1); GL = np.array([len(x) for x in g]); G = np.zeros((N, W), np.float32)
for i, x in enumerate(g): G[i, :len(x)] = x
def dips(w):
    """number of separate closures: r above 0.3 (find_blinks' own threshold), with a re-opening of at least 0.25 between them"""
    n = 0; lo = 1.0; hi = 0.0; st = 0
    for v in w:
        if st == 0:
            lo = min(lo, v) if n else 0.0
            if v > 0.3 and (n == 0 or v - lo >= 0.25): st = 1; hi = v; n += 1
        else:
            hi = max(hi, v)
            if hi - v >= 0.25: st = 0; lo = v
    return n
NAMES = ["duration ms", "held shut ms", "depth", "closing ms", "closing speed /s", "reopening ms", "reopening speed /s", "closures"]
def meas(w):
    d = np.diff(np.r_[0, w]); p = int(w.argmax()); hi = w.max(); on = np.where(w > 0.3)[0]; k = p
    while k + 1 < len(w) and w[k + 1] >= 0.8 * hi: k += 1                    # end of the closed part of the deepest closure
    e = k
    while e + 1 < len(w) and w[e] > 0.15: e += 1
    s = p
    while s > 0 and w[s] > 0.15: s -= 1
    return [(on[-1] - on[0] + 1) * MS if len(on) else 0, (w > 0.8).sum() * MS, hi, (p - s) * MS, d.max() * 37.5, (e - k) * MS, -np.diff(np.r_[w, 0])[p:].min() * 37.5, dips(w)]
rng = np.random.default_rng(0); trs = rng.permutation(tr)[:N]
mv = np.array([meas(R[i, :L[i]]) for i in va]); mt = np.array([meas(R[i, :L[i]]) for i in trs]); mg = np.array([meas(G[i, :GL[i]]) for i in range(N)])
qs = [1, 5, 25, 50, 75, 95, 99]; people = sorted(set(pid[tr])); grp = [set(rng.permutation(people)[:17]) for _ in range(20)]
print(f"blinks: val {len(va)} (17 people), training sample {len(trs)}, generated {N}; reached the {W}-sample limit: {(GL == W).mean():.4f} (real {(L[tr] == W).mean():.4f})")
print(f"{'':20s} {'quantile %':>10s} " + " ".join(f"{q:>7d}" for q in qs) + "   KS to val | KS to train | KS val-vs-17 training people: median (max)")
for j, nm in enumerate(NAMES[:7]):
    kp = [ks_2samp(mt[np.isin(pid[trs], list(s)), j], mv[:, j]).statistic for s in grp]
    for lab, m in (("real val", mv), ("real train", mt), ("generated", mg)):
        print(f"{nm:20s} {lab:>10s} " + " ".join(f"{v:7.2f}" for v in np.percentile(m[:, j], qs)) + (f"   {ks_2samp(mg[:, j], mv[:, j]).statistic:.3f} | {ks_2samp(mg[:, j], mt[:, j]).statistic:.3f} | {np.median(kp):.3f} ({max(kp):.3f})" if lab == "generated" else ""))
def rare(m): return dict(double=(m[:, 7] == 2).mean(), triple_plus=(m[:, 7] > 2).mean(), long_over_600ms=(m[:, 0] > 600).mean(), half_blink_depth_under_08=(m[:, 2] < 0.8).mean(), slow_reopen_over_300ms=(m[:, 5] > 300).mean(), very_short_under_110ms=(m[:, 0] < 110).mean())
a, b, c = rare(mv), rare(mt), rare(mg); print("\nunusual blinks (share)      val    train  generated   | range over groups of 17 training people")
for k in a: r_ = [rare(mt[np.isin(pid[trs], list(s))])[k] for s in grp]; print(f"  {k:26s} {a[k]:.4f} {b[k]:.4f} {c[k]:.4f}      {min(r_):.4f} - {max(r_):.4f}")
S = [spearmanr(m[:, :7]).statistic for m in (mv, mt, mg)]; iu = np.triu_indices(7, 1)
print(f"\nvary together (Spearman, 21 pairs): mean |generated - train| {np.abs(S[2] - S[1])[iu].mean():.3f}, max {np.abs(S[2] - S[1])[iu].max():.3f};  |val - train| {np.abs(S[0] - S[1])[iu].mean():.3f}, max {np.abs(S[0] - S[1])[iu].max():.3f}")
for x, y in ((0, 2), (0, 5), (3, 5), (1, 5), (2, 4)): print(f"  {NAMES[x]} ~ {NAMES[y]}: val {S[0][x, y]:+.2f} train {S[1][x, y]:+.2f} generated {S[2][x, y]:+.2f}")
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
fx = lambda w, l: np.c_[w, l]; Xt, Xg = fx(R[trs], L[trs]), fx(G, GL); ha, hb = np.arange(0, len(trs), 2), np.arange(1, len(trs), 2)
def auc(A, B): X = np.r_[A, B]; y = np.r_[np.zeros(len(A)), np.ones(len(B))]; return roc_auc_score(y, cross_val_predict(HGB(max_iter=150, random_state=0), X, y, cv=StratifiedKFold(3, shuffle=True, random_state=0), method="predict_proba")[:, 1])
n2 = min(len(va), len(trs) // 2); print(f"\nclassifier AUC, {n2} each: generated vs train {auc(Xt[ha][:n2], Xg[:n2]):.3f} | val vs train {auc(Xt[ha][:n2], fx(R[va], L[va])[:n2]):.3f} | train vs train {auc(Xt[ha][:n2], Xt[hb][:n2]):.3f}")
T = torch.tensor(R[tr]); same = {p: torch.tensor(pid[tr] == p) for p in people}
def nn_d(Q, own=None):
    out = []
    for i in range(0, len(Q), 250):
        d = torch.cdist(torch.tensor(Q[i:i + 250]), T)
        if own is not None:
            for j in range(len(d)): d[j, same[own[i + j]]] = 9.0            # real training blink: other people only
        out.append(d.min(1).values.numpy())
    return np.concatenate(out)
k = 3000; vi = rng.permutation(len(va))[:k]; ti = rng.permutation(len(trs))[:k]; dg, dv, dt_ = nn_d(G[:k]), nn_d(R[va][vi]), nn_d(R[trs][ti], pid[trs][ti])
print(f"\ncopies: distance (root of summed squares over samples) to the nearest of all {len(tr)} training blinks")
for lab, d in (("generated", dg), ("real val", dv), ("real train, other people", dt_)): print(f"  {lab:26s} quantiles 1/5/25/50/75/95%: " + " ".join(f"{v:.3f}" for v in np.percentile(d, [1, 5, 25, 50, 75, 95])) + f" | closer than 0.05: {np.mean(d < 0.05):.4f}")
for nm, f in (("one closure", lambda m: m[:, 7] <= 1), ("double or more", lambda m: m[:, 7] > 1), ("over 400 ms", lambda m: m[:, 0] > 400)): print(f"  {nm:16s} median: generated {np.median(dg[f(mg[:k])]):.3f} (n {f(mg[:k]).sum()}) | real val {np.median(dv[f(mv[vi])]):.3f} (n {f(mv[vi]).sum()})")
if len(sys.argv) > 2:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 4, figsize=(15, 6), sharex=True, sharey=True); tt = np.arange(W) * MS
    for c_, (nm, f) in enumerate((("random", lambda m: m[:, 7] > -1), ("double", lambda m: m[:, 7] > 1), ("long > 500 ms", lambda m: (m[:, 0] > 500) & (m[:, 7] <= 1)), ("shallow < 0.8", lambda m: m[:, 2] < 0.8))):
        for r_, (lab, Q, LL, m) in enumerate((("real (val)", R[va], L[va], mv), ("generated", G, GL, mg))):
            for i in rng.permutation(np.where(f(m))[0])[:14]: ax[r_, c_].plot(tt[:LL[i]], 1 - Q[i, :LL[i]], lw=1, alpha=.7)
            ax[r_, c_].set_title(f"{lab}: {nm}"); ax[r_, c_].set_xlim(0, 1400)
    ax[0, 0].set_ylabel("openness"); ax[1, 0].set_ylabel("openness"); ax[1, 0].set_xlabel("ms"); plt.tight_layout(); plt.savefig(sys.argv[2], dpi=80)
