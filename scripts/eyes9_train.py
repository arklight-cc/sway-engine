"""blink hazard model: P(blink onset in this 80 ms frame | audio (lag 0,+3 frames), vad, time since last blink). usage: python -I scripts/eyes9_train.py -> data/eyes9_omni16.pt"""
import sys, os, time, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from vq8_lib import load_streams; from eyes9_lib import *
dev = "cuda"; torch.manual_seed(0); rng = np.random.default_rng(0)
tr = load_streams("train"); va = load_streams("val")
def prep(streams):
    out = []
    for sm in streams:
        sm["a"] = sm["a_eye"]
        eye = sm["x"][:, 5]; ok3 = np.repeat(sm["okf"], 3)[:len(eye)]; n = len(sm["okf"])
        if ok3.mean() < 0.5: continue
        ev, b = find_blinks(eye, ok3); y = np.zeros(n, np.float32)
        for e in ev: y[min(e[0] // 3, n - 1)] = 1
        out.append(dict(sm=sm, y=y, since=since_feat(y, n), ev=ev, ok=sm["okf"]))
    return out
Ptr, Pva = prep(tr), prep(va)
def make(streams, P, items, T):
    A = []; 
    for pi, st in items:
        q = P[pi]; sm = q["sm"]; sib = q["sib"]; n = len(sm["a"]); idx = np.arange(st, st + T); i2 = np.clip(idx + 3, 0, n - 1)
        A.append((sm["a"][idx], sib["a"][idx], sm["a"][i2], sib["a"][i2], np.stack([sm["vs"][idx], sm["vo"][idx]], 1).astype(np.float32), np.stack([q["since"][idx] / 4.0, np.ones(T, np.float32)], 1), q["y"][idx], q["ok"][idx]))
    f = lambda k, d=torch.float32: torch.tensor(np.stack([a[k] for a in A]), dtype=d, device=dev)
    return f(0), f(1), f(2), f(3), f(4), f(5), f(6), f(7, torch.bool)
for P, streams in ((Ptr, tr), (Pva, va)):                    # attach partner stream (streams come in pairs A,B)
    pos = {id(s): i for i, s in enumerate(streams)}
    for q in P: q["sib"] = streams[pos[id(q["sm"])] ^ 1]
net = Hazard().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=5e-2); T = 512
pr = np.concatenate([q["y"][q["ok"]] for q in Ptr]).mean(); print("train blink onsets per frame %.4f (%.1f/min)" % (pr, pr * 12.5 * 60), flush=True)
def loss_of(batch, mode="real"):
    a, b, a2, b2, v, s, y, m = batch
    if mode == "noaudio": a, b, a2, b2 = a * 0, b * 0, a2 * 0, b2 * 0
    if mode == "sinceonly": a, b, a2, b2, v = a * 0, b * 0, a2 * 0, b2 * 0, v * 0
    lg, _ = net(a, b, a2, b2, v, s); l = F.binary_cross_entropy_with_logits(lg, y, reduction="none"); return (l * m).sum(), m.sum(), lg
@torch.no_grad()
def evaluate(mode):
    net.eval(); S = N = 0.0; ps, ys = [], []
    for pi, q in enumerate(Pva):
        n = len(q["sm"]["a"]); T_ = n - 4; batch = make(va, Pva, [(pi, 0)], T_); l, c, lg = loss_of(batch, mode); S += l.item(); N += c.item(); m = batch[7][0].cpu().numpy(); ps.append(lg[0].cpu().numpy()[m]); ys.append(batch[6][0].cpu().numpy()[m])
    p, y = np.concatenate(ps), np.concatenate(ys); from sklearn.metrics import roc_auc_score
    return S / N, roc_auc_score(y, p), float((1 / (1 + np.exp(-p))).mean() * 12.5 * 60), float(y.mean() * 12.5 * 60)
t0 = time.time(); best = (1e9, None)
for ep in range(14):
    net.train()
    for _ in range(150):
        items = []
        for _ in range(32):
            pi = int(rng.integers(len(Ptr))); n = len(Ptr[pi]["sm"]["a"]); items.append((pi, int(rng.integers(0, n - T - 4))))
        batch = make(tr, Ptr, items, T)
        if rng.random() < 0.25: batch = (batch[0] * 0, batch[1] * 0, batch[2] * 0, batch[3] * 0) + batch[4:]          # audio dropout so the vad/since path is also trained
        l, c, _ = loss_of(batch); (l / c).backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); opt.zero_grad()
    nll, auc, pm, rm = evaluate("real")
    if nll < best[0]: best = (nll, {k: x.clone() for k, x in net.state_dict().items()})
    print(f"ep{ep:2d} val NLL/frame {nll:.4f} AUC {auc:.3f} predicted {pm:.1f}/min actual {rm:.1f}/min {time.time()-t0:.0f}s", flush=True)
net.load_state_dict(best[1]); base = -(rm / 750) * np.log(rm / 750) - (1 - rm / 750) * np.log(1 - rm / 750)
print("constant-rate NLL/frame %.4f" % base)
for mode in ("real", "noaudio", "sinceonly"): nll, auc, pm, rm_ = evaluate(mode); print(f"{mode:10s} NLL/frame {nll:.4f}  (gain vs constant rate {100*(base-nll)/base:.1f}%)  AUC {auc:.3f}")
# eyelid baseline model
def XY(P):
    X, Y = [], []
    for q in P:
        sm = q["sm"]; eye = sm["x"][:, 5]; b = baseline_of(eye)[::3][: len(sm["okf"])]; f = frame_feats(sm)[: len(b)]; st = np.where(sm["vs"], 2, np.where(sm["vo"], 1, 0))[: len(b)]; m = sm["okf"][: len(b)]
        X.append(np.concatenate([f, np.eye(3)[st]], 1)[m]); Y.append(b[m])
    return np.concatenate(X), np.concatenate(Y)
from sklearn.linear_model import Ridge
Xt, Yt = XY(Ptr); mu, sd = Xt.mean(0), Xt.std(0) + 1e-6; rd = Ridge(1.0).fit((Xt - mu) / sd, Yt); res = Yt - rd.predict((Xt - mu) / sd)
print("eyelid baseline residual std %.3f" % res.std())
torch.save(dict(hazard=best[1], ridge_coef=rd.coef_, ridge_icpt=rd.intercept_, mu=mu, sd=sd, res_std=float(res.std())), "data/eyes9_omni16.pt")
