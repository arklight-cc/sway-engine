"""Stage A: gain-shape VQ tokenizers for head + body and for the face. usage: python -I scripts/vq8_train_tok.py -> data/vq8_tok_brow3.pt"""
import sys, os, time, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from vq8_lib import *
dev = "cuda"; torch.manual_seed(0); np.random.seed(0)
tr = load_streams("train"); va = load_streams("val")
def collect(streams, phases):
    D = {k: [] for k in ("traj", "v0", "vHB", "vFC")}
    for sm in streams:
        for p in phases:
            c = chunks(sm, p)
            for k in D: D[k].append(c[k])
    return {k: np.concatenate(v) for k, v in D.items()}
Dt, Dv = collect(tr, range(0, 12, 2)), collect(va, [0]); RES = {}
TODO = (("HB", HB, 256, "vHB"), ("FC", FC, 128, "vFC"))
for name, ch, K, vk in TODO:
    m = Dt[vk]; X = Dt["traj"][m][:, :, ch]; V = Dt["v0"][m][:, ch]; sdx = X.reshape(-1, len(ch)).std(0) + 1e-6; sdv = V.std(0) + 1e-6
    mv = Dv[vk]; Xv = Dv["traj"][mv][:, :, ch]; Vv = Dv["v0"][mv][:, ch]; T_ = lambda a, s: torch.tensor(a / s, dtype=torch.float32, device=dev)
    X, V, Xv, Vv = T_(X, sdx), T_(V, sdv), T_(Xv, sdx), T_(Vv, sdv)
    lgt = gain_of(X).log(); edges = torch.quantile(lgt, torch.linspace(0, 1, NA + 1, device=dev)[1:-1]); bt = torch.bucketize(lgt, edges)
    cen = torch.stack([lgt[bt == b].mean() for b in range(NA)]); print(f"[{name}] gain bins (rms) ", np.round(cen.exp().cpu().numpy(), 2))
    def prep_(X, V):
        g = gain_of(X); b = torch.bucketize(g.log(), edges); gh = cen[b]; return X / g[:, None, None], gh, b
    net = VQ(len(ch), K).to(dev); opt = torch.optim.Adam(net.parameters(), 2e-3); S, GH, B_ = prep_(X, V); Sv, GHv, Bv = prep_(Xv, Vv)
    with torch.no_grad():
        res = net.encode(S[:20000], V[:20000], GH[:20000])
        for cb in net.cbs: cb.data = res[torch.randperm(len(res))[:K]].clone(); i = torch.cdist(res, cb).argmin(1); res = res - cb[i]
    EP = 30; t0 = time.time(); d = lambda a: a[:, 1:] - a[:, :-1]
    def full(net_out, gh): return net_out * gh.exp()[:, None, None]
    for ep in range(EP):
        perm = torch.randperm(len(X), device=dev); usage = torch.zeros(NL, K, device=dev); tot = 0
        for b in range(0, len(X) - 511, 512):
            ix = perm[b:b + 512]; rec, i, vql, z = net(S[ix], V[ix], GH[ix]); fr = full(rec, GH[ix])
            loss = F.mse_loss(rec, S[ix]) + F.mse_loss(fr, X[ix]) + 3 * F.mse_loss(d(fr), d(X[ix])) / max(float(d(X[:2000]).pow(2).mean()), 1e-6) * float(X[:2000].pow(2).mean()) + vql
            opt.zero_grad(); loss.backward(); opt.step(); usage += torch.stack([torch.bincount(i[:, l], minlength=K) for l in range(NL)]); tot += loss.item()
        dead = (usage == 0).sum().item()
        if dead and ep < EP - 8:
            with torch.no_grad():
                res = net.encode(S[:20000], V[:20000], GH[:20000])
                for l, cb in enumerate(net.cbs):
                    dd = (usage[l] == 0).nonzero().flatten()
                    if len(dd): cb.data[dd] = res[torch.randint(len(res), (len(dd),))] + 0.01 * torch.randn(len(dd), net.d, device=dev)
                    i = torch.cdist(res, cb).argmin(1); res = res - cb[i]
        if ep % 13 == 12 or ep == EP - 1:
            with torch.no_grad(): rv = full(net(Sv, Vv, GHv)[0], GHv); r2 = 1 - ((rv - Xv) ** 2).sum((0, 1)) / ((Xv - Xv.mean((0, 1))) ** 2).sum((0, 1)); sp = (d(rv).abs().mean((0, 1)) / d(Xv).abs().mean((0, 1)))
            print(f"[{name}] ep{ep} dead {dead} used {[(usage[l]>0).sum().item() for l in range(NL)]}/{K} val R2 {np.round(r2.cpu().numpy(),2)} speed-ratio {np.round(sp.cpu().numpy(),2)} {time.time()-t0:.0f}s", flush=True)
    RES[name] = dict(state=net.state_dict(), sdx=sdx, sdv=sdv, K=K, ch=ch, edges=edges.cpu(), cen=cen.cpu())
torch.save(RES, TOKF); print("saved")
