"""Stage B: hierarchical chunk prior over gain + 4 residual shape codes per group (head + body, face).
usage: python -I scripts/vq8_train_prior.py [out.pt]          train (12 epochs) -> data/more_omni_brow3_om3.pt; env SEED (0)
       python -I scripts/vq8_train_prior.py eval [ckpt.pt]    only print the validation table of a checkpoint"""
import sys, os, time, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from vq8_lib import *
EP = 12          # epochs of 300 steps, 32 sequences of 32 chunks; best epoch by validation loss
LEAD = 0.3       # s: the engine generates a chunk this long before it is shown, so the other voice is masked to what is known then (live_other_mask)
VAUG, VP = 0.4, 0.7      # with probability VP the speed input is scaled by U(VAUG, 1): generated motion is slower than real, and the model must not read "slow" as "be still"
H = 384; dev = "cuda"; SEED = int(os.environ.get("SEED", "0")); torch.manual_seed(SEED)
A_ = sys.argv[1:]; EVAL = A_[:1] == ["eval"]; OUT = (A_[1:] if EVAL else A_)[:1]; OUT = OUT[0] if OUT else "data/more_omni_brow3_om3.pt"
tok = torch.load(TOKF, weights_only=False); nets = {}
for n, _, _ in GROUPS:
    r = tok[n]; v = VQ(len(r["ch"]), r["K"]).to(dev); v.load_state_dict(r["state"]); v.eval(); nets[n] = v
K1, K2 = tok["HB"]["K"], tok["FC"]["K"]
@torch.no_grad()
def tokenize(c):
    out = {}
    for n, _, vk in GROUPS:
        r = tok[n]; ch = r["ch"]; X = torch.tensor(c["traj"][:, :, ch] / r["sdx"], dtype=torch.float32, device=dev); V = torch.tensor(c["v0"][:, ch] / r["sdv"], dtype=torch.float32, device=dev)
        g = gain_of(X); b = torch.bucketize(g.log(), r["edges"].to(dev)); gh = r["cen"].to(dev)[b]; z = nets[n].encode(X / g[:, None, None], V, gh); idx = nets[n].quant(z)[0].cpu().numpy(); b = b.cpu().numpy()
        idx[~c[vk]] = r["K"]; b[~c[vk]] = NA; out[n] = (idx, b)
    return out
def prepare(streams, phases):
    P = []
    for si, sm in enumerate(streams):
        for p in phases:
            c = chunks(sm, p); t = tokenize(c); P.append(dict(si=si, p=p, f0=c["f0"], xs=c["xs"][:, POSE], v0=c["v0"][:, POSE], t1=t["HB"][0], a1=t["HB"][1], t2=t["FC"][0], a2=t["FC"][1], v1=c["vHB"], v2=c["vFC"]))
    return P
tr = load_streams("train") + load_streams("train2"); va = load_streams("val"); print("streams: train", len(tr), "val", len(va), flush=True)
Ptr = prepare(tr, range(12)); Pva = prepare(va, [0])
allx = np.concatenate([q["xs"] for q in Ptr]); allv = np.concatenate([q["v0"] for q in Ptr]); psd, vsd = allx.std(0) + 1e-6, allv.std(0) + 1e-6
def get_audio(streams, q, j, M, mode, rng):
    sm = streams[q["si"]]; f0 = q["f0"][j:j + M]; idx = np.clip(f0[:, None] + np.arange(AWIN[0], AWIN[1])[None], 0, len(sm["a"]) - 1)
    sib = streams[q["si"] ^ 1]; aS, aO = sm["a"][idx], sib["a"][idx]; vs, vo = sm["vs"][idx][..., None].astype(np.float32), sm["vo"][idx][..., None].astype(np.float32)
    mo, fo, hold = live_other_mask(f0, idx, LEAD); aO = aO.copy(); aO[~mo] = 0; om = ~fo & mo; aO[..., 43:][om] = 0
    hk = np.clip(hold, 0, len(sm["a"]) - 1); vo = np.where((idx > hold)[..., None], sm["vo"][hk][..., None].astype(np.float32), vo)
    if mode == "zero": aS, aO = aS * 0, aO * 0
    elif mode == "swap":
        oi = int(rng.integers(len(streams))); o = streams[oi]; ii = np.clip(idx, 0, min(len(o["a"]), len(streams[oi ^ 1]["a"])) - 1); aS = o["a"][ii]; aO = streams[oi ^ 1]["a"][ii]
    return np.concatenate([aS, aO, vs, vo], -1)
def batch(streams, items, M, mode="real", rng=None):
    A, PZ, T1, T2, A1, A2, V1, V2, ST = [], [], [], [], [], [], [], [], []
    for q, j in items:
        sl = slice(j, j + M); A.append(get_audio(streams, q, j, M, mode, rng)); PZ.append(np.concatenate([q["xs"][sl] / psd, q["v0"][sl] / vsd], -1))
        T1.append(q["t1"][sl]); T2.append(q["t2"][sl]); A1.append(q["a1"][sl]); A2.append(q["a2"][sl]); V1.append(q["v1"][sl]); V2.append(q["v2"][sl])
        sm = streams[q["si"]]; fr = lambda v: np.array([v[f:f + CHN].mean() for f in q["f0"][sl]]); ST.append(np.where(fr(sm["vs"]) > .5, 2, np.where(fr(sm["vo"]) > .5, 1, 0)))
    f = lambda a, d=torch.float32: torch.tensor(np.stack(a), dtype=d, device=dev)
    return f(A), f(PZ), f(T1, torch.long), f(T2, torch.long), f(A1, torch.long), f(A2, torch.long), f(V1, torch.bool), f(V2, torch.bool), np.stack(ST)
def prev(t, K): return torch.full_like(t, K)      # the previous codes are always given as "unknown": the pose and speed input carry the past, and feeding generated codes back made errors grow
net = Prior(K1, K2, h=H).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=5e-2); M, B = 32, 32; rng = np.random.default_rng(SEED)
def nlls(aw, pz, t1, t2, a1, a2):
    c1, c2 = t1.clamp(max=K1 - 1), t2.clamp(max=K2 - 1); ce = lambda lg, t, K: F.cross_entropy(lg.reshape(-1, K), t.reshape(-1), reduction="none").view_as(t)
    L1, L2, la1, la2, _ = net(aw, pz, prev(t1, K1), prev(t2, K2), prev(a1, NA), prev(a2, NA), c1, c2)
    n1 = [ce(L1[l], c1[..., l], K1) for l in range(NL)]; n2 = [ce(L2[l], c2[..., l], K2) for l in range(NL)]
    return n1, n2, ce(la1, a1.clamp(max=NA - 1), NA), ce(la2, a2.clamp(max=NA - 1), NA)
def total(n1, n2, na1, na2, v1, v2): return (sum(n1) + na1) * v1, (sum(n2) + na2) * v2
@torch.no_grad()
def evaluate(mode, SS=va):
    net.eval(); r = np.random.default_rng(1); s1 = s2 = c = 0.0; l0 = 0.0; by = {k: [0.0, 0.0, 0] for k in (0, 1, 2)}; on_ = [0.0, 0.0, 0]
    for q in Pva:
        M_ = min(len(q["f0"]), 400); aw, pz, t1, t2, a1, a2, v1, v2, st = batch(SS, [(q, 0)], M_, mode, r)
        n1, n2, na1, na2 = nlls(aw, pz, t1, t2, a1, a2); T1_, T2_ = total(n1, n2, na1, na2, v1, v2); s1 += T1_.sum().item(); s2 += T2_.sum().item(); c += v1.sum().item(); l0 += (n1[0] * v1).sum().item()
        for k in by:
            mk = torch.tensor(st == k, device=dev); by[k][0] += (T1_ * mk).sum().item(); by[k][1] += (T2_ * mk).sum().item(); by[k][2] += (mk & v1).sum().item()
        vo = va[q["si"]]["vo"].astype(bool); ons = np.nonzero(vo[12:] & ~np.array([vo[i - 12:i].any() for i in range(12, len(vo))]))[0] + 12      # the other starts after >= 0.96 s of silence
        f0 = q["f0"][:M_]; mk = torch.tensor(np.array([((ons <= f + CHN) & (ons >= f - 25)).any() for f in f0])[None], device=dev)      # chunks in the first 2 s of such a turn
        on_[0] += (T1_ * mk).sum().item(); on_[1] += (T2_ * mk).sum().item(); on_[2] += (mk & v1).sum().item()
    global LAST_ON; LAST_ON = (on_[0] / max(on_[2], 1), on_[1] / max(on_[2], 1), int(on_[2]))
    return s1 / c, s2 / c, l0 / c, {k: (v[0] / max(v[2], 1), v[1] / max(v[2], 1)) for k, v in by.items()}
t0 = time.time(); best = (1e9, None)
for ep in range(0 if EVAL else EP):
    net.train(); tot = 0; steps = 300
    for _ in range(steps):
        items = []
        for _ in range(B):
            q = Ptr[rng.integers(len(Ptr))]; j = rng.integers(0, max(1, len(q["f0"]) - M)); items.append((q, j))
        aw, pz, t1, t2, a1, a2, v1, v2, _ = batch(tr, items, M, "real", rng)
        drop = (torch.rand(B, 1, 1, 1, device=dev) < 0.3).float(); aw = torch.cat([aw[..., :-2] * (1 - drop), aw[..., -2:]], -1)
        hd = pz.shape[-1] // 2; sc = torch.where(torch.rand(B, 1, 1, device=dev) < VP, torch.empty(B, 1, 1, device=dev).uniform_(VAUG, 1.0), torch.ones(B, 1, 1, device=dev)); pz = torch.cat([pz[..., :hd], pz[..., hd:] * sc], -1)
        n1, n2, na1, na2 = nlls(aw, pz + 0.05 * torch.randn_like(pz), t1, t2, a1, a2); T1_, T2_ = total(n1, n2, na1, na2, v1, v2); l = T1_.sum() / v1.sum().clamp(min=1) + T2_.sum() / v2.sum().clamp(min=1)
        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); tot += l.item()
    e1, e2, l0, _ = evaluate("real")
    if e1 + e2 < best[0]: best = (e1 + e2, {k: x.clone() for k, x in net.state_dict().items()})
    print(f"ep{ep:2d} train {tot/steps:.3f} val HB {e1:.3f} (lvl0 {l0:.3f}) FC {e2:.3f}" + f" {time.time()-t0:.0f}s", flush=True)
if EVAL: sd_ = torch.load(OUT, weights_only=False); net.load_state_dict(sd_["state"]); best = (None, sd_["state"])
net.load_state_dict(best[1])
for mode, nm in (("real", "real audio"), ("zero", "audio zeroed (state kept)"), ("swap", "audio swapped to another stream (own state)")):
    e1, e2, l0, by = evaluate(mode); print(f"{nm:46s} HB {e1:.3f} (lvl0 {l0:.3f}) FC {e2:.3f} | idle {by[0][0]:.2f}/{by[0][1]:.2f} listen {by[1][0]:.2f}/{by[1][1]:.2f} speak {by[2][0]:.2f}/{by[2][1]:.2f} | other starts {LAST_ON[0]:.2f}/{LAST_ON[1]:.2f} ({LAST_ON[2]} chunks)", flush=True)
if EVAL: sys.exit(0)
torch.save(dict(state=best[1], psd=psd, vsd=vsd, K1=K1, K2=K2, h=H, noprev=True, sv=True, bott=64, omask_lead=LEAD), OUT); print(OUT)
