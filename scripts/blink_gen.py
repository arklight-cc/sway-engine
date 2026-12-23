"""Blink-shape generator: a small learned model that makes a new blink every time.
Autoregressive GRU over the closed fraction r (0 = open, 1 = fully closed) at 37.5 Hz: each sample is one of 64 levels (level 0 = exactly 0, 63 = exactly 1,
the others 1/62 wide, drawn uniformly inside) or END. Duration, depth, closing / reopening speed and double blinks all come out of this one distribution.
data: data/blink_events.npz (scripts/blink_events.py). Early stopping uses 10% of the training PEOPLE; val (other people) is only used by blink_gen_check.py.
usage: python -I scripts/blink_gen.py [epochs 30] -> data/blink_gen.pt"""
import sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
NLV, END, BOS, W, MINL = 64, 64, 65, 64, 5      # MINL: no real blink event is shorter, so END is not drawn before
def tok(r): r = np.clip(r, 0, 1); return np.where(r <= 0.005, 0, np.where(r >= 0.995, 63, 1 + np.minimum((r * 62).astype(int), 61)))
def untok(t, u): return np.where(t == 0, 0.0, np.where(t == 63, 1.0, (t - 1 + u) / 62))
class BlinkGen(nn.Module):
    """inputs of a step: the previous sample's level (embedding) and the step number / 32"""
    def __init__(s, e=24, h=96): super().__init__(); s.emb = nn.Embedding(66, e); s.gru = nn.GRU(e + 1, h, 1, batch_first=True); s.out = nn.Linear(h, 65)
    def forward(s, x, t0=0, h=None):
        t = (torch.arange(x.shape[1], device=x.device, dtype=torch.float32) + t0)[None, :, None].expand(x.shape[0], -1, -1) / 32
        y, h = s.gru(torch.cat([s.emb(x), t], -1), h); return s.out(y), h
@torch.no_grad()
def sample(net, n, seed=0):
    """n blinks -> list of arrays (float r)"""
    dev = next(net.parameters()).device; g = torch.Generator(device=dev).manual_seed(seed); x = torch.full((n, 1), BOS, device=dev); h = None; T = []
    for t in range(W):
        lg, h = net(x, t, h)
        if t < MINL: lg[:, 0, END] = -1e9
        x = torch.multinomial(lg[:, 0].softmax(-1), 1, generator=g); T.append(x[:, 0].cpu().numpy())
        x = torch.where(x == END, torch.zeros_like(x), x)
    T = np.stack(T, 1); u = np.random.default_rng(seed).random(T.shape); L = np.where((T == END).any(1), (T == END).argmax(1), W)
    return [untok(T[i, :L[i]], u[i, :L[i]]).astype(np.float32) for i in range(n)]
class NpGen:
    """the same step in numpy, one blink at a time with rt_core.Mulberry draws (= Rust nn::blink_shape): used by rt_core.py"""
    def __init__(s, sd): s.p = {k: v.numpy().astype(np.float64) for k, v in sd.items()}
    def shape(s, r):
        p, h, prev, out = s.p, np.zeros(s.p["gru.weight_hh_l0"].shape[1]), BOS, []; sg = lambda x: 1 / (1 + np.exp(-x))
        for t in range(W):
            x = np.r_[p["emb.weight"][prev], t / 32]; gi = np.split(p["gru.weight_ih_l0"] @ x + p["gru.bias_ih_l0"], 3); gh = np.split(p["gru.weight_hh_l0"] @ h + p["gru.bias_hh_l0"], 3)
            rr, zz = sg(gi[0] + gh[0]), sg(gi[1] + gh[1]); h = (1 - zz) * np.tanh(gi[2] + rr * gh[2]) + zz * h; lg = p["out.weight"] @ h + p["out.bias"]
            if t < MINL: lg[END] = -1e9
            q = np.exp(lg - lg.max()); c = r.categorical(q / q.sum()) if hasattr(r, "categorical") else int(r.choice(65, p=q / q.sum())); u = r.random()
            if c == END: break
            out.append(0.0 if c == 0 else 1.0 if c == 63 else (c - 1 + u) / 62); prev = c
        return np.array(out)
if __name__ == "__main__":
    EP = int(sys.argv[1]) if len(sys.argv) > 1 else 30; dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); rng = np.random.default_rng(0)
    z = np.load("data/blink_events.npz"); m = z["split"] == 0; w, L, pid = z["w"][m], z["len"][m], z["pid"][m]
    people = rng.permutation(sorted(set(pid))); stop = np.isin(pid, people[:len(people) // 10])
    Y = tok(w); Y[np.arange(W)[None] == L[:, None]] = END; M = np.arange(W)[None] <= L[:, None]; X = np.concatenate([np.full((len(Y), 1), BOS), np.where(Y[:, :-1] == END, 0, Y[:, :-1])], 1)
    X, Y, M = (torch.tensor(a, device=dev) for a in (X, Y, M)); tr, es = (torch.tensor(np.where(k)[0], device=dev) for k in (~stop, stop))
    net = BlinkGen().to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP * (len(tr) // 256)); best = (1e9, None); t0 = time.time()
    print("blinks train", len(tr), "early-stop", len(es), "parameters", sum(p.numel() for p in net.parameters()), flush=True)
    def nll(i): lg, _ = net(X[i]); l = F.cross_entropy(lg.transpose(1, 2), Y[i], reduction="none") * M[i]; return l.sum() / len(i)
    for ep in range(EP):
        net.train(); tot = 0; pm = tr[torch.randperm(len(tr), device=dev)]
        for k in range(len(tr) // 256): l = nll(pm[k * 256:(k + 1) * 256]); opt.zero_grad(); (l / 12).backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); tot += l.item()
        net.eval()
        with torch.no_grad(): v = float(np.mean([nll(e).item() for e in es.split(512)]))
        if v < best[0]: best = (v, {k: p.detach().cpu().clone() for k, p in net.state_dict().items()}, ep)
        print(f"ep {ep} NLL per blink: train {tot / (len(tr) // 256):.3f} early-stop {v:.3f} {time.time() - t0:.0f}s", flush=True)
    torch.save(dict(sd=best[1], epoch=best[2], nll=best[0]), "data/blink_gen.pt"); print("saved data/blink_gen.pt, epoch", best[2], "NLL", round(best[0], 3))
