"""Mouth-shape regression head on Omnilingual W2V 300M layer 12 (20 ms), trained on Seamless Interaction (data/mouth_seam, build_mouth_seam.py).
Targets z-scored per speaker over that speaker's valid frames; loss only where tracking is valid. funnel and close are not trained
(LipFunneler / LipPressor are nearly constant in Seamless). Best step by the validation r of jawOpen and pucker, the two channels the engine uses.
LN -> Linear 1024->H -> GELU -> Conv k=5 (+40 ms look-ahead) -> GELU -> Linear H->8.
usage: python -I scripts/train_mouth_head.py [out.pt] [steps]      default data/mouth_head_seam.pt 8000"""
import sys, glob, numpy as np, torch, torch.nn as nn
NAMES = ["jawOpen", "pucker", "funnel", "smile", "stretch", "lowerDown", "upperUp", "close"]; NC = len(NAMES)
CW = np.array([0 if n in ("funnel", "close") else 1 for n in NAMES], np.float32)      # loss weight per channel


class MouthHead(nn.Module):
    def __init__(s, H=192):
        super().__init__(); s.ln = nn.LayerNorm(1024); s.a = nn.Linear(1024, H); s.c = nn.Conv1d(H, H, 5, padding=2); s.o = nn.Linear(H, NC); s.dp = nn.Dropout(0.2)

    def forward(s, x):
        h = s.dp(nn.functional.gelu(s.a(s.ln(x)))); h = nn.functional.gelu(s.c(h.transpose(1, 2)).transpose(1, 2)); return s.o(s.dp(h))


def load(sp):
    """X f16 [N,1024] (preallocated, no 2x peak), Y f32 [N,8] z-scored, M valid, S stream id"""
    items = []; by = {}
    for f in sorted(glob.glob(f"data/mouth_seam/{sp}/*.npz")):
        t = np.load(f)
        if t["m"].sum() >= 500: by.setdefault(str(t["spk"]), []).append((f, t["Y"], t["m"]))      # skip streams with <10 s of valid tracking
    for lst in by.values():
        A = np.concatenate([y[m] for _, y, m in lst]); mu, sd = A.mean(0), A.std(0) + 1e-4
        for f, y, m in lst: items.append((f, ((y - mu) / sd) * CW, m))
    N = sum(len(y) for _, y, _ in items); X = np.empty((N, 1024), np.float16); Y = np.empty((N, NC), np.float32); M = np.empty(N, bool); S = np.empty(N, np.int64); o = 0
    for i, (f, y, m) in enumerate(items): n = len(y); X[o:o + n] = np.load(f)["X"]; Y[o:o + n] = y; M[o:o + n] = m; S[o:o + n] = i; o += n
    return X, Y, M, S


@torch.no_grad()
def predict(m, X, S, dev):
    m.eval(); P = np.zeros((len(X), NC), np.float32); b = np.r_[0, np.nonzero(np.diff(S))[0] + 1, len(S)]
    for i in range(len(b) - 1):
        for s0 in range(b[i], b[i + 1], 6000):
            e0 = min(s0 + 6000, b[i + 1]); P[s0:e0] = m(torch.from_numpy(X[s0:e0].astype(np.float32))[None].to(dev))[0].cpu().numpy()
    m.train(); return P


def corr(P, Y, M):
    with np.errstate(all="ignore"): return [float(np.corrcoef(P[M, c], Y[M, c])[0, 1]) for c in range(NC)]


if __name__ == "__main__":
    outp = sys.argv[1] if len(sys.argv) > 1 else "data/mouth_head_seam.pt"; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 8000; dev = "cuda"; torch.manual_seed(0); np.random.seed(0)
    Xt, Yt, Mt, St = load("train"); Xv, Yv, Mv, Sv = load("val"); print("frames train", len(Xt), "val", len(Xv), flush=True)
    T = 64; starts = np.nonzero(np.r_[St[T - 1:] == St[:len(St) - T + 1], np.zeros(T - 1, bool)])[0]; cw = torch.from_numpy(CW).to(dev)
    m = MouthHead().to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=0.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    best = (-9, None)
    for it in range(1, steps + 1):
        idx = np.random.choice(starts, 256)[:, None] + np.arange(T)
        x = torch.from_numpy(Xt[idx]).to(dev).float(); y = torch.from_numpy(Yt[idx]).to(dev); mk = torch.from_numpy(Mt[idx]).to(dev)
        loss = (((m(x) - y) ** 2) * cw).sum(-1)[mk].mean() / cw.sum(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if it % 1000 == 0:
            cs = corr(predict(m, Xv, Sv, dev), Yv, Mv); score = np.mean(cs[:2]); print(f"{it} loss {loss.item():.3f} val r", dict(zip(NAMES, np.round(cs, 2).tolist())), flush=True)
            if score > best[0]: best = (score, {k: v.cpu().clone() for k, v in m.state_dict().items()}, it)
    torch.save({"sd": best[1], "names": NAMES}, outp); print("best step", best[2], "score %.3f" % best[0], outp)
