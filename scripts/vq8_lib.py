"""Motion as ~1 s trajectory chunks: tokenizer (gain-shape residual VQ) + audio -> token prior. Shared code: data loading, chunks, networks."""
import glob, os, pickle, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
CHN = 12                       # frames per chunk (0.96 s); 3 sub-samples/frame -> 36 points
HB = [0, 1, 2, 7, 8, 9]        # head yaw, pitch (+ = up), roll; body yaw, pitch (+ = forward / down), roll (deg)
FC = [3, 4, 6, 10, 11, 12, 13] # gaze x, y; combined brow; smile; inner brow raise, outer brow raise, brow lower (channel 5 = eye open is made by the eye models)
NX = 14; TOKF = "data/vq8_tok_brow3.pt"
GROUPS = [("HB", HB, "vHB"), ("FC", FC, "vFC")]
POSE = HB + FC                 # channels fed to the prior as pose
AWIN = (-12, 6)                # audio window relative to chunk start (frames): 1 s of past + 0.48 s into the chunk
EYE_NPC = 16                   # audio input of the blink-time model: prosody 46 + the first 16 components
OMNI = "data/feats_new/omni12_seamless"
def hand_stats(): z = np.load("data/hand_stats.npz"); return z["mu"], z["sd"]
def omni_pca(path="data/omni_pca512.pkl"):
    """Omnilingual W2V 300M layer 12 (1024) -> per-stream z-score -> PCA 512, fitted on the train streams"""
    if os.path.exists(path): return pickle.load(open(path, "rb"))
    from sklearn.decomposition import PCA
    X = []
    for f in sorted(glob.glob("data/ds_train/*.npz")):
        o = np.load(f)
        for s in "AB": z = np.load(f"{OMNI}/{str(o[s + '_id'])}.npy").astype(np.float32); X.append(((z - z.mean(0)) / (z.std(0) + 1e-6))[::4])
    pca = PCA(512, random_state=0).fit(np.concatenate(X)); pickle.dump(pca, open(path, "wb")); return pca
def omni_feats(hand, om, opca, st):
    """audio input [n,558] fp16: hand 46 (global norm) + Omnilingual per-stream z -> PCA 512 -> per-stream z; length padded / cut to the hand grid"""
    n = len(hand); om = om[:n].astype(np.float32)
    if len(om) < n: om = np.concatenate([om, np.repeat(om[-1:], n - len(om), 0)])
    z = opca.transform((om - om.mean(0)) / (om.std(0) + 1e-6)); z = (z - z.mean(0)) / (z.std(0) + 1e-6); h = (hand - st[0]) / st[1]
    return np.concatenate([h, z], 1).astype(np.float16)
def load_streams(split):
    """list of streams {a [n,558] audio input, a_eye [n,110] input of the blink-time model, vs, vo own / other voice activity, x [n*3,14] motion, okf, okb, key, who}; pairs follow each other (A, B)"""
    st = hand_stats(); opca = omni_pca(); out = []
    for f in sorted(glob.glob(f"data/tgt3_{split}/*.npz")):
        t = np.load(f); o = np.load(f"data/ds_{split}/{os.path.basename(f)}")
        for s, p in (("A", "B"), ("B", "A")):
            a = omni_feats(o[f"{s}_hand"], np.load(f"{OMNI}/{str(o[s + '_id'])}.npy"), opca, st); ae = a[:, :110].astype(np.float32); ae[:, 46 + EYE_NPC:] = 0
            out.append(dict(a=a, a_eye=ae, vs=t[f"{s}_vad"], vo=t[f"{p}_vad"], x=t[f"{s}_sub"].reshape(-1, NX).astype(np.float32), okf=t[f"{s}_ok"], okb=t[f"{s}_ok_b"], key=os.path.basename(f)[:-4], who=s))
    return out
def chunks(sm, p):
    """chunk starts for phase p -> dict(f0, xs start position, traj [N,36,NX], v0 [N,NX] start speed, vHB, vFC valid)"""
    n = len(sm["okf"]); f0 = np.arange(p + CHN, n - CHN + 1 - 0, CHN); f0 = f0[f0 + CHN <= n]; base = 3 * f0 - 1
    x = sm["x"]; traj = x[base[:, None] + np.arange(1, 37)[None]] - x[base][:, None]; v0 = x[base] - x[base - 1]
    win = f0[:, None] + np.arange(-1, CHN)[None]; of = sm["okf"][win].all(1); ob = sm["okb"][win].all(1)
    return dict(f0=f0, xs=x[base], traj=traj, v0=v0, vHB=of & ob, vFC=of)
NA = 16     # amplitude (gain) bins
NL = 4     # residual VQ levels
class VQ(nn.Module):
    """residual VQ (NL levels) over the unit-rms SHAPE; encoder/decoder also see v0 and log-gain"""
    def __init__(self, cg, K, d=64, L=NL):
        super().__init__(); self.cg, self.K, self.d, self.L = cg, K, d, L
        self.enc = nn.Sequential(nn.Conv1d(cg, 64, 5, 2, 2), nn.GELU(), nn.Conv1d(64, 128, 5, 2, 2), nn.GELU()); self.to_z = nn.Linear(128 * 9 + cg + 1, d)
        self.cbs = nn.ParameterList([nn.Parameter(torch.randn(K, d) * (0.5 if l == 0 else 0.2)) for l in range(L)])
        self.from_z = nn.Linear(d + cg + 1, 128 * 9); self.dec = nn.Sequential(nn.ConvTranspose1d(128, 64, 4, 2, 1), nn.GELU(), nn.ConvTranspose1d(64, cg, 4, 2, 1))
    def encode(self, sh, v0, lg): h = self.enc(sh.transpose(1, 2)).flatten(1); return self.to_z(torch.cat([h, v0, lg[:, None]], -1))
    def quant(self, z):
        res, zq, idx, loss = z, 0, [], 0
        for cb in self.cbs:
            i = torch.cdist(res, cb).argmin(1); q = cb[i]; loss = loss + F.mse_loss(q, res.detach()) + 0.25 * F.mse_loss(res, q.detach()); zq = zq + q; res = res - q.detach(); idx.append(i)
        return torch.stack(idx, 1), zq, loss
    def codes_to_z(self, idx): return sum(self.cbs[l][idx[:, l]] for l in range(self.L))
    def decode(self, zq, v0, lg): return self.dec(self.from_z(torch.cat([zq, v0, lg[:, None]], -1)).view(-1, 128, 9)).transpose(1, 2)
    def forward(self, sh, v0, lg):
        z = self.encode(sh, v0, lg); idx, zq, vql = self.quant(z); zq = z + (zq - z).detach(); return self.decode(zq, v0, lg), idx, vql, z
def gain_of(Xn): return (Xn ** 2).mean((1, 2)).sqrt().clamp(min=0.03)       # Xn [N,36,cg] normalised relative trajectory
class Prior(nn.Module):
    """chunk prior: for each group (HB, FC) a gain token and NL hierarchical shape-code levels (level l conditioned on the codes already chosen in this chunk)"""
    def __init__(self, K1, K2, h=384, p=0.2, bott=64, pin=0.3, sdim=512):
        super().__init__(); self.K1, self.K2 = K1, K2; W = AWIN[1] - AWIN[0]
        self.projS = nn.Sequential(nn.Dropout(pin), nn.Linear(sdim, bott), nn.LayerNorm(bott)); self.projO = nn.Sequential(nn.Dropout(pin), nn.Linear(sdim, bott), nn.LayerNorm(bott))      # Omnilingual 512 -> bottleneck (own / other voice)
        self.f1 = nn.Sequential(nn.Linear(2 * (46 + bott) + 2, 128), nn.GELU()); self.conv = nn.Sequential(nn.Conv1d(128, 128, 3, padding=1), nn.GELU())
        self.f2 = nn.Sequential(nn.Linear(W * 128, 256), nn.GELU(), nn.Dropout(p)); self.pose = nn.Linear(2 * len(POSE), 64)
        self.pe1 = nn.ModuleList([nn.Embedding(K1 + 1, 32) for _ in range(NL)]); self.pe2 = nn.ModuleList([nn.Embedding(K2 + 1, 32) for _ in range(NL)]); self.ea1 = nn.Embedding(NA + 1, 16); self.ea2 = nn.Embedding(NA + 1, 16)
        self.gru = nn.GRU(256 + 64 + 32 + 32 + 16, h, 2, batch_first=True, dropout=p)
        self.ce1 = nn.ModuleList([nn.Embedding(K1, 64) for _ in range(NL - 1)]); self.ce2 = nn.ModuleList([nn.Embedding(K2, 64) for _ in range(NL - 1)])
        self.hd1 = nn.ModuleList([nn.Linear(h + 64, K1) for _ in range(NL)]); self.hd2 = nn.ModuleList([nn.Linear(h + 64, K2) for _ in range(NL)]); self.ha1 = nn.Linear(h, NA); self.ha2 = nn.Linear(h, NA)
    def trunk(self, aw, pose, t1, t2, a1, a2, h=None):          # t1 [B,M,NL] previous chunk's codes (K = unknown)
        B, M, W, _ = aw.shape
        D = (aw.shape[-1] - 2) // 2; aw = torch.cat([aw[..., :46], self.projS(aw[..., 46:D]), aw[..., D:D + 46], self.projO(aw[..., D + 46:2 * D]), aw[..., 2 * D:]], -1)
        x = self.f1(aw.view(B * M, W, -1)); x = self.conv(x.transpose(1, 2)).flatten(1); x = self.f2(x).view(B, M, -1)
        e1 = sum(self.pe1[l](t1[..., l]) for l in range(NL)); e2 = sum(self.pe2[l](t2[..., l]) for l in range(NL))
        return self.gru(torch.cat([x, self.pose(pose), e1, e2, self.ea1(a1) + self.ea2(a2)], -1), h)
    def level(self, y, grp, l, cur):      # cur: list of chosen codes [B,M] for levels < l
        ce, hd = (self.ce1, self.hd1) if grp == 1 else (self.ce2, self.hd2)
        cond = sum(ce[j](cur[j]) for j in range(l)) if l else torch.zeros(*y.shape[:2], 64, device=y.device)
        return hd[l](torch.cat([y, cond], -1))
    def forward(self, aw, pose, t1, t2, a1, a2, c1, c2, h=None):  # c1,c2 [B,M,NL] current-chunk true codes (teacher forcing, clamped for invalid)
        y, h = self.trunk(aw, pose, t1, t2, a1, a2, h)
        L1 = [self.level(y, 1, l, [c1[..., j] for j in range(l)]) for l in range(NL)]; L2 = [self.level(y, 2, l, [c2[..., j] for j in range(l)]) for l in range(NL)]
        return L1, L2, self.ha1(y), self.ha2(y), h


def live_other_mask(f0, idx, lead=0.15):
    """What the real-time engine knows of the OTHER voice when chunk f0 is generated (now = 0.08*f0 - lead).
    f0 [..] chunk starts, idx [.., W] window frames. returns (mel_ok, full_ok, hold): mel/energy columns 0..42 exact when
    0.08k + 0.0925 <= now; pitch columns 43..45 and Omni only when final (0.08k + 0.672 <= now and Omni block end + 0.5 s <= now);
    the other's VAD after frame `hold` repeats the value at `hold` (the last state known now)."""
    f0 = np.asarray(f0)[..., None]; k = np.asarray(idx); now = 0.08 * f0 - lead
    mel_ok = 0.08 * k + 0.0925 <= now + 1e-9
    full_ok = (0.08 * k + 0.672 <= now + 1e-9) & ((k // 5 + 1) * 0.4 + 0.501 <= now + 1e-9)
    hold = np.floor(now / 0.08 + 1e-9).astype(int) - 1
    return mel_ok, full_ok, hold
