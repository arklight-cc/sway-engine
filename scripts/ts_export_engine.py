"""Export everything the engines need besides Omnilingual, and reference outputs to test the TypeScript port.
usage: python -I scripts/ts_export_engine.py <out_dir>
  <out_dir>/engine.json  constants, small tables, the settings (rt_core.STD); "tensors" maps name -> [offset (floats), shape]
  <out_dir>/engine.bin   float32 tensors: prior.*, vq.<HB|FC>.*, hazard.*, mouth.*, blink.* = torch state_dict entries (layouts as torch);
                         opca.*, emo.*, smile.*, st.*, eye.*, prof.<self|default>.* = the sklearn / numpy pieces;
                         ref.<net>.<in|out>.<i> = random inputs and torch CPU fp32 outputs per net
"""
import sys, os, json, numpy as np
OUTD = sys.argv[1]
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import rt_core as R, tags as TG
from vq8_lib import NL, NA, AWIN, GROUPS, CHN, NX, POSE, HB, FC
from train_mouth_head import MouthHead

M = R.Models(live=False); cpu = lambda m: m.to("cpu").float().eval()
T = {}; J = {}
def put(name, a): T[name] = np.ascontiguousarray(np.asarray(a, np.float32))
def sd(prefix, mod):
    for k, v in mod.state_dict().items(): put(f"{prefix}.{k}", v.detach().cpu().float().numpy())
torch.manual_seed(0); rng = np.random.default_rng(0)

# ---- networks ----
nets = {"prior": cpu(M.net)}
for n, m in nets.items(): sd(n, m)
for G, _, _ in GROUPS: sd(f"vq.{G}", cpu(M.nets[G]))
hz = cpu(M.hz); sd("hazard", hz)
mh = MouthHead(); mh.load_state_dict(torch.load(os.environ["MOUTH_HEAD"], weights_only=True)["sd"]); mh = cpu(mh); sd("mouth", mh)
J["nets"] = {n: dict(K1=m.K1, K2=m.K2, h=m.gru.hidden_size, layers=m.gru.num_layers, npose=m.pose.in_features, sv=True,
                     bott=m.projS[1].out_features) for n, m in nets.items()}

# ---- references (random inputs, torch CPU fp32) ----
def ref(name, ins, outs):
    for i, x in enumerate(ins): put(f"ref.{name}.in.{i}", x.numpy() if torch.is_tensor(x) else x)
    for i, y in enumerate(outs): put(f"ref.{name}.out.{i}", y.detach().numpy())
W = AWIN[1] - AWIN[0]; D = 2 * 558 + 2
with torch.no_grad():
    for n, net in nets.items():
        hdim = net.gru.hidden_size
        x = [torch.randn(1, 1, W, D), torch.randn(1, 1, net.pose.in_features), torch.randint(0, net.K1 + 1, (1, 1, NL)), torch.randint(0, net.K2 + 1, (1, 1, NL)),
             torch.randint(0, NA + 1, (1, 1)), torch.randint(0, NA + 1, (1, 1)), torch.randn(2, 1, hdim) * 0.5]
        y, h2 = net.trunk(*x)
        amps = [net.ha1(y), net.ha2(y)]
        ref(f"{n}.trunk", [v.float() for v in x], [y, h2] + amps)
        for grp in range(1, 3):
            K = [net.K1, net.K2][grp - 1]; codes = [torch.randint(0, K, (1, 1)) for _ in range(NL - 1)]
            for l in range(NL): ref(f"{n}.level{grp}.{l}", [y, torch.stack([c.float() for c in codes[:max(l, 1)]], -1)], [net.level(y, grp, l, codes[:l])])
    for G, ch, _ in GROUPS:
        v = cpu(M.nets[G]); r = M.tok[G]; codes = torch.randint(0, r["K"], (1, NL)); v0 = torch.randn(1, len(r["ch"])); lg = torch.randn(1) * 0.3
        ref(f"vq.{G}", [codes.float(), v0, lg], [v.decode(v.codes_to_z(codes), v0, lg)])
    hin = [torch.randn(1, 1, 110) for _ in range(4)] + [torch.rand(1, 1, 2), torch.rand(1, 1, 2), torch.randn(1, 1, 128) * 0.5]
    lg_, h_ = hz(*hin[:6], hin[6]); ref("hazard", hin, [lg_, h_])
    xm = torch.randn(1, 37, 1024); ref("mouth", [xm], [mh(xm)])

# ---- sklearn / numpy pieces ----
put("opca.mean", M.opca.mean_); put("opca.components", M.opca.components_); assert not M.opca.whiten
put("st.mu46", M.st[0]); put("st.sd46", M.st[1])
e = M.emo; put("emo.mu", e["mu"]); put("emo.sd", e["sd"]); put("emo.pca.mean", e["pca"].mean_); put("emo.pca.components", e["pca"].components_)
put("emo.lr.coef", e["lr"].coef_); put("emo.lr.intercept", e["lr"].intercept_); assert not e["pca"].whiten
Xe = rng.standard_normal((3, 2048)).astype(np.float32); put("ref.emo.in.0", Xe)
put("ref.emo.out.0", e["lr"].predict_proba(e["pca"].transform((Xe - e["mu"]) / e["sd"])))      # checks that predict_proba = softmax here
Xo = rng.standard_normal((3, 1024)).astype(np.float32); put("ref.opca.in.0", Xo); put("ref.opca.out.0", M.opca.transform(Xo))
S = M.SRd; put("smile.mu", S["mu"]); put("smile.sd", S["sd"]); put("smile.coef", S["coef"])
put("R_", M.R_)
EY = M.EY; put("eye.ridge_coef", EY["ridge_coef"]); put("eye.mu", EY["mu"]); put("eye.sd", EY["sd"])
put("eye.Lq3", np.stack([np.asarray(M.EQ["Lq3"][i]) for i in range(3)])); put("eye.T3", np.stack([np.asarray(M.EQ["T3"][i]) for i in range(3)]))
for k, v in torch.load(os.environ["BLINK_GEN"], weights_only=True)["sd"].items(): put(f"blink.{k}", v.numpy())
for G, ch, _ in GROUPS:
    r = M.tok[G]; put(f"tok.{G}.cen", r["cen"].cpu().numpy()); put(f"tok.{G}.sdv", r["sdv"]); put(f"tok.{G}.sdx", r["sdx"])
put("psd", M.psd); put("vsd", M.vsd)
put("lo", R.lo); put("hi", R.hi); put("EXTRA", R.EXTRA); put("GB", R.GB)
for nm, p in (("self", "data/rt/prof_self.npz"), ("default", "data/rt/prof_default.npz")):
    d = dict(np.load(p))
    for k in ("mu", "sd", "zmu", "zsd"): put(f"prof.{nm}.{k}", d[k])
    J.setdefault("prof", {})[nm] = dict(q0=float(d["q0"]) if "q0" in d else None, q1=float(d["q1"]) if "q1" in d else None)

J.update(dict(
    std=R.STD, NX=NX, NL=NL, NA=NA, CHN=CHN, AWIN=list(AWIN), POSE=POSE, HB=HB, FC=FC,
    groups=[dict(name=G, ch=[int(c) for c in M.tok[G]["ch"]], K=int(M.tok[G]["K"])) for G, _, _ in GROUPS],
    noprev=bool(M.pr.get("noprev")), omask_lead=M.omask_lead, emo_WIN=int(e["WIN"]), smile_b=float(S["b"]),
    eye=dict(ridge_icpt=float(EY["ridge_icpt"]), res_std=float(EY["res_std"]), lib_len=[], gen=True),
    face_eff=M.face_eff, tag_lv=M.tag_lv, mouth_eff=M.mouth_eff, EMS=TG.EMS, ALIAS=TG.ALIAS,
    k=dict(BLK=R.BLK, LC=R.LC, RC=R.RC, SMILE_PULL=R.SMILE_PULL, SMILE_GAIN=R.SMILE_GAIN, EMO_GAIN=R.EMO_GAIN, EMO_K=R.EMO_K, IDLE=R.IDLE, IR=R.IR, IGM=R.IGM, IDLE_STEP=R.IDLE_STEP,
           HEAD_KX=R.HEAD_KX, HEAD_KY=R.HEAD_KY, HLIM=R.HLIM, TILT_K=R.TILT_K, TLIM=R.TLIM, GVMAX=R.GVMAX, GLIM=R.GLIM, BLO=R.BLO, GTC2=R.GTC2, GTC=R.GTC, GDZ=R.GDZ,
           CLOSE_P=R.CLOSE_P, BMIN=R.BMIN, BSC=R.BSC, EYE_STATE=R.EYE_STATE, EYE_HP=R.EYE_HP, EYE_HPTAU=R.EYE_HPTAU, EYE_TAU=R.EYE_TAU, EYE_NPC=R.EYE_NPC,
           VOWEL2=R.VOWEL2, MOUTH_PSHIFT=R.MOUTH_PSHIFT, MOUTH_J0=R.MOUTH_J0, MOUTH_JK=R.MOUTH_JK, VOWEL_OPEN_K=R.VOWEL_OPEN_K, MOUTH_PK=R.MOUTH_PK,
           BROW_K=R.BROW_K, BROW_NOY=R.BROW_NOY, BROW_LID=R.BROW_LID, OMASK=R.OMASK,
           TAG_ON=float(os.environ.get("TAG_ON", "0.6")), TAG_HOLD=float(os.environ.get("TAG_HOLD", "1.0")), TAG_OFF=float(os.environ.get("TAG_OFF", "0.8")),
           TAG_FACE_K=float(os.environ.get("TAG_FACE_K", "1")), TAG_BROW_K=float(os.environ.get("TAG_BROW_K", "12")), TAG_MOUTH_K=float(os.environ.get("TAG_MOUTH_K", "40"))),
))
os.makedirs(OUTD, exist_ok=True); off = 0; idx = {}
with open(os.path.join(OUTD, "engine.bin"), "wb") as f:
    for n, a in T.items(): idx[n] = [off, list(a.shape)]; f.write(a.tobytes()); off += a.size
J["tensors"] = idx
json.dump(J, open(os.path.join(OUTD, "engine.json"), "w"), indent=0, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
print(OUTD, len(T), "tensors", round(off * 4 / 2 ** 20, 1), "MB")
