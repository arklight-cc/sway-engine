"""The real-time engine in Python: the reference that the Rust and TypeScript engines are checked against, and the place where the released
settings live (STD below; environment variables of the same name override them). Description: docs/TRAINING.md.

Time base: engine clock t (s) = audio time; 80 ms frame k = [0.08k, 0.08(k+1)); output sample i at t = i / 37.5 (3 per frame).
Two voices: 's' = the avatar's own voice (clips placed at their playback start, zeros elsewhere), 'o' = the other person (live, known
up to the newest audio).  Audio that is not known yet is treated as silence (zeros); features that used such audio are provisional
and are recomputed when the audio arrives.  Per call:
  chunk f0 (0.96 s, frames f0..f0+11) is sampled from the prior when frame f0-1 is emitted (window: 1 s past + 0.48 s ahead);
  each frame is finished (tag face shift, gaze filters, eyes / blinks, mouth, output channels) when it is emitted;
  frames are emitted up to now + lead_out."""
import os, sys, json, pickle, math, warnings, numpy as np, torch, librosa
STD = dict(GAIN_BOOST="1.06", EXTRA_SCALE="0.7", GB_GAZE="0.65", GB_BROW="1.0", GAZE_TC="0.1", GAZE_DZ="0.03", TILT_K="1.5", HEAD_KX="1.2", HEAD_KY="1.4",
           PRIOR="more_omni_brow3_om3.pt", OMASK="1", EYES="data/eyes9_omni16.pt", EYE_NPC="16", SMILE_PULL="0.8", EMO_GAIN="1", EMO_K="1",
           IDLE_FIX="1", VOWEL="2", MOUTH_HEAD="data/mouth_head_seam.pt", BLINK_GEN="data/blink_gen.pt")      # the released settings
for _k, _v in STD.items(): os.environ.setdefault(_k, _v)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from vq8_lib import *
import tags as _tags
from eyes9_lib import Hazard
from rt_pyin import PyinCore, StreamPyin
warnings.filterwarnings("ignore", message="Mean of empty slice"); warnings.filterwarnings("ignore", category=RuntimeWarning)
E = os.environ.get; SR = 16000; FR = 0.08; FPS = 37.5; dev = "cuda" if torch.cuda.is_available() else "cpu"
BLK, LC, RC = 0.4, 4.0, 0.5
# ---------------- constants ----------------
lo = np.array([-30, -30, -30, -1, -1, 0, -1, -30, -30, -30, 0], np.float32); hi = np.array([30, 30, 30, 1, 1, 1, 1, 30, 30, 30, 1.5], np.float32)
lo = np.concatenate([lo, np.full(3, -0.3, np.float32)]); hi = np.concatenate([hi, np.full(3, 3.0, np.float32)])
EXTRA = np.zeros(NX, np.float32); EXTRA[[0, 1, 2, 7, 8, 9]] = np.array([-0.23, -0.15, -0.14, -0.30, -0.30, -0.28]) * float(E("EXTRA_SCALE", "1"))
GB = np.ones(NX, np.float32); GB[[0, 1, 2, 7, 8, 9]] = float(E("GAIN_BOOST", "1")); GB[[3, 4]] = float(E("GB_GAZE", "1")); GB[6] = float(E("GB_BROW", "1")); GB[10] = float(E("GB_SMILE", "1"))
SMILE_PULL, SMILE_GAIN = float(E("SMILE_PULL", "0.8")), float(E("SMILE_GAIN", "2"))
EMO_GAIN, EMO_K = E("EMO_GAIN") == "1", float(E("EMO_K", "1"))
IDLE, IR, IGM, IDLE_STEP = E("IDLE_FIX") == "1", float(E("IDLE_RATIO", "1.15")), float(E("IDLE_GMAX", "4")), float(E("IDLE_STEP", "0.5"))
HEAD_KX, HEAD_KY, HLIM = float(E("HEAD_KX", "1")), float(E("HEAD_KY", "1")), float(E("HEAD_LIM", "28")); TILT_K, TLIM = float(E("TILT_K", "1")), float(E("TILT_LIM", "24"))
GVMAX, GLIM, BLO = float(E("GAZE_VMAX", "1.5")), float(E("GAZE_LIM", "0.55")), float(E("BROW_LO", "0.8")); GTC2 = float(E("GAZE_TC2", "0.15")); GTC, GDZ = float(E("GAZE_TC", "0.1")), float(E("GAZE_DZ", "0.03"))
CLOSE_P, BMIN, BSC = float(E("BLINK_FULL", "0.95")), int(E("BLINK_MIN", "13")), float(E("BLINK_SCALE", "1.8"))
EYE_STATE, EYE_HP, EYE_HPTAU, EYE_TAU, EYE_NPC = E("EYE_STATE", "1"), float(E("EYE_HP", "0.5")), float(E("EYE_HPTAU", "1.5")), float(E("EYE_TAU", "1.0")), int(E("EYE_NPC", "64"))
VOWEL2 = E("VOWEL") == "2"; MOUTH_PSHIFT, MOUTH_J0, MOUTH_JK, VOWEL_OPEN_K, MOUTH_PK = float(E("MOUTH_PSHIFT", "0")), float(E("MOUTH_J0", "0.55")), float(E("MOUTH_JK", "1.2")), float(E("VOWEL_OPEN_K", "1.3")), float(E("MOUTH_PK", "0.4"))
BROW_K, BROW_NOY, BROW_LID = float(E("BROW_K", "1")), E("BROW_NOY") == "1", float(E("BROW_LID", "0"))
MELB = librosa.filters.mel(sr=16000, n_fft=400, n_mels=40)
OMASK = E("OMASK") == "1"      # the other voice masked exactly as in training (vq8_lib.live_other_mask)
SHARED_RNG = E("RT_RNG") == "shared"      # equivalence mode with the TypeScript engine (ts/src/rng.ts): every random draw from one small PRNG
RT_OMNI = E("RT_OMNI")      # "ggml": Omni from the resident GGML process (ggml/omni_ggml.cpp serve, normalised in-process), as the TypeScript engine


class OmniGGML:
    """client of omni_ggml serve (protocol: top of ggml/omni_ggml.cpp): encode(raw [B,T] float32) -> [B,F,1024] float32, window normalisation done by the process"""
    def __init__(s):
        import subprocess, struct; s.st = struct
        exe = E("OMNI_EXE", "data/build/omni_ggml/Release/omni_ggml.exe"); gg = E("OMNI_GGUF", "data/gguf/omni12_f16.gguf")
        s.p = subprocess.Popen([exe, "serve", gg, E("OMNI_DEV", "Vulkan0")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL); s._read()
    def _read(s):
        h = s.p.stdout.read(20); mg, st, B, F, us = s.st.unpack("<5I", h)
        if st == 0: return np.frombuffer(s.p.stdout.read(B * F * 4096), "<f4").reshape(B, F, 1024) if B else None
        n = s.st.unpack("<I", s.p.stdout.read(4))[0]; raise RuntimeError("omni_ggml: " + s.p.stdout.read(n).decode())
    def encode(s, x):
        x = np.ascontiguousarray(x, "<f4"); s.p.stdin.write(s.st.pack("<5I", 0x494E4D4F, 1, 1, x.shape[0], x.shape[1]) + x.tobytes()); s.p.stdin.flush(); return s._read()


class Mulberry:
    """mulberry32, the same numbers as ts/src/rng.ts; methods named like numpy's Generator where they replace one"""
    def __init__(s, seed): s.a = int(seed) & 0xFFFFFFFF
    def u(s):
        M_ = 0xFFFFFFFF; s.a = (s.a + 0x6D2B79F5) & M_; a = s.a
        t = ((a ^ (a >> 15)) * (a | 1)) & M_; t = ((t + (((t ^ (t >> 7)) * (t | 61)) & M_)) & M_) ^ t
        return ((t ^ (t >> 14)) & M_) / 4294967296.0
    def random(s): return s.u()
    def integers(s, n): return int(s.u() * n)
    def uniform(s, a, b): return a + (b - a) * s.u()
    def normal(s): u1 = 1.0 - s.u(); u2 = s.u(); return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    def choice(s, xs): return xs[int(s.u() * len(xs))]
    def categorical(s, p):
        """index drawn from probabilities p (float64): the first index whose cumulative sum exceeds u"""
        u = s.u(); c = 0.0
        for i, v in enumerate(p):
            c += float(v)
            if u < c: return i
        return len(p) - 1


class Models:
    """all weights, loaded once per process (~1 GB GPU with Omni)"""
    def __init__(s, live=True):
        s.tok = torch.load(TOKF, weights_only=False); pr = torch.load("data/" + E("PRIOR", "more_omni_brow3.pt"), weights_only=False); s.pr = pr; s.nets = {}
        for n, _, _ in GROUPS:
            r = s.tok[n]; v = VQ(len(r["ch"]), r["K"]).to(dev); v.load_state_dict(r["state"]); v.eval(); s.nets[n] = v
        s.net = Prior(pr["K1"], pr["K2"], h=pr["h"], bott=pr["bott"]).to(dev); s.net.load_state_dict(pr["state"]); s.net.eval()
        s.K1, s.K2 = pr["K1"], pr["K2"]; s.psd, s.vsd = pr["psd"], pr["vsd"]
        s.omask_lead = pr["omask_lead"]      # the lead the prior was trained for
        s.st = hand_stats(); s.opca = omni_pca()
        s.SRd = pickle.load(open("data/smile_level_ridge_omni.pkl", "rb")); s.emo = pickle.load(open(E("EMO_CLF", "data/emo_clf_omni.pkl"), "rb"))
        G = json.load(open("data/emo_motion_gain.json")); EMs = ["neutral", "anger", "disgust", "fear", "happy", "sad", "surprise"]; s.R_ = np.ones((7, NX), np.float32)
        for i, e in enumerate(EMs[1:], 1): s.R_[i, [0, 1, 2]] = G[e]["head"]; s.R_[i, [7, 8, 9]] = G[e]["torso"]
        s.EY = torch.load(E("EYES"), weights_only=False); s.hz = Hazard().to(dev); s.hz.load_state_dict(s.EY["hazard"]); s.hz.eval()
        from blink_gen import NpGen; s.BG = NpGen(torch.load(E("BLINK_GEN"), weights_only=True)["sd"])
        s.EQ = torch.load("data/eyes9b.pt", weights_only=False)
        s.face_eff = json.load(open("data/emo_face_effect.json"))["shift_v8_units"]; s.tag_lv = json.load(open("data/tag_levels.json"))["thinking"]["mid_turn_pause"]; s.mouth_eff = json.load(open("data/emo_mouth_effect.json"))["frac_of_p99"]
        s.OM = s.MH = None; s.pyc = PyinCore(); s.OMG = OmniGGML() if RT_OMNI == "ggml" else None
        if live:
            from omni_w2v import load_omni
            from train_mouth_head import MouthHead
            s.OM = load_omni(dev); s.MH = MouthHead(); s.MH.load_state_dict(torch.load(E("MOUTH_HEAD"), weights_only=True)["sd"]); s.MH = s.MH.to(dev).eval()


class Audio:
    """one voice, 16 kHz. live=True ('o'): known up to the newest sample; live=False ('s'): clips written at their start, zeros elsewhere"""
    def __init__(s, live):
        s.live = live; s.base = 0; s.buf = np.zeros(0, np.float32); s.known = 0 if live else math.inf; s.hard = []      # hard: changed ranges (clip write / cut)
    def _grow(s, end):
        if end - s.base > len(s.buf): s.buf = np.concatenate([s.buf, np.zeros(end - s.base - len(s.buf) + SR * 10, np.float32)])
    def write(s, a, x):
        a = int(a); x = np.asarray(x, np.float32)
        if a < s.base: x = x[s.base - a:]; a = s.base
        if not len(x): return
        s._grow(a + len(x)); s.buf[a - s.base:a - s.base + len(x)] = x
        if s.live: s.known = max(s.known, a + len(x))
        else: s.hard.append((a, a + len(x)))
    def cut(s, a):
        a = max(int(a), s.base)
        if a - s.base < len(s.buf): s.buf[a - s.base:] = 0
        s.hard.append((a, 10 ** 15))
    def get(s, a, b):
        out = np.zeros(b - a, np.float32); lo_, hi_ = max(a, s.base), min(b, s.base + len(s.buf), s.known if s.live else b)
        if hi_ > lo_: out[lo_ - a:hi_ - a] = s.buf[lo_ - s.base:hi_ - s.base]
        return out
    def trim(s, keep):
        keep = int(keep)
        if keep > s.base + SR * 20:
            d = min(keep - s.base, len(s.buf)); s.buf = s.buf[d:]; s.base += d


class LiveFeat:
    """features of one voice computed from its Audio: Omni W2V L12 (0.4 s blocks, 4 s / 0.5 s context, as extract_omni_streams.py),
    hand-crafted 46 (as extract_handcrafted.py; pYIN via rt_pyin), mouth z (20 ms, mouth head)"""
    REF = int(0.4 * SR)      # a provisional block (computed before its audio was complete) is recomputed when >= 0.4 s more audio arrived
    def __init__(s, M, au, mouth=False, file_len=None):
        s.M, s.au, s.mouth, s.L = M, au, mouth, file_len; s.blocks = {}; s.melc = {}; s.mzc = {}; s.py = StreamPyin(M.pyc, lag=None if file_len else 500); s.settled = 0
        s.hc = {}; s.pc = {}; s.ep_at = -1; s.changed = False      # hc: final hand rows; pc: provisional values, dropped at each new epoch (>= 0.2 s more settled audio, or a clip write / cut)
        s.getf = lambda a, b: s.au.get(a, b)
    def set_now(s, now_smp):
        s.settled = min(s.au.known, now_smp) if s.L is None else math.inf; s.py.known = None if (s.L is not None or s.settled == math.inf) else int(s.ep_at if s.ep_at >= 0 else s.settled)
        s.changed = bool(s.au.hard) or (s.settled != math.inf and s.settled - s.ep_at >= 0.2 * SR) or (s.settled == math.inf and s.ep_at != math.inf)
        if s.changed: s.pc = {}; s.ep_at = s.settled
        if s.py.known is not None: s.py.known = int(s.ep_at)      # pYIN sees the audio as of this epoch (provisional forward reused within the epoch)
        for a, b in s.au.hard:
            for k in [k for k, v in s.blocks.items() if v["ia"] < b and v["ib"] > a]: del s.blocks[k]
            for k in [k for k in s.melc if 1280 * k - 200 < b and 1280 * k + 1280 + 200 > a]: del s.melc[k]
            for k in [k for k in s.hc if 1280 * k - 10000 < b and 1280 * k + 10000 > a]: del s.hc[k]
            for j in [j for j in s.mzc if 320 * j - int(4.5 * SR) < b and 320 * j + SR > a]: del s.mzc[j]
            for j in [j for j in s.py.lpc if 320 * j - 512 < b and 320 * j + 512 > a]: del s.py.lpc[j]
        s.au.hard = []
    def _valid(s, v): return v["ib"] <= v["kn"] or (s.au.known < v["ib"] and s.au.known - v["kn"] < s.REF)      # incomplete block: recomputed after 0.4 s more audio, and always once its whole window is known
    def _win(s, b):
        b0 = b * BLK; s0 = max(0.0, b0 - LC); e0 = b0 + BLK + RC
        if s.L is not None: e0 = min(s.L, e0)
        return b0, int(s0 * SR), int(e0 * SR)
    def need_blocks(s, bs):
        todo = [b for b in bs if b not in s.blocks or not s._valid(s.blocks[b])]
        if not todo: return
        groups = {}
        for b in todo: b0, ia, ib = s._win(b); groups.setdefault(ib - ia, []).append((b, b0, ia, ib))
        with torch.no_grad():
            for ln, items in groups.items():
                x = np.stack([s.au.get(ia, ib) for _, _, ia, ib in items])
                if RT_OMNI == "ggml": Y = s.M.OMG.encode(x)
                else: x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-7); Y = s.M.OM(torch.from_numpy(x).to(dev, torch.float16)).last_hidden_state.float().cpu().numpy()
                for (b, b0, ia, ib), y in zip(items, Y):
                    t = ia / SR + 0.02 * (np.arange(len(y)) + 0.5); m = (t >= b0) & (t < b0 + BLK)
                    for k_ in range(5 * b, 5 * b + 5): s.pc.pop(("o80", k_), None)
                    s.blocks[b] = dict(t=t[m], Y=y[m], kk=int(round(ia / SR / 0.02)) + np.nonzero(m)[0], ia=ia, ib=ib, kn=s.au.known if s.L is None else math.inf)
    def omni80(s, ks):
        """[len(ks),1024] float16, the 80 ms grid of extract_omni_streams.to_grid (interp at frame centres)"""
        s.need_blocks(sorted({k // 5 for k in ks})); miss = [k for k in ks if ("o80", k) not in s.pc]
        out = np.zeros((len(ks), 1024), np.float16)
        for i, k in enumerate(ks):
            if ("o80", k) in s.pc: out[i] = s.pc[("o80", k)]; continue
            v = s.blocks[k // 5]; t, Y = v["t"], v["Y"]; tk = FR * k + FR / 2; j = int(np.searchsorted(t, tk, side="right")) - 1
            if j < 0: out[i] = Y[0]
            elif j >= len(t) - 1: out[i] = Y[-1]
            else: y0 = Y[j].astype(np.float64); y1 = Y[j + 1].astype(np.float64); out[i] = ((y1 - y0) / (t[j + 1] - t[j]) * (tk - t[j]) + y0).astype(np.float16)
            s.pc[("o80", k)] = out[i]
        return out
    def omni20(s, js):
        s.need_blocks(sorted({j // 20 for j in js})); out = np.zeros((len(js), 1024), np.float32)
        for i, j in enumerate(js):
            for b in (j // 20, j // 20 - 1, j // 20 + 1):
                if b < 0: continue
                if b not in s.blocks: s.need_blocks([b])
                v = s.blocks[b]; w_ = np.nonzero(v["kk"] == j)[0]
                if len(w_): out[i] = v["Y"][w_[0]]; break
        return out
    def mouthz(s, js):
        """mouth head z [len(js),8] (float16 -> float32); conv k=5 -> needs 20 ms frames j-2..j+2"""
        finz = lambda j: s.L is not None or ((j + 2) // 20 + 1) * BLK * SR + RC * SR <= s.settled
        miss = [j for j in js if j not in s.mzc and (("mz", j) not in s.pc or finz(j))]; tmp = {j: s.pc[("mz", j)] for j in js if ("mz", j) in s.pc and j not in miss}
        if miss:
            a, b = max(0, min(miss) - 2), max(miss) + 3
            if s.L is not None: b = min(b, int(s.L / 0.02))
            X = s.omni20(list(range(a, b)))
            with torch.no_grad(): Z = s.M.MH(torch.from_numpy(X)[None].to(dev))[0].cpu().numpy().astype(np.float16).astype(np.float32)
            for j in miss:
                z = Z[j - a] if 0 <= j - a < len(Z) else np.zeros(8, np.float32)
                if s.L is not None or ((j + 2) // 20 + 1) * BLK * SR + RC * SR <= s.settled: s.mzc[j] = z
                else: tmp[j] = z; s.pc[("mz", j)] = z
        return np.stack([s.mzc[j] if j in s.mzc else tmp[j] for j in js])
    def hand(s, ks):
        """[len(ks),46] float32 (extract_handcrafted.py layout)"""
        fin_ = lambda k: s.L is not None or 1280 * k + 1280 + 9472 <= s.settled      # = the hand part of Engine._final
        got = {k: s.hc[k] if k in s.hc else s.pc[("h", k)] for k in ks if k in s.hc or (("h", k) in s.pc and not fin_(k))}
        if len(got) == len(ks): return np.stack([got[k] for k in ks])
        ks_all = ks; ks = [k for k in ks if k not in got]
        k0, k1 = min(ks), max(ks) + 1; fin = s.settled if s.L is None else math.inf
        need = [k for k in range(k0, k1) if k not in s.melc]
        if need:
            a, b = need[0], need[-1] + 1; seg = s.au.get(160 * 8 * a - 200, 160 * (8 * b - 1) + 200)
            S = np.einsum("...ft,mf->...mt", np.abs(librosa.stft(seg, n_fft=400, hop_length=160, win_length=400, center=False)) ** 2, MELB, optimize=True).T      # = librosa.feature.melspectrogram (bit-exact), filter bank built once
            lm = np.log(S + 1e-10).reshape(b - a, 8, 40).mean(1); rms = librosa.feature.rms(y=seg, frame_length=400, hop_length=160, center=False)[0]
            e = 20 * np.log10(rms + 1e-6).reshape(b - a, 8); tmp = {}
            for k in range(a, b):
                v = (lm[k - a], e[k - a].mean(keepdims=True), e[k - a].max(keepdims=True), e[k - a].min(keepdims=True))
                if 1280 * k + 1280 + 200 <= fin: s.melc[k] = v
                else: tmp[k] = v
        # pYIN frames 4k..4k+3; final frames forwarded once, the rest provisional
        if s.L is not None:      # offline file: the whole-file Viterbi, decoded once (= librosa.pyin)
            if not hasattr(s, "allst"): nfr = 1 + int(s.L * SR) // 320; s.py.forward_final(s.getf, nfr); s.allst = s.py.states(s.getf, 0, nfr)
            sts = s.allst[np.minimum(np.arange(4 * k0, 4 * k1), len(s.allst) - 1)]
        else:
            jf = 4 * k1 + 100 if s.settled == math.inf else max(0, int((s.ep_at - 512) // 320) + 1)      # committed pass advanced once per epoch ...
            if s.settled != math.inf: jf = min(max([jf] + [4 * k + 29 for k in ks if fin_(k)]), max(0, int((s.settled - 512) // 320) + 1))      # ... or as far as a final row needs
            s.py.forward_final(s.getf, min(jf, 4 * k1 + 100)); sts = s.py.states(s.getf, 4 * k0, 4 * k1, prov_upto=4 * k1)
        f0, vfl = s.py.f0_voiced(sts); f0 = np.nan_to_num(f0).reshape(-1, 4); vf = vfl.astype(float).reshape(-1, 4) > 0.5
        stn = np.where((f0 > 0) & vf, 12 * np.log2(np.maximum(f0, 1) / 100), np.nan); f0m = np.nan_to_num(np.nanmean(np.where(np.isnan(stn), np.nan, stn), 1))
        out = []
        for i, k in enumerate(range(k0, k1)):
            v = s.melc[k] if k in s.melc else tmp[k]; row = stn[i][~np.isnan(stn[i])]; sl = row[-1] - row[0] if len(row) >= 2 else 0.0
            out.append(np.concatenate([v[0], v[1], v[2], v[3], vf[i].mean(keepdims=True), f0m[i:i + 1], np.array([sl])]).astype(np.float32))
        for i, k in enumerate(range(k0, k1)):
            if (s.L is not None or 4 * k + 3 < s.py.nf - 25) and k in s.melc: s.hc[k] = out[i]
            else: s.pc[("h", k)] = out[i]
            got[k] = out[i]
        return np.stack([got[k] for k in ks_all])
    def prune(s, k_keep):
        for b in [b for b in s.blocks if b < k_keep // 5 - 12]: del s.blocks[b]
        for k in [k for k in s.melc if k < k_keep - 200]: del s.melc[k]
        for k in [k for k in s.hc if k < k_keep - 200]: del s.hc[k]
        for j in [j for j in s.mzc if not isinstance(j, tuple) and j < 4 * k_keep - 200]: del s.mzc[j]
        s.au.trim(1280 * (k_keep - 160))


class Profile:
    """per-voice normalisation (replaces the offline whole-file statistics): Omni mean / sd (1024), PCA-512 mean / sd, mouth energy p10 / p95.
    fixed: from a calibration recording (rt_profile.py); running: starts from a default and adds every final frame (weight w0 frames)."""
    def __init__(s, d, running=False, w0=750):
        s.mu, s.sd, s.zmu, s.zsd = [np.asarray(d[k], np.float32) for k in ("mu", "sd", "zmu", "zsd")]; s.q0, s.q1 = d.get("q0"), d.get("q1")
        if s.q0 is not None: s.q0, s.q1 = np.float32(s.q0), np.float32(s.q1)
        s.running = running; s.w0 = w0; s.n = 0; s.S = np.zeros(1024); s.SS = np.zeros(1024); s.Z = np.zeros(512); s.ZZ = np.zeros(512); s.base = (s.mu.astype(np.float64), s.sd.astype(np.float64), s.zmu.astype(np.float64), s.zsd.astype(np.float64)); s.seen = set()
    def add(s, k, om, z):
        if not s.running or k in s.seen: return
        s.seen.add(k); s.n += 1; s.S += om; s.SS += om.astype(np.float64) ** 2; s.Z += z; s.ZZ += z.astype(np.float64) ** 2
        mu0, sd0, zm0, zs0 = s.base; W = s.w0 + s.n
        m = (s.w0 * mu0 + s.S) / W; v = (s.w0 * (sd0 ** 2 + mu0 ** 2) + s.SS) / W - m ** 2; s.mu, s.sd = m.astype(np.float32), np.sqrt(np.maximum(v, 1e-8)).astype(np.float32)
        m = (s.w0 * zm0 + s.Z) / W; v = (s.w0 * (zs0 ** 2 + zm0 ** 2) + s.ZZ) / W - m ** 2; s.zmu, s.zsd = m.astype(np.float32), np.sqrt(np.maximum(v, 1e-8)).astype(np.float32)
        if len(s.seen) > 5000: s.seen = {x for x in s.seen if x > k - 1000}


class Vad:
    """speaking intervals of one voice on the engine clock; an interval with no stop yet runs on (unknown future = last state)"""
    def __init__(s): s.iv = []
    def on(s, t):
        if not s.iv or s.iv[-1][1] != math.inf: s.iv.append([t, math.inf])
    def off(s, t):
        if s.iv and s.iv[-1][1] == math.inf: s.iv[-1][1] = t
    def frames(s, ks):
        t0 = np.asarray(ks) * 0.08; v = np.zeros(len(t0), bool)
        for a, b in s.iv: v |= np.clip(np.minimum(t0 + 0.08, b) - np.maximum(t0, a), 0, None) >= 0.04
        return v


class Tags:
    """tag events of the avatar's own voice -> tags.schedule() per frame, incrementally (frames before 'now' are committed)"""
    def __init__(s, seed):
        s.ev = []; s.rng = Mulberry(seed + 999) if SHARED_RNG else np.random.default_rng(seed); s.kc = 0; s.v = np.zeros(9); s.cache = {}
        s.on, s.hold, s.off = (float(E(k, d)) for k, d in (("TAG_ON", "0.6"), ("TAG_HOLD", "1.0"), ("TAG_OFF", "0.8")))
    def add(s, a, b, tag, w):
        tag = _tags.ALIAS.get(str(tag).lower())
        if tag is None: return
        side = s.rng.choice([-1, 1]) if tag in ("thinking", "sulk") else 1
        s.ev.append((a, b if b is not None else 1e9, (tag, float(w)), side)); s.ev.sort(key=lambda x: x[:2]); s.cache = {}
    def _tgt(s, k0, k1):
        t = np.arange(k0, k1) * 0.08; tgt = np.zeros((k1 - k0, 9)); side = np.ones(k1 - k0); ev = s.ev
        for i, (a, b, (tag, s_), sd) in enumerate(ev):
            nxt = min([c for c, _, _, _ in ev[i + 1:] if c > a] + [1e9]); m = (t >= a) & (t < min(b + s.hold, nxt))
            if tag == "thinking": tgt[m] = 0; tgt[m, 7] = min(s_, 1); side[(t >= a) & (t < nxt)] = sd
            elif tag == "sulk": tgt[m] = 0; tgt[m, 8] = min(s_, 1); tgt[m, 5] = min(s_, 1); tgt[m, 0] = 1 - min(s_, 1); side[(t >= a) & (t < nxt)] = sd
            else: tgt[m] = 0; tgt[m, _tags.EMS.index(tag)] += s_; tgt[m, 0] += 1 - s_
        return tgt, side
    def get(s, k0, k1, commit_before):
        """(E [n,7], wE, wT, side, wS) for frames [k0,k1); frames < commit_before are fixed from now on"""
        up, dn = 0.08 / s.on, 0.08 / s.off; kend = max(k1, s.kc)
        tgt, side = s._tgt(s.kc, kend); v = s.v.copy(); V = np.zeros((kend - s.kc, 9))
        for i in range(kend - s.kc): v = v + np.clip(tgt[i] - v, -dn, up); V[i] = v
        for i, k in enumerate(range(s.kc, kend)): s.cache[k] = (V[i], side[i])
        kc_new = min(max(s.kc, commit_before), kend)
        if kc_new > s.kc: s.v = V[kc_new - s.kc - 1].copy(); s.kc = kc_new
        rows = [s.cache[k] for k in range(k0, k1)]; V = np.stack([r[0] for r in rows]); sd = np.array([r[1] for r in rows])
        wE = V[:, :7].sum(1); Em = np.where(wE[:, None] > 1e-6, V[:, :7] / np.maximum(wE, 1e-6)[:, None], np.eye(7)[0])
        for k in [k for k in s.cache if k < s.kc - 200]: del s.cache[k]
        return Em, np.clip(wE, 0, 1), V[:, 7], sd, V[:, 8]


def face_shift(M, Em, wE, wT, side, wS):
    """per-frame additive shift [n,NX] in the units of the motion data (smile 10, brows 11-13, head 0-2, gaze 3-4)"""
    F, T = M.face_eff, M.tag_lv; K = float(E("TAG_FACE_K", "1")); n = len(wE); S = np.zeros((n, NX), np.float32); C = {"smile": 10, "brow_inner_up": 11, "brow_outer_up": 12, "brow_down": 13}
    for j, e in enumerate(_tags.EMS[1:], 1):
        for k, c in C.items():
            if c < NX: S[:, c] += _tags._k(c) * wE * Em[:, j] * F[e][k]
    for k, c in C.items():
        if c < NX: S[:, c] += _tags._k(c) * wS * F["contempt"][k]
    S[:, 3] += K * wS * side * T["abs_gazeX"]
    for k, c in {"pitch": 1, "gazeY": 4, **C}.items():
        if c < NX: S[:, c] += K * wT * T[k]
    S[:, 3] += K * wT * side * T["abs_gazeX"]
    return S


def frown(M, Em, wE, wS):
    """per-frame mouth-corner frown 0..1 (1 = the 99th percentile of LipCornerDepressor in Seamless = mouthForm -1), x TAG_MOUTH_K"""
    F = M.mouth_eff; K = float(E("TAG_MOUTH_K", "40"))
    f = sum(wE * Em[:, j] * F[e]["frown"] for j, e in enumerate(_tags.EMS[1:], 1)) + wS * F["contempt"]["frown"]
    return np.clip(K * f, 0, 1)


class Engine:
    def __init__(s, M, fs, fo, ps, po, vad_s, vad_o, tags, seed=0, temp=1.0, n_total=None, emo_ahead=6, noise_len=None, lead_out=0.3):
        s.M, s.F, s.P, s.V, s.tags = M, {"s": fs, "o": fo}, {"s": ps, "o": po}, {"s": vad_s, "o": vad_o}, tags
        s.seed, s.temp, s.n, s.ahead, s.lead = seed, temp, n_total, emo_ahead, lead_out; s.N = n_total if n_total else 10 ** 9
        s.g = torch.Generator(device=dev).manual_seed(seed); s.h = None
        K1, K2 = M.K1, M.K2
        s.t1 = torch.full((1, 1, NL), K1, device=dev); s.t2 = torch.full((1, 1, NL), K2, device=dev); s.a1 = torch.full((1, 1), NA, device=dev); s.a2 = torch.full((1, 1), NA, device=dev)
        s.cur = np.zeros(NX, np.float32); s.prevv = np.zeros(NX, np.float32); s.next_f0 = CHN; s.X = {}; s.last_f0 = None
        s.i_L, s.i_S, s.i_g, s.i_sil = None, None, 0.0, 0.0; s.emo_p = np.eye(7)[0]
        s.acache = {}; s.Pc = {}
        # finish / eyes state
        s.X1 = {}; s.i1 = 0; s.gz = {}      # stage-1 samples (tags, gaze filters, brow_lo)
        r = np.random.default_rng(seed + 123); s.r = r; NL_ = noise_len or int(6 * 3600 * FPS); a_ = np.exp(-1 / (EYE_TAU * FPS)); s.a_ = a_
        s.noise = r.normal(0, 1, NL_) * np.sqrt(1 - a_ ** 2); s.noise_r = np.random.default_rng(seed + 124)
        s.ar = 0.0; s.b2 = None; s.sl = None; s.p = {}; s.base = {}; s.mult = {}; s.kh = 0; s.last = -50; s.hh = None; s.geye = torch.Generator(device=dev).manual_seed(seed + 7)
        if SHARED_RNG:      # one stream per use, drawn in the same order as the TypeScript engine
            s.g, s.geye, s.r = Mulberry(seed), Mulberry(seed + 7), Mulberry(seed + 125)
            s.noise = np.zeros(0); s.noise_r = Mulberry(seed + 124)
        s.a2e = 1 - np.exp(-1 / (0.4 * FPS)); s.a3e = 1 - np.exp(-1 / (EYE_HPTAU * FPS)); s.kout = 0; s.mz = {}; s.m80 = {}; s.mouth2 = {}
        if OMASK and abs(M.omask_lead - lead_out) > 1e-6: raise ValueError("OMASK prior trained for lead %.2f s, engine lead_out %.2f s" % (M.omask_lead, lead_out))
        s.now = 0.0; s.stats = dict(chunks=0, t_chunk=0.0, t_frame=0.0); s.pc = {}
    # ---------------- inputs on demand ----------------
    def _set_now(s, now):
        s.now = now; ns = now * SR if now != math.inf else math.inf
        for f in s.F.values(): f.set_now(ns)
        if any(getattr(f, "changed", False) for f in s.F.values()): s.pc = {}
    def _a(s, w, ks):
        """normalised audio input rows (fp16, 558) = vq8_lib.omni_feats() with the profile instead of whole-file statistics"""
        ks = [int(k) for k in ks]; miss = [k for k in ks if (w, k) not in s.acache and (("p", w, k) not in s.pc or s._final(w, k))]
        if miss:
            om = s.F[w].omni80(miss).astype(np.float32); hd = s.F[w].hand(miss); P = s.P[w]
            omz = (om - P.mu) / (P.sd + 1e-6); z = s.M.opca.transform(omz); z2 = (z - P.zmu) / (P.zsd + 1e-6); h = (hd - s.M.st[0]) / s.M.st[1]
            A = np.concatenate([h, z2], 1).astype(np.float16)
            for i, k in enumerate(miss):
                if s._final(w, k): s.acache[(w, k)] = A[i]; P.add(k, om[i], z[i])
                else: s.pc[("p", w, k)] = A[i]
        out = np.stack([s.acache[(w, k)] if (w, k) in s.acache else s.pc[("p", w, k)] for k in ks]); return out
    def _final(s, w, k):
        """frame k of voice w uses only settled audio (Omni needs up to the block end + 0.5 s)"""
        if s.n is not None and s.now == math.inf: return True
        f = s.F[w]; set_ = getattr(f, "settled", math.inf); return (k // 5 + 1) * BLK * SR + RC * SR + 16 <= set_ and 1280 * k + 1280 + 9472 <= set_
    def _aeye(s, w, ks):
        a = s._a(w, ks)[:, :110].astype(np.float32); a[:, 46 + EYE_NPC:] = 0; return a
    def _emoP(s, k):
        """emo_track() value at frame k: classifier every 3 frames on the raw Omni (causal 2 s window), linear in between"""
        W = s.M.emo["WIN"]; k0 = 3 * (k // 3); k1 = k0 + 3; last = None if s.n is None else 3 * ((s.n - 1) // 3)
        def at(kk):
            if kk in s.Pc: return s.Pc[kk]
            if ("P", kk) in s.pc: return s.pc[("P", kk)]
            st = max(0, kk + 1 - W); ks = list(range(st, kk + 1)) if kk + 1 - st >= 5 else list(range(0, max(5, kk + 1)))
            Fw = s.F["s"].omni80(ks).astype(np.float32); X = np.concatenate([Fw.mean(0), Fw.std(0)])[None]
            p = s.M.emo["lr"].predict_proba(s.M.emo["pca"].transform((X - s.M.emo["mu"]) / s.M.emo["sd"]))[0]
            if s._final("s", max(ks) + 1): s.Pc[kk] = p
            else: s.pc[("P", kk)] = p
            return p
        if last is not None and k0 >= last: return at(last)
        p0, p1 = at(k0), at(k1); return np.array([np.interp(k, [k0, k1], [p0[j], p1[j]]) for j in range(len(p0))])
    def _vad(s, w, ks): return s.V[w].frames(ks)
    def _tag_rows(s, k0, k1): return s.tags.get(k0, k1, int(s.now / 0.08) if s.now != math.inf else k1)      # offline file: every tag is known -> commit
    # ---------------- one 0.96 s chunk from the prior ----------------
    @torch.no_grad()
    def _chunk(s, f0):
        M = s.M; n = s.N; idx = np.clip(f0 + np.arange(AWIN[0], AWIN[1]), 0, n - 1)
        aS, aO = s._a("s", idx), s._a("o", idx); vS, vO = s._vad("s", idx), s._vad("o", idx)
        if OMASK:
            mo, fo, hold = live_other_mask(f0, idx[None], s.lead); mo, fo, hold = mo[0], fo[0], int(hold[0]); aO = aO.copy(); aO[~mo] = 0; aO[~fo & mo, 43:] = 0
            vO = np.where(idx > hold, s._vad("o", [int(np.clip(hold, 0, n - 1))])[0], vO)
        aw = torch.tensor(np.concatenate([aS, aO, vS[:, None], vO[:, None]], -1), dtype=torch.float32, device=dev)[None, None]
        cur, prevv = s.cur, s.prevv; pz = torch.tensor(np.concatenate([cur[POSE] / M.psd, prevv[POSE] / M.vsd])[None, None], dtype=torch.float32, device=dev)
        if SHARED_RNG:
            def samp(lg, gg):
                z = lg[0, 0].float().cpu().numpy().astype(np.float64) / s.temp; p = np.exp(z - z.max()); p /= p.sum()
                return torch.tensor([gg.categorical(p)], dtype=torch.long, device=dev)
        else: samp = lambda lg, gg: torch.multinomial(torch.softmax(lg[0, 0] / s.temp, -1), 1, generator=gg)
        y, s.h = M.net.trunk(aw, pz, s.t1, s.t2, s.a1, s.a2, s.h)
        traj = np.zeros((36, NX), np.float32); new = {}
        for grp, nm_ in ((1, "HB"), (2, "FC")):
            lg_ = (M.net.ha1, M.net.ha2)[grp - 1](y)
            if IDLE and grp == 1 and s.i_g > 0: lg_ = lg_ + s.i_g * M.tok[nm_]["cen"].to(dev).reshape(1, 1, -1)
            amp = samp(lg_, s.g); codes = []
            for l in range(NL): codes.append(samp(M.net.level(y, grp, l, [c[None] for c in codes]), s.g))
            r = M.tok[nm_]; ch = r["ch"]; v0 = torch.tensor(prevv[ch] / r["sdv"], dtype=torch.float32, device=dev)[None]; gh = r["cen"].to(dev)[amp]
            zq = M.nets[nm_].codes_to_z(torch.cat(codes)[None]); shp = M.nets[nm_].decode(zq, v0, gh)[0].cpu().numpy()
            traj[:, ch] = shp * float(gh.exp()) * r["sdx"]; new[grp] = (torch.cat(codes)[None, None], amp[None])
        traj *= GB[None]
        fc = min(f0 + 6, n - 1); Em, wE, wT, side, wS = s._tag_rows(fc, fc + 1)
        # emotion gain (emo_gains): own-voice emotion over [f0-12, f0+ahead) while speaking, tag override
        lo_, hi_ = max(0, f0 - 12), min(n, f0 + s.ahead); ks = list(range(lo_, hi_)); m = s._vad("s", ks)
        if EMO_GAIN:
            Pw = np.stack([s._emoP(k) for k in ks])
            s.emo_p = Pw[m].mean(0) if m.sum() >= 4 else 0.85 * s.emo_p + 0.15 * np.eye(7)[0]
        q = (1 - wE[0]) * s.emo_p + wE[0] * Em[0]
        g_ = 1 + EMO_K * (q @ (M.R_ - 1)); g_[[0, 1, 2, 7, 8, 9]] *= 1 - wT[0] * (1 - M.tag_lv["head_speed_ratio"]); traj *= g_.astype(np.float32)[None]
        if IDLE:
            vs_, vo_ = s._vad("s", [fc])[0], s._vad("o", [fc])[0]; sil = not vs_ and not vo_; s.i_sil = s.i_sil + 0.96 if sil else 0.0
            sp_ = float(np.hypot(np.diff(traj[:, 0]), np.diff(traj[:, 1])).mean() * 37.5)
            if vo_ and not vs_: s.i_L = sp_ if s.i_L is None else 0.9 * s.i_L + 0.1 * sp_
            if sil and s.i_sil > 1.0 and s.i_L is not None:
                s.i_S = sp_ if s.i_S is None else 0.7 * s.i_S + 0.3 * sp_
                s.i_g = float(np.clip(s.i_g + IDLE_STEP * np.log(IR * s.i_L / max(s.i_S, 1e-3)), 0.0, IGM))
            else: s.i_g = 0.5 * s.i_g; s.i_S = None
        traj += (EXTRA * cur)[None] * (np.arange(1, 37) / 36.0)[:, None]
        if SMILE_PULL > 0:
            ST = s._smile_target(f0); ST = (1 - wE[0]) * ST + wE[0] * (0.216 * Em[0][[0, 4, 6]].sum())
            traj[:, 10] += SMILE_PULL * (ST - cur[10]) * (np.arange(1, 37) / 36.0)
        nw = np.clip(cur + traj, lo, hi); nw[:, 5] = cur[5]
        for i in range(36): s.X[3 * f0 + i] = nw[i]
        s.prevv = nw[-1] - nw[-2]; s.cur = nw[-1].copy(); s.last_f0 = f0; s.stats["chunks"] += 1
        if not M.pr.get("noprev"):
            s.t1, s.a1 = new[1]; s.t2, s.a2 = new[2]
    def _smile_target(s, f0):
        """smile level for one chunk (smile_level_fit.py): window means of the own-voice input"""
        n = s.N; R = s.M.SRd
        def rng_(lo_, hi_): return int(np.clip(f0 + lo_, 0, n)), int(np.clip(f0 + hi_, 0, n))
        segs = [rng_(-12, 6), rng_(-62, 6), rng_(-125, -12)]; feats = []
        for i0, i1 in segs: d = max(1, i1 - i0); feats.append(s._a("s", list(range(i0, i1))).astype(np.float64).sum(0) / d if i1 > i0 else np.zeros(558))
        i0, i1 = segs[0]; cv = s._vad("s", list(range(i0, i1))).sum() / max(1, i1 - i0)
        Fv = np.concatenate(feats + [np.array([cv])])[None]; T = ((Fv - R["mu"]) / R["sd"] @ R["coef"] + R["b"])[0]; return 0.216 + SMILE_GAIN * (T - 0.216)
    # ---------------- per-frame finishing ----------------
    def _xraw(s, i):
        if i < 3 * CHN: return np.zeros(NX, np.float32)
        if i in s.X: return s.X[i]
        return s.cur      # after the last chunk of a finite file (offline: out[3*f0s[-1]+36:] = cur)
    def _need_chunks(s, k):
        while s.next_f0 <= k and s.next_f0 <= s.N - CHN:
            s._chunk(s.next_f0); s.next_f0 += CHN
    def _stage1(s, upto):
        """samples [i1, upto): + tag face shift, gaze_filter -> slew -> glide (cols 3, 4), brow_lo (col 6)"""
        if upto <= s.i1: return
        k0, k1 = s.i1 // 3, (upto - 1) // 3 + 1; self_k = min(k1, s.N); Em, wE, wT, side, wS = s._tag_rows(k0, self_k)
        Sh = face_shift(s.M, Em, wE, wT, side, wS); Fr = frown(s.M, Em, wE, wS)
        if self_k < k1: Sh = np.concatenate([Sh, np.repeat(Sh[-1:], k1 - self_k, 0)]); Fr = np.concatenate([Fr, np.zeros(k1 - self_k)])
        ga = 1 - np.exp(-1 / (GTC * 37.5)); gl = 1 - np.exp(-1 / (GTC2 * 37.5)); m_ = GVMAX / 37.5
        for i in range(s.i1, upto):
            x = s._xraw(i).copy(); x += Sh[i // 3 - k0]; s.mz.setdefault("frown", {})[i] = Fr[i // 3 - k0]
            for c in (3, 4):
                v = x[c:c + 1]      # 1-element float32 array: the same dtype rules as the offline array code
                if i == 0: s.gz[c] = dict(y=v.copy(), h=v.copy(), sy=None, gy=None)
                st = s.gz[c]
                if i > 0: st["y"] = st["y"] + ga * (v - st["y"]); st["h"] = st["y"].copy() if abs(float(st["y"][0] - st["h"][0])) > GDZ else st["h"]
                u = GLIM * np.tanh(st["h"] / GLIM)
                st["sy"] = u.copy() if i == 0 else st["sy"] + np.clip(u - st["sy"], -m_, m_)
                if GTC2 > 0: st["gy"] = st["sy"].copy() if i == 0 else st["gy"] + gl * (st["sy"] - st["gy"]); x[c] = st["gy"][0]
                else: x[c] = st["sy"][0]
            x6 = x[6:7]; x[6] = np.where(x6 < 0, -BLO * np.tanh(-x6 / BLO), x6)[0]; s.X1[i] = x
        s.i1 = upto
    def _p(s, k):
        """eyelid baseline (ridge) of frame k from stage-1 samples"""
        if k in s.p: return s.p[k]
        fr = np.stack([s.X1[3 * k + j] for j in range(3)]).mean(0); f = np.array([fr[10], fr[4], np.abs(fr[3]), fr[1], fr[6]], np.float32)
        vs_, vo_ = s._vad("s", [k])[0], s._vad("o", [k])[0]; stt = 2 if vs_ else 1 if vo_ else 0
        EY = s.M.EY; s.p[k] = float(EY["ridge_coef"] @ ((np.concatenate([f, np.eye(3)[stt]]) - EY["mu"]) / EY["sd"]) + EY["ridge_icpt"]); s.p[("st", k)] = stt; return s.p[k]
    def _hazard(s, k):
        M = s.M; n = s.N; i2 = min(k + 3, n - 1)
        a = s._aeye("s", [k, i2]); b = s._aeye("o", [k, i2]); a0, b0, a3, b3 = [torch.tensor(v, dtype=torch.float32, device=dev)[None, None] for v in (a[0], b[0], a[1], b[1])]
        vd = torch.tensor([[[float(s._vad("s", [k])[0]), float(s._vad("o", [k])[0])]]], device=dev); sn = torch.tensor([[[np.log1p(k - s.last) / 4.0, 1.0]]], dtype=torch.float32, device=dev)
        with torch.no_grad(): lg, s.hh = M.hz(a0, b0, a3, b3, vd, sn, s.hh)
        if k - s.last >= BMIN and (s.geye.u() if SHARED_RNG else torch.rand(1, generator=s.geye, device=dev).item()) < min(1.0, BSC * torch.sigmoid(lg[0, 0]).item()):      # drawn only when allowed (as before)
            s.last = k
            for i, d in enumerate(M.BG.shape(s.r)):
                if 0 <= 3 * k - 2 + i < 3 * n: s.mult.setdefault(3 * k - 2 + i, []).append(1.0 - d)
    def _eye(s, i):
        """eye openness of sample i (causal)"""
        k = i // 3; n = s.N; nf = n
        pk = s._p(k); pk1 = s._p(k + 1) if k + 1 < nf else None
        base = pk if pk1 is None and i / 3.0 > k else float(np.interp(i / 3.0, [k, k + 1], [pk, pk1])) if pk1 is not None else pk
        if i > 0:
            e_ = s.noise[i] if i < len(s.noise) else s.noise_r.normal() * np.sqrt(1 - s.a_ ** 2); s.ar = s.a_ * s.ar + e_
        lat = base + 0.7 * s.M.EY["res_std"] * s.ar; EQ = s.M.EQ
        if EQ is not None and "Lq3" in EQ and EYE_STATE == "1":
            st_ = s.p[("st", k)]; mapped = float(np.interp(lat, EQ["Lq3"][st_], EQ["T3"][st_]))
            s.b2 = mapped if s.b2 is None else s.b2 + s.a2e * (mapped - s.b2); b = s.b2
            if EYE_HP > 0:
                dd = 1.0 - b; s.sl = dd if s.sl is None else s.sl + s.a3e * (dd - s.sl); b = 1.0 - max(dd - EYE_HP * s.sl, 0.0)
            b = float(np.clip(b, 0.05, 1.0))
        elif EQ is not None: b = float(np.clip(np.interp(lat, EQ["Lq"], EQ["T"][E("EYE_STYLE", "all")]), 0.05, 1.0))
        else: b = float(np.clip(lat, 0.05, 1.0))
        e = b
        for f in s.mult.pop(i, []): e = min(e, b * f)
        return float(np.float32(np.clip(e, 0, 1)))
    def _mouth80(s, k):
        """offline: m = clip((e - q0) / (q1 - q0), 0, 1) * vs ; mouth80 = convolve(m, [.25,.5,.25], 'same')"""
        def m(kk):
            if kk < 0 or kk >= s.N: return 0.0
            if ("m80", kk) in s.pc: return s.pc[("m80", kk)]
            if kk not in s.m80:
                e = s.F["s"].hand([kk])[:, 40]; P = s.P["s"]; v = np.clip((e - P.q0) / (P.q1 - P.q0), 0, 1) * s._vad("s", [kk]); s.m80[kk] = float(v[0])
                if not s._final("s", kk + 1): v_ = s.m80.pop(kk); s.pc[("m80", kk)] = v_; return v_
            return s.m80[kk]
        return 0.25 * m(k - 1) + 0.5 * m(k) + 0.25 * m(k + 1)
    def _mouth_i(s, i):
        """mouth openness after the VOWEL=2 jaw factor (offline: mouth * _jf * VOWEL_OPEN_K)"""
        T = 3 * s.N; i = min(max(i, 0), T - 1)
        if i in s.mouth2: return s.mouth2[i]
        mo = s._mouth80(i // 3)
        if VOWEL2: jf = float(np.clip(MOUTH_J0 + MOUTH_JK * s._sm3mz(i, 0), 0.1, 1)); v = mo * jf * VOWEL_OPEN_K
        else: v = mo
        s.mouth2[i] = v; return v
    def _mzi(s, i, c):
        T = 3 * s.N; i = min(max(i, 0), T - 1); j = int((np.array([i]) / 37.5 / 0.02).astype(int)[0])
        if s.n is not None: j = min(j, int(s.n * 0.08 / 0.02) - 1)
        z = s.F["s"].mouthz([j])[0]; return float(z[c] - (MOUTH_PSHIFT if c == 1 else 0.0))
    def _sm3mz(s, i, c): return 0.25 * s._mzi(i - 1, c) + 0.5 * s._mzi(i, c) + 0.25 * s._mzi(i + 1, c)
    def _emit_frame(s, k):
        s._need_chunks(k + 1); s._stage1(3 * min(k + 2, s.N))
        while s.kh <= min(k + 1, s.N - 1): s._hazard(s.kh); s.kh += 1
        out = []
        for i in range(3 * k, 3 * k + 3):
            x = s.X1[i].copy(); x[5] = s._eye(i)
            x[0] = HLIM * np.tanh(HEAD_KX * x[0:1] / HLIM)[0]; x[1] = HLIM * np.tanh(HEAD_KY * x[1:2] / HLIM)[0]; x[2] = TLIM * np.tanh(TILT_K * x[2:3] / TLIM)[0]
            mo = s._mouth_i(i); fr = s.mz["frown"].pop(i, 0.0)
            if VOWEL2:
                VW = float(np.clip((0.25 * s._mouth_i(i - 1 if i > 0 else 0) + 0.5 * mo + 0.25 * s._mouth_i(i + 1)) / 0.25, 0, 1)); VF = float(np.clip(-s._sm3mz(i, 1) / MOUTH_PK, -1, 1))
            out.append((i, x, mo, fr, VW if VOWEL2 else None, VF if VOWEL2 else None))
        for i in [i for i in s.mouth2 if i < 3 * k - 3]: del s.mouth2[i]
        for kk in [kk for kk in s.m80 if kk < k - 3]: del s.m80[kk]
        for i in [i for i in s.X1 if i < 3 * k - 3]: del s.X1[i]
        for i in [i for i in s.X if i < 3 * k - 3]: del s.X[i]
        for kk in [kk for kk in s.p if not isinstance(kk, tuple) and kk < k - 3]: del s.p[kk]; s.p.pop(("st", kk), None)
        if k % 50 == 0:
            for key in [key for key in s.acache if key[-1] < k - 200]: del s.acache[key]
            for kk in [kk for kk in s.Pc if kk < k - 100]: del s.Pc[kk]
            for f in s.F.values(): f.prune(k)
        return out
    def advance(s, now):
        """emit every frame whose time is <= now + lead_out (offline file: now = inf -> all n frames). returns list of (i, x, mouth, frown, VW, VF)"""
        s._set_now(now); res = []; lim = s.N if now == math.inf else int((now + s.lead) / 0.08)
        while s.kout < min(lim, s.N): res += s._emit_frame(s.kout); s.kout += 1
        return res


def to_pose(M, rows):
    """rows of Engine.advance -> list of {"t", "pose": {channel: value}}; units and directions: docs/TRAINING.md, "Output channels" """
    r3 = lambda v: round(float(v), 3) + 0.0; out = []
    for i, a, mo, fr, VW, VF in rows:
        sm = float(np.clip(a[10], 0, 1)); form = (1 - VW) * (sm - fr) + VW * VF
        inner, outer, down = np.clip(a[11] / 1.9, 0, 1.5), np.clip(a[12] / 1.5, 0, 1.5), np.clip(a[13] / 1.45, 0, 1.5)
        y = np.clip(BROW_K * (0.5 * (inner + outer) - down), -1, 1); ang = np.clip(BROW_K * (max(inner - outer, 0) - down), -1, 1); bend = -np.clip(BROW_K * (down + max(inner - outer, 0)), 0, 1)
        if BROW_NOY: y = 0.0; bend = np.clip(BROW_K * min(inner, outer), 0, 1)
        y = np.clip(y + BROW_LID * (np.clip(a[5], 0, 1) - 1), -1, 1); brow = lambda: {"y": r3(y), "angle": r3(ang), "form": r3(bend)}
        out.append({"t": round(i / FPS, 4), "pose": {
            "head": {"yaw": r3(a[0]), "pitch": r3(-a[1]), "roll": r3(a[2])}, "body": {"yaw": r3(a[7]), "pitch": r3(a[8]), "roll": r3(a[9])}, "gaze": {"x": r3(a[3]), "y": r3(a[4])},
            "eyesClosed": r3(np.clip(1 - r3(a[5]), 0, 1)), "eyeSmile": {"left": r3(0.6 * sm), "right": r3(0.6 * sm)}, "mouth": r3(np.clip(mo, 0, 1)), "mouthForm": r3(form), "brows": {"left": brow(), "right": brow()}}})
    return out
