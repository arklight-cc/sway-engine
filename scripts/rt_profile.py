"""Voice profiles for the real-time engine (they replace whole-file statistics).
usage: python -I scripts/rt_profile.py seamless <out.npz>
           default for an unknown voice: mean over the Seamless train streams of the per-stream Omni mean / sd and PCA-512 mean / sd (CPU, ~1 min)
       python -I scripts/rt_profile.py wav <wav> <out.npz> [--self]
           from a plain recording of one voice (a minute or more of the avatar's TTS voice, or of a microphone): computes the features itself
           (GPU, Omni); --self adds the mouth levels, with 'speaking' = frames within 0.16 s of energy above both the 20th percentile + 15 dB and the loudest frame - 50 dB"""
import sys, os, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vq8_lib import omni_pca
opca = omni_pca()


def stats(om, hd=None, vs=None):
    om = om.astype(np.float32); mu, sd = om.mean(0), om.std(0); z = opca.transform((om - mu) / (sd + 1e-6)); d = dict(mu=mu, sd=sd, zmu=z.mean(0), zsd=z.std(0))
    if vs is not None: q0, q1 = np.percentile(hd[:, 40][vs], [10, 95]); d.update(q0=np.float32(q0), q1=np.float32(q1))
    return d


if sys.argv[1] == "seamless":
    S = []
    for f in sorted(glob.glob("data/ds_train/*.npz")):
        o = np.load(f, allow_pickle=False)
        for s in "AB":
            p = f"data/feats_new/omni12_seamless/{str(o[s + '_id'])}.npy"
            if os.path.exists(p): S.append(stats(np.load(p)))
    d = {k: np.mean([x[k] for x in S], 0).astype(np.float32) for k in ("mu", "sd", "zmu", "zsd")}; np.savez(sys.argv[2], **d); print(sys.argv[2], len(S), "streams")
elif sys.argv[1] == "wav":
    import math, soundfile as sf, rt_core as R
    from scipy.signal import resample_poly
    a, sr = sf.read(sys.argv[2], dtype="float32"); a = a.mean(1) if a.ndim > 1 else a; x = (resample_poly(a, 16000, sr) if sr != 16000 else a).astype(np.float32); n = int(len(x) / 16000 / 0.08)
    M = R.Models(live=True); au = R.Audio(live=False); au.write(0, x); F = R.LiveFeat(M, au, file_len=len(x) / 16000); F.set_now(math.inf); ks = list(range(n))
    om = F.omni80(ks); hd = F.hand(ks); vs = None
    if "--self" in sys.argv:
        e = hd[:, 40]; on = e > max(np.percentile(e, 20) + 15, e.max() - 50); vs = np.convolve(on.astype(float), np.ones(5), "same") > 0  # the second limit: TTS files have digital silence (-120 dB)
    np.savez(sys.argv[3], **stats(om, hd, vs)); print(sys.argv[3], n, "frames")
