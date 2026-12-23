"""Prosody features (same 46-d layout as extract_handcrafted.py) of the two voices of each otoSpeech call.
usage: python -I scripts/extract_hand_streams.py <oto_root> <out_dir>      reads <oto_root>/sess/<id>/<id>.flac (channel 0 = s1, 1 = s2)
out: <out_dir>/oto_<id>.s1.npy, .s2.npy [n,46] with n = floor(dur/0.08)
env SHARD=i/n for parallel runs"""
import sys, os, glob, numpy as np, soundfile as sf, librosa
from scipy.signal import resample_poly
if os.environ.get("GPU_VITERBI", "1") == "1":  # identical output to librosa's pyin, ~6x faster (verified)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import viterbi_gpu; viterbi_gpu.patch()


def fit(x, n): return x[:n] if len(x) >= n else np.concatenate([x, np.repeat(x[-1:], n - len(x), 0)])


def hand(w):  # w: mono float32 at 16 kHz
    n = int(len(w) / 16000 / 0.08); T = n * 8
    S = librosa.feature.melspectrogram(y=w, sr=16000, n_fft=400, win_length=400, hop_length=160, n_mels=40, power=2.0).T
    lm = fit(np.log(S + 1e-10), T)[:T].reshape(n, 8, 40).mean(1)
    rms = librosa.feature.rms(y=w, frame_length=400, hop_length=160, center=True)[0]; e = 20 * np.log10(fit(rms[:, None], T)[:T, 0] + 1e-6).reshape(n, 8)
    f0, vf, _ = librosa.pyin(w, fmin=65, fmax=500, sr=16000, frame_length=1024, hop_length=320)
    f0 = fit(np.nan_to_num(f0)[:, None], n * 4)[:n * 4, 0].reshape(n, 4); vf = fit(vf.astype(float)[:, None], n * 4)[:n * 4, 0].reshape(n, 4) > 0.5
    st = np.where((f0 > 0) & vf, 12 * np.log2(np.maximum(f0, 1) / 100), np.nan)
    with np.errstate(all="ignore"): f0m = np.nan_to_num(np.nanmean(st, 1))
    slope = np.zeros(n)
    for i in range(n):
        v = st[i][~np.isnan(st[i])]
        if len(v) >= 2: slope[i] = v[-1] - v[0]
    X = np.concatenate([lm, e.mean(1, keepdims=True), e.max(1, keepdims=True), e.min(1, keepdims=True), vf.mean(1, keepdims=True), f0m[:, None], slope[:, None]], 1).astype(np.float32)
    assert X.shape == (n, 46) and np.isfinite(X).all(); return X


def jobs():
    for d in sorted(glob.glob(f"{sys.argv[1]}/sess/*/")):
        sid = os.path.basename(d.rstrip("/\\")); yield (f"{d}{sid}.flac", f"oto_{sid}", [(0, ".s1"), (1, ".s2")])


out = sys.argv[-1]; os.makedirs(out, exist_ok=True); SH = os.environ.get("SHARD")
for j, (path, base, chans) in enumerate(jobs()):
    if SH and j % int(SH.split("/")[1]) != int(SH.split("/")[0]): continue
    if all(os.path.exists(f"{out}/{base}{suf}.npy") for _, suf in chans): continue
    a, sr = sf.read(path, dtype="float32"); a = a[:, None] if a.ndim == 1 else a
    for c, suf in chans:
        w = a[:, 0 if c is None else c]
        if sr != 16000: w = resample_poly(w, 16000, sr).astype(np.float32)
        X = hand(w); np.save(f"{out}/{base}{suf}.npy", X); print(base + suf, X.shape, "voiced %.2f" % X[:, 43].mean(), flush=True)
