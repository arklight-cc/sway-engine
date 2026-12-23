"""Hand-crafted prosodic features on the same 80 ms grid (12.5 Hz) as the encoder features.
usage: python extract_handcrafted.py <raw_dir> <out_dir>
Per frame k (covers [0.08k, 0.08(k+1)) s), D=46, float32, ABSOLUTE values (normalise with dataset stats at train time):
  [0:40]  log-mel (40 bins, 16 kHz, win 25 ms, hop 10 ms; mean over the 8 sub-frames)
  [40:43] frame energy dB: mean, max, min over 10 ms sub-frames
  [43]    voiced ratio (pYIN, 20 ms hop)
  [44]    F0 in semitones re 100 Hz, mean over voiced sub-frames (0 when unvoiced)
  [45]    F0 slope: last voiced - first voiced semitone inside the frame (0 if <2 voiced)
"""
import sys, os, glob, json, numpy as np, soundfile as sf, librosa
from scipy.signal import resample_poly
raw, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
NAMES = [f"logmel{i}" for i in range(40)] + ["energy_mean_db", "energy_max_db", "energy_min_db", "voiced_ratio", "f0_semitone", "f0_slope"]
json.dump(NAMES, open(f"{out}/handcrafted_names.json", "w"))
def fit(x, n):
    return x[:n] if len(x) >= n else np.concatenate([x, np.repeat(x[-1:], n - len(x), 0)])
SH = os.environ.get("SHARD")  # "i/n": process every n-th recording (parallel runs)
for j, d in enumerate(sorted(glob.glob(raw + "/*/"))):
    if SH and j % int(SH.split("/")[1]) != int(SH.split("/")[0]): continue
    fid = os.path.basename(d.rstrip("/\\"))
    if os.path.exists(f"{out}/{fid}_hand.npy"): continue
    a, sr = sf.read(f"{d}{fid}.wav", dtype="float32"); assert sr == 48000
    w = resample_poly(a if a.ndim == 1 else a.mean(1), 1, 3).astype(np.float32); n = int(len(a) / sr / 0.08)
    S = librosa.feature.melspectrogram(y=w, sr=16000, n_fft=400, win_length=400, hop_length=160, n_mels=40, power=2.0).T  # [T10,40]
    lm = np.log(S + 1e-10); T = n * 8; lm = fit(lm, T)[:T].reshape(n, 8, 40).mean(1)
    rms = librosa.feature.rms(y=w, frame_length=400, hop_length=160, center=True)[0]; e = 20 * np.log10(fit(rms[:, None], T)[:T, 0] + 1e-6).reshape(n, 8)
    f0, vf, vp = librosa.pyin(w, fmin=65, fmax=500, sr=16000, frame_length=1024, hop_length=320)  # 20 ms
    f0 = fit(np.nan_to_num(f0)[:, None], n * 4)[:n * 4, 0].reshape(n, 4); vf = fit(vf.astype(float)[:, None], n * 4)[:n * 4, 0].reshape(n, 4) > 0.5
    st = np.where((f0 > 0) & vf, 12 * np.log2(np.maximum(f0, 1) / 100), np.nan)
    f0m = np.nan_to_num(np.nanmean(np.where(np.isnan(st), np.nan, st), 1))
    slope = np.zeros(n)
    for i in range(n):
        v = st[i][~np.isnan(st[i])]
        if len(v) >= 2: slope[i] = v[-1] - v[0]
    X = np.concatenate([lm, e.mean(1, keepdims=True), e.max(1, keepdims=True), e.min(1, keepdims=True), vf.mean(1, keepdims=True), f0m[:, None], slope[:, None]], 1).astype(np.float32)
    assert X.shape == (n, 46) and np.isfinite(X).all(), (X.shape, np.isfinite(X).all())
    np.save(f"{out}/{fid}_hand.npy", X); print(fid, X.shape, "voiced %.2f" % vf.mean(), flush=True)
