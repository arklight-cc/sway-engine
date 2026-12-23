"""Constants and reference dumps for the TypeScript front end (ts/).
usage: python -I scripts/ts_export_frontend.py <speech.wav> [secs]
writes ts/assets/frontend.json (mel bank, STFT window, pYIN constants: all from librosa, so TS needs no librosa) and
data/ts_ref/frontend_*.bin + frontend_ref.json (inputs and Python outputs the TS tests compare with)."""
import sys, os, json, numpy as np, librosa, soundfile as sf
from scipy.signal import resample_poly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rt_pyin import PyinCore, StreamPyin, HOP, FL

wavp = sys.argv[1]; secs = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
c = PyinCore(); sp = StreamPyin(c, lag=None); sp._init(np.ones((2 * c.nb, 1)))
melb = librosa.filters.mel(sr=16000, n_fft=400, n_mels=40)       # float32 [40, 201]
win = librosa.filters.get_window("hann", 400, fftbins=True)       # float64, what librosa.stft uses
C = dict(sr=16000, mel=melb.astype(float).tolist(), win=win.tolist(),
         pyin=dict(min_period=c.min_period, max_period=c.max_period, nb=c.nb, nbps=c.nbps, fmin=65.0, thresholds=c.thresholds.tolist(), beta_probs=c.beta_probs.tolist(),
                   freqs=c.freqs.tolist(), logp_init=float(sp.logp_init[0]), C=sp.C, cnt=sp.cnt.tolist(), K=[sp.K[j, :sp.cnt[j]].tolist() for j in range(2 * c.nb)],
                   LV=[sp.LV[j, :sp.cnt[j]].tolist() for j in range(2 * c.nb)]))
json.dump(C, open("ts/assets/frontend.json", "w"))

# reference: 48 kHz wav -> 16 kHz (resample_poly as the clients do), mel/energy rows, pYIN states (whole-file and live)
a, sr = sf.read(wavp, dtype="float32"); a = a.mean(1) if a.ndim > 1 else a; a = a[:int(sr * secs)].astype(np.float32)
w = resample_poly(a, 16000, sr).astype(np.float32)
R = "data/ts_ref/"; a.tofile(R + "frontend_in48k.f32"); w.tofile(R + "frontend_16k.f32")
for up, dn, nm in [(2, 3, "24k"), (160, 441, "44k")]:      # other input rates: input = the 16 kHz signal resampled up, so the test is self-contained
    src = resample_poly(w, dn, up).astype(np.float32); src.tofile(R + f"frontend_in{nm}.f32"); resample_poly(src, up, dn).astype(np.float32).tofile(R + f"frontend_out{nm}.f32")
# mel / energy rows k = 0..K-1 (80 ms), as LiveFeat.hand: seg = [1280k - 200, 1280(k+1) - 160 + 200)
get = lambda x, lo, hi: np.concatenate([np.zeros(max(0, -lo), np.float32), x[max(0, lo):max(0, min(hi, len(x)))], np.zeros(max(0, hi - max(lo, len(x))), np.float32)])[:hi - lo]
K = len(w) // 1280 - 1; seg = get(w, -200, 160 * (8 * K - 1) + 200)
S = np.einsum("...ft,mf->...mt", np.abs(librosa.stft(seg, n_fft=400, hop_length=160, win_length=400, center=False)) ** 2, melb, optimize=True).T
lm = np.log(S + 1e-10).reshape(K, 8, 40).mean(1); rms = librosa.feature.rms(y=seg, frame_length=400, hop_length=160, center=False)[0]; e = 20 * np.log10(rms + 1e-6).reshape(K, 8)
mel_rows = np.concatenate([lm, e.mean(1, keepdims=True), e.max(1, keepdims=True), e.min(1, keepdims=True)], 1).astype(np.float32); mel_rows.tofile(R + "frontend_mel43.f32")
# pYIN: log obs rows, whole-file states, and the live schedule of rt_pyin's self-test (0.4 s blocks, 0.5 s look-ahead)
n = 1 + len(w) // HOP; g = lambda lo, hi: get(w, lo, hi)
lp = sp._lp(c.obs(sp.frames(g, 0, n))); lp.astype(np.float64).tofile(R + "frontend_pyin_logobs.f64")
s1 = StreamPyin(c, lag=None); s1.forward_final(g, n); st_full = s1.states(g, 0, n)
s2 = StreamPyin(c, lag=500); st_live = np.zeros(n, int) - 1
for b in range(0, n, 20):
    s2.known = min(len(w), 320 * (b + 20 + 25)); fin = max(0, b + 20 - 25); s2.forward_final(g, fin); s_ = s2.states(g, b, min(n, b + 20), prov_upto=min(n, b + 20 + 25)); st_live[b:b + len(s_)] = s_
st_full.astype(np.int32).tofile(R + "frontend_pyin_full.i32"); st_live.astype(np.int32).tofile(R + "frontend_pyin_live.i32")
json.dump(dict(wav=wavp, secs=secs, n16=len(w), K=K, nfr=n, mel_cols=43, nb=c.nb), open(R + "frontend_ref.json", "w"))
print("frontend.json + refs:", len(w), "samples,", K, "mel rows,", n, "pYIN frames")
