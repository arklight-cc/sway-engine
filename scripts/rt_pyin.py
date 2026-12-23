"""Streaming pYIN with the same numbers as librosa.pyin (librosa 0.11, the defaults extract_handcrafted.py uses).
The frame-wise part (YIN + observation probabilities) is local (1024-sample window), so it is computed once per frame.
Viterbi: the forward pass is run frame by frame (same maths as librosa.sequence._viterbi); a frame's state is read by
backtracking from the best state of the newest frame. With the whole file forwarded this equals librosa.pyin exactly.
Live: frames older than LAG frames are committed (their state never changes again); newer ones are re-read on each request.
usage (test): python -I scripts/rt_pyin.py <wav16k> -> compares with librosa.pyin on the same audio."""
import numpy as np, scipy.stats, librosa, numba
import librosa.core.pitch as _P
from librosa import sequence, util
_helper_raw = getattr(_P, "__pyin_helper")
SR, FL, HOP, FMIN, FMAX = 16000, 1024, 320, 65.0, 500.0


@numba.njit(cache=True)
def _fwd_dense(value_prev, log_trans_T, lp):
    m = lp.shape[0]; val = np.empty(m); ptr = np.empty(m, np.uint16)
    for j in range(m):
        row = value_prev + log_trans_T[j]; k = np.argmax(row); ptr[j] = k; val[j] = lp[j] + row[k]
    return val, ptr


@numba.njit(cache=True)
def _fwd_sparse(value_prev, log_trans_T, lp, K, LV, cnt, C):
    """same result as _fwd_dense: every zero transition has the same log value C = log(tiny); the best non-zero one wins
    whenever it is >= max(value_prev) + C (otherwise fall back to the full row, which practically never happens)"""
    m = lp.shape[0]; val = np.empty(m); ptr = np.empty(m, np.uint16); vg = np.max(value_prev)
    for j in range(m):
        best = -np.inf; bk = 0
        for q in range(cnt[j]):
            x = value_prev[K[j, q]] + LV[j, q]
            if x > best: best = x; bk = K[j, q]
        if best > vg + C: ptr[j] = bk; val[j] = lp[j] + best
        else:
            row = value_prev + log_trans_T[j]; k = np.argmax(row); ptr[j] = k; val[j] = lp[j] + row[k]
    return val, ptr


class PyinCore:
    def __init__(s):
        s.min_period = int(np.floor(SR / FMAX)); s.max_period = min(int(np.ceil(SR / FMIN)), FL - 1)
        s.thresholds = np.linspace(0, 1, 101); s.beta_probs = np.diff(scipy.stats.beta.cdf(s.thresholds, 2, 18))
        s.nbps = int(np.ceil(1.0 / 0.1)); s.nb = int(np.floor(12 * s.nbps * np.log2(FMAX / FMIN))) + 1
        msp = round(35.92 * 12 * HOP / SR); tw = msp * s.nbps + 1
        tr = sequence.transition_local(s.nb, tw, window="triangle", wrap=False); tr = np.kron(sequence.transition_loop(2, 1 - 0.01), tr)
        s.tr = tr; s.freqs = FMIN * 2 ** (np.arange(s.nb) / (12 * s.nbps))

    def obs(s, frames):
        """frames [FL, t] (columns = 1024-sample windows) -> log observation probs [t, 2*nb] (float64, librosa's epsilon)"""
        yin = _P._cumulative_mean_normalized_difference(frames, s.min_period, s.max_period); par = _P._parabolic_interpolation(yin)
        helper = np.vectorize(lambda a, b: _helper_raw(a, b, SR, s.thresholds, 2, s.beta_probs, 0.01, s.min_period, FMIN, s.nb, s.nbps), signature="(f,t),(k,t)->(1,d,t),(j,t)")
        op, _ = helper(yin, par); op = op[0]
        return op


class StreamPyin:
    """frames j = 0,1,2,... centred at 320*j samples (librosa center=True with zero padding). get(seg_fn) reads audio [a,b) with zeros outside."""
    def __init__(s, core, lag=500):
        s.c = core; s.lag = lag; s.val = None; s.ptr = []; s.p0 = 0; s.nf = 0; s.commit = {}; s.logp_init = None; s.lpc = {}; s.lpp = {}; s._pk = None; s.known = None; s.pv = None      # pv: provisional forward pass, kept while nf and known stay the same and extended on demand

    def _lps(s, get, j0, j1):
        """log obs rows for frames [j0, j1); rows whose 1024-sample window lies inside the known audio (s.known, samples) are cached"""
        if getattr(s, "_pk", None) != s.known: s.lpp = {}; s._pk = s.known      # rows past the known audio: kept while 'known' stays the same (one epoch)
        miss = [j for j in range(j0, j1) if j not in s.lpc and j not in s.lpp]
        if miss:
            a, b = miss[0], miss[-1] + 1; op = s.c.obs(s.frames(get, a, b))
            if s.logp_init is None: s._init(op)
            lp = s._lp(op)
            for j in range(a, b):
                if s.known is None or HOP * j + FL // 2 <= s.known: s.lpc[j] = lp[j - a]
                elif j not in s.lpp: s.lpp[j] = lp[j - a]
            rows = {j: lp[j - a] for j in range(a, b)}
        else: rows = {}
        return np.stack([s.lpc[j] if j in s.lpc else rows[j] if j in rows else s.lpp[j] for j in range(j0, j1)])

    def _lp(s, op):      # librosa: epsilon = tiny(prob); log of prob + epsilon; prob here is [2nb, t]
        eps = np.finfo(op.dtype).tiny; return np.log(op + eps).T

    def _init(s, op):
        eps = np.finfo(op.dtype).tiny; m = 2 * s.c.nb
        s.log_trans_T = np.ascontiguousarray(np.log(s.c.tr + np.finfo(s.c.tr.dtype).tiny).T); s.logp_init = np.log(np.ones(m) / m + eps)
        nz = [np.nonzero(s.c.tr[:, j] > 0)[0] for j in range(m)]; L = max(len(z) for z in nz); s.cnt = np.array([len(z) for z in nz], np.int64)
        s.K = np.zeros((m, L), np.int64); s.LV = np.zeros((m, L))
        for j, z in enumerate(nz): s.K[j, :len(z)] = z; s.LV[j, :len(z)] = s.log_trans_T[j, z]
        s.C = float(np.log(0.0 + np.finfo(s.c.tr.dtype).tiny))

    def _step(s, val, lp):
        return _fwd_sparse(val, s.log_trans_T, np.ascontiguousarray(lp), s.K, s.LV, s.cnt, s.C)

    def frames(s, get, j0, j1):
        seg = get(HOP * j0 - FL // 2, HOP * (j1 - 1) + FL // 2); return util.frame(seg, frame_length=FL, hop_length=HOP)

    def forward_final(s, get, upto):
        """advance the committed forward pass over frames [nf, upto) (their audio must be final)"""
        if upto <= s.nf: return
        lp = s._lps(get, s.nf, upto)
        for t in range(lp.shape[0]):
            if s.val is None: s.val = lp[t] + s.logp_init; s.ptr.append(None)
            else: s.val, p = s._step(s.val, lp[t]); s.ptr.append(p)
        for j in range(s.nf, upto): s.lpc.pop(j, None)
        s.nf = upto
        if s.lag is not None and s.nf - s.p0 > 2 * s.lag: s._commit(s.nf - s.lag)

    def _back(s, val, extra_ptr):
        st = int(np.argmax(val)); out = []
        for p in reversed(extra_ptr): out.append(st); st = int(p[st])
        for p in reversed(s.ptr[1:]): out.append(st); st = int(p[st])
        out.append(st); return out[::-1]      # states for frames p0 .. nf-1 + len(extra)

    def _commit(s, upto):
        sts = s._back(s.val, [])
        for j in range(s.p0, upto): s.commit[j] = sts[j - s.p0]
        k = upto - s.p0; s.ptr = [None] + s.ptr[k + 1:] if k < len(s.ptr) else [None]; s.p0 = upto
        for j in [j for j in s.commit if j < upto - 4 * s.lag]: del s.commit[j]

    def states(s, get, j0, j1, prov_upto=None):
        """states of frames [j0, j1); frames >= nf (not final yet) are forwarded provisionally (audio as it is now) up to max(j1, prov_upto)"""
        J = max(j1, prov_upto or 0); extra = []; val = s.val; J0 = s.nf
        pv = s.pv
        if pv is not None and pv["nf"] == s.nf and pv["known"] == s.known and pv["val0"] is s.val:
            if J <= pv["J"]: extra, val = pv["extra"][:J - s.nf], (pv["vals"][J - s.nf - 1] if J > s.nf else s.val); J0 = J
            else: extra = list(pv["extra"]); val = pv["vals"][-1] if pv["vals"] else s.val; J0 = pv["J"]
        vals = [] if J0 == s.nf else None
        if J > J0:
            lp = s._lps(get, J0, J)
            for t in range(lp.shape[0]):
                if val is None: val = lp[t] + s.logp_init; extra.append(None)
                else: val, p = s._step(val, lp[t]); extra.append(p)
                if vals is not None: vals.append(val)
                elif pv is not None and J > pv["J"]: pv["vals"].append(val)
            if vals is not None: s.pv = dict(nf=s.nf, known=s.known, val0=s.val, J=J, extra=list(extra), vals=vals)
            elif pv is not None: pv["extra"] = list(extra); pv["J"] = J
        if s.val is None and extra and extra[0] is None:      # nothing committed yet: the first provisional frame is the initial one
            sts = s._back_from_scratch(val, extra)
        else: sts = s._back(val, extra)
        out = []
        for j in range(j0, j1): out.append(s.commit[j] if j < s.p0 else sts[j - s.p0])
        return np.array(out)

    def _back_from_scratch(s, val, extra):
        st = int(np.argmax(val)); out = []
        for p in reversed(extra[1:]): out.append(st); st = int(p[st])
        out.append(st); return out[::-1]

    def f0_voiced(s, sts):
        nb = s.c.nb; f0 = s.c.freqs[sts % nb]; v = sts < nb; return np.where(v, f0, np.nan), v


if __name__ == "__main__":
    import sys, soundfile as sf, time
    w, sr = sf.read(sys.argv[1], dtype="float32"); w = w.mean(1) if w.ndim > 1 else w; assert sr == SR; w = w[:SR * 30]
    t = time.time(); f0, vf, _ = librosa.pyin(w, fmin=FMIN, fmax=FMAX, sr=SR, frame_length=FL, hop_length=HOP); t_ref = time.time() - t
    n = len(f0); get = lambda a, b: np.concatenate([np.zeros(max(0, -a), np.float32), w[max(0, a):max(0, min(b, len(w)))], np.zeros(max(0, b - max(a, len(w))), np.float32)])[:b - a]
    sp = StreamPyin(PyinCore(), lag=None); t = time.time(); sp.forward_final(get, n); sts = sp.states(get, 0, n); t_s = time.time() - t
    f1, v1 = sp.f0_voiced(sts)
    print("full forward: voiced agree %.4f, f0 max diff %.3g Hz (ref %.1fs, stream %.1fs)" % ((v1 == vf).mean(), np.nanmax(np.abs(np.nan_to_num(f1) - np.nan_to_num(f0))), t_ref, t_s))
    # live: forward 0.4 s at a time (frames final 0.5 s later), read frames as they become needed with the frames known by then
    sp = StreamPyin(PyinCore(), lag=500); got = np.zeros(n, int) - 1; t = time.time()
    for b in range(0, n, 20):
        sp.known = min(len(w), 320 * (b + 20 + 25)); fin = max(0, b + 20 - 25); sp.forward_final(get, fin); s_ = sp.states(get, b, min(n, b + 20), prov_upto=min(n, b + 20 + 25)); got[b:b + len(s_)] = s_
    f2, v2 = sp.f0_voiced(got)
    print("live (0.4 s blocks, 0.5 s look-ahead): voiced agree %.4f, f0 agree (within 1 bin) %.4f, %.2f ms per 1 s of audio" % ((v2 == vf).mean(), (np.abs(np.nan_to_num(f2) - np.nan_to_num(f0)) < 1.0).mean(), 1000 * (time.time() - t) / (n / 50)))
