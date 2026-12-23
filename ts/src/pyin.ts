/**
 * Streaming pYIN, port of scripts/rt_pyin.py (same numbers as librosa.pyin 0.11 with fmin 65, fmax 500, sr 16000,
 * frame 1024, hop 320). Frames j = 0, 1, ... are centred at 320 j (zeros outside the audio).
 * obs(): YIN cumulative mean normalised difference + parabolic shifts + pYIN observation probabilities (librosa's
 * __pyin_helper), as log probabilities [2 nb]. StreamPyin: the Viterbi forward pass frame by frame, with committed
 * (final) frames and a provisional tail, as rt_pyin.StreamPyin.
 */
import { frontendConsts } from './assets.ts';

export const SR = 16000, FL = 1024, HOP = 320;
const TINY32 = 1.1754943508222875e-38, TINY64 = 2.2250738585072014e-308;

/** round half to even (numpy.round) */
const rint = (x: number): number => {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
};

export class PyinCore {
  readonly minP: number; readonly maxP: number; readonly nb: number; readonly nbps: number; readonly fmin: number;
  readonly thr: Float64Array; readonly beta: Float64Array; readonly freqs: Float64Array;
  readonly logpInit: number; readonly C: number;
  readonly cnt: Int32Array; readonly K: Int32Array[]; readonly LV: Float64Array[];
  private logT: Float64Array | null = null;      // dense log transitions, built only for the (rare) fallback

  constructor() {
    const P = frontendConsts().pyin;
    this.minP = P.min_period; this.maxP = P.max_period; this.nb = P.nb; this.nbps = P.nbps; this.fmin = P.fmin;
    this.thr = Float64Array.from(P.thresholds); this.beta = Float64Array.from(P.beta_probs); this.freqs = Float64Array.from(P.freqs);
    this.logpInit = P.logp_init; this.C = P.C;
    this.cnt = Int32Array.from(P.cnt); this.K = P.K.map((r) => Int32Array.from(r)); this.LV = P.LV.map((r) => Float64Array.from(r));
  }

  /** one 1024-sample frame -> log observation probabilities [2 nb] (float64, librosa's epsilon) */
  obs(fr: Float32Array | Float64Array): Float64Array {
    const { minP, maxP, nb } = this, N = FL;
    // autocorrelation lags 0..maxP and cumulative energy
    const acf = new Float64Array(maxP + 1);
    for (let k = 0; k <= maxP; k++) { let s = 0; for (let n = 0; n + k < N; n++) s += fr[n]! * fr[n + k]!; acf[k] = s; }
    const cs = new Float64Array(maxP + 1);
    let c = 0;
    for (let n = 0; n <= maxP; n++) { c += fr[n]! * fr[n]!; cs[n] = c; }
    // difference function d[k] = 2 (acf0 - acf[k]) - cumsq[k - 1], k = 1..maxP; cumulative mean normalised
    const d = new Float64Array(maxP + 1);
    for (let k = 1; k <= maxP; k++) d[k] = 2 * (acf[0]! - acf[k]!) - cs[k - 1]!;
    const L = maxP - minP + 1, yin = new Float64Array(L);
    let cm = 0;
    const cmean = new Float64Array(maxP + 1);      // cmean[k] = mean(d[1..k])
    for (let k = 1; k <= maxP; k++) { cm += d[k]!; cmean[k] = cm / k; }
    for (let i = 0; i < L; i++) { const den = cmean[minP + i]!; yin[i] = d[minP + i]! / (den + TINY32); }
    // parabolic interpolation shifts (librosa _pi_stencil, ends 0)
    const sh = new Float64Array(L);
    for (let i = 1; i < L - 1; i++) {
      const a = yin[i + 1]! + yin[i - 1]! - 2 * yin[i]!, b = (yin[i + 1]! - yin[i - 1]!) / 2;
      sh[i] = Math.abs(b) >= Math.abs(a) ? 0 : -b / a;
    }
    // troughs (librosa util.localmin, first and last element as in __pyin_helper)
    const tr: number[] = [];
    for (let i = 0; i < L; i++) {
      const isT = i === 0 ? yin[0]! < yin[1]! : i === L - 1 ? yin[i]! < yin[i - 1]! : yin[i]! < yin[i - 1]! && yin[i]! <= yin[i + 1]!;
      if (isT) tr.push(i);
    }
    const op = new Float64Array(2 * nb);
    if (tr.length) {
      const nT = this.thr.length - 1, lam = 2;
      const probs = new Float64Array(tr.length);
      const pos = new Int32Array(nT), nTr = new Int32Array(nT);
      for (let q = 0; q < nT; q++) for (const t of tr) if (yin[t]! < this.thr[q + 1]!) nTr[q]!++;
      const norm = (1 - Math.exp(-lam));
      for (let ti = 0; ti < tr.length; ti++) {
        const h = yin[tr[ti]!]!;
        let p = 0;
        for (let q = 0; q < nT; q++) {
          if (!(h < this.thr[q + 1]!)) continue;
          const k = pos[q]!; pos[q] = k + 1;      // position among the troughs below this threshold (cumsum - 1)
          const n = nTr[q]!;
          p += ((norm * Math.exp(-lam * k)) / (1 - Math.exp(-lam * n))) * this.beta[q]!;      // scipy.stats.boltzmann.pmf(k, 2, n)
        }
        probs[ti] = p;
      }
      let gm = 0;
      for (let ti = 1; ti < tr.length; ti++) if (yin[tr[ti]!]! < yin[tr[gm]!]!) gm = ti;
      let below = 0;
      for (let q = 0; q < nT; q++) if (!(yin[tr[gm]!]! < this.thr[q + 1]!)) below++;
      let sb = 0;
      for (let q = 0; q < below; q++) sb += this.beta[q]!;
      probs[gm]! += 0.01 * sb;
      for (let ti = 0; ti < tr.length; ti++) {
        const pr = Math.fround(probs[ti]!);      // yin_probs is float32 in librosa
        if (pr === 0) continue;
        const period = minP + tr[ti]! + sh[tr[ti]!]!, f0 = SR / period;
        let bin = rint(12 * this.nbps * Math.log2(f0 / this.fmin));
        bin = Math.min(Math.max(bin, 0), nb);
        op[bin] = pr;
      }
    }
    let vp = 0;
    for (let i = 0; i < nb; i++) vp += op[i]!;
    vp = Math.min(Math.max(vp, 0), 1);
    for (let i = nb; i < 2 * nb; i++) op[i] = (1 - vp) / nb;
    for (let i = 0; i < 2 * nb; i++) op[i] = Math.log(op[i]! + TINY64);
    return op;
  }

  /** one forward step: (best previous value + log transition) for every state, as rt_pyin._fwd_sparse */
  step(prev: Float64Array, lp: Float64Array): { val: Float64Array; ptr: Uint16Array } {
    const m = 2 * this.nb, val = new Float64Array(m), ptr = new Uint16Array(m);
    let vg = -Infinity;
    for (let i = 0; i < m; i++) if (prev[i]! > vg) vg = prev[i]!;
    for (let j = 0; j < m; j++) {
      const K = this.K[j]!, LV = this.LV[j]!;
      let best = -Infinity, bk = 0;
      for (let q = 0; q < K.length; q++) { const x = prev[K[q]!]! + LV[q]!; if (x > best) { best = x; bk = K[q]!; } }
      if (best > vg + this.C) { ptr[j] = bk; val[j] = lp[j]! + best; }
      else {      // full row (practically never)
        const T = this.dense();
        let bv = -Infinity, k = 0;
        for (let i = 0; i < m; i++) { const x = prev[i]! + T[j * m + i]!; if (x > bv) { bv = x; k = i; } }
        ptr[j] = k; val[j] = lp[j]! + bv;
      }
    }
    return { val, ptr };
  }

  private dense(): Float64Array {
    if (this.logT) return this.logT;
    const m = 2 * this.nb, T = new Float64Array(m * m).fill(this.C);
    for (let j = 0; j < m; j++) { const K = this.K[j]!, LV = this.LV[j]!; for (let q = 0; q < K.length; q++) T[j * m + K[q]!] = LV[q]!; }
    this.logT = T;
    return T;
  }
}

const argmax = (v: Float64Array): number => { let k = 0; for (let i = 1; i < v.length; i++) if (v[i]! > v[k]!) k = i; return k; };

/** audio reader: samples [a, b) with zeros outside what is there */
export type Get = (a: number, b: number) => Float32Array;

export class StreamPyin {
  readonly c: PyinCore; readonly lag: number | null;
  /** samples of audio known now (live voice), or null (all final); rows whose window lies inside are cached */
  known: number | null = null;
  nf = 0;                                 // frames forwarded (final)
  private val: Float64Array | null = null;
  private ptr: (Uint16Array | null)[] = [];
  private p0 = 0;
  private commit = new Map<number, number>();
  readonly lpc = new Map<number, Float64Array>();      // log obs rows of final audio (dropped by the caller when audio changes)
  private lpp = new Map<number, Float64Array>(); private pk: number | null | undefined = undefined;
  private pv: { nf: number; known: number | null; val0: Float64Array | null; J: number; extra: (Uint16Array | null)[]; vals: Float64Array[] } | null = null;

  constructor(core: PyinCore, lag: number | null = 500) { this.c = core; this.lag = lag; }

  private lps(get: Get, j0: number, j1: number): Float64Array[] {
    if (this.pk !== this.known) { this.lpp = new Map(); this.pk = this.known; }
    const out: Float64Array[] = [];
    for (let j = j0; j < j1; j++) {
      let r = this.lpc.get(j) ?? this.lpp.get(j);
      if (!r) {
        r = this.c.obs(get(HOP * j - FL / 2, HOP * j + FL / 2));
        if (this.known === null || HOP * j + FL / 2 <= this.known) this.lpc.set(j, r); else this.lpp.set(j, r);
      }
      out.push(r);
    }
    return out;
  }

  private stepFrom(val: Float64Array | null, lp: Float64Array): { val: Float64Array; ptr: Uint16Array | null } {
    if (val === null) { const v = new Float64Array(lp.length); for (let i = 0; i < lp.length; i++) v[i] = lp[i]! + this.c.logpInit; return { val: v, ptr: null }; }
    return this.c.step(val, lp);
  }

  /** advance the committed forward pass over frames [nf, upto) (their audio must be final) */
  forwardFinal(get: Get, upto: number): void {
    if (upto <= this.nf) return;
    for (const lp of this.lps(get, this.nf, upto)) { const r = this.stepFrom(this.val, lp); this.val = r.val; this.ptr.push(r.ptr); }
    for (let j = this.nf; j < upto; j++) this.lpc.delete(j);
    this.nf = upto;
    if (this.lag !== null && this.nf - this.p0 > 2 * this.lag) this.doCommit(this.nf - this.lag);
  }

  private back(val: Float64Array, extra: (Uint16Array | null)[]): number[] {
    let st = argmax(val);
    const out: number[] = [];
    for (let i = extra.length - 1; i >= 0; i--) { out.push(st); st = extra[i]![st]!; }
    for (let i = this.ptr.length - 1; i >= 1; i--) { out.push(st); st = this.ptr[i]![st]!; }
    out.push(st);
    return out.reverse();
  }

  private doCommit(upto: number): void {
    const sts = this.back(this.val!, []);
    for (let j = this.p0; j < upto; j++) this.commit.set(j, sts[j - this.p0]!);
    const k = upto - this.p0;
    this.ptr = k < this.ptr.length ? [null, ...this.ptr.slice(k + 1)] : [null];
    this.p0 = upto;
    for (const j of [...this.commit.keys()]) if (j < upto - 4 * this.lag!) this.commit.delete(j);
  }

  /** states of frames [j0, j1); frames >= nf are forwarded provisionally (audio as it is now) up to max(j1, provUpto) */
  states(get: Get, j0: number, j1: number, provUpto = 0): Int32Array {
    const J = Math.max(j1, provUpto);
    let extra: (Uint16Array | null)[] = [], val = this.val, J0 = this.nf;
    const pv = this.pv;
    if (pv && pv.nf === this.nf && pv.known === this.known && pv.val0 === this.val) {
      if (J <= pv.J) { extra = pv.extra.slice(0, J - this.nf); val = J > this.nf ? pv.vals[J - this.nf - 1]! : this.val; J0 = J; }
      else { extra = [...pv.extra]; val = pv.vals.length ? pv.vals[pv.vals.length - 1]! : this.val; J0 = pv.J; }
    }
    const fresh = J0 === this.nf ? ([] as Float64Array[]) : null;
    if (J > J0) {
      for (const lp of this.lps(get, J0, J)) {
        const r = this.stepFrom(val, lp); val = r.val; extra.push(r.ptr);
        if (fresh) fresh.push(val); else if (pv && J > pv.J) pv.vals.push(val);
      }
      if (fresh) this.pv = { nf: this.nf, known: this.known, val0: this.val, J, extra: [...extra], vals: fresh };
      else if (pv) { pv.extra = [...extra]; pv.J = J; }
    }
    let sts: number[];
    if (this.val === null && extra.length && extra[0] === null) {      // nothing committed yet: the first provisional frame is the initial one
      let st = argmax(val!);
      sts = [];
      for (let i = extra.length - 1; i >= 1; i--) { sts.push(st); st = extra[i]![st]!; }
      sts.push(st); sts.reverse();
    } else sts = this.back(val!, extra);
    const out = new Int32Array(j1 - j0);
    for (let j = j0; j < j1; j++) out[j - j0] = j < this.p0 ? this.commit.get(j)! : sts[j - this.p0]!;
    return out;
  }

  /** f0 (Hz, NaN when unvoiced) and voiced flags of states */
  f0Voiced(sts: Int32Array): { f0: Float64Array; voiced: Uint8Array } {
    const nb = this.c.nb, f0 = new Float64Array(sts.length), v = new Uint8Array(sts.length);
    for (let i = 0; i < sts.length; i++) { const s = sts[i]!; v[i] = s < nb ? 1 : 0; f0[i] = s < nb ? this.c.freqs[s % nb]! : NaN; }
    return { f0, voiced: v };
  }
}
