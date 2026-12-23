/**
 * The real-time engine in TypeScript: a line-by-line port of scripts/rt_core.py (Audio, LiveFeat, Profile, Vad, Tags,
 * face_shift, frown, Engine, to_pose).
 * Omni runs in the resident GGML process (omni_proc.ts, window normalisation in the process), so every step that may need Omni is async.
 * Random draws: rng.ts (mulberry32), the same streams as rt_core with RT_RNG=shared.
 * Numbers: float64 inside; the places where rt_core rounds to float16 (Omni 80 ms rows, the 558-d input rows,
 * mouth z) round the same way (Math.f16round); per-sample state kept as float32 like rt_core's float32 arrays.
 */
import { Weights, Prior, vqDecode, hazardStep, blinkShape, mouthHead, sigmoid, type Tensor } from './nn.ts';
import { Mulberry, softmax } from './rng.ts';
import { melRows } from './mel.ts';
import { PyinCore, StreamPyin } from './pyin.ts';
import type { OmniProc } from './omni_proc.ts';

export const SR = 16000, FR = 0.08, FPS = 37.5;
const f16 = Math.f16round, f32 = Math.fround;
const clip = (v: number, a: number, b: number) => Math.min(Math.max(v, a), b);
/** numpy.interp for one x */
function interp(x: number, xp: ArrayLike<number>, fp: ArrayLike<number>): number {
  const n = xp.length;
  if (x <= xp[0]!) return fp[0]!;
  if (x >= xp[n - 1]!) return fp[n - 1]!;
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xp[m]! <= x) lo = m; else hi = m; }
  return fp[lo]! + (fp[hi]! - fp[lo]!) * (x - xp[lo]!) / (xp[hi]! - xp[lo]!);
}
const floorDiv = (a: number, b: number) => Math.floor(a / b);

// ---------------- constants and models ----------------
export class Models {
  w: Weights; J: any; k: any; NX: number; nets: Record<string, Prior> = {};
  pca: { mean: Tensor; comp: Tensor }; emo: { mu: Tensor; sd: Tensor; mean: Tensor; comp: Tensor; coef: Tensor; icpt: Tensor; WIN: number };
  smile: { mu: Tensor; sd: Tensor; coef: Tensor; b: number }; st: { mu: Tensor; sd: Tensor }; R_: Tensor;
  eye: { coef: Tensor; mu: Tensor; sd: Tensor; icpt: number; res: number; Lq3: number[][]; T3: number[][]; lib: Float32Array[] };
  tok: Record<string, { ch: number[]; K: number; cen: Tensor; sdv: Tensor; sdx: Tensor }> = {};
  lo: Tensor; hi: Tensor; EXTRA: Tensor; GB: Tensor; psd: Tensor; vsd: Tensor;
  constructor(dir: string) {
    this.w = new Weights(`${dir}/engine.json`, `${dir}/engine.bin`); const w = this.w, J = w.meta; this.J = J; this.k = J.k; this.NX = J.NX;
    if (J.std.OMASK !== '1' || J.std.VOWEL !== '2' || J.std.IDLE_FIX !== '1' || J.std.EMO_GAIN !== '1') throw new Error('engine export does not have the released settings');
    for (const name of Object.keys(J.nets)) this.nets[name] = new Prior(w, name, J.nets[name], J.AWIN);
    this.pca = { mean: w.get('opca.mean'), comp: w.get('opca.components') };
    this.emo = { mu: w.get('emo.mu'), sd: w.get('emo.sd'), mean: w.get('emo.pca.mean'), comp: w.get('emo.pca.components'), coef: w.get('emo.lr.coef'), icpt: w.get('emo.lr.intercept'), WIN: J.emo_WIN };
    this.smile = { mu: w.get('smile.mu'), sd: w.get('smile.sd'), coef: w.get('smile.coef'), b: J.smile_b };
    this.st = { mu: w.get('st.mu46'), sd: w.get('st.sd46') }; this.R_ = w.get('R_');
    const L = w.get('eye.Lq3'), T = w.get('eye.T3'), nq = L.shape[1]!, libD = w.has('eye.lib') ? w.get('eye.lib').d : new Float32Array(0), lib: Float32Array[] = []; let o = 0;
    for (const len of J.eye.lib_len as number[]) { lib.push(libD.slice(o, o + len)); o += len; }
    this.eye = { coef: w.get('eye.ridge_coef'), mu: w.get('eye.mu'), sd: w.get('eye.sd'), icpt: J.eye.ridge_icpt, res: J.eye.res_std,
      Lq3: [0, 1, 2].map((s) => Array.from(L.d.subarray(s * nq, (s + 1) * nq))), T3: [0, 1, 2].map((s) => Array.from(T.d.subarray(s * nq, (s + 1) * nq))), lib };
    for (const g of J.groups) this.tok[g.name] = { ch: g.ch, K: g.K, cen: w.get(`tok.${g.name}.cen`), sdv: w.get(`tok.${g.name}.sdv`), sdx: w.get(`tok.${g.name}.sdx`) };
    this.lo = w.get('lo'); this.hi = w.get('hi'); this.EXTRA = w.get('EXTRA'); this.GB = w.get('GB'); this.psd = w.get('psd'); this.vsd = w.get('vsd');
  }
  /** (x - mean) @ components.T for one 1024 row -> 512 */
  pcaT(x: ArrayLike<number>): Float64Array {
    const { mean, comp } = this.pca, [K, D] = comp.shape as [number, number], c = new Float64Array(D), z = new Float64Array(K);
    for (let i = 0; i < D; i++) c[i] = x[i]! - mean.d[i]!;
    for (let k = 0; k < K; k++) { let s = 0; const o = k * D; for (let i = 0; i < D; i++) s += c[i]! * comp.d[o + i]!; z[k] = s; }
    return z;
  }
  /** emo classifier: predict_proba(pca.transform((X - mu) / sd)) for one 2048 row (multinomial softmax) */
  emoProba(X: ArrayLike<number>): Float64Array {
    const e = this.emo, [K, D] = e.comp.shape as [number, number], c = new Float64Array(D), z = new Float64Array(K);
    for (let i = 0; i < D; i++) c[i] = (X[i]! - e.mu.d[i]!) / e.sd.d[i]! - e.mean.d[i]!;
    for (let k = 0; k < K; k++) { let s = 0; for (let i = 0; i < D; i++) s += c[i]! * e.comp.d[k * D + i]!; z[k] = s; }
    const C = e.coef.shape[0]!, lg = new Float64Array(C);
    for (let j = 0; j < C; j++) { let s = e.icpt.d[j]!; for (let k = 0; k < K; k++) s += z[k]! * e.coef.d[j * K + k]!; lg[j] = s; }
    return softmax(lg);
  }
  prof(name: 'self' | 'default'): ProfileData {
    const g = (k: string) => Float64Array.from(this.w.get(`prof.${name}.${k}`).d), q = this.J.prof[name];
    return { mu: g('mu'), sd: g('sd'), zmu: g('zmu'), zsd: g('zsd'), q0: q.q0, q1: q.q1 };
  }
}

// ---------------- Audio ----------------
/** one voice, 16 kHz. live ('o'): known up to the newest sample; not live ('s'): clips written at their start, zeros elsewhere */
export class Audio {
  base = 0; buf = new Float32Array(0); known: number; hard: [number, number][] = []; live: boolean;
  constructor(live: boolean) { this.live = live; this.known = live ? 0 : Infinity; }
  private grow(end: number) {
    if (end - this.base > this.buf.length) { const nb = new Float32Array(end - this.base + SR * 10); nb.set(this.buf); this.buf = nb; }
  }
  write(a: number, x: Float32Array) {
    a = Math.trunc(a);
    if (a < this.base) { x = x.subarray(this.base - a); a = this.base; }
    if (!x.length) return;
    this.grow(a + x.length); this.buf.set(x, a - this.base);
    if (this.live) this.known = Math.max(this.known, a + x.length); else this.hard.push([a, a + x.length]);
  }
  cut(a: number) {
    a = Math.max(Math.trunc(a), this.base);
    if (a - this.base < this.buf.length) this.buf.fill(0, a - this.base);
    this.hard.push([a, 1e15]);
  }
  get(a: number, b: number): Float32Array {
    const out = new Float32Array(b - a), lo = Math.max(a, this.base), hi = Math.min(b, this.base + this.buf.length, this.live ? this.known : b);
    if (hi > lo) out.set(this.buf.subarray(lo - this.base, hi - this.base), lo - a);
    return out;
  }
  trim(keep: number) {
    keep = Math.trunc(keep);
    if (keep > this.base + SR * 20) { const d = Math.min(keep - this.base, this.buf.length); this.buf = this.buf.slice(d); this.base += d; }
  }
}

// ---------------- features of one voice ----------------
interface Block { t: Float64Array; Y: Float32Array[]; kk: Int32Array; ia: number; ib: number; kn: number }
type MelRow = Float32Array;   // 43: log-mel 40, energy mean, max, min

export class LiveFeat {
  static REF = Math.trunc(0.4 * SR);
  blocks = new Map<number, Block>(); melc = new Map<number, MelRow>(); mzc = new Map<number, Float32Array>(); hc = new Map<number, Float32Array>();
  pcO80 = new Map<number, Float32Array>(); pcMz = new Map<number, Float32Array>(); pcH = new Map<number, Float32Array>();
  settled = 0; epAt = -1; changed = false; py: StreamPyin;
  M: Models; au: Audio; omni: OmniProc; getf: (a: number, b: number) => Float32Array;
  constructor(M: Models, au: Audio, omni: OmniProc, pyc: PyinCore) {
    this.M = M; this.au = au; this.omni = omni; this.py = new StreamPyin(pyc, 500); this.getf = (a, b) => this.au.get(a, b);
  }
  private clearPc() { this.pcO80.clear(); this.pcMz.clear(); this.pcH.clear(); }
  setNow(nowSmp: number) {
    this.settled = Math.min(this.au.known, nowSmp);
    this.py.known = this.settled === Infinity ? null : Math.trunc(this.epAt >= 0 ? this.epAt : this.settled);
    this.changed = this.au.hard.length > 0 || (this.settled !== Infinity && this.settled - this.epAt >= 0.2 * SR) || (this.settled === Infinity && this.epAt !== Infinity);
    if (this.changed) { this.clearPc(); this.epAt = this.settled; }
    if (this.py.known !== null) this.py.known = Math.trunc(this.epAt);
    for (const [a, b] of this.au.hard) {
      for (const [k, v] of [...this.blocks]) if (v.ia < b && v.ib > a) this.blocks.delete(k);
      for (const k of [...this.melc.keys()]) if (1280 * k - 200 < b && 1280 * k + 1280 + 200 > a) this.melc.delete(k);
      for (const k of [...this.hc.keys()]) if (1280 * k - 10000 < b && 1280 * k + 10000 > a) this.hc.delete(k);
      for (const j of [...this.mzc.keys()]) if (320 * j - Math.trunc(4.5 * SR) < b && 320 * j + SR > a) this.mzc.delete(j);
      for (const j of [...this.py.lpc.keys()]) if (320 * j - 512 < b && 320 * j + 512 > a) this.py.lpc.delete(j);
    }
    this.au.hard = [];
  }
  private valid(v: Block) { return v.ib <= v.kn || (this.au.known < v.ib && this.au.known - v.kn < LiveFeat.REF); }
  private win(b: number): [number, number, number] {
    const k = this.M.k, b0 = b * k.BLK, s0 = Math.max(0, b0 - k.LC), e0 = b0 + k.BLK + k.RC;
    return [b0, Math.trunc(s0 * SR), Math.trunc(e0 * SR)];
  }
  async needBlocks(bs: number[]) {
    const todo = bs.filter((b) => !this.blocks.has(b) || !this.valid(this.blocks.get(b)!));
    if (!todo.length) return;
    const groups = new Map<number, [number, number, number, number][]>();
    for (const b of todo) { const [b0, ia, ib] = this.win(b); const L = ib - ia; if (!groups.has(L)) groups.set(L, []); groups.get(L)!.push([b, b0, ia, ib]); }
    const BLK = this.M.k.BLK;
    for (const [L, items] of groups) {
      const x = new Float32Array(items.length * L);
      items.forEach(([, , ia, ib], i) => x.set(this.au.get(ia, ib), i * L));
      const r = await this.omni.encode(x, items.length, L, true), F = r.F;      // window normalisation in the process (double; rt_core RT_OMNI=ggml)
      items.forEach(([b, b0, ia, ib], i) => {
        const t: number[] = [], Y: Float32Array[] = [], kk: number[] = [], base = Math.round(ia / SR / 0.02);
        for (let f = 0; f < F; f++) {
          const tf = ia / SR + 0.02 * (f + 0.5);
          if (tf >= b0 && tf < b0 + BLK) { t.push(tf); Y.push(r.feats.slice((i * F + f) * 1024, (i * F + f + 1) * 1024)); kk.push(base + f); }
        }
        for (let k_ = 5 * b; k_ < 5 * b + 5; k_++) this.pcO80.delete(k_);
        this.blocks.set(b, { t: Float64Array.from(t), Y, kk: Int32Array.from(kk), ia, ib, kn: this.au.known });
      });
    }
  }
  /** the 80 ms grid of Omni (interp at frame centres), float16 values */
  async omni80(ks: number[]): Promise<Float32Array[]> {
    await this.needBlocks([...new Set(ks.map((k) => floorDiv(k, 5)))].sort((a, b) => a - b));
    return ks.map((k) => {
      const c = this.pcO80.get(k); if (c) return c;
      const v = this.blocks.get(floorDiv(k, 5))!, t = v.t, Y = v.Y, tk = FR * k + FR / 2;
      let j = -1; for (let q = 0; q < t.length; q++) if (t[q]! <= tk) j = q;      // searchsorted(side=right) - 1
      const o = new Float32Array(1024);
      if (j < 0) for (let d = 0; d < 1024; d++) o[d] = f16(Y[0]![d]!);
      else if (j >= t.length - 1) for (let d = 0; d < 1024; d++) o[d] = f16(Y[Y.length - 1]![d]!);
      else { const y0 = Y[j]!, y1 = Y[j + 1]!; for (let d = 0; d < 1024; d++) o[d] = f16((y1[d]! - y0[d]!) / (t[j + 1]! - t[j]!) * (tk - t[j]!) + y0[d]!); }
      this.pcO80.set(k, o); return o;
    });
  }
  async omni20(js: number[]): Promise<Float32Array[]> {
    await this.needBlocks([...new Set(js.map((j) => floorDiv(j, 20)))].sort((a, b) => a - b));
    const out: Float32Array[] = [];
    for (const j of js) {
      let row = new Float32Array(1024);
      for (const b of [floorDiv(j, 20), floorDiv(j, 20) - 1, floorDiv(j, 20) + 1]) {
        if (b < 0) continue;
        if (!this.blocks.has(b)) await this.needBlocks([b]);
        const v = this.blocks.get(b)!, w_ = v.kk.indexOf(j);
        if (w_ >= 0) { row = v.Y[w_]!; break; }
      }
      out.push(row);
    }
    return out;
  }
  /** mouth head z [8] per 20 ms frame j (float16 values) */
  async mouthz(js: number[]): Promise<Float32Array[]> {
    const k = this.M.k, finz = (j: number) => (floorDiv(j + 2, 20) + 1) * k.BLK * SR + k.RC * SR <= this.settled;
    const miss = js.filter((j) => !this.mzc.has(j) && (!this.pcMz.has(j) || finz(j)));
    const tmp = new Map<number, Float32Array>(); for (const j of js) if (this.pcMz.has(j) && !miss.includes(j)) tmp.set(j, this.pcMz.get(j)!);
    if (miss.length) {
      const a = Math.max(0, Math.min(...miss) - 2), b = Math.max(...miss) + 3, X = await this.omni20(Array.from({ length: b - a }, (_, i) => a + i));
      const flat = new Float32Array(X.length * 1024); X.forEach((r, i) => flat.set(r, i * 1024));
      const Z = mouthHead(this.M.w, flat, X.length), NC = Z.length / X.length;
      for (const j of miss) {
        const z = new Float32Array(NC);
        if (j - a >= 0 && j - a < X.length) for (let c = 0; c < NC; c++) z[c] = f16(Z[(j - a) * NC + c]!);
        if (finz(j)) this.mzc.set(j, z); else { tmp.set(j, z); this.pcMz.set(j, z); }
      }
    }
    return js.map((j) => this.mzc.get(j) ?? tmp.get(j)!);
  }
  /** the 46 hand-crafted features per 80 ms row k (extract_handcrafted.py layout) */
  hand(ks: number[]): Float32Array[] {
    const fin_ = (k: number) => 1280 * k + 1280 + 9472 <= this.settled;
    const got = new Map<number, Float32Array>();
    for (const k of ks) { if (this.hc.has(k)) got.set(k, this.hc.get(k)!); else if (this.pcH.has(k) && !fin_(k)) got.set(k, this.pcH.get(k)!); }
    if (got.size === new Set(ks).size) return ks.map((k) => got.get(k)!);
    const ksAll = ks; ks = ks.filter((k) => !got.has(k));
    const k0 = Math.min(...ks), k1 = Math.max(...ks) + 1, fin = this.settled;
    const need: number[] = []; for (let k = k0; k < k1; k++) if (!this.melc.has(k)) need.push(k);
    const tmp = new Map<number, MelRow>();
    if (need.length) {
      const a = need[0]!, b = need[need.length - 1]! + 1, seg = this.au.get(1280 * a - 200, 160 * (8 * b - 1) + 200), rows = melRows(seg, b - a);
      for (let k = a; k < b; k++) { const v = rows[k - a]!; if (1280 * k + 1280 + 200 <= fin) this.melc.set(k, v); else tmp.set(k, v); }
    }
    let jf = Math.max(0, Math.trunc(floorDiv(this.epAt - 512, 320)) + 1);
    jf = Math.min(Math.max(jf, ...ks.filter(fin_).map((k) => 4 * k + 29)), Math.max(0, Math.trunc(floorDiv(this.settled - 512, 320)) + 1));
    this.py.forwardFinal(this.getf, Math.min(jf, 4 * k1 + 100));
    const sts = this.py.states(this.getf, 4 * k0, 4 * k1, 4 * k1), { f0, voiced } = this.py.f0Voiced(sts);
    for (let i = 0; i < k1 - k0; i++) {
      const k = k0 + i, v = this.melc.get(k) ?? tmp.get(k)!, st: number[] = []; let vs = 0;
      for (let q = 0; q < 4; q++) {
        const f = Number.isNaN(f0[4 * i + q]!) ? 0 : f0[4 * i + q]!, vf = voiced[4 * i + q]! > 0.5;
        if (vf) vs++;
        st.push(f > 0 && vf ? 12 * Math.log2(Math.max(f, 1) / 100) : NaN);
      }
      const ok = st.filter((x) => !Number.isNaN(x)), f0m = ok.length ? ok.reduce((p, q) => p + q, 0) / ok.length : 0, sl = ok.length >= 2 ? ok[ok.length - 1]! - ok[0]! : 0;
      const row = new Float32Array(46); row.set(v.subarray(0, 43)); row[43] = vs / 4; row[44] = f0m; row[45] = sl;
      if (4 * k + 3 < this.py.nf - 25 && this.melc.has(k)) this.hc.set(k, row); else this.pcH.set(k, row);
      got.set(k, row);
    }
    return ksAll.map((k) => got.get(k)!);
  }
  prune(kKeep: number) {
    for (const b of [...this.blocks.keys()]) if (b < floorDiv(kKeep, 5) - 12) this.blocks.delete(b);
    for (const k of [...this.melc.keys()]) if (k < kKeep - 200) this.melc.delete(k);
    for (const k of [...this.hc.keys()]) if (k < kKeep - 200) this.hc.delete(k);
    for (const j of [...this.mzc.keys()]) if (j < 4 * kKeep - 200) this.mzc.delete(j);
    this.au.trim(1280 * (kKeep - 160));
  }
}

// ---------------- Profile / Vad / Tags ----------------
export interface ProfileData { mu: Float64Array; sd: Float64Array; zmu: Float64Array; zsd: Float64Array; q0: number | null; q1: number | null }
/** per-voice normalisation; running: starts from a default and adds every final frame (weight w0 frames) */
export class Profile {
  mu: Float64Array; sd: Float64Array; zmu: Float64Array; zsd: Float64Array; q0: number | null; q1: number | null;
  running: boolean; w0: number; n = 0; S = new Float64Array(1024); SS = new Float64Array(1024); Z = new Float64Array(512); ZZ = new Float64Array(512); seen = new Set<number>();
  private b: ProfileData;
  constructor(d: ProfileData, running = false, w0 = 750) {
    this.b = d; this.mu = d.mu.map(f32); this.sd = d.sd.map(f32); this.zmu = d.zmu.map(f32); this.zsd = d.zsd.map(f32); this.q0 = d.q0; this.q1 = d.q1; this.running = running; this.w0 = w0;
  }
  add(k: number, om: ArrayLike<number>, z: ArrayLike<number>) {
    if (!this.running || this.seen.has(k)) return;
    this.seen.add(k); this.n++; const W = this.w0 + this.n, b = this.b;
    for (let i = 0; i < 1024; i++) { this.S[i]! += om[i]!; this.SS[i]! += om[i]! * om[i]!; const m = (this.w0 * b.mu[i]! + this.S[i]!) / W, v = (this.w0 * (b.sd[i]! ** 2 + b.mu[i]! ** 2) + this.SS[i]!) / W - m * m; this.mu[i] = f32(m); this.sd[i] = f32(Math.sqrt(Math.max(v, 1e-8))); }
    for (let i = 0; i < 512; i++) { this.Z[i]! += z[i]!; this.ZZ[i]! += z[i]! * z[i]!; const m = (this.w0 * b.zmu[i]! + this.Z[i]!) / W, v = (this.w0 * (b.zsd[i]! ** 2 + b.zmu[i]! ** 2) + this.ZZ[i]!) / W - m * m; this.zmu[i] = f32(m); this.zsd[i] = f32(Math.sqrt(Math.max(v, 1e-8))); }
    if (this.seen.size > 5000) this.seen = new Set([...this.seen].filter((x) => x > k - 1000));
  }
}
/** speaking intervals of one voice; an interval with no stop yet runs on */
export class Vad {
  iv: [number, number][] = [];
  on(t: number) { if (!this.iv.length || this.iv[this.iv.length - 1]![1] !== Infinity) this.iv.push([t, Infinity]); }
  off(t: number) { if (this.iv.length && this.iv[this.iv.length - 1]![1] === Infinity) this.iv[this.iv.length - 1]![1] = t; }
  frame(k: number): boolean {
    const t0 = k * 0.08; let v = false;
    for (const [a, b] of this.iv) if (Math.max(Math.min(t0 + 0.08, b) - Math.max(t0, a), 0) >= 0.04) v = true;
    return v;
  }
}
export class Tags {
  ev: [number, number, [string, number], number][] = []; rng: Mulberry; kc = 0; v = new Float64Array(9); cache = new Map<number, [Float64Array, number]>();
  J: any;
  constructor(J: any, seed: number) { this.J = J; this.rng = new Mulberry(seed + 999); }
  add(a: number, b: number | null | undefined, tag: string, w: number) {
    const t = this.J.ALIAS[String(tag).toLowerCase()]; if (!t) return;
    const side = t === 'thinking' || t === 'sulk' ? this.rng.choice([-1, 1]) : 1;
    this.ev.push([a, b ?? 1e9, [t, w], side]); this.ev.sort((p, q) => p[0] - q[0] || p[1] - q[1]); this.cache.clear();
  }
  private tgt(k0: number, k1: number): { tgt: Float64Array[]; side: number[] } {
    const n = k1 - k0, tgt = Array.from({ length: n }, () => new Float64Array(9)), side = new Array(n).fill(1), ev = this.ev, EMS = this.J.EMS as string[], hold = this.J.k.TAG_HOLD;
    ev.forEach(([a, b, [tag, s_], sd], i) => {
      const nxt = Math.min(...ev.slice(i + 1).map((e) => e[0]).filter((c) => c > a), 1e9);
      for (let q = 0; q < n; q++) {
        const t = (k0 + q) * 0.08, m = t >= a && t < Math.min(b + hold, nxt), ms = t >= a && t < nxt, g = tgt[q]!;
        if (tag === 'thinking') { if (m) { g.fill(0); g[7] = Math.min(s_, 1); } if (ms) side[q] = sd; }
        else if (tag === 'sulk') { if (m) { g.fill(0); g[8] = Math.min(s_, 1); g[5] = Math.min(s_, 1); g[0] = 1 - Math.min(s_, 1); } if (ms) side[q] = sd; }
        else if (m) { g.fill(0); g[EMS.indexOf(tag)]! += s_; g[0]! += 1 - s_; }
      }
    });
    return { tgt, side };
  }
  /** (Em [n][7], wE, wT, side, wS) for frames [k0,k1); frames < commitBefore are fixed from now on */
  get(k0: number, k1: number, commitBefore: number) {
    const up = 0.08 / this.J.k.TAG_ON, dn = 0.08 / this.J.k.TAG_OFF, kend = Math.max(k1, this.kc), { tgt, side } = this.tgt(this.kc, kend);
    let v = Float64Array.from(this.v); const V: Float64Array[] = [];
    for (let i = 0; i < kend - this.kc; i++) { const nv = new Float64Array(9); for (let j = 0; j < 9; j++) nv[j] = v[j]! + clip(tgt[i]![j]! - v[j]!, -dn, up); v = nv; V.push(nv); }
    for (let i = 0; i < kend - this.kc; i++) this.cache.set(this.kc + i, [V[i]!, side[i]!]);
    const kcNew = Math.min(Math.max(this.kc, commitBefore), kend);
    if (kcNew > this.kc) { this.v = Float64Array.from(V[kcNew - this.kc - 1]!); this.kc = kcNew; }
    const Em: Float64Array[] = [], wE: number[] = [], wT: number[] = [], sd: number[] = [], wS: number[] = [];
    for (let k = k0; k < k1; k++) {
      const [r, s] = this.cache.get(k)!; let w = 0; for (let j = 0; j < 7; j++) w += r[j]!;
      const e = new Float64Array(7); if (w > 1e-6) for (let j = 0; j < 7; j++) e[j] = r[j]! / Math.max(w, 1e-6); else e[0] = 1;
      Em.push(e); wE.push(clip(w, 0, 1)); wT.push(r[7]!); sd.push(s); wS.push(r[8]!);
    }
    for (const k of [...this.cache.keys()]) if (k < this.kc - 200) this.cache.delete(k);
    return { Em, wE, wT, side: sd, wS };
  }
}
function faceShift(M: Models, Em: Float64Array[], wE: number[], wT: number[], side: number[], wS: number[]): Float64Array[] {
  const F = M.J.face_eff, T = M.J.tag_lv, kk = M.k, K = kk.TAG_FACE_K, EMS = M.J.EMS as string[], NX = M.NX;
  const C: [string, number][] = [['smile', 10], ['brow_inner_up', 11], ['brow_outer_up', 12], ['brow_down', 13]], kc = (c: number) => (c >= 11 && c <= 13 ? kk.TAG_BROW_K : kk.TAG_FACE_K);
  return wE.map((we, r) => {
    const S = new Float64Array(NX);
    for (let j = 1; j < EMS.length; j++) for (const [k, c] of C) if (c < NX) S[c]! += kc(c) * we * Em[r]![j]! * F[EMS[j]!][k];
    for (const [k, c] of C) if (c < NX) S[c]! += kc(c) * wS[r]! * F.contempt[k];
    S[3]! += K * wS[r]! * side[r]! * T.abs_gazeX;
    for (const [k, c] of [['pitch', 1], ['gazeY', 4], ...C] as [string, number][]) if (c < NX) S[c]! += K * wT[r]! * T[k];
    S[3]! += K * wT[r]! * side[r]! * T.abs_gazeX;
    return S;
  });
}
function frown(M: Models, Em: Float64Array[], wE: number[], wS: number[]): number[] {
  const F = M.J.mouth_eff, K = M.k.TAG_MOUTH_K, EMS = M.J.EMS as string[];
  return wE.map((we, r) => { let f = 0; for (let j = 1; j < EMS.length; j++) f += we * Em[r]![j]! * F[EMS[j]!].frown; f += wS[r]! * F.contempt.frown; return clip(K * f, 0, 1); });
}

// ---------------- the engine ----------------
export interface Row { i: number; x: Float32Array; mo: number; fr: number; VW: number; VF: number }

export class Engine {
  M: Models; F: { s: LiveFeat; o: LiveFeat }; P: { s: Profile; o: Profile }; V: { s: Vad; o: Vad }; tags: Tags;
  temp: number; ahead: number; lead: number; N = 1e9;
  g: Mulberry; geye: Mulberry; r: Mulberry; noiseR: Mulberry;
  h: Float64Array[]; t1: number[]; t2: number[]; a1: number; a2: number;
  cur: Float32Array; prevv: Float32Array; nextF0: number; X = new Map<number, Float32Array>();
  iL: number | null = null; iS: number | null = null; ig = 0; isil = 0; emoP_: Float64Array;
  acache = new Map<string, Float32Array>(); pcA = new Map<string, Float32Array>(); Pc = new Map<number, Float64Array>(); pcP = new Map<number, Float64Array>();
  X1 = new Map<number, Float32Array>(); i1 = 0; gz: Record<number, { y: number; h: number; sy: number; gy: number }> = {};
  ar = 0; b2: number | null = null; sl: number | null = null; p = new Map<number, number>(); pst = new Map<number, number>(); mult = new Map<number, number[]>();
  kh = 0; last = -50; hh: Float64Array[]; a_: number; a2e: number; a3e: number; kout = 0; frownM = new Map<number, number>();
  m80 = new Map<number, number>(); pcM80 = new Map<number, number>(); mouth2 = new Map<number, number>(); now = 0;
  stats = { chunks: 0 };
  constructor(M: Models, fs: LiveFeat, fo: LiveFeat, ps: Profile, po: Profile, vs: Vad, vo: Vad, tags: Tags, seed = 0, temp = 1, emoAhead = 6, leadOut = 0.15) {
    this.M = M; this.F = { s: fs, o: fo }; this.P = { s: ps, o: po }; this.V = { s: vs, o: vo }; this.tags = tags; this.temp = temp; this.ahead = emoAhead; this.lead = leadOut;
    this.g = new Mulberry(seed); this.geye = new Mulberry(seed + 7); this.r = new Mulberry(seed + 125); this.noiseR = new Mulberry(seed + 124);
    const J = M.J, net = M.nets.prior!, NA = J.NA, NL = J.NL, k = M.k;
    this.h = net.initH();
    this.t1 = new Array(NL).fill(net.K1); this.t2 = new Array(NL).fill(net.K2); this.a1 = NA; this.a2 = NA;
    this.cur = new Float32Array(M.NX); this.prevv = new Float32Array(M.NX); this.nextF0 = J.CHN; this.emoP_ = Float64Array.from([1, 0, 0, 0, 0, 0, 0]);
    this.hh = [new Float64Array(M.w.get('hazard.gru.weight_hh_l0').shape[1]!)];
    this.a_ = Math.exp(-1 / (k.EYE_TAU * FPS)); this.a2e = 1 - Math.exp(-1 / (0.4 * FPS)); this.a3e = 1 - Math.exp(-1 / (k.EYE_HPTAU * FPS));
    if (Math.abs(J.omask_lead - leadOut) > 1e-6) throw new Error(`OMASK prior trained for lead ${J.omask_lead} s, engine lead_out ${leadOut} s`);
  }
  private setNow(now: number) {
    this.now = now; const ns = now * SR;
    this.F.s.setNow(ns); this.F.o.setNow(ns);
    if (this.F.s.changed || this.F.o.changed) { this.pcA.clear(); this.pcP.clear(); this.pcM80.clear(); }
  }
  private final(w: 's' | 'o', k: number): boolean {
    const s = this.F[w].settled, kk = this.M.k;
    return (floorDiv(k, 5) + 1) * kk.BLK * SR + kk.RC * SR + 16 <= s && 1280 * k + 1280 + 9472 <= s;
  }
  /** normalised input rows (558, float16 values): hand 46 + PCA-512 of the profile-normalised Omni */
  async a(w: 's' | 'o', ks: number[]): Promise<Float32Array[]> {
    const key = (k: number) => `${w}${k}`, miss = ks.filter((k) => !this.acache.has(key(k)) && (!this.pcA.has(key(k)) || this.final(w, k)));
    const uniq = [...new Set(miss)];
    if (uniq.length) {
      const om = await this.F[w].omni80(uniq), hd = this.F[w].hand(uniq), P = this.P[w], M = this.M;
      const mu = Float64Array.from(P.mu), sd = Float64Array.from(P.sd), zmu = Float64Array.from(P.zmu), zsd = Float64Array.from(P.zsd);   // as of this batch
      const rows = uniq.map((k, i) => {
        const omz = new Float64Array(1024); for (let d = 0; d < 1024; d++) omz[d] = f32((om[i]![d]! - mu[d]!) / (sd[d]! + 1e-6));
        const z = M.pcaT(omz), A = new Float32Array(558);
        for (let d = 0; d < 46; d++) A[d] = f16((hd[i]![d]! - M.st.mu.d[d]!) / M.st.sd.d[d]!);
        for (let d = 0; d < 512; d++) A[46 + d] = f16((f32(z[d]!) - zmu[d]!) / (zsd[d]! + 1e-6));
        return { A, z };
      });
      uniq.forEach((k, i) => {
        if (this.final(w, k)) { this.acache.set(key(k), rows[i]!.A); P.add(k, om[i]!, rows[i]!.z.map(f32)); } else this.pcA.set(key(k), rows[i]!.A);
      });
    }
    return ks.map((k) => this.acache.get(key(k)) ?? this.pcA.get(key(k))!);
  }
  private async aeye(w: 's' | 'o', ks: number[]): Promise<Float32Array[]> {
    const npc = this.M.k.EYE_NPC; return (await this.a(w, ks)).map((r) => { const o = r.slice(0, 110); o.fill(0, 46 + npc); return o; });
  }
  private async emoP(k: number): Promise<Float64Array> {
    const W = this.M.emo.WIN, k0 = 3 * floorDiv(k, 3), k1 = k0 + 3;
    const at = async (kk: number) => {
      const c = this.Pc.get(kk) ?? this.pcP.get(kk); if (c) return c;
      const st = Math.max(0, kk + 1 - W), ks = kk + 1 - st >= 5 ? range(st, kk + 1) : range(0, Math.max(5, kk + 1));
      const Fw = await this.F.s.omni80(ks), X = new Float64Array(2048);
      for (let d = 0; d < 1024; d++) {
        let m = 0; for (const r of Fw) m += r[d]!; m /= Fw.length; let v = 0; for (const r of Fw) v += (r[d]! - m) ** 2;
        X[d] = f32(m); X[1024 + d] = f32(Math.sqrt(v / Fw.length));
      }
      const p = this.M.emoProba(X);
      if (this.final('s', Math.max(...ks) + 1)) this.Pc.set(kk, p); else this.pcP.set(kk, p);
      return p;
    };
    const p0 = await at(k0), p1 = await at(k1); return p0.map((v, j) => v + (p1[j]! - v) * (k - k0) / 3);
  }
  private vad(w: 's' | 'o', k: number) { return this.V[w].frame(k); }
  private tagRows(k0: number, k1: number) { return this.tags.get(k0, k1, Math.trunc(this.now / 0.08)); }

  // ---------- one 0.96 s chunk from the prior ----------
  private samp(lg: Float64Array, g: Mulberry): number { return g.categorical(softmax(lg, this.temp)); }
  private async chunk(f0: number) {
    const M = this.M, J = M.J, k = M.k, NX = M.NX, n = this.N, [w0, w1] = J.AWIN as [number, number], idx = range(f0 + w0, f0 + w1).map((i) => clip(i, 0, n - 1));
    const aS = await this.a('s', idx), aO0 = await this.a('o', idx), vS = idx.map((i) => this.vad('s', i)); let vO = idx.map((i) => this.vad('o', i));
    const aO = aO0.map((r) => r.slice());
    if (k.OMASK) {
      const now = 0.08 * f0 - this.lead, hold = Math.floor(now / 0.08 + 1e-9) - 1;
      idx.forEach((kk, q) => {
        const mo = 0.08 * kk + 0.0925 <= now + 1e-9, fo = 0.08 * kk + 0.672 <= now + 1e-9 && (floorDiv(kk, 5) + 1) * 0.4 + 0.501 <= now + 1e-9;
        if (!mo) aO[q]!.fill(0); else if (!fo) aO[q]!.fill(0, 43);
      });
      const vh = this.vad('o', clip(hold, 0, n - 1)); vO = vO.map((v, q) => (idx[q]! > hold ? vh : v));
    }
    const W = idx.length, D = 2 * 558 + 2, aw = new Float32Array(W * D);
    for (let q = 0; q < W; q++) { aw.set(aS[q]!, q * D); aw.set(aO[q]!, q * D + 558); aw[q * D + 1116] = vS[q] ? 1 : 0; aw[q * D + 1117] = vO[q] ? 1 : 0; }
    const cur = this.cur, prevv = this.prevv, POSE = J.POSE as number[], pz = [...POSE.map((c, i) => cur[c]! / M.psd.d[i]!), ...POSE.map((c, i) => prevv[c]! / M.vsd.d[i]!)];
    const net = M.nets.prior!;
    type G = [number, string, Prior, { y: Float64Array; amp: Float64Array[] }, Mulberry];
    const o = net.trunk(aw, pz, this.t1, this.t2, this.a1, this.a2, this.h), grps: G[] = [[1, 'HB', net, o, this.g], [2, 'FC', net, o, this.g]];
    const traj = Array.from({ length: 36 }, () => new Float64Array(NX)), nw: Record<number, [number[], number]> = {};
    for (const [grp, nm, nt, yy, gg] of grps) {
      let lg = yy.amp[grp - 1]!; const tk = M.tok[nm]!;
      if (k.IDLE && grp === 1 && this.ig > 0) lg = lg.map((v, i) => v + this.ig * tk.cen.d[i]!);
      const amp = this.samp(lg, gg), codes: number[] = [];
      for (let l = 0; l < J.NL; l++) codes.push(this.samp(nt.level(yy.y, grp, l, codes), gg));
      const ch = tk.ch, v0 = ch.map((c, i) => prevv[c]! / tk.sdv.d[i]!), gh = tk.cen.d[amp]!, shp = vqDecode(M.w, nm, codes, v0, gh), cg = ch.length;
      for (let t = 0; t < 36; t++) ch.forEach((c, i) => { traj[t]![c] = shp[t * cg + i]! * Math.exp(gh) * tk.sdx.d[i]!; });
      nw[grp] = [codes, amp];
    }
    for (const r of traj) for (let c = 0; c < NX; c++) r[c]! *= M.GB.d[c]!;
    const fc = Math.min(f0 + 6, n - 1), TR = this.tagRows(fc, fc + 1), Em0 = TR.Em[0]!, wE0 = TR.wE[0]!, wT0 = TR.wT[0]!;
    // emotion gain: own-voice emotion over [f0-12, f0+ahead) while speaking, tag override
    {
      const ks = range(Math.max(0, f0 - 12), Math.min(n, f0 + this.ahead)), m = ks.map((kk) => this.vad('s', kk));
      const Pw: Float64Array[] = []; for (const kk of ks) Pw.push(await this.emoP(kk));
      const sel = Pw.filter((_, i) => m[i]);
      if (sel.length >= 4) this.emoP_ = sel[0]!.map((_, j) => sel.reduce((s, p) => s + p[j]!, 0) / sel.length);
      else this.emoP_ = this.emoP_.map((v, j) => 0.85 * v + 0.15 * (j === 0 ? 1 : 0));
      const q = this.emoP_.map((v, j) => (1 - wE0) * v + wE0 * Em0[j]!), R_ = M.R_.d, g_ = new Float64Array(NX);
      for (let c = 0; c < NX; c++) { let s = 0; for (let j = 0; j < 7; j++) s += q[j]! * (R_[j * NX + c]! - 1); g_[c] = 1 + k.EMO_K * s; }
      for (const c of [0, 1, 2, 7, 8, 9]) g_[c]! *= 1 - wT0 * (1 - J.tag_lv.head_speed_ratio);
      for (const r of traj) for (let c = 0; c < NX; c++) r[c]! *= f32(g_[c]!);
    }
    if (k.IDLE) {
      const vs_ = this.vad('s', fc), vo_ = this.vad('o', fc), sil = !vs_ && !vo_; this.isil = sil ? this.isil + 0.96 : 0;
      let sp = 0; for (let t = 1; t < 36; t++) sp += Math.hypot(traj[t]![0]! - traj[t - 1]![0]!, traj[t]![1]! - traj[t - 1]![1]!); sp = sp / 35 * 37.5;
      if (vo_ && !vs_) this.iL = this.iL === null ? sp : 0.9 * this.iL + 0.1 * sp;
      if (sil && this.isil > 1.0 && this.iL !== null) {
        this.iS = this.iS === null ? sp : 0.7 * this.iS + 0.3 * sp;
        this.ig = clip(this.ig + k.IDLE_STEP * Math.log(k.IR * this.iL / Math.max(this.iS, 1e-3)), 0, k.IGM);
      } else { this.ig = 0.5 * this.ig; this.iS = null; }
    }
    for (let t = 0; t < 36; t++) for (let c = 0; c < NX; c++) traj[t]![c]! += M.EXTRA.d[c]! * cur[c]! * ((t + 1) / 36);
    if (k.SMILE_PULL > 0) {
      let ST = await this.smileTarget(f0); ST = (1 - wE0) * ST + wE0 * (0.216 * (Em0[0]! + Em0[4]! + Em0[6]!));
      for (let t = 0; t < 36; t++) traj[t]![10]! += k.SMILE_PULL * (ST - cur[10]!) * ((t + 1) / 36);
    }
    const out = traj.map((r) => { const x = new Float32Array(NX); for (let c = 0; c < NX; c++) x[c] = clip(cur[c]! + r[c]!, M.lo.d[c]!, M.hi.d[c]!); x[5] = cur[5]!; return x; });
    out.forEach((x, i) => this.X.set(3 * f0 + i, x));
    this.prevv = out[35]!.map((v, c) => v - out[34]![c]!); this.cur = out[35]!.slice(); this.stats.chunks++;
    if (!J.noprev) {
      [this.t1, this.a1] = nw[1]!; [this.t2, this.a2] = nw[2]!;
    }
  }
  private async smileTarget(f0: number): Promise<number> {
    const n = this.N, R = this.M.smile, k = this.M.k, rg = (a: number, b: number): [number, number] => [clip(f0 + a, 0, n), clip(f0 + b, 0, n)];
    const segs = [rg(-12, 6), rg(-62, 6), rg(-125, -12)], Fv = new Float64Array(3 * 558 + 1);
    for (let s = 0; s < 3; s++) {
      const [i0, i1] = segs[s]!; if (i1 <= i0) continue;
      const rows = await this.a('s', range(i0, i1)), d = Math.max(1, i1 - i0);
      for (let c = 0; c < 558; c++) { let x = 0; for (const r of rows) x += r[c]!; Fv[s * 558 + c] = x / d; }
    }
    const [i0, i1] = segs[0]!; let cv = 0; for (let kk = i0; kk < i1; kk++) cv += this.vad('s', kk) ? 1 : 0; Fv[3 * 558] = cv / Math.max(1, i1 - i0);
    let T = R.b; for (let c = 0; c < Fv.length; c++) T += (Fv[c]! - R.mu.d[c]!) / R.sd.d[c]! * R.coef.d[c]!;
    return 0.216 + k.SMILE_GAIN * (T - 0.216);
  }
  // ---------- per-frame finishing ----------
  private xraw(i: number): Float32Array {
    if (i < 3 * this.M.J.CHN) return new Float32Array(this.M.NX);
    return this.X.get(i) ?? this.cur;
  }
  private async needChunks(kk: number) {
    const CHN = this.M.J.CHN;
    while (this.nextF0 <= kk && this.nextF0 <= this.N - CHN) { await this.chunk(this.nextF0); this.nextF0 += CHN; }
  }
  private stage1(upto: number) {
    if (upto <= this.i1) return;
    const k = this.M.k, k0 = floorDiv(this.i1, 3), k1 = floorDiv(upto - 1, 3) + 1, TR = this.tagRows(k0, k1);
    const Sh = faceShift(this.M, TR.Em, TR.wE, TR.wT, TR.side, TR.wS), Fr = frown(this.M, TR.Em, TR.wE, TR.wS);
    const ga = 1 - Math.exp(-1 / (k.GTC * 37.5)), gl = 1 - Math.exp(-1 / (k.GTC2 * 37.5)), m_ = k.GVMAX / 37.5;
    for (let i = this.i1; i < upto; i++) {
      const x = this.xraw(i).slice(), sh = Sh[floorDiv(i, 3) - k0]!; for (let c = 0; c < x.length; c++) x[c]! += sh[c]!;
      this.frownM.set(i, Fr[floorDiv(i, 3) - k0]!);
      for (const c of [3, 4]) {
        const v = x[c]!;
        if (i === 0) this.gz[c] = { y: v, h: v, sy: NaN, gy: NaN };
        const st = this.gz[c]!;
        if (i > 0) { st.y = f32(st.y + f32(ga * f32(v - st.y))); if (Math.abs(f32(st.y - st.h)) > k.GDZ) st.h = st.y; }
        const u = f32(k.GLIM * Math.tanh(f32(st.h / k.GLIM)));
        st.sy = i === 0 ? u : f32(st.sy + clip(f32(u - st.sy), -m_, m_));
        if (k.GTC2 > 0) { st.gy = i === 0 ? st.sy : f32(st.gy + f32(gl * f32(st.sy - st.gy))); x[c] = st.gy; } else x[c] = st.sy;
      }
      const x6 = x[6]!; x[6] = x6 < 0 ? -k.BLO * Math.tanh(-x6 / k.BLO) : x6;
      this.X1.set(i, x);
    }
    this.i1 = upto;
  }
  private pk(kk: number): number {
    const c = this.p.get(kk); if (c !== undefined) return c;
    const E = this.M.eye, fr = new Float64Array(this.M.NX);
    for (let j = 0; j < 3; j++) { const x = this.X1.get(3 * kk + j)!; for (let c2 = 0; c2 < fr.length; c2++) fr[c2]! += x[c2]!; }
    for (let c2 = 0; c2 < fr.length; c2++) fr[c2] = f32(fr[c2]! / 3);
    const f = [fr[10]!, fr[4]!, Math.abs(fr[3]!), fr[1]!, fr[6]!].map(f32), stt = this.vad('s', kk) ? 2 : this.vad('o', kk) ? 1 : 0, v = [...f, stt === 0 ? 1 : 0, stt === 1 ? 1 : 0, stt === 2 ? 1 : 0];
    let p = E.icpt; for (let j = 0; j < v.length; j++) p += E.coef.d[j]! * ((v[j]! - E.mu.d[j]!) / E.sd.d[j]!);
    this.p.set(kk, p); this.pst.set(kk, stt); return p;
  }
  private async hazard(kk: number) {
    const k = this.M.k, n = this.N, i2 = Math.min(kk + 3, n - 1), a = await this.aeye('s', [kk, i2]), b = await this.aeye('o', [kk, i2]);
    const lg = hazardStep(this.M.w, a[0]!, b[0]!, a[1]!, b[1]!, [this.vad('s', kk) ? 1 : 0, this.vad('o', kk) ? 1 : 0], [f32(Math.log1p(kk - this.last) / 4.0), 1], this.hh);
    if (kk - this.last >= k.BMIN && this.geye.u() < Math.min(1, k.BSC * sigmoid(lg))) {
      const lib = this.M.eye.lib, t0 = 3 * kk - 2; this.last = kk;
      if (!lib.length) {      // a new shape each time; its depth is the model's own
        blinkShape(this.M.w, this.r).forEach((d, i) => { if (0 <= t0 + i && t0 + i < 3 * n) { const l = this.mult.get(t0 + i) ?? []; l.push(1 - d); this.mult.set(t0 + i, l); } });
        return;
      }
      const w = lib[this.r.integers(lib.length)]!;
      let pkv = -Infinity; for (const d of w) pkv = Math.max(pkv, d); pkv = Math.max(pkv, 1e-3);
      const clo = this.r.random() < k.CLOSE_P ? 1.0 : this.r.uniform(0.6, 1.0);
      w.forEach((d, i) => { if (0 <= t0 + i && t0 + i < 3 * n) { const l = this.mult.get(t0 + i) ?? []; l.push(1 - clo * d / pkv); this.mult.set(t0 + i, l); } });
    }
  }
  private eye(i: number): number {
    const k = this.M.k, E = this.M.eye, kk = floorDiv(i, 3), p0 = this.pk(kk), p1 = this.pk(kk + 1), base = interp(i / 3, [kk, kk + 1], [p0, p1]);
    if (i > 0) { const e_ = this.noiseR.normal() * Math.sqrt(1 - this.a_ ** 2); this.ar = this.a_ * this.ar + e_; }
    const lat = base + 0.7 * E.res * this.ar, st = this.pst.get(kk)!, mapped = interp(lat, E.Lq3[st]!, E.T3[st]!);
    this.b2 = this.b2 === null ? mapped : this.b2 + this.a2e * (mapped - this.b2); let b = this.b2;
    if (k.EYE_HP > 0) { const dd = 1 - b; this.sl = this.sl === null ? dd : this.sl + this.a3e * (dd - this.sl); b = 1 - Math.max(dd - k.EYE_HP * this.sl, 0); }
    b = clip(b, 0.05, 1);
    let e = b; for (const f of this.mult.get(i) ?? []) e = Math.min(e, b * f); this.mult.delete(i);
    return f32(clip(e, 0, 1));
  }
  private mouth80(kk: number): number {
    const m = (q: number): number => {
      if (q < 0 || q >= this.N) return 0;
      const c = this.pcM80.get(q); if (c !== undefined) return c;
      if (!this.m80.has(q)) {
        const e = this.F.s.hand([q])[0]![40]!, P = this.P.s, v = clip((e - P.q0!) / (P.q1! - P.q0!), 0, 1) * (this.vad('s', q) ? 1 : 0);
        if (!this.final('s', q + 1)) { this.pcM80.set(q, v); return v; }
        this.m80.set(q, v);
      }
      return this.m80.get(q)!;
    };
    return 0.25 * m(kk - 1) + 0.5 * m(kk) + 0.25 * m(kk + 1);
  }
  private async mouthI(i: number): Promise<number> {
    const T = 3 * this.N, k = this.M.k; i = Math.min(Math.max(i, 0), T - 1);
    const c = this.mouth2.get(i); if (c !== undefined) return c;
    const mo = this.mouth80(floorDiv(i, 3)), jf = clip(k.MOUTH_J0 + k.MOUTH_JK * await this.sm3mz(i, 0), 0.1, 1), v = mo * jf * k.VOWEL_OPEN_K;
    this.mouth2.set(i, v); return v;
  }
  private async mzi(i: number, c: number): Promise<number> {
    const T = 3 * this.N; i = Math.min(Math.max(i, 0), T - 1); const j = Math.trunc(i / 37.5 / 0.02);
    const z = (await this.F.s.mouthz([j]))[0]!; return z[c]! - (c === 1 ? this.M.k.MOUTH_PSHIFT : 0);
  }
  private async sm3mz(i: number, c: number) { return 0.25 * await this.mzi(i - 1, c) + 0.5 * await this.mzi(i, c) + 0.25 * await this.mzi(i + 1, c); }
  private async emitFrame(kk: number): Promise<Row[]> {
    const k = this.M.k, n = this.N;
    await this.needChunks(kk + 1); this.stage1(3 * Math.min(kk + 2, n));
    while (this.kh <= Math.min(kk + 1, n - 1)) { await this.hazard(this.kh); this.kh++; }
    const out: Row[] = [];
    for (let i = 3 * kk; i < 3 * kk + 3; i++) {
      const x = this.X1.get(i)!.slice(); x[5] = this.eye(i);
      x[0] = k.HLIM * Math.tanh(k.HEAD_KX * x[0]! / k.HLIM); x[1] = k.HLIM * Math.tanh(k.HEAD_KY * x[1]! / k.HLIM); x[2] = k.TLIM * Math.tanh(k.TILT_K * x[2]! / k.TLIM);
      const mo = await this.mouthI(i), fr = this.frownM.get(i) ?? 0; this.frownM.delete(i);
      const VW = clip((0.25 * await this.mouthI(i > 0 ? i - 1 : 0) + 0.5 * mo + 0.25 * await this.mouthI(i + 1)) / 0.25, 0, 1), VF = clip(-(await this.sm3mz(i, 1)) / k.MOUTH_PK, -1, 1);
      out.push({ i, x, mo, fr, VW, VF });
    }
    for (const i of [...this.mouth2.keys()]) if (i < 3 * kk - 3) this.mouth2.delete(i);
    for (const q of [...this.m80.keys()]) if (q < kk - 3) this.m80.delete(q);
    for (const i of [...this.X1.keys()]) if (i < 3 * kk - 3) this.X1.delete(i);
    for (const i of [...this.X.keys()]) if (i < 3 * kk - 3) this.X.delete(i);
    for (const q of [...this.p.keys()]) if (q < kk - 3) { this.p.delete(q); this.pst.delete(q); }
    if (kk % 50 === 0) {
      for (const key of [...this.acache.keys()]) if (Number(key.slice(1)) < kk - 200) this.acache.delete(key);
      for (const q of [...this.Pc.keys()]) if (q < kk - 100) this.Pc.delete(q);
      this.F.s.prune(kk); this.F.o.prune(kk);
    }
    return out;
  }
  /** emit every frame whose time is <= now + lead_out */
  async advance(now: number): Promise<Row[]> {
    this.setNow(now); const res: Row[] = [], lim = Math.trunc((now + this.lead) / 0.08);
    while (this.kout < Math.min(lim, this.N)) { res.push(...await this.emitFrame(this.kout)); this.kout++; }
    return res;
  }
}
function range(a: number, b: number): number[] { const r: number[] = []; for (let i = a; i < b; i++) r.push(i); return r; }

// ---------------- output channels (rt_core.to_pose; units and directions: docs/TRAINING.md, "Output channels") ----------------
export interface Turn { yaw: number; pitch: number; roll: number }
export interface Brow { y: number; angle: number; form: number }
export interface SwayPose {
  head: Turn; body: Turn;      // degrees; yaw + = to her left, pitch + = down, roll + = tilted to her left
  gaze: { x: number; y: number };      // -1..1; x + = to her left, y + = up
  eyesClosed: number;      // 0 open .. 1 shut
  eyeSmile: { left: number; right: number };
  mouth: number; mouthForm: number;      // 0..1 open; -1..1, + = smile
  brows: { left: Brow; right: Brow };      // -1..1
}
const r3 = (v: number) => Math.round(v * 1000) / 1000 + 0;
export function toPose(M: Models, rows: Row[]): { t: number; pose: SwayPose }[] {
  const k = M.k;
  return rows.map(({ i, x: a, mo, fr, VW, VF }) => {
    const smile = clip(a[10]!, 0, 1), form = (1 - VW) * (smile - fr) + VW * VF;
    const inner = clip(a[11]! / 1.9, 0, 1.5), outer = clip(a[12]! / 1.5, 0, 1.5), down = clip(a[13]! / 1.45, 0, 1.5);
    let y = clip(k.BROW_K * (0.5 * (inner + outer) - down), -1, 1), bend = -clip(k.BROW_K * (down + Math.max(inner - outer, 0)), 0, 1);
    const angle = clip(k.BROW_K * (Math.max(inner - outer, 0) - down), -1, 1);
    if (k.BROW_NOY) { y = 0; bend = clip(k.BROW_K * Math.min(inner, outer), 0, 1); }
    y = clip(y + k.BROW_LID * (clip(a[5]!, 0, 1) - 1), -1, 1);
    const brow = (): Brow => ({ y: r3(y), angle: r3(angle), form: r3(bend) }), es = r3(0.6 * smile);
    return { t: Math.round(i / FPS * 10000) / 10000, pose: {
      head: { yaw: r3(a[0]!), pitch: r3(-r3(a[1]!)), roll: r3(a[2]!) },
      body: { yaw: r3(a[7]!), pitch: r3(-r3(-a[8]!)), roll: r3(a[9]!) },
      gaze: { x: r3(a[3]!), y: r3(a[4]!) },
      eyesClosed: r3(clip(1 - r3(a[5]!), 0, 1)), eyeSmile: { left: es, right: es },
      mouth: r3(clip(mo, 0, 1)), mouthForm: r3(form), brows: { left: brow(), right: brow() },
    } };
  });
}
