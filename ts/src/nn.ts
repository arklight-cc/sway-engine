/**
 * The small networks of the engine in plain TypeScript (no runtime dependency): the chunk prior trunk and code levels,
 * the VQ decoders, the blink hazard GRU and the mouth head. Same maths as torch (vq8_lib.Prior / VQ, eyes9_lib.Hazard,
 * train_mouth_head.MouthHead); weights from scripts/ts_export_engine.py. Sums are in float64 (JS numbers).
 * Layouts: a matrix [rows, cols] is row-major; torch Linear weight [out, in]; Conv1d [out, in, k]; ConvTranspose1d [in, out, k].
 */
import { readFileSync } from 'node:fs';
import { softmax, type Mulberry } from './rng.ts';

export interface Tensor { d: Float32Array; shape: number[] }

export class Weights {
  meta: any;
  private buf: Float32Array;
  constructor(jsonPath: string, binPath: string) {
    this.meta = JSON.parse(readFileSync(jsonPath, 'utf8'));
    const b = readFileSync(binPath);
    this.buf = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
  }
  has(name: string): boolean { return name in this.meta.tensors; }
  get(name: string): Tensor {
    const e = this.meta.tensors[name];
    if (!e) throw new Error(`missing tensor ${name}`);
    const [off, shape] = e as [number, number[]];
    const n = shape.reduce((a: number, b: number) => a * b, 1);
    return { d: this.buf.subarray(off, off + n), shape };
  }
}

// ---------- ops ----------
/** erf, |error| < 1.2e-7 (Numerical Recipes erfc, Chebyshev) */
export function erf(x: number): number {
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
    t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? 1 - r : r - 1;
}
export const gelu = (x: number) => 0.5 * x * (1 + erf(x / Math.SQRT2));
export const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

/** y[r, o] = b[o] + sum_i x[r, i] W[o, i]  (x: rows x in) */
export function linear(x: ArrayLike<number>, rows: number, W: Tensor, b?: Tensor, xOff = 0, xStride?: number): Float64Array {
  const [O, I] = W.shape as [number, number], st = xStride ?? I, y = new Float64Array(rows * O), w = W.d;
  for (let r = 0; r < rows; r++) {
    const xo = xOff + r * st;
    for (let o = 0; o < O; o++) {
      let s = b ? b.d[o]! : 0; const wo = o * I;
      for (let i = 0; i < I; i++) s += x[xo + i]! * w[wo + i]!;
      y[r * O + o] = s;
    }
  }
  return y;
}
export function layerNorm(x: Float64Array, rows: number, g: Tensor, b: Tensor, eps = 1e-5): Float64Array {
  const C = g.shape[0]!, y = new Float64Array(x.length);
  for (let r = 0; r < rows; r++) {
    let m = 0; for (let c = 0; c < C; c++) m += x[r * C + c]!; m /= C;
    let v = 0; for (let c = 0; c < C; c++) { const d = x[r * C + c]! - m; v += d * d; } v /= C;
    const s = 1 / Math.sqrt(v + eps);
    for (let c = 0; c < C; c++) y[r * C + c] = (x[r * C + c]! - m) * s * g.d[c]! + b.d[c]!;
  }
  return y;
}
export function mapInPlace(x: Float64Array, f: (v: number) => number): Float64Array { for (let i = 0; i < x.length; i++) x[i] = f(x[i]!); return x; }

/** Conv1d over x [C_in, L] (channels first), W [C_out, C_in, K], stride 1. Returns [C_out, L_out]. */
export function conv1d(x: Float64Array, L: number, W: Tensor, b: Tensor | undefined, pad: number): Float64Array {
  const [O, I, K] = W.shape as [number, number, number], Lo = L + 2 * pad - K + 1, y = new Float64Array(O * Lo), w = W.d;
  for (let o = 0; o < O; o++) for (let t = 0; t < Lo; t++) {
    let s = b ? b.d[o]! : 0;
    for (let i = 0; i < I; i++) for (let k = 0; k < K; k++) {
      const u = t + k - pad; if (u >= 0 && u < L) s += x[i * L + u]! * w[(o * I + i) * K + k]!;
    }
    y[o * Lo + t] = s;
  }
  return y;
}
/** ConvTranspose1d over x [C_in, L], W [C_in, C_out, K]. Returns [C_out, (L-1)*stride - 2*pad + K]. */
export function convT1d(x: Float64Array, L: number, W: Tensor, b: Tensor | undefined, stride: number, pad: number): Float64Array {
  const [I, O, K] = W.shape as [number, number, number], Lo = (L - 1) * stride - 2 * pad + K, y = new Float64Array(O * Lo), w = W.d;
  for (let o = 0; o < O; o++) for (let t = 0; t < Lo; t++) y[o * Lo + t] = b ? b.d[o]! : 0;
  for (let i = 0; i < I; i++) for (let s = 0; s < L; s++) {
    const xv = x[i * L + s]!;
    for (let o = 0; o < O; o++) for (let k = 0; k < K; k++) {
      const t = s * stride - pad + k; if (t >= 0 && t < Lo) y[o * Lo + t]! += xv * w[(i * O + o) * K + k]!;
    }
  }
  return y;
}
function addRow(dst: Float64Array, E: Tensor, idx: number, off = 0) {
  const D = E.shape[1]!; for (let j = 0; j < D; j++) dst[off + j]! += E.d[idx * D + j]!;
}

/** one step of a multi-layer GRU (torch gate order r, z, n). h: [layers][H], updated in place; returns the top layer's output. */
export function gruStep(w: Weights, pre: string, layers: number, x: Float64Array, h: Float64Array[]): Float64Array {
  let inp = x;
  for (let l = 0; l < layers; l++) {
    const Wi = w.get(`${pre}.weight_ih_l${l}`), Wh = w.get(`${pre}.weight_hh_l${l}`), bi = w.get(`${pre}.bias_ih_l${l}`), bh = w.get(`${pre}.bias_hh_l${l}`);
    const H = Wh.shape[1]!, gi = linear(inp, 1, Wi, bi), gh = linear(h[l]!, 1, Wh, bh), hn = new Float64Array(H);
    for (let j = 0; j < H; j++) {
      const r = sigmoid(gi[j]! + gh[j]!), z = sigmoid(gi[H + j]! + gh[H + j]!), n = Math.tanh(gi[2 * H + j]! + r * gh[2 * H + j]!);
      hn[j] = (1 - z) * n + z * h[l]![j]!;
    }
    h[l] = hn; inp = hn;
  }
  return inp;
}

// ---------- networks ----------
const NL = 4;

/** vq8_lib.Prior: trunk (one chunk) + code levels + amplitude heads */
export class Prior {
  K1: number; K2: number; H: number; layers: number; sv: boolean; W: number;
  private w: Weights; private p: string;
  constructor(w: Weights, p: string, cfg: any, awin: number[]) {
    this.w = w; this.p = p;
    this.K1 = cfg.K1; this.K2 = cfg.K2; this.H = cfg.h; this.layers = cfg.layers; this.sv = cfg.sv; this.W = awin[1]! - awin[0]!;
  }
  initH(): Float64Array[] { return Array.from({ length: this.layers }, () => new Float64Array(this.H)); }
  /** aw: W rows x D (D = 2*558+2), pose: 2*npose, t*: NL codes each (K = unknown), a*: amp token (NA = unknown). Returns y (H) and the amp logits per group; h is updated in place. */
  trunk(aw: Float32Array | Float64Array, pose: ArrayLike<number>, t1: number[], t2: number[], a1: number, a2: number, h: Float64Array[]): { y: Float64Array; amp: Float64Array[] } {
    const w = this.w, p = this.p, W = this.W, D = aw.length / W;
    let X: Float64Array;
    if (this.sv) {
      const Dh = (D - 2) / 2, B = w.get(`${p}.projS.1.weight`).shape[0]!, rowD = 2 * (46 + B) + 2; X = new Float64Array(W * rowD);
      for (let t = 0; t < W; t++) {
        const r = t * D, o = t * rowD;
        const ps = layerNorm(linear(aw, 1, w.get(`${p}.projS.1.weight`), w.get(`${p}.projS.1.bias`), r + 46), 1, w.get(`${p}.projS.2.weight`), w.get(`${p}.projS.2.bias`));
        const po = layerNorm(linear(aw, 1, w.get(`${p}.projO.1.weight`), w.get(`${p}.projO.1.bias`), r + Dh + 46), 1, w.get(`${p}.projO.2.weight`), w.get(`${p}.projO.2.bias`));
        for (let i = 0; i < 46; i++) X[o + i] = aw[r + i]!;
        X.set(ps, o + 46);
        for (let i = 0; i < 46; i++) X[o + 46 + B + i] = aw[r + Dh + i]!;
        X.set(po, o + 92 + B);
        X[o + 92 + 2 * B] = aw[r + 2 * Dh]!; X[o + 93 + 2 * B] = aw[r + 2 * Dh + 1]!;
      }
    } else X = Float64Array.from(aw);
    const f1 = mapInPlace(linear(X, W, w.get(`${p}.f1.0.weight`), w.get(`${p}.f1.0.bias`)), gelu);      // [W, 128]
    const C = f1.length / W, ct = new Float64Array(C * W);
    for (let t = 0; t < W; t++) for (let c = 0; c < C; c++) ct[c * W + t] = f1[t * C + c]!;
    const cv = mapInPlace(conv1d(ct, W, w.get(`${p}.conv.0.weight`), w.get(`${p}.conv.0.bias`), 1), gelu);   // [128, W], flattened c-major
    const f2 = mapInPlace(linear(cv, 1, w.get(`${p}.f2.0.weight`), w.get(`${p}.f2.0.bias`)), gelu);
    const pz = linear(pose, 1, w.get(`${p}.pose.weight`), w.get(`${p}.pose.bias`));
    const e1 = new Float64Array(32), e2 = new Float64Array(32);
    for (let l = 0; l < NL; l++) { addRow(e1, w.get(`${p}.pe1.${l}.weight`), t1[l]!); addRow(e2, w.get(`${p}.pe2.${l}.weight`), t2[l]!); }
    const ea = new Float64Array(16); addRow(ea, w.get(`${p}.ea1.weight`), a1); addRow(ea, w.get(`${p}.ea2.weight`), a2);
    const parts: Float64Array[] = [f2, pz, e1, e2];
    parts.push(ea);
    const gin = new Float64Array(parts.reduce((a, b) => a + b.length, 0)); let o = 0; for (const q of parts) { gin.set(q, o); o += q.length; }
    const y = gruStep(w, `${p}.gru`, this.layers, gin, h);
    const amp = [linear(y, 1, w.get(`${p}.ha1.weight`), w.get(`${p}.ha1.bias`)), linear(y, 1, w.get(`${p}.ha2.weight`), w.get(`${p}.ha2.bias`))];
    return { y, amp };
  }
  /** logits of code level l of group grp (1 head and body, 2 face) given the codes already chosen for levels < l */
  level(y: Float64Array, grp: number, l: number, cur: number[]): Float64Array {
    const w = this.w, p = this.p, x = new Float64Array(y.length + 64); x.set(y);
    for (let j = 0; j < l; j++) addRow(x, w.get(`${p}.ce${grp}.${j}.weight`), cur[j]!, y.length);
    return linear(x, 1, w.get(`${p}.hd${grp}.${l}.weight`), w.get(`${p}.hd${grp}.${l}.bias`));
  }
}

/** vq8_lib.VQ decode: codes [NL] + v0 [cg] + log gain -> shape [36, cg] (row-major) */
export function vqDecode(w: Weights, G: string, codes: number[], v0: ArrayLike<number>, lg: number): Float64Array {
  const p = `vq.${G}`, d = w.get(`${p}.cbs.0`).shape[1]!, cg = v0.length, x = new Float64Array(d + cg + 1);
  for (let l = 0; l < codes.length; l++) { const cb = w.get(`${p}.cbs.${l}`); for (let j = 0; j < d; j++) x[j]! += cb.d[codes[l]! * d + j]!; }
  for (let j = 0; j < cg; j++) x[d + j] = v0[j]!; x[d + cg] = lg;
  const z = linear(x, 1, w.get(`${p}.from_z.weight`), w.get(`${p}.from_z.bias`));             // [128*9] = [128, 9]
  const h = mapInPlace(convT1d(z, 9, w.get(`${p}.dec.0.weight`), w.get(`${p}.dec.0.bias`), 2, 1), gelu);   // [64, 18]
  const o = convT1d(h, 18, w.get(`${p}.dec.2.weight`), w.get(`${p}.dec.2.bias`), 2, 1);       // [cg, 36]
  const y = new Float64Array(36 * cg); for (let c = 0; c < cg; c++) for (let t = 0; t < 36; t++) y[t * cg + c] = o[c * 36 + t]!;
  return y;
}

/** eyes9_lib.Hazard: one 80 ms step. Returns the logit; h (one layer) updated in place. */
export function hazardStep(w: Weights, aS: ArrayLike<number>, aO: ArrayLike<number>, aS2: ArrayLike<number>, aO2: ArrayLike<number>, vad: [number, number], since: [number, number], h: Float64Array[]): number {
  const D = aS.length, x = new Float64Array(4 * D + 4);
  for (let i = 0; i < D; i++) { x[i] = aS[i]!; x[D + i] = aO[i]!; x[2 * D + i] = aS2[i]!; x[3 * D + i] = aO2[i]!; }
  x[4 * D] = vad[0]; x[4 * D + 1] = vad[1]; x[4 * D + 2] = since[0]; x[4 * D + 3] = since[1];
  const u = mapInPlace(linear(x, 1, w.get('hazard.inp.0.weight'), w.get('hazard.inp.0.bias')), gelu);
  const y = gruStep(w, 'hazard.gru', 1, u, h);
  return linear(y, 1, w.get('hazard.out.weight'), w.get('hazard.out.bias'))[0]!;
}

/** blink_gen.BlinkGen: one new blink shape, closed fraction per 37.5 Hz sample (0 open .. 1 shut), drawn until END (5 to 64 samples) */
export function blinkShape(w: Weights, r: Mulberry): number[] {
  const emb = w.get('blink.emb.weight'), d = emb.shape[1]!, h = [new Float64Array(w.get('blink.gru.weight_hh_l0').shape[1]!)], out: number[] = [];
  for (let t = 0, prev = 65; t < 64; t++) {
    const x = Float64Array.from([...emb.d.subarray(prev * d, (prev + 1) * d), t / 32]);
    const lg = linear(gruStep(w, 'blink.gru', 1, x, h), 1, w.get('blink.out.weight'), w.get('blink.out.bias'));
    if (t < 5) lg[64] = -1e9;
    const c = r.categorical(softmax(lg)), u = r.u(); if (c === 64) break;
    out.push(c === 0 ? 0 : c === 63 ? 1 : (c - 1 + u) / 62); prev = c;
  }
  return out;
}

/** train_mouth_head.MouthHead over T frames of Omni 20 ms features [T, 1024] -> z [T, NC] */
export function mouthHead(w: Weights, x: ArrayLike<number>, T: number): Float64Array {
  const n = layerNorm(Float64Array.from(x as ArrayLike<number>), T, w.get('mouth.ln.weight'), w.get('mouth.ln.bias'));
  const a = mapInPlace(linear(n, T, w.get('mouth.a.weight'), w.get('mouth.a.bias')), gelu);    // [T, H]
  const H = a.length / T, at = new Float64Array(H * T);
  for (let t = 0; t < T; t++) for (let c = 0; c < H; c++) at[c * T + t] = a[t * H + c]!;
  const c = mapInPlace(conv1d(at, T, w.get('mouth.c.weight'), w.get('mouth.c.bias'), 2), gelu);  // [H, T]
  const ct = new Float64Array(T * H); for (let t = 0; t < T; t++) for (let j = 0; j < H; j++) ct[t * H + j] = c[j * T + t]!;
  return linear(ct, T, w.get('mouth.o.weight'), w.get('mouth.o.bias'));
}
