/**
 * The mel / energy part of the 46 hand-crafted features (rt_core LiveFeat.hand, = extract_handcrafted.py):
 * per 80 ms row k, 8 STFT frames (n_fft 400, hop 160, no centring) of the audio [1280k - 200, 1280(k+1) - 160 + 200):
 * log-mel 40 (mean of log(power mel + 1e-10)), then energy in dB (20 log10(rms + 1e-6)) mean, max, min. 43 values a row.
 */
import { frontendConsts } from './assets.ts';

const NFFT = 400, HOP = 160, NB = 201, NM = 40;
let tables: { cos: Float64Array; sin: Float64Array; win: Float64Array; mel: Float64Array } | null = null;

function getTables() {
  if (tables) return tables;
  const C = frontendConsts(), cos = new Float64Array(NB * NFFT), sin = new Float64Array(NB * NFFT);
  for (let f = 0; f < NB; f++)
    for (let n = 0; n < NFFT; n++) {
      const a = (2 * Math.PI * ((f * n) % NFFT)) / NFFT;
      cos[f * NFFT + n] = Math.cos(a);
      sin[f * NFFT + n] = Math.sin(a);
    }
  const mel = new Float64Array(NM * NB);
  for (let m = 0; m < NM; m++) for (let f = 0; f < NB; f++) mel[m * NB + f] = C.mel[m]![f]!;
  tables = { cos, sin, win: Float64Array.from(C.win), mel };
  return tables;
}

/** seg: audio from 1280*k0 - 200 to 1280*k1 - 160 + 200 (zeros outside the signal). Returns [k1 - k0][43]. */
export function melRows(seg: Float32Array, nRows: number): Float32Array[] {
  const T = getTables(), nFr = 8 * nRows, x = new Float64Array(NFFT), pw = new Float64Array(NB);
  if (seg.length < HOP * (nFr - 1) + NFFT) throw new Error('melRows: segment too short');
  const out: Float32Array[] = [];
  let lm = new Float64Array(NM), e = new Float64Array(8);
  for (let t = 0; t < nFr; t++) {
    const o = HOP * t;
    let sq = 0;
    for (let n = 0; n < NFFT; n++) { const v = seg[o + n]!; x[n] = v * T.win[n]!; sq += v * v; }
    for (let f = 0; f < NB; f++) {
      let re = 0, im = 0;
      const b = f * NFFT;
      for (let n = 0; n < NFFT; n++) { re += x[n]! * T.cos[b + n]!; im -= x[n]! * T.sin[b + n]!; }
      pw[f] = re * re + im * im;
    }
    for (let m = 0; m < NM; m++) {
      let s = 0;
      const b = m * NB;
      for (let f = 0; f < NB; f++) s += T.mel[b + f]! * pw[f]!;
      lm[m]! += Math.log(s + 1e-10);
    }
    e[t % 8] = 20 * Math.log10(Math.sqrt(sq / NFFT) + 1e-6);
    if (t % 8 === 7) {
      const row = new Float32Array(43);
      for (let m = 0; m < NM; m++) row[m] = lm[m]! / 8;
      let s = 0, mx = -Infinity, mn = Infinity;
      for (const v of e) { s += v; mx = Math.max(mx, v); mn = Math.min(mn, v); }
      row[40] = s / 8; row[41] = mx; row[42] = mn;
      out.push(row);
      lm = new Float64Array(NM); e = new Float64Array(8);
    }
  }
  return out;
}
