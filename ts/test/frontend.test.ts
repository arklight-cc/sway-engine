/** Front end vs Python (refs from scripts/ts_export_frontend.py in data/ts_ref/). node --test test/ */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { Resampler } from '../src/resample.ts';
import { melRows } from '../src/mel.ts';
import { PyinCore, StreamPyin, type Get } from '../src/pyin.ts';

const R = new URL('../../data/ts_ref/', import.meta.url);
const f32 = (n: string) => { const b = readFileSync(new URL(n, R)); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); };
const f64 = (n: string) => { const b = readFileSync(new URL(n, R)); return new Float64Array(b.buffer, b.byteOffset, b.byteLength / 8); };
const i32 = (n: string) => { const b = readFileSync(new URL(n, R)); return new Int32Array(b.buffer, b.byteOffset, b.byteLength / 4); };
const skip = existsSync(new URL('frontend_ref.json', R)) ? false : 'no data/ts_ref (make it with scripts/ts_export_frontend.py)';
const ref = skip ? {} : JSON.parse(readFileSync(new URL('frontend_ref.json', R), 'utf8'));
const w = skip ? new Float32Array(0) : f32('frontend_16k.f32');
const getW: Get = (a, b) => { const o = new Float32Array(b - a); for (let i = Math.max(a, 0); i < Math.min(b, w.length); i++) o[i - a] = w[i]!; return o; };
const report = (name: string, s: string) => console.log(`  ${name}: ${s}`);

for (const [nm, rate] of [['48k', 48000], ['24k', 24000], ['44k', 44100]] as const) {
  test(`resample ${nm} -> 16k in 20 ms pieces = resample_poly on the whole signal`, { skip }, () => {
    const x = f32(`frontend_in${nm}.f32`), want = nm === '48k' ? w : f32(`frontend_out${nm}.f32`);
    const rs = new Resampler(rate, 16000), got: number[] = [], step = Math.round(rate * 0.02);
    for (let i = 0; i < x.length; i += step) for (const v of rs.push(x.subarray(i, i + step))) got.push(v);
    for (const v of rs.flush()) got.push(v);
    assert.equal(got.length, want.length);
    let mx = 0, peak = 0;
    for (let i = 0; i < want.length; i++) { mx = Math.max(mx, Math.abs(got[i]! - want[i]!)); peak = Math.max(peak, Math.abs(want[i]!)); }
    report(nm, `max diff ${mx.toExponential(2)} (signal peak ${peak.toFixed(3)})`);
    assert.ok(mx < 1e-5);
  });
}

test('mel / energy rows = LiveFeat.hand columns 0..42', { skip }, () => {
  const K = ref.K as number[] & number, want = f32('frontend_mel43.f32');
  const rows = melRows(getW(-200, 160 * (8 * K - 1) + 200), K);
  let mx = 0, mxe = 0;
  rows.forEach((r, k) => { for (let c = 0; c < 43; c++) { const d = Math.abs(r[c]! - want[k * 43 + c]!); if (c < 40) mx = Math.max(mx, d); else mxe = Math.max(mxe, d); } });
  report('mel', `log-mel max diff ${mx.toExponential(2)}, energy dB max diff ${mxe.toExponential(2)} over ${K} rows`);
  assert.ok(mx < 1e-3 && mxe < 1e-3);
});

test('pYIN observation log-probs and states = rt_pyin (whole file and live schedule)', { skip }, () => {
  const core = new PyinCore(), n = ref.nfr as number, m = 2 * core.nb, lo = f64('frontend_pyin_logobs.f64');
  let bad = 0, mx = 0;
  for (let j = 0; j < n; j++) {
    const r = core.obs(getW(320 * j - 512, 320 * j + 512));
    let rowBad = false;
    for (let i = 0; i < m; i++) {
      const a = r[i]!, b = lo[j * m + i]!;
      if (a < -600 && b < -600) continue;      // both log(tiny): no probability
      const d = Math.abs(a - b); if (d > 1e-3) rowBad = true; else mx = Math.max(mx, d);
    }
    if (rowBad) bad++;
  }
  report('pyin obs', `${n - bad}/${n} frames match (max diff ${mx.toExponential(2)} where they do)`);
  const full = i32('frontend_pyin_full.i32'), live = i32('frontend_pyin_live.i32');
  const s1 = new StreamPyin(new PyinCore(), null); s1.forwardFinal(getW, n); const st1 = s1.states(getW, 0, n);
  const s2 = new StreamPyin(new PyinCore(), 500), st2 = new Int32Array(n).fill(-1);
  for (let b = 0; b < n; b += 20) {
    s2.known = Math.min(w.length, 320 * (b + 20 + 25)); s2.forwardFinal(getW, Math.max(0, b + 20 - 25));
    st2.set(s2.states(getW, b, Math.min(n, b + 20), Math.min(n, b + 20 + 25)), b);
  }
  const agree = (a: Int32Array, b: Int32Array) => { let s = 0; for (let i = 0; i < a.length; i++) if (a[i] === b[i]) s++; return s / a.length; };
  const voiced = (a: Int32Array, b: Int32Array) => { let s = 0; for (let i = 0; i < a.length; i++) if ((a[i]! < core.nb) === (b[i]! < core.nb)) s++; return s / a.length; };
  report('pyin states', `whole file: same state ${(100 * agree(st1, full)).toFixed(2)}%, same voicing ${(100 * voiced(st1, full)).toFixed(2)}%; live: same state ${(100 * agree(st2, live)).toFixed(2)}%, same voicing ${(100 * voiced(st2, live)).toFixed(2)}%`);
  assert.ok(voiced(st1, full) > 0.995 && voiced(st2, live) > 0.995);
});
