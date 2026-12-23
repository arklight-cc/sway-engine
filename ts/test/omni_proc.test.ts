/**
 * omni_proc.ts + `omni_ggml serve`: same features as the one-shot CLI, errors, pipelining, shutdown.
 * Needs the built exe and the GGUF; skipped when they are missing.
 * env: OMNI_EXE, OMNI_GGUF, OMNI_DEV (default Vulkan0)
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, writeFileSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { execFileSync } from 'node:child_process';
import { OmniProc, OmniError } from '../src/omni_proc.ts';
import { fileURLToPath } from 'node:url';
const at = (f: string) => fileURLToPath(new URL(`../../data/${f}`, import.meta.url));   // default places in the repo's data/ folder

const EXE = process.env.OMNI_EXE ?? at('build/omni_ggml/Release/omni_ggml.exe');
const GGUF = process.env.OMNI_GGUF ?? at('gguf/omni12_f16.gguf');
const DEV = process.env.OMNI_DEV ?? 'Vulkan0';
const skip = !existsSync(EXE) || !existsSync(GGUF) ? 'omni_ggml exe or gguf missing' : false;

function noise(n: number, seed: number): Float32Array {
  const x = new Float32Array(n); let s = seed >>> 0;
  for (let i = 0; i < n; i++) { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; x[i] = (s / 2 ** 32 - 0.5) * 0.2; }
  return x;
}
/** frames out of the 7 convs (kernel, stride): (10,5) (3,2)x4 (2,2)x2 */
function frames(T: number): number {
  let L = Math.floor((T - 10) / 5) + 1;
  for (let i = 0; i < 4; i++) L = Math.floor((L - 3) / 2) + 1;
  for (let i = 0; i < 2; i++) L = Math.floor((L - 2) / 2) + 1;
  return L;
}
function normalise(x: Float32Array, B: number, T: number): Float32Array {
  const y = new Float32Array(x.length);
  for (let b = 0; b < B; b++) {
    let s = 0; for (let i = 0; i < T; i++) s += x[b * T + i]!;
    const mu = s / T; let s2 = 0; for (let i = 0; i < T; i++) { const d = x[b * T + i]! - mu; s2 += d * d; }
    const sd = Math.sqrt(s2 / T) + 1e-7; for (let i = 0; i < T; i++) y[b * T + i] = Math.fround((x[b * T + i]! - mu) / sd);
  }
  return y;
}

test('serve = one-shot CLI, bit for bit (B=2, 4.9 s)', { skip }, async () => {
  const B = 2, T = 78400, x = noise(B * T, 1), xn = normalise(x, B, T);
  const d = mkdtempSync(join(tmpdir(), 'omni-')), fi = join(d, 'in.f32'), fo = join(d, 'out.f32');
  writeFileSync(fi, Buffer.from(xn.buffer));
  execFileSync(EXE, [GGUF, DEV, fi, fo, '-b', String(B)], { stdio: 'ignore' });
  const ref = new Float32Array(new Uint8Array(readFileSync(fo)).buffer);
  const om = await OmniProc.start({ exe: EXE, model: GGUF, device: DEV });
  try {
    const r = await om.encode(xn, B, T, false);
    assert.equal(r.B, B); assert.equal(r.F, 244); assert.equal(r.feats.length, ref.length);
    let mx = 0; for (let i = 0; i < ref.length; i++) mx = Math.max(mx, Math.abs(r.feats[i]! - ref[i]!));
    assert.equal(mx, 0);
    // normalising in the process (double) vs here (double, then fround): tiny differences only
    const r2 = await om.encode(x, B, T, true);
    let m2 = 0; for (let i = 0; i < ref.length; i++) m2 = Math.max(m2, Math.abs(r2.feats[i]! - ref[i]!));
    assert.ok(m2 < 1e-3, `normalise in process: max diff ${m2}`);
  } finally { assert.equal(await om.close(), 0); }
});

test('bad argument is reported and the process keeps going; pipelined calls answer in order', { skip }, async () => {
  const om = await OmniProc.start({ exe: EXE, model: GGUF, device: DEV });
  try {
    await assert.rejects(om.encode(new Float32Array(100), 1, 100), (e: unknown) => e instanceof OmniError && e.status === 2);
    const Ts = [14400, 78400, 22400, 78400];               // edge window (0.9 s), full, 1.4 s, full
    const rs = await Promise.all(Ts.map((T, i) => om.encode(noise(T, 10 + i), 1, T)));
    assert.deepEqual(rs.map((r) => r.F), Ts.map(frames));
  } finally { assert.equal(await om.close(), 0); }
});

test('calls after the process is gone reject', { skip }, async () => {
  const om = await OmniProc.start({ exe: EXE, model: GGUF, device: DEV });
  await om.close();
  await assert.rejects(om.encode(noise(78400, 3), 1, 78400));
});
