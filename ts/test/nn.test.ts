/** nn.ts = torch CPU fp32 on the reference inputs saved by scripts/ts_export_engine.py (skipped when the export is missing). env: TS_ENGINE_DIR */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { Weights, Prior, vqDecode, hazardStep, mouthHead } from '../src/nn.ts';
import { fileURLToPath } from 'node:url';
const at = (f: string) => fileURLToPath(new URL(`../../data/${f}`, import.meta.url));   // default places in the repo's data/ folder

const DIR = process.env.TS_ENGINE_DIR ?? at('ts_engine');
const cfgs = ['engine'].filter((n) => existsSync(`${DIR}/${n}.bin`));
const maxd = (a: ArrayLike<number>, b: ArrayLike<number>) => { assert.equal(a.length, b.length); let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]! - b[i]!)); return m; };
const ints = (t: Float32Array) => Array.from(t, (v) => Math.round(v));

for (const cfg of cfgs) {
  const w = new Weights(`${DIR}/${cfg}.json`, `${DIR}/${cfg}.bin`), J = w.meta;
  const r = (n: string) => w.get(`ref.${n}`).d;
  for (const name of Object.keys(J.nets)) {
    test(`${cfg}: ${name} trunk, amp heads and code levels`, () => {
      const P = new Prior(w, name, J.nets[name], J.AWIN);
      const hin = r(`${name}.trunk.in.6`), H = P.H, h = [hin.slice(0, H), hin.slice(H, 2 * H)].map((x) => Float64Array.from(x));
      const out = P.trunk(r(`${name}.trunk.in.0`), r(`${name}.trunk.in.1`), ints(r(`${name}.trunk.in.2`)), ints(r(`${name}.trunk.in.3`)),
        Math.round(r(`${name}.trunk.in.4`)[0]!), Math.round(r(`${name}.trunk.in.5`)[0]!), h);
      const d = [maxd(out.y, r(`${name}.trunk.out.0`)), maxd([...h[0]!, ...h[1]!], r(`${name}.trunk.out.1`)), ...out.amp.map((a, i) => maxd(a, r(`${name}.trunk.out.${2 + i}`)))];
      assert.ok(Math.max(...d) < 1e-4, `trunk diffs ${d}`);
      const y = Float64Array.from(r(`${name}.trunk.out.0`));
      for (let g = 1; g <= 2; g++) for (let l = 0; l < 4; l++) {
        const key = `${name}.level${g}.${l}`; if (!w.has(`ref.${key}.out.0`)) continue;
        const dl = maxd(P.level(y, g, l, ints(r(`${key}.in.1`))), r(`${key}.out.0`)); assert.ok(dl < 1e-4, `${key} ${dl}`);
      }
    });
  }
  test(`${cfg}: VQ decoders, hazard, mouth head`, () => {
    for (const g of J.groups) {
      const d = maxd(vqDecode(w, g.name, ints(r(`vq.${g.name}.in.0`)), r(`vq.${g.name}.in.1`), r(`vq.${g.name}.in.2`)[0]!), r(`vq.${g.name}.out.0`));
      assert.ok(d < 1e-4, `vq.${g.name} ${d}`);
    }
    const h = [Float64Array.from(r('hazard.in.6'))], v = r('hazard.in.4'), s = r('hazard.in.5');
    const lg = hazardStep(w, r('hazard.in.0'), r('hazard.in.1'), r('hazard.in.2'), r('hazard.in.3'), [v[0]!, v[1]!], [s[0]!, s[1]!], h);
    assert.ok(Math.abs(lg - r('hazard.out.0')[0]!) < 1e-4 && maxd(h[0]!, r('hazard.out.1')) < 1e-4);
    const dm = maxd(mouthHead(w, r('mouth.in.0'), 37), r('mouth.out.0')); assert.ok(dm < 1e-4, `mouth ${dm}`);
  });
}
