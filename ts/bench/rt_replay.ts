/**
 * Replay a batch list (scripts/rt_events.py) through the TypeScript engine, like scripts/rt_replay.py does through rt_core:
 * one call; each batch, then advance(now); frames {"t","pose"} (toPose) as JSON lines.
 * usage: node bench/rt_replay.ts <events.jsonl> <out.jsonl> [--seed N] [--lead 0.3]
 * env: TS_ENGINE_DIR (default data/ts_engine), OMNI_EXE, OMNI_GGUF, OMNI_DEV (default Vulkan0)
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { Models, Audio, LiveFeat, Profile, Vad, Tags, Engine, SR, toPose } from '../src/engine.ts';
import { OmniProc } from '../src/omni_proc.ts';
import { PyinCore } from '../src/pyin.ts';
import { fileURLToPath } from 'node:url';
const at = (f: string) => fileURLToPath(new URL(`../../data/${f}`, import.meta.url));   // default places in the repo's data/ folder

const av = process.argv.slice(2), opt = (k: string, d: string) => { const i = av.indexOf(k); return i >= 0 ? av[i + 1]! : d; };
const [evPath, outPath] = av as [string, string], seed = Number(opt('--seed', '0')), lead = Number(opt('--lead', '0.3'));
const M = new Models(process.env.TS_ENGINE_DIR ?? at('ts_engine'));
const om = await OmniProc.start({ exe: process.env.OMNI_EXE ?? at('build/omni_ggml/Release/omni_ggml.exe'), model: process.env.OMNI_GGUF ?? at('gguf/omni12_f16.gguf'), device: process.env.OMNI_DEV ?? 'Vulkan0' });
const pyc = new PyinCore(), auS = new Audio(false), auO = new Audio(true), vs = new Vad(), vo = new Vad(), tags = new Tags(M.J, seed);
const eng = new Engine(M, new LiveFeat(M, auS, om, pyc), new LiveFeat(M, auO, om, pyc), new Profile(M.prof('self')), new Profile(M.prof('default'), true, 125), vs, vo, tags, seed, 1, 6, lead);
const out: string[] = []; let now = 0; const t0 = performance.now(); let busy = 0;
for (const line of readFileSync(evPath, 'utf8').split('\n')) {
  if (!line.trim()) continue;
  for (const m of JSON.parse(line) as any[]) {
    if (m.type === 'audio') {
      const b = Buffer.from(m.pcm, 'base64'), x = new Float32Array(b.length / 4); new Uint8Array(x.buffer).set(b);
      const a = Math.round(Number(m.t) * SR);
      if (m.stream === 'self') auS.write(a, x); else { auO.write(a, x); now = Math.max(now, (a + x.length) / SR); }
    } else if (m.type === 'vad') { const v = m.stream === 'self' ? vs : vo; if (m.on) v.on(Number(m.t)); else v.off(Number(m.t)); }
    else if (m.type === 'tag') tags.add(Number(m.t), m.end, m.tag, m.w ?? 1);
  }
  const tb = performance.now();
  for (const o of toPose(M, await eng.advance(now))) out.push(JSON.stringify(o));
  busy += performance.now() - tb;
}
await om.close();
writeFileSync(outPath, out.join('\n') + '\n');
console.error(`rt_replay.ts: ${out.length} frames, ${now.toFixed(1)} s of audio in ${((performance.now() - t0) / 1000).toFixed(1)} s (advance ${(busy / 1000).toFixed(1)} s, ${eng.stats.chunks} chunks)`);
