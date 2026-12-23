/**
 * mulberry32: the one small PRNG of the engine, the same numbers as rt_core.Mulberry (Python, RT_RNG=shared),
 * so the TypeScript and Python engines can be compared draw for draw.
 */
export class Mulberry {
  private a: number;
  constructor(seed: number) { this.a = seed >>> 0; }
  u(): number {
    this.a = (this.a + 0x6d2b79f5) >>> 0; const a = this.a;
    let t = Math.imul(a ^ (a >>> 15), a | 1) >>> 0;
    t = (((t + (Math.imul(t ^ (t >>> 7), t | 61) >>> 0)) >>> 0) ^ t) >>> 0;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  random(): number { return this.u(); }
  integers(n: number): number { return Math.floor(this.u() * n); }
  uniform(a: number, b: number): number { return a + (b - a) * this.u(); }
  normal(): number { const u1 = 1 - this.u(), u2 = this.u(); return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2); }
  choice<T>(xs: T[]): T { return xs[Math.floor(this.u() * xs.length)]!; }
  /** index drawn from probabilities p: the first index whose cumulative sum exceeds u */
  categorical(p: ArrayLike<number>): number {
    const u = this.u(); let c = 0;
    for (let i = 0; i < p.length; i++) { c += p[i]!; if (u < c) return i; }
    return p.length - 1;
  }
}

/** softmax(logits / temp) in float64 */
export function softmax(lg: ArrayLike<number>, temp = 1): Float64Array {
  let m = -Infinity; for (let i = 0; i < lg.length; i++) m = Math.max(m, lg[i]! / temp);
  const p = new Float64Array(lg.length); let s = 0;
  for (let i = 0; i < lg.length; i++) { p[i] = Math.exp(lg[i]! / temp - m); s += p[i]!; }
  for (let i = 0; i < p.length; i++) p[i]! /= s;
  return p;
}
