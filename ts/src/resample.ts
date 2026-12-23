/**
 * Streaming rational resampler with the same filter and alignment as scipy.signal.resample_poly(x, up, down)
 * (Kaiser beta 5 FIR, half length 10 * max(up, down), padtype 'constant'). Feeding the signal in pieces gives the
 * same output as resample_poly on the whole signal; flush() pads the end with zeros like resample_poly does.
 */

const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b));

/** Modified Bessel function of the first kind, order 0 (power series; scipy.special.i0 to ~1e-16). */
function i0(x: number): number {
  let sum = 1, term = 1;
  const q = (x * x) / 4;
  for (let k = 1; k < 500; k++) {
    term *= q / (k * k);
    sum += term;
    if (term < sum * 1e-17) break;
  }
  return sum;
}

/** scipy.signal.firwin(n, fc, window=('kaiser', beta)) for a low-pass, scaled to unit gain at DC. */
export function firwinKaiser(n: number, fc: number, beta: number): Float64Array {
  const h = new Float64Array(n), alpha = 0.5 * (n - 1), ib = i0(beta);
  for (let i = 0; i < n; i++) {
    const m = i - alpha, x = fc * m;
    const sinc = x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
    const r = (i - alpha) / alpha;
    h[i] = fc * sinc * (i0(beta * Math.sqrt(Math.max(0, 1 - r * r))) / ib);
  }
  let s = 0;
  for (let i = 0; i < n; i++) s += h[i]!;
  for (let i = 0; i < n; i++) h[i]! /= s;
  return h;
}

export class Resampler {
  readonly up: number;
  readonly down: number;
  private h: Float64Array;      // zero-padded filter (resample_poly's h after the pre/post padding), times up
  private npr: number;          // n_pre_remove
  private buf: Float64Array = new Float64Array(0);
  private base = 0;             // input index of buf[0]
  private nIn = 0;              // input samples received
  private nOutDone = 0;         // output samples emitted

  constructor(fromRate: number, toRate: number) {
    const g = gcd(toRate, fromRate);
    this.up = toRate / g;
    this.down = fromRate / g;
    const maxRate = Math.max(this.up, this.down), half = 10 * maxRate;
    const f = firwinKaiser(2 * half + 1, 1 / maxRate, 5.0);
    const pre = this.down - (half % this.down);
    this.npr = Math.floor((half + pre) / this.down);
    // post padding only matters for the last outputs; zeros beyond the filter contribute nothing, so it is left out
    this.h = new Float64Array(pre + f.length);
    for (let i = 0; i < f.length; i++) this.h[pre + i] = Math.fround(Math.fround(f[i]!) * this.up);      // float32, as resample_poly casts h to the input dtype
  }

  /** output sample i needs input samples up to floor(D / up), D = (i + npr) * down */
  private lastNeeded(i: number): number { return Math.floor(((i + this.npr) * this.down) / this.up); }

  private out(i: number): number {
    const D = (i + this.npr) * this.down, L = this.h.length;
    const p0 = Math.max(0, Math.ceil((D - L + 1) / this.up)), p1 = Math.min(Math.floor(D / this.up), this.nIn - 1);
    let s = 0;
    for (let p = p0; p <= p1; p++) s += this.h[D - this.up * p]! * this.buf[p - this.base]!;
    return s;
  }

  private emit(limitIn: number, total?: number): Float32Array {
    const res: number[] = [];
    while (total === undefined ? this.lastNeeded(this.nOutDone) < limitIn : this.nOutDone < total) {
      res.push(this.out(this.nOutDone));
      this.nOutDone++;
    }
    // drop input no later output needs
    const keepFrom = Math.max(0, Math.ceil(((this.nOutDone + this.npr) * this.down - this.h.length + 1) / this.up));
    if (keepFrom - this.base > 1 << 16) { this.buf = this.buf.slice(keepFrom - this.base); this.base = keepFrom; }
    return Float32Array.from(res);
  }

  /** feed input samples; returns the output samples that are now complete */
  push(x: ArrayLike<number>): Float32Array {
    const nb = new Float64Array(this.nIn - this.base + x.length);
    nb.set(this.buf.subarray(0, this.nIn - this.base));
    for (let i = 0; i < x.length; i++) nb[this.nIn - this.base + i] = x[i]!;
    this.buf = nb;
    this.nIn += x.length;
    return this.emit(this.nIn);
  }

  /** end of the signal: the remaining outputs (resample_poly's length ceil(nIn * up / down)) */
  flush(): Float32Array {
    const total = Math.ceil((this.nIn * this.up) / this.down);
    return this.emit(this.nIn, total);
  }
}
