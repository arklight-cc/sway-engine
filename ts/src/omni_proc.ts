/**
 * Client for the resident GGML Omni process (ggml/omni_ggml.cpp, `omni_ggml serve`).
 * The protocol is documented at the top of omni_ggml.cpp.
 *
 *   const om = await OmniProc.start({ exe, model, device: 'Vulkan0' });
 *   const r = await om.encode(pcm16k, B, T);   // B windows of T samples, back to back
 *   r.feats: Float32Array [B, F, 1024]; r.computeUs: time inside the process
 *   await om.close();
 *
 * Calls may be issued without waiting; they are answered in order. If the process dies, every pending
 * and later call rejects.
 */
import { spawn, type ChildProcess } from 'node:child_process';

const MAGIC = 0x494e4d4f; // "OMNI"
const OP_ENCODE = 1, OP_SHUTDOWN = 2, FLAG_NORMALISE = 1;

export interface OmniResult { feats: Float32Array; B: number; F: number; computeUs: number }
export class OmniError extends Error {
  status: number;
  constructor(msg: string, status: number) { super(msg); this.status = status; }
}

interface Pending { resolve: (r: OmniResult) => void; reject: (e: Error) => void }

export class OmniProc {
  private buf = Buffer.alloc(0);
  private chunks: Buffer[] = [];   // received but not yet joined (joined only once a whole frame is there)
  private have = 0;
  private want = 20;
  private queue: Pending[] = [];
  private dead: Error | null = null;
  private exited: Promise<number>;
  loadUs = 0;
  stderr = '';

  private p: ChildProcess;

  private constructor(p: ChildProcess, ready: Pending) {
    this.p = p;
    this.queue.push(ready);
    p.stdout!.on('data', (d: Buffer) => {
      this.chunks.push(d); this.have += d.length;
      if (this.have < this.want) return;
      this.buf = this.chunks.length === 1 ? this.chunks[0]! : Buffer.concat(this.chunks, this.have);
      this.chunks = []; this.parse(); this.have = this.buf.length; if (this.have) this.chunks.push(this.buf);
    });
    p.stderr!.on('data', (d: Buffer) => { this.stderr = (this.stderr + d.toString()).slice(-8000); });
    this.exited = new Promise((res) => p.on('exit', (code) => {
      this.fail(new OmniError(`omni_ggml exited (${code}): ${this.stderr.trim().split('\n').slice(-3).join(' | ')}`, -1));
      res(code ?? -1);
    }));
    p.on('error', (e) => this.fail(e));
    p.stdin!.on('error', (e) => this.fail(e));
  }

  static async start(o: { exe: string; model: string; device: string; threads?: number }): Promise<OmniProc> {
    const args = ['serve', o.model, o.device, '-t', String(o.threads ?? 4)];
    const p = spawn(o.exe, args, { stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true });
    let ok!: (r: OmniResult) => void, ng!: (e: Error) => void;
    const ready = new Promise<OmniResult>((a, b) => { ok = a; ng = b; });
    const me = new OmniProc(p, { resolve: ok, reject: ng });
    const r = await ready;
    if (r.F !== 1024) throw new OmniError(`unexpected feature width ${r.F}`, -1);
    me.loadUs = r.computeUs;
    return me;
  }

  /** pcm: B windows of T samples (16 kHz), window b at b*T. normalise: (x-mean)/(std+1e-7) per window in the process. */
  encode(pcm: Float32Array, B: number, T: number, normalise = true): Promise<OmniResult> {
    if (pcm.length !== B * T) return Promise.reject(new OmniError(`pcm length ${pcm.length} != B*T ${B * T}`, 2));
    return this.send(OP_ENCODE, normalise ? FLAG_NORMALISE : 0, B, T, pcm);
  }

  /** Asks the process to exit and waits for it. */
  async close(): Promise<number> {
    if (!this.dead) { this.send(OP_SHUTDOWN, 0, 0, 0, null).catch(() => {}); this.p.stdin!.end(); }
    return this.exited;
  }

  private send(op: number, flags: number, B: number, T: number, pcm: Float32Array | null): Promise<OmniResult> {
    if (this.dead) return Promise.reject(this.dead);
    const h = Buffer.alloc(20);
    h.writeUInt32LE(MAGIC, 0); h.writeUInt32LE(op, 4); h.writeUInt32LE(flags, 8); h.writeUInt32LE(B, 12); h.writeUInt32LE(T, 16);
    return new Promise((resolve, reject) => {
      this.queue.push({ resolve, reject });
      this.p.stdin!.write(h);
      if (pcm && pcm.length) this.p.stdin!.write(Buffer.from(pcm.buffer, pcm.byteOffset, pcm.byteLength));
    });
  }

  private parse(): void {
    for (;;) {
      this.want = 20;
      if (this.buf.length < 20) return;
      if (this.buf.readUInt32LE(0) !== MAGIC) { this.fail(new OmniError('bad frame from omni_ggml', 1)); this.p.kill(); return; }
      const status = this.buf.readUInt32LE(4), B = this.buf.readUInt32LE(8), F = this.buf.readUInt32LE(12), us = this.buf.readUInt32LE(16);
      let need = 20;
      if (status === 0) need += B * F * 1024 * 4;
      else { if (this.buf.length < 24) { this.want = 24; return; } need += 4 + this.buf.readUInt32LE(20); }
      if (this.buf.length < need) { this.want = need; return; }
      const frame = this.buf.subarray(0, need); this.buf = this.buf.subarray(need);
      const q = this.queue.shift();
      if (!q) continue;
      if (status === 0) {
        const n = B * F * 1024, feats = new Float32Array(n);   // copy: aligned, and independent of the stream buffer
        new Uint8Array(feats.buffer).set(frame.subarray(20, 20 + n * 4));
        q.resolve({ feats, B, F, computeUs: us });
      } else {
        q.reject(new OmniError(frame.subarray(24).toString('utf8'), status));
      }
    }
  }

  private fail(e: Error): void {
    if (!this.dead) this.dead = e;
    for (const q of this.queue.splice(0)) q.reject(e);
  }
}
