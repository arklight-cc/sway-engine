//! The hand-crafted front end (port of ts/src/mel.ts and ts/src/pyin.ts; = rt_core LiveFeat.hand / rt_pyin.py).
//! Constants: frontend.json (scripts/ts_export_frontend.py: librosa's mel bank, STFT window, pYIN tables).
//! The mel STFT uses a mixed-radix FFT (400 = 2^4 * 5^2) instead of the plain DFT of mel.ts.
use crate::json::Value;
use std::collections::HashMap;

pub const SR: i64 = 16000;
pub const FL: i64 = 1024;
pub const HOP: i64 = 320;
const NFFT: usize = 400;
const MHOP: usize = 160;
const NB: usize = 201;
const NM: usize = 40;
const TINY32: f64 = 1.1754943508222875e-38;
const TINY64: f64 = 2.2250738585072014e-308;

pub struct Front { win: Vec<f64>, mel: Vec<f64>, w25: Vec<(f64, f64)>, w16: Vec<(f64, f64)>, tw: Vec<(f64, f64)>, pub py: PyinConsts }
pub struct PyinConsts {
    pub min_p: usize, pub max_p: usize, pub nb: usize, pub nbps: f64, pub fmin: f64,
    pub thr: Vec<f64>, pub beta: Vec<f64>, pub freqs: Vec<f64>, pub logp_init: f64, pub c: f64, pub k: Vec<Vec<usize>>, pub lv: Vec<Vec<f64>>,
    runs: Vec<Vec<(usize, usize, usize)>>,      // per state: (first predecessor, count, offset in lv), K[j] as contiguous runs
}

impl Front {
    pub fn load(path: &str) -> Front {
        let j = crate::json::parse(&std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"))).unwrap();
        let mut mel = vec![0.0; NM * NB];
        for (m, r) in j.at("mel").arr().iter().enumerate() { for (f, v) in r.arr().iter().enumerate() { mel[m * NB + f] = v.f(); } }
        let p = j.at("pyin"); let g = |k: &str| p.at(k);
        let py = PyinConsts {
            min_p: g("min_period").i() as usize, max_p: g("max_period").i() as usize, nb: g("nb").i() as usize, nbps: g("nbps").f(), fmin: g("fmin").f(),
            thr: g("thresholds").vf(), beta: g("beta_probs").vf(), freqs: g("freqs").vf(), logp_init: g("logp_init").f(), c: g("C").f(),
            k: g("K").arr().iter().map(Value::vi).collect(), lv: g("LV").arr().iter().map(Value::vf).collect(), runs: Vec::new(),
        };
        let mut py = py;
        py.runs = py.k.iter().map(|k| { let mut r: Vec<(usize, usize, usize)> = Vec::new();
            for (q, &s) in k.iter().enumerate() { match r.last_mut() { Some(l) if l.0 + l.1 == s => l.1 += 1, _ => r.push((s, 1, q)) } } r }).collect();
        let e = |n: usize, d: usize| { let a = -2.0 * std::f64::consts::PI * n as f64 / d as f64; (a.cos(), a.sin()) };
        let w25 = (0..625).map(|i| e((i / 25) * (i % 25) % 25, 25)).collect(); let w16 = (0..256).map(|i| e((i / 16) * (i % 16) % 16, 16)).collect();
        let tw = (0..400).map(|i| e((i / 25) * (i % 25), 400)).collect();
        Front { win: j.at("win").vf(), mel, w25, w16, tw, py }
    }
    /// seg: audio from 1280*k0 - 200 to 160*(8*k1 - 1) + 200. Returns [n_rows][43]: log-mel 40, energy dB mean, max, min
    pub fn mel_rows(&self, seg: &[f32], n_rows: usize) -> Vec<[f32; 43]> {
        let _p = crate::prof::Scope::new("mel");
        let nfr = 8 * n_rows; assert!(seg.len() >= MHOP * (nfr - 1) + NFFT, "mel_rows: segment too short");
        let mut out = Vec::with_capacity(n_rows); let mut lm = [0.0f64; NM]; let mut e = [0.0f64; 8];
        let mut x = vec![0.0f64; NFFT]; let mut pw = [0.0f64; NB];
        for t in 0..nfr {
            let o = MHOP * t; let mut sq = 0.0;
            for n in 0..NFFT { let v = seg[o + n] as f64; x[n] = v * self.win[n]; sq += v * v; }
            self.power400(&x, &mut pw);
            for m in 0..NM { let b = m * NB; let mut s = 0.0; for f in 0..NB { s += self.mel[b + f] * pw[f]; } lm[m] += (s + 1e-10).ln(); }
            e[t % 8] = 20.0 * ((sq / NFFT as f64).sqrt() + 1e-6).log10();
            if t % 8 == 7 {
                let mut row = [0.0f32; 43]; for m in 0..NM { row[m] = (lm[m] / 8.0) as f32; }
                let s: f64 = e.iter().sum(); row[40] = (s / 8.0) as f32;
                row[41] = e.iter().cloned().fold(f64::NEG_INFINITY, f64::max) as f32; row[42] = e.iter().cloned().fold(f64::INFINITY, f64::min) as f32;
                out.push(row); lm = [0.0; NM]; e = [0.0; 8];
            }
        }
        out
    }
}
impl Front {
    /// |DFT|^2 bins 0..200 of 400 real samples: Cooley-Tukey with N1 = 16, N2 = 25 (n = n1 + 16 n2, k = 25 k1 + k2)
    fn power400(&self, x: &[f64], pw: &mut [f64; NB]) {
        let mut z = [(0.0f64, 0.0f64); 400];      // z[n1 * 25 + k2]
        for n1 in 0..16 { for k2 in 0..25 {
            let (mut re, mut im) = (0.0, 0.0);
            for n2 in 0..25 { let v = x[n1 + 16 * n2]; let w = self.w25[n2 * 25 + k2]; re += v * w.0; im += v * w.1; }
            let t = self.tw[n1 * 25 + k2]; z[n1 * 25 + k2] = (re * t.0 - im * t.1, re * t.1 + im * t.0);
        } }
        for k in 0..NB {
            let (k1, k2) = (k / 25, k % 25); let (mut re, mut im) = (0.0, 0.0);
            for n1 in 0..16 { let a = z[n1 * 25 + k2]; let w = self.w16[n1 * 16 + k1]; re += a.0 * w.0 - a.1 * w.1; im += a.0 * w.1 + a.1 * w.0; }
            pw[k] = re * re + im * im;
        }
    }
}

/// numpy.round (half to even)
fn rint(x: f64) -> f64 { let r = x.round(); if (x % 1.0).abs() == 0.5 && r % 2.0 != 0.0 { r - (r - x).signum() * 1.0 } else { r } }

impl PyinConsts {
    /// one 1024-sample frame -> log observation probabilities [2 nb]
    pub fn obs(&self, fr: &[f32]) -> Vec<f64> {
        let _p = crate::prof::Scope::new("pyin_obs");
        let (min_p, max_p, nb) = (self.min_p, self.max_p, self.nb); let n_ = FL as usize; let f: Vec<f64> = fr.iter().map(|&v| v as f64).collect();
        let mut acf = vec![0.0; max_p + 1];
        for k in 0..=max_p {
            let (a, b) = (&f[..n_ - k], &f[k..]); let m = n_ - k; let mut acc = [0.0f64; 8]; let ch = m / 8;
            for (ca, cb) in a.chunks_exact(8).zip(b.chunks_exact(8)) { for l in 0..8 { acc[l] = ca[l].mul_add(cb[l], acc[l]); } }
            let mut s = 0.0; for n in ch * 8..m { s += a[n] * b[n]; }
            acf[k] = s + ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        }
        let mut cs = vec![0.0; max_p + 1]; let mut c = 0.0; for n in 0..=max_p { c += f[n] * f[n]; cs[n] = c; }
        let mut d = vec![0.0; max_p + 1]; for k in 1..=max_p { d[k] = 2.0 * (acf[0] - acf[k]) - cs[k - 1]; }
        let l = max_p - min_p + 1; let mut yin = vec![0.0; l]; let mut cmean = vec![0.0; max_p + 1]; let mut cm = 0.0;
        for k in 1..=max_p { cm += d[k]; cmean[k] = cm / k as f64; }
        for i in 0..l { yin[i] = d[min_p + i] / (cmean[min_p + i] + TINY32); }
        let mut sh = vec![0.0; l];
        for i in 1..l - 1 { let a = yin[i + 1] + yin[i - 1] - 2.0 * yin[i]; let b = (yin[i + 1] - yin[i - 1]) / 2.0; sh[i] = if b.abs() >= a.abs() { 0.0 } else { -b / a }; }
        let mut tr = Vec::new();
        for i in 0..l {
            let is_t = if i == 0 { yin[0] < yin[1] } else if i == l - 1 { yin[i] < yin[i - 1] } else { yin[i] < yin[i - 1] && yin[i] <= yin[i + 1] };
            if is_t { tr.push(i); }
        }
        let mut op = vec![0.0; 2 * nb];
        if !tr.is_empty() {
            let nt = self.thr.len() - 1; let lam = 2.0; let mut probs = vec![0.0; tr.len()]; let mut pos = vec![0usize; nt]; let mut ntr = vec![0usize; nt];
            for q in 0..nt { for &t in &tr { if yin[t] < self.thr[q + 1] { ntr[q] += 1; } } }
            let norm = 1.0 - (-lam as f64).exp();
            for (ti, &t) in tr.iter().enumerate() {
                let h = yin[t]; let mut p = 0.0;
                for q in 0..nt {
                    if !(h < self.thr[q + 1]) { continue; }
                    let k = pos[q]; pos[q] = k + 1; let n = ntr[q] as f64;
                    p += (norm * (-lam * k as f64).exp()) / (1.0 - (-lam * n).exp()) * self.beta[q];
                }
                probs[ti] = p;
            }
            let mut gm = 0; for ti in 1..tr.len() { if yin[tr[ti]] < yin[tr[gm]] { gm = ti; } }
            let mut below = 0; for q in 0..nt { if !(yin[tr[gm]] < self.thr[q + 1]) { below += 1; } }
            let sb: f64 = self.beta[..below].iter().sum(); probs[gm] += 0.01 * sb;
            for (ti, &t) in tr.iter().enumerate() {
                let pr = probs[ti] as f32 as f64; if pr == 0.0 { continue; }
                let period = min_p as f64 + t as f64 + sh[t]; let f0 = SR as f64 / period;
                let bin = rint(12.0 * self.nbps * (f0 / self.fmin).log2()).clamp(0.0, nb as f64) as usize;
                op[bin] = pr;
            }
        }
        let vp: f64 = op[..nb].iter().sum::<f64>().clamp(0.0, 1.0);
        for i in nb..2 * nb { op[i] = (1.0 - vp) / nb as f64; }
        for v in op.iter_mut() { *v = (*v + TINY64).ln(); }
        op
    }
    /// one forward step (sparse transitions); the dense fallback when the best sparse predecessor is far below the best overall
    pub fn step(&self, prev: &[f64], lp: &[f64]) -> (Vec<f64>, Vec<u16>) {
        let _p = crate::prof::Scope::new("pyin_step");
        let m = 2 * self.nb; let mut val = vec![0.0; m]; let mut ptr = vec![0u16; m];
        let vg = prev.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        for j in 0..m {
            let (k, lv) = (&self.k[j], &self.lv[j]); let (mut best, mut bk) = (f64::NEG_INFINITY, 0usize);
            for &(s0, n, o) in &self.runs[j] {      // first maximum in K order, as before: the max (4 lanes), then its first index
                let (pv, lw) = (&prev[s0..s0 + n], &lv[o..o + n]); let mut mx = [f64::NEG_INFINITY; 4];
                for (cp, cl) in pv.chunks_exact(4).zip(lw.chunks_exact(4)) { for l in 0..4 { let x = cp[l] + cl[l]; mx[l] = if x > mx[l] { x } else { mx[l] }; } }
                let mut m = mx[0].max(mx[1]).max(mx[2].max(mx[3])); for q in (n / 4) * 4..n { let x = pv[q] + lw[q]; if x > m { m = x; } }
                if m > best { best = m; bk = s0 + (0..n).find(|&q| pv[q] + lw[q] == m).unwrap(); }
            }
            if best > vg + self.c { ptr[j] = bk as u16; val[j] = lp[j] + best; }
            else {
                let mut dense = vec![self.c; m]; for q in 0..k.len() { dense[k[q]] = lv[q]; }
                let (mut bv, mut kk) = (f64::NEG_INFINITY, 0); for i in 0..m { let x = prev[i] + dense[i]; if x > bv { bv = x; kk = i; } }
                ptr[j] = kk as u16; val[j] = lp[j] + bv;
            }
        }
        (val, ptr)
    }
}
fn argmax(v: &[f64]) -> usize { let mut k = 0; for i in 1..v.len() { if v[i] > v[k] { k = i; } } k }

/// audio reader for pYIN: samples [a, b)
pub trait Get { fn get(&self, a: i64, b: i64) -> Vec<f32>; fn known(&self) -> i64; }

struct Pv { nf: usize, known: Option<i64>, ver: u64, j: usize, extra: Vec<Option<Vec<u16>>>, vals: Vec<Vec<f64>> }
/// the Viterbi forward pass frame by frame, committed (final) frames and a provisional tail (= rt_pyin.StreamPyin, pyin.ts)
pub struct StreamPyin {
    lag: Option<usize>, pub known: Option<i64>, pub nf: usize,
    val: Option<Vec<f64>>, ver: u64, ptr: Vec<Option<Vec<u16>>>, p0: usize, commit: HashMap<usize, usize>,
    pub lpc: HashMap<usize, Vec<f64>>, lpp: HashMap<usize, Vec<f64>>, pk: Option<Option<i64>>, pv: Option<Pv>,
}
impl StreamPyin {
    pub fn new(lag: Option<usize>) -> StreamPyin {
        StreamPyin { lag, known: None, nf: 0, val: None, ver: 0, ptr: Vec::new(), p0: 0, commit: HashMap::new(), lpc: HashMap::new(), lpp: HashMap::new(), pk: None, pv: None }
    }
    fn lps(&mut self, c: &PyinConsts, g: &dyn Get, j0: usize, j1: usize) -> Vec<Vec<f64>> {
        if self.pk != Some(self.known) { self.lpp.clear(); self.pk = Some(self.known); }
        let mut out = Vec::with_capacity(j1.saturating_sub(j0));
        for j in j0..j1 {
            let r = if let Some(r) = self.lpc.get(&j).or_else(|| self.lpp.get(&j)) { r.clone() } else {
                let jj = j as i64; let r = c.obs(&g.get(HOP * jj - FL / 2, HOP * jj + FL / 2));
                // kept for good once its whole window is audio that is there now (rt_pyin keeps it per epoch: same values, as the audio
                // under it no longer changes; clip writes / cuts drop it in LiveFeat.set_now)
                if self.known.map_or(true, |k| HOP * jj + FL / 2 <= k) || HOP * jj + FL / 2 <= g.known() { self.lpc.insert(j, r.clone()); } else { self.lpp.insert(j, r.clone()); }
                r
            };
            out.push(r);
        }
        out
    }
    fn step_from(c: &PyinConsts, val: Option<&Vec<f64>>, lp: &[f64]) -> (Vec<f64>, Option<Vec<u16>>) {
        match val { None => (lp.iter().map(|v| v + c.logp_init).collect(), None), Some(v) => { let (a, b) = c.step(v, lp); (a, Some(b)) } }
    }
    pub fn forward_final(&mut self, c: &PyinConsts, g: &dyn Get, upto: usize) {
        if upto <= self.nf { return; }
        for lp in self.lps(c, g, self.nf, upto) { let (v, p) = Self::step_from(c, self.val.as_ref(), &lp); self.val = Some(v); self.ver += 1; self.ptr.push(p); }
        for j in self.nf..upto { self.lpc.remove(&j); }
        self.nf = upto;
        if let Some(lag) = self.lag { if self.nf - self.p0 > 2 * lag { self.do_commit(self.nf - lag); } }
    }
    fn back(&self, val: &[f64], extra: &[Option<Vec<u16>>]) -> Vec<usize> {
        let mut st = argmax(val); let mut out = Vec::new();
        for i in (0..extra.len()).rev() { out.push(st); st = extra[i].as_ref().unwrap()[st] as usize; }
        for i in (1..self.ptr.len()).rev() { out.push(st); st = self.ptr[i].as_ref().unwrap()[st] as usize; }
        out.push(st); out.reverse(); out
    }
    fn do_commit(&mut self, upto: usize) {
        let sts = self.back(self.val.as_ref().unwrap(), &[]);
        for j in self.p0..upto { self.commit.insert(j, sts[j - self.p0]); }
        let k = upto - self.p0;
        self.ptr = if k < self.ptr.len() { let mut v = vec![None]; v.extend(self.ptr.drain(k + 1..)); v } else { vec![None] };
        self.p0 = upto; let lag = self.lag.unwrap();
        self.commit.retain(|&j, _| j + 4 * lag >= upto);
    }
    /// states of frames [j0, j1); frames >= nf forwarded provisionally up to max(j1, prov_upto)
    pub fn states(&mut self, c: &PyinConsts, g: &dyn Get, j0: usize, j1: usize, prov_upto: usize) -> Vec<usize> {
        let jj = j1.max(prov_upto);
        let mut extra: Vec<Option<Vec<u16>>> = Vec::new(); let mut val: Option<Vec<f64>> = self.val.clone(); let mut jstart = self.nf;
        let mut reuse = false;
        if let Some(pv) = &self.pv {
            if pv.nf == self.nf && pv.known == self.known && pv.ver == self.ver {
                reuse = true;
                if jj <= pv.j { let e = jj as isize - self.nf as isize; let n = if e >= 0 { e as usize } else { (pv.extra.len() as isize + e).max(0) as usize }; extra = pv.extra[..n].to_vec();      // Python / JS slice [:J - nf], negative when J < nf (as rt_pyin.py)
 val = if jj > self.nf { Some(pv.vals[jj - self.nf - 1].clone()) } else { self.val.clone() }; jstart = jj; }
                else { extra = pv.extra.clone(); val = pv.vals.last().cloned().or_else(|| self.val.clone()); jstart = pv.j; }
            }
        }
        let fresh = jstart == self.nf;
        if jj > jstart {
            let lps = self.lps(c, g, jstart, jj); let mut fv: Vec<Vec<f64>> = Vec::new(); let mut more: Vec<Vec<f64>> = Vec::new();
            for lp in lps {
                let (v, p) = Self::step_from(c, val.as_ref(), &lp); val = Some(v.clone()); extra.push(p);
                if fresh { fv.push(v); } else if reuse && jj > self.pv.as_ref().unwrap().j { more.push(v); }
            }
            if fresh { self.pv = Some(Pv { nf: self.nf, known: self.known, ver: self.ver, j: jj, extra: extra.clone(), vals: fv }); }
            else if reuse { let pv = self.pv.as_mut().unwrap(); pv.vals.extend(more); pv.extra = extra.clone(); pv.j = jj; }
        }
        let sts: Vec<usize> = if self.val.is_none() && !extra.is_empty() && extra[0].is_none() {
            let mut st = argmax(val.as_ref().unwrap()); let mut s = Vec::new();
            for i in (1..extra.len()).rev() { s.push(st); st = extra[i].as_ref().unwrap()[st] as usize; }
            s.push(st); s.reverse(); s
        } else { self.back(val.as_ref().unwrap(), &extra) };
        (j0..j1).map(|j| if j < self.p0 { self.commit[&j] } else { sts[j - self.p0] }).collect()
    }
    pub fn f0_voiced(c: &PyinConsts, sts: &[usize]) -> (Vec<f64>, Vec<bool>) {
        let nb = c.nb; (sts.iter().map(|&s| if s < nb { c.freqs[s % nb] } else { f64::NAN }).collect(), sts.iter().map(|&s| s < nb).collect())
    }
}
