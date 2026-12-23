//! The real-time engine: a port of ts/src/engine.ts (itself a line-by-line port of scripts/rt_core.py).
//! Random draws: mulberry32 (rng.rs), the same streams as rt_core with RT_RNG=shared. Omni in-process (omni.rs).
//! Numbers: f64 inside; where rt_core rounds to float16 (Omni 80 ms rows, the 558-d input rows, mouth z) we round the same way.
use crate::front::{Front, Get, StreamPyin};
use crate::json::Value;
use crate::nn::{self, Prior};
use crate::omni::Omni;
use crate::rng::{softmax, Mulberry};
use crate::weights::{Tensor, Weights};
use std::collections::{HashMap, HashSet};

pub const SR: i64 = 16000;
pub const FR: f64 = 0.08;
pub const FPS: f64 = 37.5;
const INF: i64 = i64::MAX / 4;

/// float16 round-to-nearest-even of a value (as numpy's astype(float16) of a float32 value)
pub fn f16(x: f64) -> f64 {
    let x = x as f32 as f64;
    if !x.is_finite() || x == 0.0 { return x; }
    let a = x.abs();
    if a >= 65520.0 { return x.signum() * f64::INFINITY; }
    let e = a.log2().floor().max(-14.0);
    let q = 2f64.powi(e as i32 - 10);
    let v = a / q;
    let fl = v.floor();
    let r = if v - fl > 0.5 { fl + 1.0 } else if v - fl < 0.5 { fl } else if fl % 2.0 == 0.0 { fl } else { fl + 1.0 };
    x.signum() * r * q
}
#[inline] fn f32r(x: f64) -> f64 { x as f32 as f64 }
#[inline] fn clip(v: f64, a: f64, b: f64) -> f64 { v.max(a).min(b) }
#[inline] fn fdiv(a: i64, b: i64) -> i64 { a.div_euclid(b) }
fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if x <= xp[0] { return fp[0]; }
    if x >= xp[n - 1] { return fp[n - 1]; }
    let (mut lo, mut hi) = (0, n - 1);
    while hi - lo > 1 { let m = (lo + hi) / 2; if xp[m] <= x { lo = m; } else { hi = m; } }
    fp[lo] + (fp[hi] - fp[lo]) * (x - xp[lo]) / (xp[hi] - xp[lo])
}

// ---------------- constants and models ----------------
pub struct K { v: HashMap<String, f64> }
impl K {
    fn new(j: &Value) -> K {
        K { v: j.obj().iter().map(|(k, x)| (k.clone(), match x {
            Value::Num(n) => *n, Value::Bool(b) => *b as i32 as f64, Value::Null => f64::NAN, Value::Str(s) => s.parse().unwrap_or(f64::NAN), _ => f64::NAN,
        })).collect() }
    }
    pub fn g(&self, k: &str) -> f64 { *self.v.get(k).unwrap_or_else(|| panic!("engine k: missing {k}")) }
}
pub struct Group { pub name: String, pub ch: Vec<usize> }
pub struct Models {
    pub w: Weights, pub j: Value, pub k: K, pub nx: usize, pub chn: i64, pub awin: [i64; 2], pub nl: usize, pub na: usize, pub noprev: bool,
    pub prior: Prior, pub groups: Vec<Group>, pub pose: Vec<usize>,
    pub ems: Vec<String>, pub alias: HashMap<String, String>, pub lib: Vec<Vec<f64>>, pub lq3: Vec<Vec<f64>>, pub t3: Vec<Vec<f64>>,
    pub omask_lead: f64, pub emo_win: i64, pub smile_b: f64, pub eye_icpt: f64, pub eye_res: f64,
    cache: HashMap<String, Vec<f64>>,
}
impl Models {
    pub fn load(dir: &str) -> Models {
        let w = Weights::load(&format!("{dir}/engine.json"), &format!("{dir}/engine.bin"));
        let j = w.meta.clone();
        let std_ = j.at("std");
        for (k, v) in [("OMASK", "1"), ("VOWEL", "2"), ("IDLE_FIX", "1"), ("EMO_GAIN", "1")] { assert_eq!(std_.at(k).s(), v, "engine export does not have the released settings"); }
        let awin = { let a = j.at("AWIN").vf(); [a[0] as i64, a[1] as i64] };
        let nets = j.at("nets");
        let prior = Prior::new("prior", nets.at("prior"), &awin);
        let groups = j.at("groups").arr().iter().map(|g| Group { name: g.at("name").s().to_string(), ch: g.at("ch").vi() }).collect();
        let lt = w.get("eye.Lq3"); let tt = w.get("eye.T3"); let nq = lt.shape[1];
        let lq3 = (0..3).map(|s| lt.d[s * nq..(s + 1) * nq].iter().map(|&v| v as f64).collect()).collect();
        let t3 = (0..3).map(|s| tt.d[s * nq..(s + 1) * nq].iter().map(|&v| v as f64).collect()).collect();
        let mut lib = Vec::new(); let mut o = 0;      // recorded blinks (older exports); empty when the blink-shape generator (blink.*) is in the export
        if !w.has("blink.emb.weight") { let ld = &w.get("eye.lib").d; for len in j.at("eye").at("lib_len").vi() { lib.push(ld[o..o + len].iter().map(|&v| v as f64).collect()); o += len; } }
        let mut cache = HashMap::new();
        let mut names: Vec<String> = ["st.mu46", "st.sd46", "psd", "vsd", "GB", "R_", "EXTRA", "lo", "hi", "smile.mu", "smile.sd", "smile.coef", "eye.ridge_coef", "eye.mu", "eye.sd"].iter().map(|s| s.to_string()).collect();
        for g in j.at("groups").arr() { let nm = g.at("name").s(); for t in ["cen", "sdv", "sdx"] { names.push(format!("tok.{nm}.{t}")); } }
        for nm in names { let v = w.get(&nm).d.iter().map(|&v| v as f64).collect(); cache.insert(nm, v); }
        Models {
            k: K::new(j.at("k")), nx: j.at("NX").i() as usize, chn: j.at("CHN").i(), awin, nl: j.at("NL").i() as usize, na: j.at("NA").i() as usize,
            noprev: matches!(j.at("noprev"), Value::Bool(true)), prior, groups,
            pose: j.at("POSE").vi(), ems: j.at("EMS").arr().iter().map(|v| v.s().to_string()).collect(),
            alias: j.at("ALIAS").obj().iter().map(|(a, b)| (a.clone(), b.s().to_string())).collect(), lib, lq3, t3,
            omask_lead: j.at("omask_lead").f(), emo_win: j.at("emo_WIN").i(), smile_b: j.at("smile_b").f(),
            eye_icpt: j.at("eye").at("ridge_icpt").f(), eye_res: j.at("eye").at("res_std").f(), cache, w, j,
        }
    }
    fn t(&self, k: &str) -> &Tensor { self.w.get(k) }
    pub fn tv(&self, k: &str) -> &[f64] { self.cache.get(k).unwrap_or_else(|| panic!("models: {k} not cached")) }
    /// (x - mean) @ components.T for one 1024 row -> 512
    fn pca_t(&self, x: &[f64]) -> Vec<f64> {
        let _p = crate::prof::Scope::new("pca");
        let (mean, comp) = (self.t("opca.mean"), self.t("opca.components")); let (k_, d) = (comp.shape[0], comp.shape[1]);
        let c: Vec<f32> = (0..d).map(|i| (x[i] - mean.d[i] as f64) as f32).collect();
        (0..k_).map(|k| nn::dot32(&c, &comp.d[k * d..(k + 1) * d]) as f64).collect()
    }
    fn emo_proba(&self, x: &[f64]) -> Vec<f64> {
        let (mu, sd, mean, comp, coef, icpt) = (self.t("emo.mu"), self.t("emo.sd"), self.t("emo.pca.mean"), self.t("emo.pca.components"), self.t("emo.lr.coef"), self.t("emo.lr.intercept"));
        let (k_, d) = (comp.shape[0], comp.shape[1]);
        let c: Vec<f64> = (0..d).map(|i| (x[i] - mu.d[i] as f64) / sd.d[i] as f64 - mean.d[i] as f64).collect();
        let z: Vec<f64> = (0..k_).map(|k| { let mut s = 0.0; for i in 0..d { s += c[i] * comp.d[k * d + i] as f64; } s }).collect();
        let cc = coef.shape[0];
        let lg: Vec<f64> = (0..cc).map(|j| { let mut s = icpt.d[j] as f64; for k in 0..k_ { s += z[k] * coef.d[j * k_ + k] as f64; } s }).collect();
        softmax(&lg, 1.0)
    }
    pub fn prof(&self, name: &str) -> ProfileData {
        let g = |k: &str| self.t(&format!("prof.{name}.{k}")).d.iter().map(|&v| v as f64).collect::<Vec<f64>>();
        let q = self.j.at("prof").at(name);
        let o = |v: &Value| if v.is_null() { None } else { Some(v.f()) };
        ProfileData { mu: g("mu"), sd: g("sd"), zmu: g("zmu"), zsd: g("zsd"), q0: o(q.at("q0")), q1: o(q.at("q1")) }
    }
}

// ---------------- Audio ----------------
pub struct Audio { pub base: i64, buf: Vec<f32>, pub known: i64, pub hard: Vec<(i64, i64)>, live: bool, end: i64 }
impl Audio {
    pub fn new(live: bool) -> Audio { Audio { base: 0, buf: Vec::new(), known: if live { 0 } else { INF }, hard: Vec::new(), live, end: 0 } }
    fn grow(&mut self, end: i64) { let need = (end - self.base) as usize; if need > self.buf.len() { self.buf.resize(need + SR as usize * 10, 0.0); } }
    pub fn write(&mut self, mut a: i64, mut x: &[f32]) {
        if a < self.base { let d = (self.base - a) as usize; x = if d < x.len() { &x[d..] } else { &[] }; a = self.base; }
        if x.is_empty() { return; }
        self.grow(a + x.len() as i64); let o = (a - self.base) as usize; self.buf[o..o + x.len()].copy_from_slice(x); self.end = self.end.max(a + x.len() as i64);
        if self.live { self.known = self.known.max(a + x.len() as i64); } else { self.hard.push((a, a + x.len() as i64)); }
    }
    pub fn cut(&mut self, a: i64) {
        let a = a.max(self.base); let o = (a - self.base) as usize;
        if o < self.buf.len() { for v in &mut self.buf[o..] { *v = 0.0; } }
        self.hard.push((a, 1_000_000_000_000_000));
    }
    pub fn get(&self, a: i64, b: i64) -> Vec<f32> {
        let mut out = vec![0.0f32; (b - a).max(0) as usize];
        let lo = a.max(self.base); let hi = b.min(self.base + self.buf.len() as i64).min(if self.live { self.known } else { b });
        if hi > lo { out[(lo - a) as usize..(hi - a) as usize].copy_from_slice(&self.buf[(lo - self.base) as usize..(hi - self.base) as usize]); }
        out
    }
    fn trim(&mut self, keep: i64) {
        if keep > self.base + SR * 20 { let d = ((keep - self.base) as usize).min(self.buf.len()); self.buf.drain(..d); self.base += d as i64; }
    }
}
impl Get for Audio { fn get(&self, a: i64, b: i64) -> Vec<f32> { Audio::get(self, a, b) } fn known(&self) -> i64 { self.known } }

// ---------------- features of one voice ----------------
struct Block { t: Vec<f64>, y: Vec<Vec<f32>>, kk: Vec<i64>, ia: i64, ib: i64, kn: i64 }
pub struct LiveFeat {
    pub au: Audio, blocks: HashMap<i64, Block>, melc: HashMap<i64, [f32; 43]>, mzc: HashMap<i64, Vec<f64>>, hc: HashMap<i64, Vec<f64>>,
    pc_o80: HashMap<i64, Vec<f64>>, pc_mz: HashMap<i64, Vec<f64>>, pc_h: HashMap<i64, Vec<f64>>,
    pub settled: i64, ep_at: i64, pub changed: bool, py: StreamPyin,
    pend: HashMap<i64, (u64, usize, i64)>, pf: i64,      // Omni computed ahead: block -> (job, window in it, audio known then); next block to look at
    jobs: HashMap<u64, (Vec<f32>, usize)>,              // results of those jobs, until every window of them is used or dropped
    pub prov_once: bool,                                // --prov once: a provisional block is computed once and kept until its window is final (not again every REF)
    pub prov_skip: bool,                                // --prov skip (check only): a provisional block is not computed at all (zeros)
}
const REF: i64 = 6400;
impl LiveFeat {
    pub fn new(au: Audio) -> LiveFeat {
        LiveFeat { au, blocks: HashMap::new(), melc: HashMap::new(), mzc: HashMap::new(), hc: HashMap::new(), pc_o80: HashMap::new(), pc_mz: HashMap::new(),
                   pc_h: HashMap::new(), settled: 0, ep_at: -1, changed: false, py: StreamPyin::new(Some(500)), pend: HashMap::new(), pf: 0, jobs: HashMap::new(), prov_once: false, prov_skip: false }
    }
    fn set_now(&mut self, m: &Models, now_smp: i64, om: &mut Omni) {
        self.settled = self.au.known.min(now_smp);
        self.changed = !self.au.hard.is_empty() || self.settled - self.ep_at >= (0.2 * SR as f64) as i64;
        if self.changed { self.pc_o80.clear(); self.pc_mz.clear(); self.pc_h.clear(); self.ep_at = self.settled; }
        self.py.known = Some(self.ep_at);
        let hard = std::mem::take(&mut self.au.hard);
        for (a, b) in hard {
            self.blocks.retain(|_, v| !(v.ia < b && v.ib > a));
            let gone: Vec<i64> = self.pend.keys().cloned().filter(|&q| { let (_, ia, ib) = Self::win(m, q); ia < b && ib > a }).collect();
            for q in gone { self.drop_pend(q, om); }
            self.pf = self.pf.min((fdiv(a, (m.k.g("BLK") * SR as f64) as i64) - 2 - ((m.k.g("RC") / m.k.g("BLK")).ceil() as i64)).max(0));
            self.melc.retain(|&k, _| !(1280 * k - 200 < b && 1280 * k + 1280 + 200 > a));
            self.hc.retain(|&k, _| !(1280 * k - 10000 < b && 1280 * k + 10000 > a));
            self.mzc.retain(|&j, _| !(320 * j - 72000 < b && 320 * j + SR > a));
            self.py.lpc.retain(|&j, _| { let j = j as i64; !(320 * j - 512 < b && 320 * j + 512 > a) });
        }
        // a window computed ahead while its audio was not all there yet is what need_blocks would compute only while the audio known is the same
        let known = self.au.known;
        let stale: Vec<i64> = self.pend.iter().filter(|(&q, &(_, _, kn))| Self::win(m, q).2 > kn && kn != known).map(|(&q, _)| q).collect();
        for q in stale { self.drop_pend(q, om); }
    }
    fn drop_pend(&mut self, b: i64, om: &mut Omni) {
        let Some((id, _, _)) = self.pend.remove(&b) else { return };
        if self.pend.values().any(|p| p.0 == id) { return; }
        if self.jobs.remove(&id).is_none() { om.forget(id); }
    }
    fn valid(&self, v: &Block) -> bool { v.ib <= v.kn || (self.au.known < v.ib && (self.prov_once || self.au.known - v.kn < REF)) }
    fn win(m: &Models, b: i64) -> (f64, i64, i64) {
        let (blk, lc, rc) = (m.k.g("BLK"), m.k.g("LC"), m.k.g("RC"));
        let b0 = b as f64 * blk; let s0 = (b0 - lc).max(0.0); let e0 = b0 + blk + rc;
        (b0, (s0 * SR as f64) as i64, (e0 * SR as f64) as i64)
    }
    fn make_block(&mut self, m: &Models, b: i64, feats: &[f32], i: usize, f: usize, kn: i64) {
        let v = Self::block_of(m, b, feats, i, f, kn);
        for k in 5 * b..5 * b + 5 { self.pc_o80.remove(&k); }
        self.blocks.insert(b, v);
    }
    fn block_of(m: &Models, b: i64, feats: &[f32], i: usize, f: usize, kn: i64) -> Block {
        let (b0, ia, ib) = Self::win(m, b); let blk = m.k.g("BLK");
        let (mut t, mut y, mut kk) = (Vec::new(), Vec::new(), Vec::new());
        let base = (ia as f64 / SR as f64 / 0.02).round() as i64;
        for fi in 0..f {
            let tf = ia as f64 / SR as f64 + 0.02 * (fi as f64 + 0.5);
            if tf >= b0 && tf < b0 + blk { t.push(tf); y.push(feats[(i * f + fi) * 1024..(i * f + fi + 1) * 1024].to_vec()); kk.push(base + fi as i64); }
        }
        Block { t, y, kk, ia, ib, kn }
    }
    fn interp80(v: &Block, k: i64) -> Vec<f64> {
        let (t, y) = (&v.t, &v.y); let tk = FR * k as f64 + FR / 2.0;
        let mut j: isize = -1;
        for q in 0..t.len() { if t[q] <= tk { j = q as isize; } }
        if j < 0 { y[0].iter().map(|&a| f16(a as f64)).collect() }
        else if j as usize >= t.len() - 1 { y[y.len() - 1].iter().map(|&a| f16(a as f64)).collect() }
        else {
            let j = j as usize; let (y0, y1) = (&y[j], &y[j + 1]); let dt = t[j + 1] - t[j];
            (0..1024).map(|d| f16((y1[d] as f64 - y0[d] as f64) / dt * (tk - t[j]) + y0[d] as f64)).collect()
        }
    }
    fn need_blocks(&mut self, m: &Models, om: &mut Omni, bs: &[i64]) {
        let todo: Vec<i64> = bs.iter().cloned().filter(|b| self.blocks.get(b).map_or(true, |v| !self.valid(v))).collect();
        if todo.is_empty() { return; }
        let mut groups: Vec<(i64, Vec<i64>)> = Vec::new();
        for b in todo {
            if let Some(&(id, i, kn)) = self.pend.get(&b) {      // computed ahead from the same audio: the same values
                if !self.jobs.contains_key(&id) { let r = om.wait(id); self.jobs.insert(id, r); }
                let (feats, f) = self.jobs.remove(&id).unwrap(); self.make_block(m, b, &feats, i, f, kn); self.jobs.insert(id, (feats, f));
                om.ahead_used += 1; self.drop_pend(b, om); continue;
            }
            let (_, ia, ib) = Self::win(m, b); let l = ib - ia;
            if self.prov_skip && ib > self.au.known { let f = (l / 320) as usize; let z = vec![0.0f32; f * 1024]; let kn = self.au.known; self.make_block(m, b, &z, 0, f, kn); continue; }
            match groups.iter_mut().find(|g| g.0 == l) { Some(g) => g.1.push(b), None => groups.push((l, vec![b])) }
        }
        for (l, items) in groups {
            let l = l as usize; let mut x = vec![0.0f32; items.len() * l];
            for (i, &b) in items.iter().enumerate() { let (_, ia, ib) = Self::win(m, b); x[i * l..(i + 1) * l].copy_from_slice(&self.au.get(ia, ib)); }
            let (feats, f) = om.encode(&x, items.len(), l); let kn = self.au.known;
            for (i, &b) in items.iter().enumerate() { self.make_block(m, b, &feats, i, f, kn); }
        }
    }
    /// queue (low priority) the blocks whose whole window is final audio now and that are not computed yet;
    /// the other voice: up to the audio known; her own voice (clips, known everywhere): up to the end written
    fn prefetch(&mut self, m: &Models, om: &mut Omni) {
        // only her own voice: the other voice's blocks are read while provisional and almost never again once final (4 of 44 blocks in one test talk)
        if self.au.live { return; }
        let lim = self.au.end;
        loop {
            let b = self.pf; let (_, ia, ib) = Self::win(m, b);
            if ib > lim { break; }
            let fin = self.blocks.get(&b).map_or(false, |v| v.ib <= v.kn);
            if !fin && !self.pend.contains_key(&b) { let x = self.au.get(ia, ib); let id = om.submit(x, 1, (ib - ia) as usize, false); self.pend.insert(b, (id, 0, self.au.known)); }
            self.pf += 1;
        }
    }
    /// at the start of advance: queue now, in one job per window length, the blocks in [b0, b1] that need_blocks would compute
    /// from the audio as it is now (missing, or no longer valid), so Omni runs while the CPU works on the rest
    fn early(&mut self, m: &Models, om: &mut Omni, bs: &[i64]) {
        let mut groups: Vec<(i64, Vec<i64>)> = Vec::new();
        for &b in bs {
            if self.pend.contains_key(&b) || self.blocks.get(&b).map_or(false, |v| self.valid(v)) { continue; }
            let (_, ia, ib) = Self::win(m, b); let l = ib - ia;
            if self.prov_skip && ib > self.au.known { continue; }
            match groups.iter_mut().find(|g| g.0 == l) { Some(g) => g.1.push(b), None => groups.push((l, vec![b])) }
        }
        for (l, items) in groups {
            let l = l as usize; let mut x = vec![0.0f32; items.len() * l];
            for (i, &b) in items.iter().enumerate() { let (_, ia, ib) = Self::win(m, b); x[i * l..(i + 1) * l].copy_from_slice(&self.au.get(ia, ib)); }
            let id = om.submit(x, items.len(), l, true);
            for (i, &b) in items.iter().enumerate() { self.pend.insert(b, (id, i, self.au.known)); }
        }
    }
    fn sorted_unique(v: impl Iterator<Item = i64>) -> Vec<i64> { let mut a: Vec<i64> = v.collect(); a.sort(); a.dedup(); a }
    /// the 80 ms grid of Omni (interp at frame centres), float16 values
    fn omni80(&mut self, m: &Models, om: &mut Omni, ks: &[i64]) -> Vec<Vec<f64>> {
        let bs = Self::sorted_unique(ks.iter().map(|&k| fdiv(k, 5))); self.need_blocks(m, om, &bs);
        ks.iter().map(|&k| {
            if let Some(c) = self.pc_o80.get(&k) { return c.clone(); }
            let o = Self::interp80(&self.blocks[&fdiv(k, 5)], k);
            self.pc_o80.insert(k, o.clone()); o
        }).collect()
    }
    fn omni20(&mut self, m: &Models, om: &mut Omni, js: &[i64]) -> Vec<Vec<f32>> {
        let bs = Self::sorted_unique(js.iter().map(|&j| fdiv(j, 20))); self.need_blocks(m, om, &bs);
        let mut out = Vec::with_capacity(js.len());
        for &j in js {
            let mut row = vec![0.0f32; 1024];
            for b in [fdiv(j, 20), fdiv(j, 20) - 1, fdiv(j, 20) + 1] {
                if b < 0 { continue; }
                if !self.blocks.contains_key(&b) { self.need_blocks(m, om, &[b]); }
                let v = &self.blocks[&b];
                if let Some(w) = v.kk.iter().position(|&q| q == j) { row = v.y[w].clone(); break; }
            }
            out.push(row);
        }
        out
    }
    /// mouth head z [8] per 20 ms frame j (float16 values)
    fn mouthz(&mut self, m: &Models, om: &mut Omni, js: &[i64]) -> Vec<Vec<f64>> {
        let (blk, rc) = (m.k.g("BLK"), m.k.g("RC")); let settled = self.settled;
        let finz = |j: i64| ((fdiv(j + 2, 20) + 1) as f64 * blk * SR as f64 + rc * SR as f64) <= settled as f64;
        let miss: Vec<i64> = js.iter().cloned().filter(|j| !self.mzc.contains_key(j) && (!self.pc_mz.contains_key(j) || finz(*j))).collect();
        let mut tmp: HashMap<i64, Vec<f64>> = HashMap::new();
        for &j in js { if let Some(v) = self.pc_mz.get(&j) { if !miss.contains(&j) { tmp.insert(j, v.clone()); } } }
        if !miss.is_empty() {
            let a = (miss.iter().min().unwrap() - 2).max(0); let b = miss.iter().max().unwrap() + 3;
            let x = self.omni20(m, om, &(a..b).collect::<Vec<_>>()); let n = x.len();
            let flat: Vec<f64> = x.iter().flat_map(|r| r.iter().map(|&v| v as f64)).collect();
            let z = { let _p = crate::prof::Scope::new("mouth_head"); nn::mouth_head(&m.w, &flat, n) }; let nc = z.len() / n;
            for &j in &miss {
                let mut zz = vec![0.0; nc];
                if j - a >= 0 && ((j - a) as usize) < n { for c in 0..nc { zz[c] = f16(z[(j - a) as usize * nc + c]); } }
                if finz(j) { self.mzc.insert(j, zz); } else { tmp.insert(j, zz.clone()); self.pc_mz.insert(j, zz); }
            }
        }
        js.iter().map(|j| self.mzc.get(j).or_else(|| tmp.get(j)).unwrap().clone()).collect()
    }
    /// the 46 hand-crafted features per 80 ms row k
    fn hand(&mut self, fr: &Front, ks: &[i64]) -> Vec<Vec<f64>> {
        let _p = crate::prof::Scope::new("hand(all)");
        let settled = self.settled; let fin_ = |k: i64| 1280 * k + 1280 + 9472 <= settled;
        let mut got: HashMap<i64, Vec<f64>> = HashMap::new();
        for &k in ks {
            if let Some(v) = self.hc.get(&k) { got.insert(k, v.clone()); }
            else if let Some(v) = self.pc_h.get(&k) { if !fin_(k) { got.insert(k, v.clone()); } }
        }
        let uniq: HashSet<i64> = ks.iter().cloned().collect();
        if got.len() == uniq.len() { return ks.iter().map(|k| got[k].clone()).collect(); }
        let rest: Vec<i64> = ks.iter().cloned().filter(|k| !got.contains_key(k)).collect();
        let k0 = *rest.iter().min().unwrap(); let k1 = rest.iter().max().unwrap() + 1;
        let need: Vec<i64> = (k0..k1).filter(|k| !self.melc.contains_key(k)).collect();
        let mut tmp: HashMap<i64, [f32; 43]> = HashMap::new();
        if !need.is_empty() {
            let (a, b) = (need[0], need[need.len() - 1] + 1);
            let seg = self.au.get(1280 * a - 200, 160 * (8 * b - 1) + 200); let rows = fr.mel_rows(&seg, (b - a) as usize);
            for k in a..b { let v = rows[(k - a) as usize]; if 1280 * k + 1280 + 200 <= settled { self.melc.insert(k, v); } else { tmp.insert(k, v); } }
        }
        let mut jf = (fdiv(self.ep_at - 512, 320) + 1).max(0);
        for &k in &rest { if fin_(k) { jf = jf.max(4 * k + 29); } }
        jf = jf.min((fdiv(self.settled - 512, 320) + 1).max(0));
        self.py.forward_final(&fr.py, &self.au, jf.min(4 * k1 + 100) as usize);
        let sts = self.py.states(&fr.py, &self.au, (4 * k0) as usize, (4 * k1) as usize, (4 * k1) as usize);
        let (f0, voiced) = StreamPyin::f0_voiced(&fr.py, &sts);
        for i in 0..(k1 - k0) as usize {
            let k = k0 + i as i64; let v = self.melc.get(&k).or_else(|| tmp.get(&k)).unwrap(); let mut st = Vec::new(); let mut vs = 0;
            for q in 0..4 {
                let f = if f0[4 * i + q].is_nan() { 0.0 } else { f0[4 * i + q] }; let vf = voiced[4 * i + q];
                if vf { vs += 1; }
                if f > 0.0 && vf { st.push(12.0 * (f.max(1.0) / 100.0).log2()); }
            }
            let f0m = if st.is_empty() { 0.0 } else { st.iter().sum::<f64>() / st.len() as f64 };
            let sl = if st.len() >= 2 { st[st.len() - 1] - st[0] } else { 0.0 };
            let mut row: Vec<f64> = v.iter().map(|&x| x as f64).collect(); row.push(f32r(vs as f64 / 4.0)); row.push(f32r(f0m)); row.push(f32r(sl));
            if 4 * k + 3 < self.py.nf as i64 - 25 && self.melc.contains_key(&k) { self.hc.insert(k, row.clone()); } else { self.pc_h.insert(k, row.clone()); }
            got.insert(k, row);
        }
        ks.iter().map(|k| got[k].clone()).collect()
    }
    fn prune(&mut self, keep: i64, om: &mut Omni) {
        let old: Vec<i64> = self.pend.keys().cloned().filter(|&b| b < fdiv(keep, 5) - 12).collect();
        for b in old { self.drop_pend(b, om); }
        self.blocks.retain(|&b, _| b >= fdiv(keep, 5) - 12); self.melc.retain(|&k, _| k >= keep - 200); self.hc.retain(|&k, _| k >= keep - 200);
        self.mzc.retain(|&j, _| j >= 4 * keep - 200); self.au.trim(1280 * (keep - 160));
    }
}

// ---------------- Profile / Vad / Tags ----------------
#[derive(Clone)]
pub struct ProfileData { pub mu: Vec<f64>, pub sd: Vec<f64>, pub zmu: Vec<f64>, pub zsd: Vec<f64>, pub q0: Option<f64>, pub q1: Option<f64> }
pub struct Profile {
    mu: Vec<f64>, sd: Vec<f64>, zmu: Vec<f64>, zsd: Vec<f64>, pub q0: Option<f64>, pub q1: Option<f64>, running: bool, w0: f64, n: f64,
    s: Vec<f64>, ss: Vec<f64>, z: Vec<f64>, zz: Vec<f64>, seen: HashSet<i64>, b: ProfileData,
}
impl Profile {
    pub fn new(d: ProfileData, running: bool, w0: f64) -> Profile {
        let r = |v: &Vec<f64>| v.iter().map(|&x| f32r(x)).collect::<Vec<f64>>();
        Profile { mu: r(&d.mu), sd: r(&d.sd), zmu: r(&d.zmu), zsd: r(&d.zsd), q0: d.q0, q1: d.q1, running, w0, n: 0.0,
                  s: vec![0.0; 1024], ss: vec![0.0; 1024], z: vec![0.0; 512], zz: vec![0.0; 512], seen: HashSet::new(), b: d }
    }
    fn add(&mut self, k: i64, om: &[f64], z: &[f64]) {
        if !self.running || self.seen.contains(&k) { return; }
        self.seen.insert(k); self.n += 1.0; let w = self.w0 + self.n; let b = &self.b;
        for i in 0..1024 {
            self.s[i] += om[i]; self.ss[i] += om[i] * om[i];
            let m = (self.w0 * b.mu[i] + self.s[i]) / w; let v = (self.w0 * (b.sd[i] * b.sd[i] + b.mu[i] * b.mu[i]) + self.ss[i]) / w - m * m;
            self.mu[i] = f32r(m); self.sd[i] = f32r(v.max(1e-8).sqrt());
        }
        for i in 0..512 {
            self.z[i] += z[i]; self.zz[i] += z[i] * z[i];
            let m = (self.w0 * b.zmu[i] + self.z[i]) / w; let v = (self.w0 * (b.zsd[i] * b.zsd[i] + b.zmu[i] * b.zmu[i]) + self.zz[i]) / w - m * m;
            self.zmu[i] = f32r(m); self.zsd[i] = f32r(v.max(1e-8).sqrt());
        }
        if self.seen.len() > 5000 { self.seen.retain(|&x| x > k - 1000); }
    }
}
#[derive(Default)]
pub struct Vad { pub iv: Vec<(f64, f64)> }
impl Vad {
    pub fn on(&mut self, t: f64) { if self.iv.last().map_or(true, |l| l.1 != f64::INFINITY) { self.iv.push((t, f64::INFINITY)); } }
    pub fn off(&mut self, t: f64) { if let Some(l) = self.iv.last_mut() { if l.1 == f64::INFINITY { l.1 = t; } } }
    fn frame(&self, k: i64) -> bool { let t0 = k as f64 * 0.08; self.iv.iter().any(|&(a, b)| ((t0 + 0.08).min(b) - t0.max(a)).max(0.0) >= 0.04) }
}
pub struct Tags { ev: Vec<(f64, f64, String, f64, f64)>, rng: Mulberry, kc: i64, v: [f64; 9], cache: HashMap<i64, ([f64; 9], f64)> }
pub struct TagRows { em: Vec<[f64; 7]>, we: Vec<f64>, wt: Vec<f64>, side: Vec<f64>, ws: Vec<f64> }
impl Tags {
    pub fn new(seed: i64) -> Tags { Tags { ev: Vec::new(), rng: Mulberry::new(seed + 999), kc: 0, v: [0.0; 9], cache: HashMap::new() } }
    fn add(&mut self, m: &Models, a: f64, b: Option<f64>, tag: &str, w: f64) {
        let Some(t) = m.alias.get(&tag.to_lowercase()).cloned() else { return };
        let side = if t == "thinking" || t == "sulk" { if self.rng.integers(2) == 0 { -1.0 } else { 1.0 } } else { 1.0 };
        self.ev.push((a, b.unwrap_or(1e9), t, w, side));
        self.ev.sort_by(|p, q| p.0.partial_cmp(&q.0).unwrap().then(p.1.partial_cmp(&q.1).unwrap()));
        self.cache.clear();
    }
    fn tgt(&self, m: &Models, k0: i64, k1: i64) -> (Vec<[f64; 9]>, Vec<f64>) {
        let n = (k1 - k0).max(0) as usize; let mut tgt = vec![[0.0; 9]; n]; let mut side = vec![1.0; n]; let hold = m.k.g("TAG_HOLD");
        for (i, (a, b, tag, s_, sd)) in self.ev.iter().enumerate() {
            let nxt = self.ev[i + 1..].iter().map(|e| e.0).filter(|&c| c > *a).fold(1e9, f64::min);
            for q in 0..n {
                let t = (k0 + q as i64) as f64 * 0.08; let mm = t >= *a && t < (b + hold).min(nxt); let ms = t >= *a && t < nxt; let g = &mut tgt[q];
                if tag == "thinking" { if mm { *g = [0.0; 9]; g[7] = s_.min(1.0); } if ms { side[q] = *sd; } }
                else if tag == "sulk" { if mm { *g = [0.0; 9]; g[8] = s_.min(1.0); g[5] = s_.min(1.0); g[0] = 1.0 - s_.min(1.0); } if ms { side[q] = *sd; } }
                else if mm { *g = [0.0; 9]; g[m.ems.iter().position(|e| e == tag).unwrap()] += s_; g[0] += 1.0 - s_; }
            }
        }
        (tgt, side)
    }
    fn get(&mut self, m: &Models, k0: i64, k1: i64, commit_before: i64) -> TagRows {
        let up = 0.08 / m.k.g("TAG_ON"); let dn = 0.08 / m.k.g("TAG_OFF"); let kend = k1.max(self.kc); let (tgt, side) = self.tgt(m, self.kc, kend);
        let mut v = self.v; let mut vv = Vec::with_capacity(tgt.len());
        for row in &tgt { let mut nv = [0.0; 9]; for j in 0..9 { nv[j] = v[j] + clip(row[j] - v[j], -dn, up); } v = nv; vv.push(nv); }
        for i in 0..vv.len() { self.cache.insert(self.kc + i as i64, (vv[i], side[i])); }
        let kc_new = self.kc.max(commit_before).min(kend);
        if kc_new > self.kc { self.v = vv[(kc_new - self.kc - 1) as usize]; self.kc = kc_new; }
        let mut r = TagRows { em: vec![], we: vec![], wt: vec![], side: vec![], ws: vec![] };
        for k in k0..k1 {
            let (row, s) = self.cache[&k]; let w: f64 = row[..7].iter().sum(); let mut e = [0.0; 7];
            if w > 1e-6 { for j in 0..7 { e[j] = row[j] / w.max(1e-6); } } else { e[0] = 1.0; }
            r.em.push(e); r.we.push(clip(w, 0.0, 1.0)); r.wt.push(row[7]); r.side.push(s); r.ws.push(row[8]);
        }
        let kc = self.kc; self.cache.retain(|&k, _| k >= kc - 200);
        r
    }
}
fn face_shift(m: &Models, r: &TagRows) -> Vec<Vec<f64>> {
    let (f, t) = (m.j.at("face_eff"), m.j.at("tag_lv")); let kf = m.k.g("TAG_FACE_K"); let kb = m.k.g("TAG_BROW_K"); let nx = m.nx;
    let cc: [(&str, usize); 4] = [("smile", 10), ("brow_inner_up", 11), ("brow_outer_up", 12), ("brow_down", 13)];
    let kc = |c: usize| if (11..=13).contains(&c) { kb } else { kf };
    (0..r.we.len()).map(|q| {
        let mut s = vec![0.0; nx];
        for j in 1..m.ems.len() { for &(k, c) in &cc { if c < nx { s[c] += kc(c) * r.we[q] * r.em[q][j] * f.at(&m.ems[j]).at(k).f(); } } }
        for &(k, c) in &cc { if c < nx { s[c] += kc(c) * r.ws[q] * f.at("contempt").at(k).f(); } }
        s[3] += kf * r.ws[q] * r.side[q] * t.at("abs_gazeX").f();
        for &(k, c) in [("pitch", 1usize), ("gazeY", 4)].iter().chain(cc.iter()) { if c < nx { s[c] += kf * r.wt[q] * t.at(k).f(); } }
        s[3] += kf * r.wt[q] * r.side[q] * t.at("abs_gazeX").f();
        s
    }).collect()
}
fn frown(m: &Models, r: &TagRows) -> Vec<f64> {
    let f = m.j.at("mouth_eff"); let k = m.k.g("TAG_MOUTH_K");
    (0..r.we.len()).map(|q| {
        let mut x = 0.0;
        for j in 1..m.ems.len() { x += r.we[q] * r.em[q][j] * f.at(&m.ems[j]).at("frown").f(); }
        x += r.ws[q] * f.at("contempt").at("frown").f(); clip(k * x, 0.0, 1.0)
    }).collect()
}

// ---------------- the engine ----------------
pub struct Row { pub i: i64, pub x: Vec<f64>, pub mo: f64, pub fr: f64, pub vw: f64, pub vf: f64 }
struct Gz { y: f64, h: f64, sy: f64, gy: f64 }
pub struct Engine {
    pub m: Models, pub front: Front, pub omni: Omni, pub f: [LiveFeat; 2], p: [Profile; 2], pub v: [Vad; 2], tags: Tags,
    temp: f64, ahead: i64, lead: f64, n: i64,
    g: Mulberry, geye: Mulberry, r: Mulberry, noise_r: Mulberry,
    h: Vec<Vec<f64>>, t1: Vec<usize>, t2: Vec<usize>, a1: usize, a2: usize,
    cur: Vec<f64>, prevv: Vec<f64>, next_f0: i64, x: HashMap<i64, Vec<f64>>,
    i_l: Option<f64>, i_s: Option<f64>, ig: f64, isil: f64, emo_p: Vec<f64>,
    acache: HashMap<(usize, i64), Vec<f64>>, pc_a: HashMap<(usize, i64), Vec<f64>>, pcache: HashMap<i64, Vec<f64>>, pc_p: HashMap<i64, Vec<f64>>,
    x1: HashMap<i64, Vec<f64>>, i1: i64, gz: HashMap<usize, Gz>, ar: f64, b2: Option<f64>, sl: Option<f64>, pk: HashMap<i64, (f64, usize)>, mult: HashMap<i64, Vec<f64>>,
    kh: i64, last: i64, hh: Vec<Vec<f64>>, a_: f64, a2e: f64, a3e: f64, kout: i64, frown_m: HashMap<i64, f64>,
    m80: HashMap<i64, f64>, pc_m80: HashMap<i64, f64>, mouth2: HashMap<i64, f64>, now: f64, pub chunks: usize,
    /// --blink-rate: multiplies the blink probability per 80 ms step (BSC · sigmoid(hazard), capped at 1). 1 = as trained; main.rs sets 0.35 by default
    pub blink_k: f64,
}
impl Engine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(m: Models, front: Front, omni: Omni, ps: Profile, po: Profile, seed: i64, temp: f64, emo_ahead: i64, lead: f64) -> Engine {
        assert!((m.omask_lead - lead).abs() < 1e-6, "OMASK prior trained for lead {} s, engine lead_out {lead} s", m.omask_lead);
        let h = m.prior.init_h();
        let hh_n = m.w.get("hazard.gru.weight_hh_l0").shape[1]; let nx = m.nx;
        let a_ = (-1.0 / (m.k.g("EYE_TAU") * FPS)).exp(); let a2e = 1.0 - (-1.0 / (0.4 * FPS)).exp(); let a3e = 1.0 - (-1.0 / (m.k.g("EYE_HPTAU") * FPS)).exp();
        let (nl, na, k1, k2, chn) = (m.nl, m.na, m.prior.k1, m.prior.k2, m.chn);
        Engine {
            front, omni, f: [LiveFeat::new(Audio::new(false)), LiveFeat::new(Audio::new(true))], p: [ps, po], v: [Vad::default(), Vad::default()], tags: Tags::new(seed),
            temp, ahead: emo_ahead, lead, n: 1_000_000_000,
            g: Mulberry::new(seed), geye: Mulberry::new(seed + 7), r: Mulberry::new(seed + 125), noise_r: Mulberry::new(seed + 124),
            h, t1: vec![k1; nl], t2: vec![k2; nl], a1: na, a2: na,
            cur: vec![0.0; nx], prevv: vec![0.0; nx], next_f0: chn, x: HashMap::new(), i_l: None, i_s: None, ig: 0.0, isil: 0.0, emo_p: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            acache: HashMap::new(), pc_a: HashMap::new(), pcache: HashMap::new(), pc_p: HashMap::new(), x1: HashMap::new(), i1: 0, gz: HashMap::new(),
            ar: 0.0, b2: None, sl: None, pk: HashMap::new(), mult: HashMap::new(), kh: 0, last: -50, hh: vec![vec![0.0; hh_n]], a_, a2e, a3e, kout: 0,
            frown_m: HashMap::new(), m80: HashMap::new(), pc_m80: HashMap::new(), mouth2: HashMap::new(), now: 0.0, chunks: 0, blink_k: 1.0, m,
        }
    }
    /// the input rows this advance (frames kout..lim) will make a() compute (the hazard reads kh..kh+3, the chunks
    /// AWIN around f0 and, for her voice, the smile windows) -> their blocks, queued at once (LiveFeat::early)
    fn early(&mut self, lim: i64) {
        let n = self.n; let mut rows: [Vec<i64>; 2] = [Vec::new(), Vec::new()];
        for kh in self.kh..=lim.min(n - 1) { for w in 0..2 { rows[w].push(kh); rows[w].push((kh + 3).min(n - 1)); } }
        let (chn, w0, w1) = (self.m.chn, self.m.awin[0], self.m.awin[1]); let mut f0 = self.next_f0;
        while f0 <= lim && f0 <= n - chn {
            for w in 0..2 { for i in f0 + w0..f0 + w1 { rows[w].push(i.clamp(0, n - 1)); } }
            for i in (f0 - 125).max(0)..(f0 + 6).min(n) { rows[0].push(i); }
            f0 += chn;
        }
        for w in 0..2 {
            let mut bs: Vec<i64> = rows[w].iter().cloned().filter(|&k| !self.acache.contains_key(&(w, k)) && (!self.pc_a.contains_key(&(w, k)) || self.final_(w, k))).map(|k| fdiv(k, 5)).collect();
            bs.sort(); bs.dedup(); self.f[w].early(&self.m, &mut self.omni, &bs);
        }
    }
    pub fn tag(&mut self, a: f64, b: Option<f64>, tag: &str, w: f64) { self.tags.add(&self.m, a, b, tag, w); }
    fn set_now(&mut self, now: f64) {
        self.now = now; let ns = (now * SR as f64) as i64;
        self.f[0].set_now(&self.m, ns, &mut self.omni); self.f[1].set_now(&self.m, ns, &mut self.omni);
        if self.f[0].changed || self.f[1].changed { self.pc_a.clear(); self.pc_p.clear(); self.pc_m80.clear(); }
    }
    fn final_(&self, w: usize, k: i64) -> bool {
        let s = self.f[w].settled as f64; let (blk, rc) = (self.m.k.g("BLK"), self.m.k.g("RC"));
        (fdiv(k, 5) + 1) as f64 * blk * SR as f64 + rc * SR as f64 + 16.0 <= s && (1280 * k + 1280 + 9472) as f64 <= s
    }
    /// normalised input rows (558, float16 values): hand 46 + PCA-512 of the profile-normalised Omni
    fn a(&mut self, w: usize, ks: &[i64]) -> Vec<Vec<f64>> {
        let mut uniq: Vec<i64> = Vec::new();
        for &k in ks {
            if !self.acache.contains_key(&(w, k)) && (!self.pc_a.contains_key(&(w, k)) || self.final_(w, k)) && !uniq.contains(&k) { uniq.push(k); }
        }
        if !uniq.is_empty() {
            let om = self.f[w].omni80(&self.m, &mut self.omni, &uniq); let hd = self.f[w].hand(&self.front, &uniq);
            let (mu, sd, zmu, zsd) = { let p = &self.p[w]; (p.mu.clone(), p.sd.clone(), p.zmu.clone(), p.zsd.clone()) };
            for (i, &k) in uniq.iter().enumerate() {
                let omz: Vec<f64> = (0..1024).map(|d| f32r((om[i][d] - mu[d]) / (sd[d] + 1e-6))).collect();
                let z = self.m.pca_t(&omz); let mut a = vec![0.0; 558];
                { let (smu, ssd) = (self.m.tv("st.mu46"), self.m.tv("st.sd46")); for d in 0..46 { a[d] = f16((hd[i][d] - smu[d]) / ssd[d]); } }
                for d in 0..512 { a[46 + d] = f16((f32r(z[d]) - zmu[d]) / (zsd[d] + 1e-6)); }
                if self.final_(w, k) {
                    let zf: Vec<f64> = z.iter().map(|&v| f32r(v)).collect(); self.p[w].add(k, &om[i], &zf); self.acache.insert((w, k), a);
                } else { self.pc_a.insert((w, k), a); }
            }
        }
        ks.iter().map(|k| self.acache.get(&(w, *k)).or_else(|| self.pc_a.get(&(w, *k))).unwrap().clone()).collect()
    }
    fn aeye(&mut self, w: usize, ks: &[i64]) -> Vec<Vec<f64>> {
        let npc = self.m.k.g("EYE_NPC") as usize;
        self.a(w, ks).into_iter().map(|r| { let mut o = r[..110].to_vec(); for v in &mut o[46 + npc..] { *v = 0.0; } o }).collect()
    }
    fn emo_at(&mut self, kk: i64) -> Vec<f64> {
        let _p = crate::prof::Scope::new("emo(all)");
        if let Some(c) = self.pcache.get(&kk).or_else(|| self.pc_p.get(&kk)) { return c.clone(); }
        let wn = self.m.emo_win; let st = (kk + 1 - wn).max(0);
        let ks: Vec<i64> = if kk + 1 - st >= 5 { (st..kk + 1).collect() } else { (0..(kk + 1).max(5)).collect() };
        let fw = self.f[0].omni80(&self.m, &mut self.omni, &ks); let mut x = vec![0.0; 2048]; let nf = fw.len() as f64;
        for d in 0..1024 {
            let mut m = 0.0; for r in &fw { m += r[d]; } m /= nf;
            let mut v = 0.0; for r in &fw { v += (r[d] - m) * (r[d] - m); }
            x[d] = f32r(m); x[1024 + d] = f32r((v / nf).sqrt());
        }
        let p = self.m.emo_proba(&x);
        if self.final_(0, ks.iter().max().unwrap() + 1) { self.pcache.insert(kk, p.clone()); } else { self.pc_p.insert(kk, p.clone()); }
        p
    }
    fn emo_p_at(&mut self, k: i64) -> Vec<f64> {
        let k0 = 3 * fdiv(k, 3); let k1 = k0 + 3; let p0 = self.emo_at(k0); let p1 = self.emo_at(k1);
        p0.iter().zip(&p1).map(|(a, b)| a + (b - a) * (k - k0) as f64 / 3.0).collect()
    }
    fn vad(&self, w: usize, k: i64) -> bool { self.v[w].frame(k) }
    fn tag_rows(&mut self, k0: i64, k1: i64) -> TagRows { let cb = (self.now / 0.08) as i64; self.tags.get(&self.m, k0, k1, cb) }
    fn samp(lg: &[f64], temp: f64, g: &mut Mulberry) -> usize { g.categorical(&softmax(lg, temp)) }

    // ---------- one 0.96 s chunk from the prior ----------
    fn chunk(&mut self, f0: i64) {
        let _p = crate::prof::Scope::new("chunk(all)");
        let n = self.n; let nx = self.m.nx; let (w0, w1) = (self.m.awin[0], self.m.awin[1]);
        let idx: Vec<i64> = (f0 + w0..f0 + w1).map(|i| i.clamp(0, n - 1)).collect();
        let a_s = self.a(0, &idx); let mut a_o = self.a(1, &idx);
        let v_s: Vec<bool> = idx.iter().map(|&i| self.vad(0, i)).collect(); let mut v_o: Vec<bool> = idx.iter().map(|&i| self.vad(1, i)).collect();
        if self.m.k.g("OMASK") > 0.0 {
            let now = 0.08 * f0 as f64 - self.lead; let hold = (now / 0.08 + 1e-9).floor() as i64 - 1;
            for (q, &kk) in idx.iter().enumerate() {
                let mo = 0.08 * kk as f64 + 0.0925 <= now + 1e-9;
                let fo = 0.08 * kk as f64 + 0.672 <= now + 1e-9 && (fdiv(kk, 5) + 1) as f64 * 0.4 + 0.501 <= now + 1e-9;
                if !mo { for v in a_o[q].iter_mut() { *v = 0.0; } } else if !fo { for v in a_o[q][43..].iter_mut() { *v = 0.0; } }
            }
            let vh = self.vad(1, hold.clamp(0, n - 1));
            for (q, v) in v_o.iter_mut().enumerate() { if idx[q] > hold { *v = vh; } }
        }
        let ww = idx.len(); let d = 2 * 558 + 2; let mut aw = vec![0.0; ww * d];
        for q in 0..ww {
            aw[q * d..q * d + 558].copy_from_slice(&a_s[q]); aw[q * d + 558..q * d + 1116].copy_from_slice(&a_o[q]);
            aw[q * d + 1116] = v_s[q] as i32 as f64; aw[q * d + 1117] = v_o[q] as i32 as f64;
        }
        let mut pz: Vec<f64> = { let psd = self.m.tv("psd"); self.m.pose.iter().enumerate().map(|(i, &c)| self.cur[c] / psd[i]).collect() };
        { let vsd = self.m.tv("vsd"); pz.extend(self.m.pose.iter().enumerate().map(|(i, &c)| self.prevv[c] / vsd[i])); }
        let _pt = crate::prof::Scope::new("prior_trunk");
        let o = self.m.prior.trunk(&self.m.w, &aw, &pz, &self.t1, &self.t2, self.a1, self.a2, &mut self.h);
        drop(_pt);
        let mut traj = vec![vec![0.0; nx]; 36]; let mut nw: HashMap<usize, (Vec<usize>, usize)> = HashMap::new();
        for grp in 1..=2usize {
            let gname = ["HB", "FC"][grp - 1];
            let ch = self.m.groups.iter().find(|g| g.name == gname).unwrap().ch.clone();
            let mut lg = o.amp[grp - 1].clone();
            if self.m.k.g("IDLE") > 0.0 && grp == 1 && self.ig > 0.0 { let cen = self.m.tv("tok.HB.cen"); for (i, v) in lg.iter_mut().enumerate() { *v += self.ig * cen[i]; } }
            let temp = self.temp;
            let amp = Self::samp(&lg, temp, &mut self.g);
            let mut codes: Vec<usize> = Vec::new();
            for l in 0..self.m.nl {
                let lgl = self.m.prior.level(&self.m.w, &o.y, grp, l, &codes);
                codes.push(Self::samp(&lgl, temp, &mut self.g));
            }
            let (cen, sdv, sdx) = (self.m.tv(&format!("tok.{gname}.cen")), self.m.tv(&format!("tok.{gname}.sdv")), self.m.tv(&format!("tok.{gname}.sdx")));
            let v0: Vec<f64> = ch.iter().enumerate().map(|(i, &c)| self.prevv[c] / sdv[i]).collect(); let gh = cen[amp];
            let shp = nn::vq_decode(&self.m.w, gname, &codes, &v0, gh); let cg = ch.len();
            for t in 0..36 { for (i, &c) in ch.iter().enumerate() { traj[t][c] = shp[t * cg + i] * gh.exp() * sdx[i]; } }
            nw.insert(grp, (codes, amp));
        }
        { let gb = self.m.tv("GB"); for r in traj.iter_mut() { for c in 0..nx { r[c] *= gb[c]; } } }
        let fc = (f0 + 6).min(n - 1); let tr = self.tag_rows(fc, fc + 1); let (em0, we0, wt0) = (tr.em[0], tr.we[0], tr.wt[0]);
        {
            let ks: Vec<i64> = ((f0 - 12).max(0)..(f0 + self.ahead).min(n)).collect(); let mk: Vec<bool> = ks.iter().map(|&k| self.vad(0, k)).collect();
            let mut pw = Vec::new(); for &k in &ks { pw.push(self.emo_p_at(k)); }
            let sel: Vec<&Vec<f64>> = pw.iter().zip(&mk).filter(|(_, &m)| m).map(|(p, _)| p).collect();
            if sel.len() >= 4 { self.emo_p = (0..7).map(|j| sel.iter().map(|p| p[j]).sum::<f64>() / sel.len() as f64).collect(); }
            else { self.emo_p = self.emo_p.iter().enumerate().map(|(j, v)| 0.85 * v + 0.15 * if j == 0 { 1.0 } else { 0.0 }).collect(); }
            let q: Vec<f64> = (0..7).map(|j| (1.0 - we0) * self.emo_p[j] + we0 * em0[j]).collect(); let ek = self.m.k.g("EMO_K");
            let mut g_: Vec<f64> = { let r_ = self.m.tv("R_"); (0..nx).map(|c| { let mut s = 0.0; for j in 0..7 { s += q[j] * (r_[j * nx + c] - 1.0); } 1.0 + ek * s }).collect() };
            let hsr = self.m.j.at("tag_lv").at("head_speed_ratio").f();
            for c in [0, 1, 2, 7, 8, 9] { g_[c] *= 1.0 - wt0 * (1.0 - hsr); }
            for r in traj.iter_mut() { for c in 0..nx { r[c] *= f32r(g_[c]); } }
        }
        if self.m.k.g("IDLE") > 0.0 {
            let (vs_, vo_) = (self.vad(0, fc), self.vad(1, fc)); let sil = !vs_ && !vo_; self.isil = if sil { self.isil + 0.96 } else { 0.0 };
            let mut sp = 0.0; for t in 1..36 { sp += (traj[t][0] - traj[t - 1][0]).hypot(traj[t][1] - traj[t - 1][1]); } sp = sp / 35.0 * 37.5;
            if vo_ && !vs_ { self.i_l = Some(self.i_l.map_or(sp, |l| 0.9 * l + 0.1 * sp)); }
            if sil && self.isil > 1.0 && self.i_l.is_some() {
                let is = self.i_s.map_or(sp, |s| 0.7 * s + 0.3 * sp); self.i_s = Some(is);
                self.ig = clip(self.ig + self.m.k.g("IDLE_STEP") * (self.m.k.g("IR") * self.i_l.unwrap() / is.max(1e-3)).ln(), 0.0, self.m.k.g("IGM"));
            } else { self.ig *= 0.5; self.i_s = None; }
        }
        { let extra = self.m.tv("EXTRA"); for t in 0..36 { for c in 0..nx { traj[t][c] += extra[c] * self.cur[c] * ((t + 1) as f64 / 36.0); } } }
        let sp_k = self.m.k.g("SMILE_PULL");
        if sp_k > 0.0 {
            let mut st = self.smile_target(f0); st = (1.0 - we0) * st + we0 * (0.216 * (em0[0] + em0[4] + em0[6]));
            for t in 0..36 { traj[t][10] += sp_k * (st - self.cur[10]) * ((t + 1) as f64 / 36.0); }
        }
        let out: Vec<Vec<f64>> = { let (lo, hi) = (self.m.tv("lo"), self.m.tv("hi"));
            traj.iter().map(|r| { let mut x: Vec<f64> = (0..nx).map(|c| clip(self.cur[c] + r[c], lo[c], hi[c])).collect(); x[5] = self.cur[5]; x }).collect() };
        for (i, x) in out.iter().enumerate() { self.x.insert(3 * f0 + i as i64, x.clone()); }
        self.prevv = (0..nx).map(|c| out[35][c] - out[34][c]).collect(); self.cur = out[35].clone(); self.chunks += 1;
        if !self.m.noprev {
            let (c1, a1) = nw.remove(&1).unwrap(); self.t1 = c1; self.a1 = a1;
            let (c2, a2) = nw.remove(&2).unwrap(); self.t2 = c2; self.a2 = a2;
        }
    }
    fn smile_target(&mut self, f0: i64) -> f64 {
        let n = self.n; let rg = |a: i64, b: i64| ((f0 + a).clamp(0, n), (f0 + b).clamp(0, n));
        let segs = [rg(-12, 6), rg(-62, 6), rg(-125, -12)]; let mut fv = vec![0.0; 3 * 558 + 1];
        for (s, &(i0, i1)) in segs.iter().enumerate() {
            if i1 <= i0 { continue; }
            let rows = self.a(0, &(i0..i1).collect::<Vec<_>>()); let d = (i1 - i0).max(1) as f64;
            for c in 0..558 { let mut x = 0.0; for r in &rows { x += r[c]; } fv[s * 558 + c] = x / d; }
        }
        let (i0, i1) = segs[0]; let cv = (i0..i1).filter(|&k| self.vad(0, k)).count() as f64; fv[3 * 558] = cv / (i1 - i0).max(1) as f64;
        let (mu, sd, coef) = (self.m.tv("smile.mu"), self.m.tv("smile.sd"), self.m.tv("smile.coef"));
        let mut t = self.m.smile_b; for c in 0..fv.len() { t += (fv[c] - mu[c]) / sd[c] * coef[c]; }
        0.216 + self.m.k.g("SMILE_GAIN") * (t - 0.216)
    }
    fn xraw(&self, i: i64) -> Vec<f64> { if i < 3 * self.m.chn { return vec![0.0; self.m.nx]; } self.x.get(&i).cloned().unwrap_or_else(|| self.cur.clone()) }
    fn need_chunks(&mut self, kk: i64) { let chn = self.m.chn; while self.next_f0 <= kk && self.next_f0 <= self.n - chn { self.chunk(self.next_f0); self.next_f0 += chn; } }
    fn stage1(&mut self, upto: i64) {
        if upto <= self.i1 { return; }
        let (gtc, gtc2, gvmax, gdz, glim, blo) = { let k = &self.m.k; (k.g("GTC"), k.g("GTC2"), k.g("GVMAX"), k.g("GDZ"), k.g("GLIM"), k.g("BLO")) };
        let k0 = fdiv(self.i1, 3); let k1 = fdiv(upto - 1, 3) + 1; let tr = self.tag_rows(k0, k1); let sh = face_shift(&self.m, &tr); let fr = frown(&self.m, &tr);
        let ga = 1.0 - (-1.0 / (gtc * 37.5)).exp(); let gl = 1.0 - (-1.0 / (gtc2 * 37.5)).exp(); let m_ = gvmax / 37.5;
        for i in self.i1..upto {
            let mut x = self.xraw(i); let s = &sh[(fdiv(i, 3) - k0) as usize]; for c in 0..x.len() { x[c] += s[c]; }
            self.frown_m.insert(i, fr[(fdiv(i, 3) - k0) as usize]);
            for c in [3usize, 4] {
                let v = x[c];
                if i == 0 { self.gz.insert(c, Gz { y: v, h: v, sy: f64::NAN, gy: f64::NAN }); }
                let st = self.gz.get_mut(&c).unwrap();
                if i > 0 { st.y = f32r(st.y + f32r(ga * f32r(v - st.y))); if f32r(st.y - st.h).abs() > gdz { st.h = st.y; } }
                let u = f32r(glim * f32r(st.h / glim).tanh());
                st.sy = if i == 0 { u } else { f32r(st.sy + clip(f32r(u - st.sy), -m_, m_)) };
                if gtc2 > 0.0 { st.gy = if i == 0 { st.sy } else { f32r(st.gy + f32r(gl * f32r(st.sy - st.gy))) }; x[c] = st.gy; } else { x[c] = st.sy; }
            }
            let x6 = x[6]; x[6] = if x6 < 0.0 { -blo * (-x6 / blo).tanh() } else { x6 };
            self.x1.insert(i, x);
        }
        self.i1 = upto;
    }
    fn pkf(&mut self, kk: i64) -> f64 {
        if let Some(&(p, _)) = self.pk.get(&kk) { return p; }
        let nx = self.m.nx; let mut fr = vec![0.0; nx];
        for j in 0..3 { let x = &self.x1[&(3 * kk + j)]; for c in 0..nx { fr[c] += x[c]; } }
        for c in 0..nx { fr[c] = f32r(fr[c] / 3.0); }
        let f = [fr[10], fr[4], fr[3].abs(), fr[1], fr[6]].map(f32r);
        let stt = if self.vad(0, kk) { 2 } else if self.vad(1, kk) { 1 } else { 0 };
        let v = [f[0], f[1], f[2], f[3], f[4], (stt == 0) as i32 as f64, (stt == 1) as i32 as f64, (stt == 2) as i32 as f64];
        let (coef, mu, sd) = (self.m.tv("eye.ridge_coef"), self.m.tv("eye.mu"), self.m.tv("eye.sd"));
        let mut p = self.m.eye_icpt; for j in 0..8 { p += coef[j] * ((v[j] - mu[j]) / sd[j]); }
        self.pk.insert(kk, (p, stt)); p
    }
    fn hazard(&mut self, kk: i64) {
        let n = self.n; let i2 = (kk + 3).min(n - 1); let a = self.aeye(0, &[kk, i2]); let b = self.aeye(1, &[kk, i2]);
        let vd = [self.vad(0, kk) as i32 as f64, self.vad(1, kk) as i32 as f64]; let since = [f32r(((kk - self.last) as f64).ln_1p() / 4.0), 1.0];
        let _p = crate::prof::Scope::new("hazard");
        let lg = nn::hazard_step(&self.m.w, &a[0], &b[0], &a[1], &b[1], vd, since, &mut self.hh);
        let (bmin, bsc, close_p) = (self.m.k.g("BMIN") as i64, self.m.k.g("BSC"), self.m.k.g("CLOSE_P"));
        if kk - self.last >= bmin && self.geye.u() < (bsc * self.blink_k * nn::sigmoid(lg)).min(1.0) {
            self.last = kk; let t0 = 3 * kk - 2;
            if self.m.lib.is_empty() {      // a new shape each time; its depth is the model's own
                let w = nn::blink_shape(&self.m.w, &mut self.r);
                for (i, d) in w.iter().enumerate() { let t = t0 + i as i64; if 0 <= t && t < 3 * n { self.mult.entry(t).or_default().push(1.0 - d); } }
                return;
            }
            let w = self.m.lib[self.r.integers(self.m.lib.len())].clone();
            let pkv = w.iter().cloned().fold(f64::NEG_INFINITY, f64::max).max(1e-3);
            let clo = if self.r.u() < close_p { 1.0 } else { self.r.uniform(0.6, 1.0) };
            for (i, d) in w.iter().enumerate() { let t = t0 + i as i64; if 0 <= t && t < 3 * n { self.mult.entry(t).or_default().push(1.0 - clo * d / pkv); } }
        }
    }
    fn eye(&mut self, i: i64) -> f64 {
        let kk = fdiv(i, 3); let p0 = self.pkf(kk); let p1 = self.pkf(kk + 1);
        let base = interp(i as f64 / 3.0, &[kk as f64, (kk + 1) as f64], &[p0, p1]);
        if i > 0 { let e_ = self.noise_r.normal() * (1.0 - self.a_ * self.a_).sqrt(); self.ar = self.a_ * self.ar + e_; }
        let lat = base + 0.7 * self.m.eye_res * self.ar; let st = self.pk[&kk].1; let mapped = interp(lat, &self.m.lq3[st], &self.m.t3[st]);
        let b2 = match self.b2 { None => mapped, Some(b) => b + self.a2e * (mapped - b) }; self.b2 = Some(b2); let mut b = b2;
        let hp = self.m.k.g("EYE_HP");
        if hp > 0.0 {
            let dd = 1.0 - b; let sl = match self.sl { None => dd, Some(s) => s + self.a3e * (dd - s) }; self.sl = Some(sl);
            b = 1.0 - (dd - hp * sl).max(0.0);
        }
        b = clip(b, 0.05, 1.0); let mut e = b;
        if let Some(fs) = self.mult.remove(&i) { for f in fs { e = e.min(b * f); } }
        f32r(clip(e, 0.0, 1.0))
    }
    fn m80f(&mut self, q: i64) -> f64 {
        if q < 0 || q >= self.n { return 0.0; }
        if let Some(&c) = self.pc_m80.get(&q) { return c; }
        if let Some(&c) = self.m80.get(&q) { return c; }
        let e = self.f[0].hand(&self.front, &[q])[0][40]; let (q0, q1) = (self.p[0].q0.unwrap(), self.p[0].q1.unwrap());
        let v = clip((e - q0) / (q1 - q0), 0.0, 1.0) * self.vad(0, q) as i32 as f64;
        if !self.final_(0, q + 1) { self.pc_m80.insert(q, v); } else { self.m80.insert(q, v); }
        v
    }
    fn mouth80(&mut self, kk: i64) -> f64 { 0.25 * self.m80f(kk - 1) + 0.5 * self.m80f(kk) + 0.25 * self.m80f(kk + 1) }
    fn mouth_i(&mut self, i: i64) -> f64 {
        let i = i.clamp(0, 3 * self.n - 1);
        if let Some(&c) = self.mouth2.get(&i) { return c; }
        let mo = self.mouth80(fdiv(i, 3)); let (j0, jk, vk) = { let k = &self.m.k; (k.g("MOUTH_J0"), k.g("MOUTH_JK"), k.g("VOWEL_OPEN_K")) };
        let jf = clip(j0 + jk * self.sm3mz(i, 0), 0.1, 1.0); let v = mo * jf * vk; self.mouth2.insert(i, v); v
    }
    fn mzi(&mut self, i: i64, c: usize) -> f64 {
        let i = i.clamp(0, 3 * self.n - 1); let j = (i as f64 / 37.5 / 0.02) as i64;
        let z = self.f[0].mouthz(&self.m, &mut self.omni, &[j]).remove(0);
        z[c] - if c == 1 { self.m.k.g("MOUTH_PSHIFT") } else { 0.0 }
    }
    fn sm3mz(&mut self, i: i64, c: usize) -> f64 { 0.25 * self.mzi(i - 1, c) + 0.5 * self.mzi(i, c) + 0.25 * self.mzi(i + 1, c) }
    fn emit_frame(&mut self, kk: i64) -> Vec<Row> {
        let n = self.n; self.need_chunks(kk + 1); self.stage1(3 * (kk + 2).min(n));
        while self.kh <= (kk + 1).min(n - 1) { self.hazard(self.kh); self.kh += 1; }
        let (hlim, hkx, hky, tlim, tk, mpk) = { let k = &self.m.k; (k.g("HLIM"), k.g("HEAD_KX"), k.g("HEAD_KY"), k.g("TLIM"), k.g("TILT_K"), k.g("MOUTH_PK")) };
        {   // all 20 ms mouth frames this output frame reads (sm3mz over i-2..i+2), in one mouth head call
            let top = 3 * n - 1; let j = |i: i64| (i.clamp(0, top) as f64 / 37.5 / 0.02) as i64;
            let js: Vec<i64> = (j(3 * kk - 2)..=j(3 * kk + 4)).collect(); self.f[0].mouthz(&self.m, &mut self.omni, &js);
        }
        let mut out = Vec::new();
        for i in 3 * kk..3 * kk + 3 {
            let mut x = self.x1[&i].clone(); x[5] = self.eye(i);
            x[0] = hlim * (hkx * x[0] / hlim).tanh(); x[1] = hlim * (hky * x[1] / hlim).tanh(); x[2] = tlim * (tk * x[2] / tlim).tanh();
            let mo = self.mouth_i(i); let fr = self.frown_m.remove(&i).unwrap_or(0.0);
            let vw = clip((0.25 * self.mouth_i(if i > 0 { i - 1 } else { 0 }) + 0.5 * mo + 0.25 * self.mouth_i(i + 1)) / 0.25, 0.0, 1.0);
            let vf = clip(-self.sm3mz(i, 1) / mpk, -1.0, 1.0);
            out.push(Row { i, x, mo, fr, vw, vf });
        }
        self.mouth2.retain(|&i, _| i >= 3 * kk - 3); self.m80.retain(|&q, _| q >= kk - 3); self.x1.retain(|&i, _| i >= 3 * kk - 3);
        self.x.retain(|&i, _| i >= 3 * kk - 3); self.pk.retain(|&q, _| q >= kk - 3);
        if kk % 50 == 0 {
            self.acache.retain(|&(_, k), _| k >= kk - 200); self.pcache.retain(|&q, _| q >= kk - 100);
            self.f[0].prune(kk, &mut self.omni); self.f[1].prune(kk, &mut self.omni);
        }
        out
    }
    /// emit every frame whose time is <= now + lead_out
    pub fn advance(&mut self, now: f64) -> Vec<Row> {
        self.set_now(now); let lim = ((now + self.lead) / 0.08) as i64; let mut res = Vec::new();
        if self.kout < lim.min(self.n) { self.early(lim.min(self.n)); }
        while self.kout < lim.min(self.n) { res.extend(self.emit_frame(self.kout)); self.kout += 1; }
        self.omni.poll(); for w in 0..2 { self.f[w].prefetch(&self.m, &mut self.omni); }      // Omni works on these until the next call
        res
    }
}
