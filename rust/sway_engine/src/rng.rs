//! mulberry32 (= ts/src/rng.ts, rt_core.Mulberry with RT_RNG=shared)
pub struct Mulberry { a: u32 }
impl Mulberry {
    pub fn new(seed: i64) -> Mulberry { Mulberry { a: seed as u32 } }
    pub fn u(&mut self) -> f64 {
        self.a = self.a.wrapping_add(0x6d2b79f5); let a = self.a;
        let mut t = (a ^ (a >> 15)).wrapping_mul(a | 1);
        t = (t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61))) ^ t;
        (t ^ (t >> 14)) as f64 / 4294967296.0
    }
    pub fn integers(&mut self, n: usize) -> usize { (self.u() * n as f64) as usize }
    pub fn uniform(&mut self, a: f64, b: f64) -> f64 { a + (b - a) * self.u() }
    pub fn normal(&mut self) -> f64 { let u1 = 1.0 - self.u(); let u2 = self.u(); (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos() }
    pub fn categorical(&mut self, p: &[f64]) -> usize { let u = self.u(); let mut c = 0.0; for (i, v) in p.iter().enumerate() { c += v; if u < c { return i; } } p.len() - 1 }
}
pub fn softmax(lg: &[f64], temp: f64) -> Vec<f64> {
    let m = lg.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b / temp)); let mut p: Vec<f64> = lg.iter().map(|&v| (v / temp - m).exp()).collect();
    let s: f64 = p.iter().sum(); for v in p.iter_mut() { *v /= s; } p
}
