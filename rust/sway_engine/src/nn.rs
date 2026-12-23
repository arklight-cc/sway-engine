//! The small networks (port of ts/src/nn.ts, same maths as torch: vq8_lib.Prior / VQ, eyes9_lib.Hazard, train_mouth_head.MouthHead).
//! Sums in f64. Layouts: matrices row-major; Linear weight [out, in]; Conv1d [out, in, k]; ConvTranspose1d [in, out, k].
use crate::weights::{Tensor, Weights};

/// erf, |error| < 1.2e-7 (Numerical Recipes erfc, Chebyshev), as nn.ts
pub fn erf(x: f64) -> f64 {
    let z = x.abs(); let t = 1.0 / (1.0 + 0.5 * z);
    let r = t * (-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
        t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))).exp();
    if x >= 0.0 { 1.0 - r } else { r - 1.0 }
}
#[inline] pub fn gelu(x: f64) -> f64 { 0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2)) }
#[inline] pub fn sigmoid(x: f64) -> f64 { 1.0 / (1.0 + (-x).exp()) }

/// f32 dot product, 16 lanes (AVX2/FMA after vectorisation); torch computes these layers in f32 too
#[inline]
pub fn dot32(x: &[f32], w: &[f32]) -> f32 {
    let n = x.len().min(w.len()); let mut acc = [0.0f32; 16]; let ch = n / 16;
    for c in 0..ch { let (xa, wa) = (&x[c * 16..c * 16 + 16], &w[c * 16..c * 16 + 16]); for l in 0..16 { acc[l] = xa[l].mul_add(wa[l], acc[l]); } }
    let mut s = 0.0f32; for i in ch * 16..n { s = x[i].mul_add(w[i], s); }
    let mut t = [0.0f32; 4]; for l in 0..16 { t[l % 4] += acc[l]; } s + (t[0] + t[1]) + (t[2] + t[3])
}
/// y[r, o] = b[o] + sum_i x[r, i] W[o, i]
pub fn linear(x: &[f64], rows: usize, w: &Tensor, b: Option<&Tensor>) -> Vec<f64> {
    let (o_, i_) = (w.shape[0], w.shape[1]); let mut y = vec![0.0; rows * o_]; let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    for r in 0..rows { let xr = &x32[r * i_..(r + 1) * i_]; for o in 0..o_ { y[r * o_ + o] = b.map_or(0.0, |b| b.d[o] as f64) + dot32(xr, &w.d[o * i_..(o + 1) * i_]) as f64; } }
    y
}
pub fn layer_norm(x: &mut [f64], rows: usize, g: &Tensor, b: &Tensor) {
    let c = g.shape[0];
    for r in 0..rows {
        let v = &mut x[r * c..(r + 1) * c]; let m = v.iter().sum::<f64>() / c as f64;
        let var = v.iter().map(|q| (q - m) * (q - m)).sum::<f64>() / c as f64; let s = 1.0 / (var + 1e-5).sqrt();
        for j in 0..c { v[j] = (v[j] - m) * s * g.d[j] as f64 + b.d[j] as f64; }
    }
}
pub fn map_gelu(x: &mut [f64]) { for v in x.iter_mut() { *v = gelu(*v); } }
/// Conv1d over x [C_in, L], stride 1 -> [C_out, L_out]
pub fn conv1d(x: &[f64], l: usize, w: &Tensor, b: Option<&Tensor>, pad: usize) -> Vec<f64> {
    let (o_, i_, k_) = (w.shape[0], w.shape[1], w.shape[2]); let lo = l + 2 * pad - k_ + 1; let mut y = vec![0.0; o_ * lo];
    for o in 0..o_ {
        let yo = &mut y[o * lo..(o + 1) * lo]; let bv = b.map_or(0.0, |b| b.d[o] as f64); for v in yo.iter_mut() { *v = bv; }
        for i in 0..i_ {
            let xi = &x[i * l..(i + 1) * l];
            for k in 0..k_ {
                let wv = w.d[(o * i_ + i) * k_ + k] as f64;
                // output t uses input u = t + k - pad
                let t0 = pad.saturating_sub(k); let t1 = (l + pad - k).min(lo);
                for t in t0..t1 { yo[t] += xi[t + k - pad] * wv; }
            }
        }
    }
    y
}
/// ConvTranspose1d over x [C_in, L], W [C_in, C_out, K] -> [C_out, (L-1)*stride - 2*pad + K]
pub fn conv_t1d(x: &[f64], l: usize, w: &Tensor, b: Option<&Tensor>, stride: usize, pad: usize) -> Vec<f64> {
    let (i_, o_, k_) = (w.shape[0], w.shape[1], w.shape[2]); let lo = (l - 1) * stride + k_ - 2 * pad; let mut y = vec![0.0; o_ * lo];
    for o in 0..o_ { let bv = b.map_or(0.0, |b| b.d[o] as f64); for t in 0..lo { y[o * lo + t] = bv; } }
    for i in 0..i_ { for s in 0..l {
        let xv = x[i * l + s];
        for o in 0..o_ { for k in 0..k_ {
            let t = (s * stride + k) as isize - pad as isize; if t >= 0 && (t as usize) < lo { y[o * lo + t as usize] += xv * w.d[(i * o_ + o) * k_ + k] as f64; }
        } }
    } }
    y
}
fn add_row(dst: &mut [f64], e: &Tensor, idx: usize, off: usize) { let d = e.shape[1]; for j in 0..d { dst[off + j] += e.d[idx * d + j] as f64; } }

/// one step of a multi-layer GRU (torch gate order r, z, n); h updated in place; returns the top layer's output
pub fn gru_step(w: &Weights, pre: &str, layers: usize, x: &[f64], h: &mut [Vec<f64>]) -> Vec<f64> {
    let mut inp = x.to_vec();
    for l in 0..layers {
        let wi = w.get(&format!("{pre}.weight_ih_l{l}")); let wh = w.get(&format!("{pre}.weight_hh_l{l}"));
        let bi = w.get(&format!("{pre}.bias_ih_l{l}")); let bh = w.get(&format!("{pre}.bias_hh_l{l}"));
        let hh = wh.shape[1]; let gi = linear(&inp, 1, wi, Some(bi)); let gh = linear(&h[l], 1, wh, Some(bh)); let mut hn = vec![0.0; hh];
        for j in 0..hh {
            let r = sigmoid(gi[j] + gh[j]); let z = sigmoid(gi[hh + j] + gh[hh + j]); let n = (gi[2 * hh + j] + r * gh[2 * hh + j]).tanh();
            hn[j] = (1.0 - z) * n + z * h[l][j];
        }
        h[l] = hn.clone(); inp = hn;
    }
    inp
}

const NL: usize = 4;
/// vq8_lib.Prior: trunk (one chunk) + code levels + amplitude heads
pub struct Prior { pub k1: usize, pub k2: usize, pub h: usize, pub layers: usize, pub sv: bool, pub w_: usize, p: String }
pub struct TrunkOut { pub y: Vec<f64>, pub amp: Vec<Vec<f64>> }
impl Prior {
    pub fn new(p: &str, cfg: &crate::json::Value, awin: &[i64]) -> Prior {
        Prior { k1: cfg.at("K1").i() as usize, k2: cfg.at("K2").i() as usize, h: cfg.at("h").i() as usize, layers: cfg.at("layers").i() as usize,
                sv: matches!(cfg.at("sv"), crate::json::Value::Bool(true)), w_: (awin[1] - awin[0]) as usize, p: p.to_string() }
    }
    pub fn init_h(&self) -> Vec<Vec<f64>> { vec![vec![0.0; self.h]; self.layers] }
    /// aw: W rows x D (D = 2*558+2); pose: 2*npose; t*: NL codes; a*: amp token. h updated in place.
    #[allow(clippy::too_many_arguments)]
    pub fn trunk(&self, w: &Weights, aw: &[f64], pose: &[f64], t1: &[usize], t2: &[usize], a1: usize, a2: usize, h: &mut [Vec<f64>]) -> TrunkOut {
        let p = &self.p; let ww = self.w_; let d = aw.len() / ww; let g = |n: &str| w.get(&format!("{p}.{n}"));
        let x: Vec<f64> = if self.sv {
            let dh = (d - 2) / 2; let bb = g("projS.1.weight").shape[0]; let row = 2 * (46 + bb) + 2; let mut x = vec![0.0; ww * row];
            for t in 0..ww {
                let r = t * d; let o = t * row;
                let mut ps = linear(&aw[r + 46..r + dh], 1, g("projS.1.weight"), Some(g("projS.1.bias"))); layer_norm(&mut ps, 1, g("projS.2.weight"), g("projS.2.bias"));
                let mut po = linear(&aw[r + dh + 46..r + 2 * dh], 1, g("projO.1.weight"), Some(g("projO.1.bias"))); layer_norm(&mut po, 1, g("projO.2.weight"), g("projO.2.bias"));
                x[o..o + 46].copy_from_slice(&aw[r..r + 46]); x[o + 46..o + 46 + bb].copy_from_slice(&ps);
                x[o + 46 + bb..o + 92 + bb].copy_from_slice(&aw[r + dh..r + dh + 46]); x[o + 92 + bb..o + 92 + 2 * bb].copy_from_slice(&po);
                x[o + 92 + 2 * bb] = aw[r + 2 * dh]; x[o + 93 + 2 * bb] = aw[r + 2 * dh + 1];
            }
            x
        } else { aw.to_vec() };
        let mut f1 = linear(&x, ww, g("f1.0.weight"), Some(g("f1.0.bias"))); map_gelu(&mut f1);
        let c = f1.len() / ww; let mut ct = vec![0.0; c * ww];
        for t in 0..ww { for cc in 0..c { ct[cc * ww + t] = f1[t * c + cc]; } }
        let mut cv = conv1d(&ct, ww, g("conv.0.weight"), Some(g("conv.0.bias")), 1); map_gelu(&mut cv);
        let mut f2 = linear(&cv, 1, g("f2.0.weight"), Some(g("f2.0.bias"))); map_gelu(&mut f2);
        let pz = linear(pose, 1, g("pose.weight"), Some(g("pose.bias")));
        let (mut e1, mut e2, mut ea) = (vec![0.0; 32], vec![0.0; 32], vec![0.0; 16]);
        for l in 0..NL { add_row(&mut e1, g(&format!("pe1.{l}.weight")), t1[l], 0); add_row(&mut e2, g(&format!("pe2.{l}.weight")), t2[l], 0); }
        add_row(&mut ea, g("ea1.weight"), a1, 0); add_row(&mut ea, g("ea2.weight"), a2, 0);
        let mut gin = Vec::new(); gin.extend(f2); gin.extend(pz); gin.extend(e1); gin.extend(e2);
        gin.extend(ea);
        let y = gru_step(w, &format!("{p}.gru"), self.layers, &gin, h);
        let amp = vec![linear(&y, 1, g("ha1.weight"), Some(g("ha1.bias"))), linear(&y, 1, g("ha2.weight"), Some(g("ha2.bias")))];
        TrunkOut { y, amp }
    }
    /// logits of code level l of group grp (1 head and body, 2 face) given the codes already chosen
    pub fn level(&self, w: &Weights, y: &[f64], grp: usize, l: usize, cur: &[usize]) -> Vec<f64> {
        let p = &self.p; let mut x = vec![0.0; y.len() + 64]; x[..y.len()].copy_from_slice(y);
        for (j, &c) in cur.iter().enumerate().take(l) { add_row(&mut x, w.get(&format!("{p}.ce{grp}.{j}.weight")), c, y.len()); }
        linear(&x, 1, w.get(&format!("{p}.hd{grp}.{l}.weight")), Some(w.get(&format!("{p}.hd{grp}.{l}.bias"))))
    }
}
/// VQ decode: codes [NL] + v0 [cg] + log gain -> [36, cg] row-major
pub fn vq_decode(w: &Weights, g: &str, codes: &[usize], v0: &[f64], lg: f64) -> Vec<f64> {
    let p = format!("vq.{g}"); let cb0 = w.get(&format!("{p}.cbs.0")); let d = cb0.shape[1]; let cg = v0.len(); let mut x = vec![0.0; d + cg + 1];
    for (l, &c) in codes.iter().enumerate() { let cb = w.get(&format!("{p}.cbs.{l}")); for j in 0..d { x[j] += cb.d[c * d + j] as f64; } }
    x[d..d + cg].copy_from_slice(v0); x[d + cg] = lg;
    let z = linear(&x, 1, w.get(&format!("{p}.from_z.weight")), Some(w.get(&format!("{p}.from_z.bias"))));
    let mut h = conv_t1d(&z, 9, w.get(&format!("{p}.dec.0.weight")), Some(w.get(&format!("{p}.dec.0.bias"))), 2, 1); map_gelu(&mut h);
    let o = conv_t1d(&h, 18, w.get(&format!("{p}.dec.2.weight")), Some(w.get(&format!("{p}.dec.2.bias"))), 2, 1);
    let mut y = vec![0.0; 36 * cg]; for c in 0..cg { for t in 0..36 { y[t * cg + c] = o[c * 36 + t]; } } y
}
/// eyes9_lib.Hazard: one 80 ms step -> logit; h updated
pub fn hazard_step(w: &Weights, a_s: &[f64], a_o: &[f64], a_s2: &[f64], a_o2: &[f64], vad: [f64; 2], since: [f64; 2], h: &mut [Vec<f64>]) -> f64 {
    let d = a_s.len(); let mut x = vec![0.0; 4 * d + 4];
    x[..d].copy_from_slice(a_s); x[d..2 * d].copy_from_slice(a_o); x[2 * d..3 * d].copy_from_slice(a_s2); x[3 * d..4 * d].copy_from_slice(a_o2);
    x[4 * d] = vad[0]; x[4 * d + 1] = vad[1]; x[4 * d + 2] = since[0]; x[4 * d + 3] = since[1];
    let mut u = linear(&x, 1, w.get("hazard.inp.0.weight"), Some(w.get("hazard.inp.0.bias"))); map_gelu(&mut u);
    let y = gru_step(w, "hazard.gru", 1, &u, h);
    linear(&y, 1, w.get("hazard.out.weight"), Some(w.get("hazard.out.bias")))[0]
}
/// blink_gen.BlinkGen: one new blink shape, closed fraction per 37.5 Hz sample (0 open .. 1 shut), drawn sample by sample until END (at most 64)
pub fn blink_shape(w: &Weights, r: &mut crate::rng::Mulberry) -> Vec<f64> {
    let emb = w.get("blink.emb.weight"); let d = emb.shape[1]; let mut h = vec![vec![0.0; w.get("blink.gru.weight_hh_l0").shape[1]]]; let (mut prev, mut out) = (65usize, Vec::new());
    for t in 0..64 {
        let mut x: Vec<f64> = emb.d[prev * d..(prev + 1) * d].iter().map(|&v| v as f64).collect(); x.push(t as f64 / 32.0);
        let y = gru_step(w, "blink.gru", 1, &x, &mut h); let mut lg = linear(&y, 1, w.get("blink.out.weight"), Some(w.get("blink.out.bias")));
        if t < 5 { lg[64] = -1e9; }      // blink_gen.MINL: no real blink event is shorter than 5 samples
        let c = r.categorical(&crate::rng::softmax(&lg, 1.0)); let u = r.u(); if c == 64 { break; }
        out.push(match c { 0 => 0.0, 63 => 1.0, _ => (c as f64 - 1.0 + u) / 62.0 }); prev = c;
    }
    out
}
/// MouthHead over T frames of Omni 20 ms features [T, 1024] -> z [T, NC]
pub fn mouth_head(w: &Weights, x: &[f64], t_: usize) -> Vec<f64> {
    let mut n = x.to_vec(); layer_norm(&mut n, t_, w.get("mouth.ln.weight"), w.get("mouth.ln.bias"));
    let mut a = linear(&n, t_, w.get("mouth.a.weight"), Some(w.get("mouth.a.bias"))); map_gelu(&mut a);
    let hh = a.len() / t_; let mut at = vec![0.0; hh * t_]; for t in 0..t_ { for c in 0..hh { at[c * t_ + t] = a[t * hh + c]; } }
    let mut c = conv1d(&at, t_, w.get("mouth.c.weight"), Some(w.get("mouth.c.bias")), 2); map_gelu(&mut c);
    let mut ct = vec![0.0; t_ * hh]; for t in 0..t_ { for j in 0..hh { ct[t * hh + j] = c[j * t_ + t]; } }
    linear(&ct, t_, w.get("mouth.o.weight"), Some(w.get("mouth.o.bias")))
}
