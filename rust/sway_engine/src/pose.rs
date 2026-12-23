//! Engine rows -> the output channels (rt_core.to_pose, ts/src/engine.ts toPose). Units and directions: docs/TRAINING.md, "Output channels".
use crate::engine::{Models, Row, FPS};
use crate::json::num;

fn r3(v: f64) -> f64 { let r = (v * 1000.0).round() / 1000.0; if r == 0.0 { 0.0 } else { r } }
fn clip(v: f64, a: f64, b: f64) -> f64 { v.max(a).min(b) }

/// time (s) of a row
pub fn time(r: &Row) -> f64 { (r.i as f64 / FPS * 10000.0).round() / 10000.0 }

/// one row as pose JSON: {"head":{..},"body":{..},"gaze":{..},"eyesClosed":..,"eyeSmile":{..},"mouth":..,"mouthForm":..,"brows":{..}}
pub fn json(m: &Models, r: &Row) -> String {
    let (k, noy, lid) = (m.k.g("BROW_K"), m.k.g("BROW_NOY") > 0.0, m.k.g("BROW_LID")); let n = |v: f64| num(r3(v));
    let a = &r.x; let smile = clip(a[10], 0.0, 1.0); let form = (1.0 - r.vw) * (smile - r.fr) + r.vw * r.vf;
    let (inner, outer, down) = (clip(a[11] / 1.9, 0.0, 1.5), clip(a[12] / 1.5, 0.0, 1.5), clip(a[13] / 1.45, 0.0, 1.5));
    let mut y = clip(k * (0.5 * (inner + outer) - down), -1.0, 1.0); let angle = clip(k * ((inner - outer).max(0.0) - down), -1.0, 1.0);
    let mut bend = -clip(k * (down + (inner - outer).max(0.0)), 0.0, 1.0);
    if noy { y = 0.0; bend = clip(k * inner.min(outer), 0.0, 1.0); }
    y = clip(y + lid * (clip(a[5], 0.0, 1.0) - 1.0), -1.0, 1.0);
    let brow = format!("{{\"y\":{},\"angle\":{},\"form\":{}}}", n(y), n(angle), n(bend)); let es = n(0.6 * smile);
    format!(
        "{{\"head\":{{\"yaw\":{},\"pitch\":{},\"roll\":{}}},\"body\":{{\"yaw\":{},\"pitch\":{},\"roll\":{}}},\"gaze\":{{\"x\":{},\"y\":{}}},\"eyesClosed\":{},\"eyeSmile\":{{\"left\":{es},\"right\":{es}}},\"mouth\":{},\"mouthForm\":{},\"brows\":{{\"left\":{brow},\"right\":{brow}}}}}",
        n(a[0]), n(-a[1]), n(a[2]), n(a[7]), n(a[8]), n(a[9]), n(a[3]), n(a[4]), n(clip(1.0 - r3(a[5]), 0.0, 1.0)), n(clip(r.mo, 0.0, 1.0)), n(form))
}
