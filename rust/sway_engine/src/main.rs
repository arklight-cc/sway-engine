//! sway_engine: the sway real-time engine as one resident process.
//! Speech audio of both voices -> avatar pose frames at 37.5 fps. Omni (GGML) runs in this process; no crates.
//!
//!   sway_engine serve  [options]                    JSON lines on stdin -> JSON lines on stdout (protocol below)
//!   sway_engine replay <events.jsonl> <out.jsonl> [options]   batches from scripts/rt_events.py; a batch, then advance(now); frames as JSON lines {"t":..,"pose":{..}}
//!   sway_engine blinks <n> [--seed N] [--engine-dir D]   n shapes from the blink-shape generator, one JSON list per line (for checks)
//! options: --seed N (0)  --lead S (0.3)  --engine-dir D (the exe's folder): engine.bin, engine.json  --frontend F (frontend.json next to the exe)
//!          --gguf G (omni/omni12_f16.gguf in the engine dir)  --device Vulkan0|CUDA0|CPU (Vulkan0)  --threads N (4)
//!          --prov once|refresh (once): the other voice's provisional blocks are computed once until final, or again when the audio known has grown 0.4 s (refresh, as Python); skip (check only): never, zeros
//!          --blink-rate X (0.35): multiplies the blink probability per 80 ms step. 1 = as trained (the Python and TypeScript versions always use 1)
//! Her voice is normalised with the exported 'self' profile (ts_export_engine.py); the other voice with the running profile (default, w0 125).
//!
//! protocol (t = seconds on the call's audio clock; pcm = base64 float32 little-endian, 16 kHz mono)
//!   in : {"type":"audio","stream":"other"|"self","t":..,"pcm":..}  {"type":"vad","stream":..,"t":..,"on":true|false}
//!        {"type":"tag","t":..,"end":..,"tag":"angry","w":0.5}  {"type":"cut","stream":"self","t":..}  {"type":"tick","t":..}  {"type":"reset"}  {"type":"stop"}
//!   out: {"type":"ready","fps":37.5,"lead":..}  {"type":"frame","t":..,"pose":{..}}  {"type":"error","msg":..}
//!   All messages waiting are handled, then one advance(now): every frame up to now + lead.
mod b64;
mod engine;
mod front;
mod json;
mod nn;
mod omni;
mod pose;
mod prof;
mod rng;
mod weights;

use engine::{Engine, Models, Profile, SR};
use json::Value;
use std::io::{BufRead, Write};

struct Opt { seed: i64, lead: f64, dir: String, frontend: String, gguf: String, device: String, threads: i32, prov_once: bool, prov_skip: bool, blink: f64 }
fn opts(a: &[String]) -> Opt {
    let g = |k: &str, d: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].clone()).unwrap_or_else(|| d.to_string());
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let exe_dir = exe_dir.unwrap_or_else(|| ".".into()); let under = |d: &str, f: &str| std::path::Path::new(d).join(f).to_string_lossy().into_owned();
    let here = exe_dir.to_string_lossy().into_owned(); let dir = g("--engine-dir", &here);
    Opt { seed: g("--seed", "0").parse().unwrap(), lead: g("--lead", "0.3").parse().unwrap(),
          frontend: g("--frontend", &under(&here, "frontend.json")),
          gguf: g("--gguf", &under(&dir, "omni/omni12_f16.gguf")), dir, device: g("--device", "Vulkan0"), threads: g("--threads", "4").parse().unwrap(),
          prov_once: match g("--prov", "once").as_str() { "once" => true, "refresh" | "skip" => false, x => panic!("--prov refresh|once|skip, not {x}") },
          prov_skip: g("--prov", "once") == "skip", blink: g("--blink-rate", "0.35").parse().unwrap() }
}
fn new_engine(o: &Opt, m: Models, fr: front::Front, om: omni::Omni) -> Engine {
    let ps = Profile::new(m.prof("self"), false, 750.0); let po = Profile::new(m.prof("default"), true, 125.0);
    let mut e = Engine::new(m, fr, om, ps, po, o.seed, 1.0, 6, o.lead); e.f[1].prov_once = o.prov_once; e.f[1].prov_skip = o.prov_skip; e.blink_k = o.blink; e
}
/// stops with the option's name when a file is not there
fn need(path: &str, opt: &str) { if !std::path::Path::new(path).is_file() { eprintln!("sway_engine: {path} not found (set it with {opt})"); std::process::exit(2) } }
fn load(o: &Opt) -> Engine {
    for x in ["json", "bin"] { need(&format!("{}/engine.{x}", o.dir), "--engine-dir"); } need(&o.frontend, "--frontend"); need(&o.gguf, "--gguf");
    let m = Models::load(&o.dir); let fr = front::Front::load(&o.frontend);
    let om = omni::Omni::open(&o.gguf, &o.device, o.threads).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
    new_engine(o, m, fr, om)
}
/// one message; returns false on stop
fn handle(e: &mut Engine, now: &mut f64, m: &Value) -> Result<bool, String> {
    let ty = m.get("type").map(|v| v.s()).unwrap_or("");
    let stream_self = m.get("stream").map_or(false, |v| v.s() == "self");
    match ty {
        "audio" => {
            let x = b64::f32s(m.at("pcm").s()); let a = (m.at("t").f() * SR as f64).round() as i64;
            if stream_self { e.f[0].au.write(a, &x); } else { e.f[1].au.write(a, &x); *now = now.max((a + x.len() as i64) as f64 / SR as f64); }
        }
        "vad" => { let v = &mut e.v[if stream_self { 0 } else { 1 }]; let t = m.at("t").f(); if matches!(m.get("on"), Some(Value::Bool(true))) { v.on(t) } else { v.off(t) } }
        "tag" => {
            let end = m.get("end").filter(|v| !v.is_null()).map(|v| v.f()); let w = m.get("w").map_or(1.0, |v| v.f());
            e.tag(m.at("t").f(), end, m.get("tag").map_or("", |v| v.s()), w);
        }
        "cut" => {
            let t = m.at("t").f(); e.f[0].au.cut((t * SR as f64) as i64); let iv = &mut e.v[0].iv;
            if let Some(l) = iv.last_mut() { if l.1 > t { l.1 = t; } }
            iv.retain(|v| v.0 < t);
        }
        "tick" => { *now = now.max(m.at("t").f()); }
        "stop" => return Ok(false),
        "reset" => {}
        _ => return Err(format!("unknown type {ty}")),
    }
    Ok(true)
}
fn frames_out(e: &Engine, rows: &[engine::Row], out: &mut impl Write) {
    for r in rows { let _ = writeln!(out, "{{\"type\":\"frame\",\"t\":{},\"pose\":{}}}", json::num(pose::time(r)), pose::json(&e.m, r)); }
    let _ = out.flush();
}
fn reset(o: &Opt, e: Engine) -> Engine { let Engine { m, front, mut omni, .. } = e; omni.clear(); new_engine(o, m, front, omni) }

fn serve(o: Opt) {
    let t0 = std::time::Instant::now(); let mut e = load(&o);
    {   // warm-up (GPU kernels): 3 s of a silent call, then a fresh call
        e.f[1].au.write(0, &vec![0.0; 3 * SR as usize]); e.advance(3.0); e = reset(&o, e);
    }
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{{\"type\":\"ready\",\"fps\":37.5,\"lead\":{}}}", json::num(o.lead)); let _ = out.flush();
    eprintln!("sway_engine ready ({:.1} s)", t0.elapsed().as_secs_f64());
    let (tx, rx) = std::sync::mpsc::channel::<Option<String>>();
    std::thread::spawn(move || { for l in std::io::stdin().lock().lines() { match l { Ok(l) => { if tx.send(Some(l)).is_err() { return; } } Err(_) => break } } let _ = tx.send(None); });
    let (mut now, mut busy, mut done) = (0.0f64, 0.0f64, false);
    while !done {
        let mut lines = vec![match rx.recv() { Ok(l) => l, Err(_) => None }];
        while let Ok(l) = rx.try_recv() { lines.push(l); }
        for l in lines {
            let Some(l) = l else { done = true; break };
            let l = l.trim(); if l.is_empty() { continue; }
            match json::parse(l) {
                Ok(m) => {
                    if m.get("type").map(|v| v.s()) == Some("reset") { e = reset(&o, e); now = 0.0; continue; }
                    match handle(&mut e, &mut now, &m) { Ok(true) => {}, Ok(false) => { done = true; break } Err(s) => { let _ = writeln!(out, "{{\"type\":\"error\",\"msg\":{}}}", json::esc(&s)); } }
                }
                Err(s) => { let _ = writeln!(out, "{{\"type\":\"error\",\"msg\":{}}}", json::esc(&s)); }
            }
        }
        let tb = std::time::Instant::now(); let rows = e.advance(now); busy += tb.elapsed().as_secs_f64(); frames_out(&e, &rows, &mut out);
    }
    eprintln!("sway_engine stop: busy {busy:.1}s over {now:.1}s of audio (omni {} calls, {} windows, {:.1}s; waited {:.1}s; ahead {} windows, {} used)", e.omni.calls, e.omni.windows, e.omni.secs, e.omni.wait, e.omni.ahead, e.omni.ahead_used);
}

fn replay(ev: &str, outp: &str, o: Opt) {
    let mut e = load(&o); let mut out = std::io::BufWriter::new(std::fs::File::create(outp).unwrap());
    let (mut now, mut nfr, mut busy, mut worst) = (0.0f64, 0usize, 0.0f64, 0.0f64); let mut dts: Vec<(f64, f64)> = Vec::new(); let t0 = std::time::Instant::now();
    for line in std::fs::read_to_string(ev).unwrap().lines() {
        if line.trim().is_empty() { continue; }
        for m in json::parse(line).unwrap().arr() { handle(&mut e, &mut now, m).unwrap(); }
        let tb = std::time::Instant::now(); let rows = e.advance(now); let dt = tb.elapsed().as_secs_f64(); busy += dt; worst = worst.max(dt); dts.push((dt, now));
        for r in &rows { writeln!(out, "{{\"t\":{},\"pose\":{}}}", json::num(pose::time(r)), pose::json(&e.m, r)).unwrap(); nfr += 1; }
    }
    eprintln!("sway_engine replay: {nfr} frames, {now:.1} s of audio in {:.1} s (advance {busy:.2} s, worst advance {:.0} ms, {} chunks; omni {} calls, {} windows, {:.2} s, waited {:.2} s; ahead {} windows, {} used)",
              t0.elapsed().as_secs_f64(), worst * 1000.0, e.chunks, e.omni.calls, e.omni.windows, e.omni.secs, e.omni.wait, e.omni.ahead, e.omni.ahead_used);
    eprintln!("stages: {}", prof::report());
    let mut d: Vec<f64> = dts.iter().map(|x| x.0).collect(); d.sort_by(|a, b| a.partial_cmp(b).unwrap()); let q = |p: f64| d[((d.len() - 1) as f64 * p) as usize] * 1000.0;
    let slow: Vec<String> = dts.iter().filter(|x| x.0 > 0.1).map(|x| format!("{:.2}s:{:.0}ms", x.1, x.0 * 1000.0)).collect();
    eprintln!("advance per batch: median {:.1} ms, p99 {:.1} ms, max {:.0} ms; > 100 ms at {}", q(0.5), q(0.99), q(1.0), slow.join(" "));
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(|s| s.as_str()) {
        Some("serve") => serve(opts(&a[2..])),
        Some("replay") if a.len() >= 4 => replay(&a[2], &a[3], opts(&a[4..])),
        Some("blinks") if a.len() >= 3 => {
            let o = opts(&a[3..]); let m = Models::load(&o.dir); let mut r = rng::Mulberry::new(o.seed);
            for _ in 0..a[2].parse::<usize>().unwrap() { println!("[{}]", nn::blink_shape(&m.w, &mut r).iter().map(|v| json::num(*v)).collect::<Vec<_>>().join(",")); }
        }
        _ => { eprintln!("usage: sway_engine serve [options] | sway_engine replay <events.jsonl> <out.jsonl> [options]"); std::process::exit(2); }
    }
}
