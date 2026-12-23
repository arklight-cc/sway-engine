//! Omni W2V 300M L12 on GGML, in-process (omni_lib.dll: ggml/omni_ggml.cpp built with OMNI_LIB).
//! The model runs on its own thread with two queues: windows the engine needs now (hi) go before
//! windows computed ahead of time (lo, from LiveFeat::prefetch). The values do not depend on the queue.
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::{mpsc, Arc, Condvar, Mutex};
#[link(name = "omni_lib")]
extern "C" {
    fn omni_open(gguf: *const c_char, dev: *const c_char, threads: c_int) -> *mut c_void;
    fn omni_encode(h: *mut c_void, x: *const f32, b: c_int, t: c_int, normalise: c_int, f: *mut c_int) -> *const f32;
    fn omni_close(h: *mut c_void);
}
struct Job { id: u64, x: Vec<f32>, b: usize, t: usize }
#[derive(Default)]
struct Q { hi: VecDeque<Job>, lo: VecDeque<Job>, stop: bool }
type Done = (u64, Vec<f32>, usize, f64, usize);      // id, features [B*F*1024], F, seconds, B

pub struct Omni {
    q: Arc<(Mutex<Q>, Condvar)>, rx: mpsc::Receiver<Done>, th: Option<std::thread::JoinHandle<()>>, next: u64,
    done: HashMap<u64, (Vec<f32>, usize)>, out: HashSet<u64>, dead: HashSet<u64>,
    pub calls: usize, pub windows: usize, pub secs: f64, pub wait: f64, pub ahead: usize, pub ahead_used: usize,
}
impl Omni {
    pub fn open(gguf: &str, dev: &str, threads: i32) -> Result<Omni, String> {
        let q: Arc<(Mutex<Q>, Condvar)> = Arc::new((Mutex::new(Q::default()), Condvar::new()));
        let (tx, rx) = mpsc::channel::<Done>(); let (rtx, rrx) = mpsc::channel::<Result<(), String>>();
        let (g, d, qq) = (gguf.to_string(), dev.to_string(), q.clone());
        let th = std::thread::spawn(move || {
            let (gc, dc) = (CString::new(g.clone()).unwrap(), CString::new(d.clone()).unwrap());
            let h = unsafe { omni_open(gc.as_ptr(), dc.as_ptr(), threads) };
            if h.is_null() { let _ = rtx.send(Err(format!("omni_open failed ({g}, {d})"))); return; }
            let _ = rtx.send(Ok(()));
            loop {
                let job = { let (m, cv) = &*qq; let mut s = m.lock().unwrap();
                    loop { if s.stop { break None; } if let Some(j) = s.hi.pop_front().or_else(|| s.lo.pop_front()) { break Some(j); } s = cv.wait(s).unwrap(); } };
                let Some(j) = job else { break };
                let t0 = std::time::Instant::now(); let mut f: c_int = 0;
                let p = unsafe { omni_encode(h, j.x.as_ptr(), j.b as c_int, j.t as c_int, 1, &mut f) };
                if p.is_null() { panic!("omni_encode failed (B={}, T={})", j.b, j.t); }
                let v = unsafe { std::slice::from_raw_parts(p, j.b * f as usize * 1024) }.to_vec();
                if tx.send((j.id, v, f as usize, t0.elapsed().as_secs_f64(), j.b)).is_err() { break; }
            }
            unsafe { omni_close(h) }
        });
        rrx.recv().map_err(|_| "omni thread died".to_string())??;
        Ok(Omni { q, rx, th: Some(th), next: 0, done: HashMap::new(), out: HashSet::new(), dead: HashSet::new(),
                  calls: 0, windows: 0, secs: 0.0, wait: 0.0, ahead: 0, ahead_used: 0 })
    }
    /// queue B windows of T samples (raw audio; normalised per window inside); returns a job id
    pub fn submit(&mut self, x: Vec<f32>, b: usize, t: usize, now: bool) -> u64 {
        let id = self.next; self.next += 1; self.out.insert(id); if !now { self.ahead += b; }
        let (m, cv) = &*self.q; let mut s = m.lock().unwrap(); let j = Job { id, x, b, t };
        if now { s.hi.push_back(j) } else { s.lo.push_back(j) } cv.notify_one(); id
    }
    fn got(&mut self, d: Done) {
        let (id, v, f, secs, b) = d; self.calls += 1; self.windows += b; self.secs += secs; self.out.remove(&id);
        if !self.dead.remove(&id) { self.done.insert(id, (v, f)); }
    }
    /// collect what has finished, without waiting
    pub fn poll(&mut self) { while let Ok(d) = self.rx.try_recv() { self.got(d); } }
    /// the result of a job ([B*F*1024], F), waiting for it (a job still queued as 'ahead' moves to the front)
    pub fn wait(&mut self, id: u64) -> (Vec<f32>, usize) {
        if let Some(r) = self.done.remove(&id) { return r; }
        { let (m, _) = &*self.q; let mut s = m.lock().unwrap();
          if let Some(p) = s.lo.iter().position(|j| j.id == id) { let j = s.lo.remove(p).unwrap(); s.hi.push_front(j); } }
        let t0 = std::time::Instant::now();
        let r = loop {
            let d = self.rx.recv().expect("omni thread died"); let id_d = d.0; self.got(d);
            if id_d == id { break self.done.remove(&id).unwrap(); }
        };
        let w = t0.elapsed().as_secs_f64(); self.wait += w; crate::prof::add("omni_wait", w); r
    }
    /// B windows now ([B*F*1024], F)
    pub fn encode(&mut self, x: &[f32], b: usize, t: usize) -> (Vec<f32>, usize) { let id = self.submit(x.to_vec(), b, t, true); self.wait(id) }
    /// a job whose result is no longer wanted
    pub fn forget(&mut self, id: u64) {
        if self.done.remove(&id).is_some() { return; }
        let (m, _) = &*self.q; let mut s = m.lock().unwrap();
        if let Some(p) = s.lo.iter().position(|j| j.id == id) { s.lo.remove(p); self.out.remove(&id); return; }
        drop(s); if self.out.contains(&id) { self.dead.insert(id); }
    }
    /// forget every job (a new call)
    pub fn clear(&mut self) {
        { let (m, _) = &*self.q; let mut s = m.lock().unwrap(); for j in s.lo.drain(..) { self.out.remove(&j.id); } }
        self.done.clear(); self.dead.extend(self.out.iter().cloned());
    }
}
impl Drop for Omni {
    fn drop(&mut self) {
        { let (m, cv) = &*self.q; m.lock().unwrap().stop = true; cv.notify_all(); }
        while self.rx.try_recv().is_ok() {}
        if let Some(t) = self.th.take() { let _ = t.join(); }
    }
}
