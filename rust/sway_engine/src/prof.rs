//! coarse wall-time counters per stage (printed by replay)
use std::cell::RefCell;
thread_local! { static T: RefCell<Vec<(&'static str, f64, usize)>> = RefCell::new(Vec::new()); }
pub fn add(k: &'static str, s: f64) { T.with(|t| { let mut t = t.borrow_mut(); match t.iter_mut().find(|e| e.0 == k) { Some(e) => { e.1 += s; e.2 += 1; } None => t.push((k, s, 1)) } }); }
pub fn report() -> String { T.with(|t| t.borrow().iter().map(|(k, s, n)| format!("{k} {s:.2}s/{n}")).collect::<Vec<_>>().join(", ")) }
pub struct Scope(&'static str, std::time::Instant);
impl Scope { pub fn new(k: &'static str) -> Scope { Scope(k, std::time::Instant::now()) } }
impl Drop for Scope { fn drop(&mut self) { add(self.0, self.1.elapsed().as_secs_f64()); } }
