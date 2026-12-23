//! engine.{json,bin} from scripts/ts_export_engine.py: "tensors": name -> [offset in floats, shape]
use crate::json::{self, Value};
use std::collections::HashMap;
pub struct Tensor { pub d: Vec<f32>, pub shape: Vec<usize> }
pub struct Weights { pub meta: Value, t: HashMap<String, Tensor> }
impl Weights {
    pub fn load(jp: &str, bp: &str) -> Weights {
        let meta = json::parse(&std::fs::read_to_string(jp).unwrap_or_else(|e| panic!("{jp}: {e}"))).unwrap();
        let raw = std::fs::read(bp).unwrap_or_else(|e| panic!("{bp}: {e}"));
        let mut t = HashMap::new();
        for (k, v) in meta.at("tensors").obj() {
            let a = v.arr(); let off = a[0].i() as usize; let shape = a[1].vi(); let n: usize = shape.iter().product::<usize>().max(1);
            let d = raw[off * 4..(off + n) * 4].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            t.insert(k.clone(), Tensor { d, shape });
        }
        Weights { meta, t }
    }
    pub fn get(&self, k: &str) -> &Tensor { self.t.get(k).unwrap_or_else(|| panic!("weights: missing {k}")) }
    pub fn has(&self, k: &str) -> bool { self.t.contains_key(k) }
}
