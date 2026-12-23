//! Minimal JSON (std only): parse to Value, write compact text. Numbers are f64.
#[derive(Clone, Debug)]
pub enum Value { Null, Bool(bool), Num(f64), Str(String), Arr(Vec<Value>), Obj(Vec<(String, Value)>) }

impl Value {
    pub fn get(&self, k: &str) -> Option<&Value> {
        if let Value::Obj(v) = self { v.iter().find(|(a, _)| a == k).map(|(_, b)| b) } else { None }
    }
    pub fn at(&self, k: &str) -> &Value { self.get(k).unwrap_or_else(|| panic!("json: missing key {k}")) }
    pub fn f(&self) -> f64 { match self { Value::Num(x) => *x, Value::Bool(b) => *b as i32 as f64, Value::Null => f64::NAN, _ => panic!("json: not a number: {self:?}") } }
    pub fn i(&self) -> i64 { self.f() as i64 }
    pub fn s(&self) -> &str { if let Value::Str(s) = self { s } else { panic!("json: not a string") } }
    pub fn arr(&self) -> &[Value] { if let Value::Arr(a) = self { a } else { panic!("json: not an array") } }
    pub fn obj(&self) -> &[(String, Value)] { if let Value::Obj(a) = self { a } else { panic!("json: not an object") } }
    pub fn is_null(&self) -> bool { matches!(self, Value::Null) }
    pub fn vf(&self) -> Vec<f64> { self.arr().iter().map(|v| v.f()).collect() }
    pub fn vi(&self) -> Vec<usize> { self.arr().iter().map(|v| v.i() as usize).collect() }
}

pub fn parse(s: &str) -> Result<Value, String> {
    let b = s.as_bytes(); let mut p = 0usize; let v = val(b, &mut p)?; ws(b, &mut p);
    if p != b.len() { return Err(format!("json: trailing data at {p}")); }
    Ok(v)
}
fn ws(b: &[u8], p: &mut usize) { while *p < b.len() && matches!(b[*p], b' ' | b'\t' | b'\n' | b'\r') { *p += 1; } }
fn val(b: &[u8], p: &mut usize) -> Result<Value, String> {
    ws(b, p);
    if *p >= b.len() { return Err("json: unexpected end".into()); }
    match b[*p] {
        b'{' => {
            *p += 1; let mut o = Vec::new(); ws(b, p);
            if *p < b.len() && b[*p] == b'}' { *p += 1; return Ok(Value::Obj(o)); }
            loop {
                ws(b, p); let k = if let Value::Str(k) = string(b, p)? { k } else { unreachable!() };
                ws(b, p); if *p >= b.len() || b[*p] != b':' { return Err(format!("json: ':' expected at {p}")); } *p += 1;
                o.push((k, val(b, p)?)); ws(b, p);
                if *p < b.len() && b[*p] == b',' { *p += 1; continue; }
                if *p < b.len() && b[*p] == b'}' { *p += 1; return Ok(Value::Obj(o)); }
                return Err(format!("json: ',' or '}}' expected at {p}"));
            }
        }
        b'[' => {
            *p += 1; let mut a = Vec::new(); ws(b, p);
            if *p < b.len() && b[*p] == b']' { *p += 1; return Ok(Value::Arr(a)); }
            loop {
                a.push(val(b, p)?); ws(b, p);
                if *p < b.len() && b[*p] == b',' { *p += 1; continue; }
                if *p < b.len() && b[*p] == b']' { *p += 1; return Ok(Value::Arr(a)); }
                return Err(format!("json: ',' or ']' expected at {p}"));
            }
        }
        b'"' => string(b, p),
        b't' if b[*p..].starts_with(b"true") => { *p += 4; Ok(Value::Bool(true)) }
        b'f' if b[*p..].starts_with(b"false") => { *p += 5; Ok(Value::Bool(false)) }
        b'n' if b[*p..].starts_with(b"null") => { *p += 4; Ok(Value::Null) }
        b'N' if b[*p..].starts_with(b"NaN") => { *p += 3; Ok(Value::Num(f64::NAN)) }
        b'I' if b[*p..].starts_with(b"Infinity") => { *p += 8; Ok(Value::Num(f64::INFINITY)) }
        b'-' if b[*p..].starts_with(b"-Infinity") => { *p += 9; Ok(Value::Num(f64::NEG_INFINITY)) }
        _ => {
            let st = *p;
            while *p < b.len() && matches!(b[*p], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') { *p += 1; }
            std::str::from_utf8(&b[st..*p]).ok().and_then(|t| t.parse::<f64>().ok()).map(Value::Num).ok_or_else(|| format!("json: bad value at {st}"))
        }
    }
}
fn string(b: &[u8], p: &mut usize) -> Result<Value, String> {
    if b[*p] != b'"' { return Err(format!("json: string expected at {p}")); }
    *p += 1; let mut out: Vec<u8> = Vec::new();
    while *p < b.len() {
        let c = b[*p]; *p += 1;
        match c {
            b'"' => return String::from_utf8(out).map(Value::Str).map_err(|e| e.to_string()),
            b'\\' => {
                let e = b[*p]; *p += 1;
                match e {
                    b'n' => out.push(b'\n'), b't' => out.push(b'\t'), b'r' => out.push(b'\r'), b'b' => out.push(8), b'f' => out.push(12),
                    b'u' => {
                        let mut cp = u32::from_str_radix(std::str::from_utf8(&b[*p..*p + 4]).unwrap_or("0"), 16).unwrap_or(0xfffd); *p += 4;
                        if (0xd800..0xdc00).contains(&cp) && b[*p..].starts_with(b"\\u") {
                            let lo = u32::from_str_radix(std::str::from_utf8(&b[*p + 2..*p + 6]).unwrap_or("0"), 16).unwrap_or(0); *p += 6;
                            cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                        }
                        let mut buf = [0u8; 4]; out.extend_from_slice(char::from_u32(cp).unwrap_or('\u{fffd}').encode_utf8(&mut buf).as_bytes());
                    }
                    x => out.push(x),
                }
            }
            x => out.push(x),
        }
    }
    Err("json: unterminated string".into())
}

/// a number as Python's json.dumps / JS JSON.stringify would print it for these values (shortest round trip)
pub fn num(x: f64) -> String {
    if !x.is_finite() { return "null".into(); }
    if x == x.trunc() && x.abs() < 1e15 { return format!("{}", x as i64); }
    format!("{x}")
}
pub fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2); o.push('"');
    for c in s.chars() { match c { '"' => o.push_str("\\\""), '\\' => o.push_str("\\\\"), '\n' => o.push_str("\\n"), c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)), c => o.push(c) } }
    o.push('"'); o
}
