//! base64 decoding (standard alphabet, padding optional)
pub fn decode(s: &str) -> Vec<u8> {
    let mut t = [255u8; 256];
    for (i, c) in b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/".iter().enumerate() { t[*c as usize] = i as u8; }
    let mut out = Vec::with_capacity(s.len() * 3 / 4); let (mut acc, mut n) = (0u32, 0);
    for &c in s.as_bytes() {
        let v = t[c as usize]; if v == 255 { continue; }
        acc = (acc << 6) | v as u32; n += 6;
        if n >= 8 { n -= 8; out.push((acc >> n) as u8); }
    }
    out
}
pub fn f32s(s: &str) -> Vec<f32> { decode(s).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
