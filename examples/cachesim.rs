use std::collections::{HashMap, HashSet};
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text = String::from_utf8_lossy(&std::fs::read(&args[1]).unwrap()).into_owned();
    let tok = turbotoken::Tokenizer::gpt2();
    let ranks = turbotoken::internals::parse_tiktoken(turbotoken::internals::R50K_BASE);
    let vocab: HashSet<&[u8]> = ranks.iter().map(|v| v.as_slice()).collect();
    let b = text.as_bytes();
    let misses: Vec<&[u8]> = tok.pretokenize(&text).into_iter().map(|(s, e)| &b[s..e])
        .filter(|p| p.len() <= 16 && !vocab.contains(p)).collect();
    let distinct: HashSet<&[u8]> = misses.iter().copied().collect();
    println!("misses {} distinct {} -> perfect hit {:.1}%", misses.len(), distinct.len(), 100.0 * (1.0 - distinct.len() as f64 / misses.len() as f64));
    let hash = |p: &[u8]| { let mut x: u64 = 0xcbf29ce484222325; for &c in p { x = (x ^ c as u64).wrapping_mul(0x100000001b3); } x ^ (x >> 29) };
    for total_bits in [13u32, 14, 15, 16, 17] {
        for ways in [1usize, 2, 4, 8] {
            let sets = (1usize << total_bits) / ways;
            let mut c: Vec<Vec<&[u8]>> = vec![Vec::with_capacity(ways); sets];
            let mut h = 0usize;
            for &p in &misses {
                let s = &mut c[(hash(p) as usize) % sets];
                if let Some(i) = s.iter().position(|q| *q == p) { h += 1; let q = s.remove(i); s.insert(0, q); }
                else { if s.len() == ways { s.pop(); } s.insert(0, p); }
            }
            print!("  2^{total_bits} ({:>5} KiB) {ways}-way: {:.1}%", (1usize << total_bits) * 64 / 1024, 100.0 * h as f64 / misses.len() as f64);
        }
        println!();
    }
    let _ = HashMap::<u8,u8>::new();
}
