//! Simulate the lookup pipeline to measure hit rates.
use std::collections::{HashMap, HashSet};
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text = String::from_utf8_lossy(&std::fs::read(&args[1]).unwrap()).into_owned();
    let tok = turbotoken::Tokenizer::gpt2();
    let ranks = turbotoken::internals::parse_tiktoken(turbotoken::internals::R50K_BASE);
    let vocab: HashSet<&[u8]> = ranks.iter().map(|v| v.as_slice()).collect();
    let pieces = tok.pretokenize(&text);
    let b = text.as_bytes();
    let mut hit = 0; let mut miss = 0; let mut miss_bytes = 0; let mut long = 0;
    let mut distinct_miss: HashMap<&[u8], usize> = HashMap::new();
    let mut lens = [0usize; 18];
    for &(s, e) in &pieces {
        let p = &b[s..e];
        lens[p.len().min(17)] += 1;
        if vocab.contains(p) { hit += 1; } else { miss += 1; miss_bytes += p.len(); if p.len() > 16 { long += 1; } *distinct_miss.entry(p).or_default() += 1; }
    }
    println!("pieces {} avg len {:.2}  vocab-hit {:.1}%  miss {:.1}% (long {})  distinct miss {}  avg miss len {:.1}",
        pieces.len(), b.len() as f64 / pieces.len() as f64, 100.0 * hit as f64 / pieces.len() as f64,
        100.0 * miss as f64 / pieces.len() as f64, long, distinct_miss.len(), miss_bytes as f64 / miss.max(1) as f64);
    println!("len hist: {:?}", lens);
    // direct-mapped cache simulation for various sizes (approximate: hash by FxHash-ish)
    for bits in [13u32, 15, 16, 17] {
        let mut slots: Vec<Option<&[u8]>> = vec![None; 1 << bits];
        let (mut h, mut m) = (0, 0);
        for &(s, e) in &pieces {
            let p = &b[s..e];
            if p.len() > 16 || vocab.contains(p) { continue; }
            let mut x: u64 = 0xcbf29ce484222325; for &c in p { x = (x ^ c as u64).wrapping_mul(0x100000001b3); }
            let i = (x >> (64 - bits)) as usize;
            if slots[i] == Some(p) { h += 1 } else { m += 1; slots[i] = Some(p); }
        }
        println!("cache 2^{bits} ({} KiB): hit {:.1}% of misses", (1usize << bits) * 64 / 1024, 100.0 * h as f64 / (h + m).max(1) as f64);
    }
}
