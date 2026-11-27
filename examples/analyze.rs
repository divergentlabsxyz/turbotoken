use turbotoken::internals::*;
use std::collections::HashMap;
fn main() {
    let ranks = parse_tiktoken(R50K_BASE);
    let map: HashMap<Vec<u8>, u32> = ranks.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
    let rank_of = |b: &[u8]| map.get(b).copied();
    // 1. tokens whose own-bytes BPE is not themselves
    let mut unstable = vec![];
    for (i, t) in ranks.iter().enumerate() {
        if t.len() < 2 { continue; }
        let r = bpe_reference(&rank_of, t);
        if r != vec![i as u32] { unstable.push((i, String::from_utf8_lossy(t).to_string(), r)); }
    }
    println!("unstable tokens: {}", unstable.len());
    for u in unstable.iter().take(15) { println!("  {:?}", u); }
    // 2. joinable byte pairs
    let mut join = vec![false; 65536];
    for t in &ranks { for w in t.windows(2) { join[(w[0] as usize) << 8 | w[1] as usize] = true; } }
    println!("joinable pairs: {} / 65536", join.iter().filter(|&&b| b).count());
    // 3. fraction of splittable char boundaries in chinese text
    for f in ["data/wiki_zh.txt", "data/wiki_ja.txt", "data/wiki_ru.txt", "data/wiki_hi.txt"] {
        let s = std::fs::read_to_string(f).unwrap();
        let tok = turbotoken::Tokenizer::gpt2();
        let pieces = tok.pretokenize(&s);
        let (mut long, mut long_bytes, mut splits, mut subpieces_bytes) = (0, 0, 0, 0usize);
        let mut hist = HashMap::new();
        for &(a, b) in &pieces {
            let p = &s.as_bytes()[a..b];
            *hist.entry(p.len().min(64)).or_insert(0usize) += 1;
            if p.len() > 16 {
                long += 1; long_bytes += p.len();
                let mut last = 0;
                for i in 1..p.len() { if !join[(p[i-1] as usize) << 8 | p[i] as usize] { splits += 1; subpieces_bytes = subpieces_bytes.max(i - last); last = i; } }
            }
        }
        println!("{f}: pieces {} long(>16) {} long_bytes {:.1}% splits {} avg sub {:.1}B", pieces.len(), long, 100.0 * long_bytes as f64 / s.len() as f64, splits, long_bytes as f64 / (splits + long).max(1) as f64);
    }
}
