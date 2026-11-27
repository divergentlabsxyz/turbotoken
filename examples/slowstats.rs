use std::sync::atomic::Ordering::Relaxed;
use turbotoken::internals::SLOW_STATS;
fn main() {
    let tok = turbotoken::Tokenizer::gpt2();
    for path in std::env::args().skip(1) {
        let raw = std::fs::read(&path).unwrap();
        let mb: usize = std::env::var("MB").ok().and_then(|v| v.parse().ok()).unwrap_or(20); let text = String::from_utf8_lossy(&raw[..raw.len().min(mb << 20)]).into_owned();
        let npieces = tok.pretokenize(&text).len();
        for pass in 0..2 {
            for s in &SLOW_STATS { s.store(0, Relaxed); }
            let n = tok.encode_ordinary(&text).len();
            let g = |i: usize| SLOW_STATS[i].load(Relaxed);
            println!("{path} pass {pass}: pieces {npieces} tokens {n} slow {} ({:.2}%) long {} displaced-hit {} uncacheable {} cache {:?}",
                g(0), 100.0 * g(0) as f64 / npieces as f64, g(1), g(2), g(3), tok.cache_stats());
        }
    }
}
