//! Cold vs warm single-thread encode over the same text (thread-local cache persists).
use std::time::Instant;
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let mb: usize = std::env::args().nth(2).map(|s| s.parse().unwrap()).unwrap_or(50);
    let raw = std::fs::read(&path).unwrap();
    let raw = &raw[..raw.len().min(mb << 20)];
    let text = String::from_utf8_lossy(raw).into_owned();
    let tok = turbotoken::Tokenizer::gpt2();
    for pass in 0..4 {
        let t = Instant::now();
        let n = tok.encode_ordinary(&text).len();
        let dt = t.elapsed().as_secs_f64();
        println!("pass {pass}: {:.0} MB/s ({n} tokens)", text.len() as f64 / dt / 1e6);
    }
    println!("lookup-only: {:.0} MB/s", {
        let t = Instant::now();
        std::hint::black_box(tok.__scan(&text, 1));
        text.len() as f64 / t.elapsed().as_secs_f64() / 1e6
    });
}
