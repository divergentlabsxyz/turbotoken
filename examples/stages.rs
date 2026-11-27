//! Per-stage single-thread throughput: pretokenize / +lookup / full encode.
use std::time::Instant;
fn best<F: FnMut() -> usize>(mut f: F, bytes: usize) -> f64 {
    let mut b = f64::MAX;
    for _ in 0..15 { let t = Instant::now(); std::hint::black_box(f()); b = b.min(t.elapsed().as_secs_f64()); }
    bytes as f64 / b / 1e6
}
fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let tok = if args.first().map(String::as_str) == Some("--deepseek") {
        args.remove(0);
        turbotoken::Tokenizer::deepseek_v3()
    } else {
        turbotoken::Tokenizer::gpt2()
    };
    for path in args {
        let raw = std::fs::read(&path).unwrap();
        let raw = &raw[..raw.len().min(20_000_000)];
        let text = String::from_utf8_lossy(raw).into_owned();
        let n = text.len();
        let a = best(|| tok.__scan(&text, 0), n);
        let b = best(|| tok.__scan(&text, 1), n);
        let s1 = best(|| tok.__stage(&text, 1), n);
        let s2 = best(|| tok.__stage(&text, 2), n);
        let c = best(|| tok.encode_ordinary(&text).len(), n);
        println!("   batched: (a) {s1:.0}  (a+b) {s2:.0}");
        let d = best(|| tok.count(&text), n);
        println!("{:<20} pretok {:>5.0} MB/s | +lookup {:>5.0} | encode {:>5.0} | count {:>5.0}", path.rsplit('/').next().unwrap(), a, b, c, d);
    }
}
