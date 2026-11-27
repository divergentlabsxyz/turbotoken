//! cargo run --release --example prof -- <file> [seconds]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text = String::from_utf8_lossy(&std::fs::read(&args[1]).unwrap()).into_owned();
    let secs: f64 = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(5.0);
    let tok = turbotoken::Tokenizer::gpt2();
    let t = std::time::Instant::now();
    let mut n = 0usize;
    let mut bytes = 0usize;
    while t.elapsed().as_secs_f64() < secs {
        n += std::hint::black_box(tok.encode_ordinary(&text)).len();
        bytes += text.len();
    }
    eprintln!("{:.1} MB/s ({} tokens)", bytes as f64 / t.elapsed().as_secs_f64() / 1e6, n);
}
