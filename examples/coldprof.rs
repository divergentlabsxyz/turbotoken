//! Repeated cold passes: a fresh tokenizer (empty cache) per iteration.
fn main() {
    let raw = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let iters: usize = std::env::args().nth(2).map(|s| s.parse().unwrap()).unwrap_or(20);
    for i in 0..iters {
        let tok = turbotoken::Tokenizer::new_gpt2();
        let t = std::time::Instant::now();
        let b = if std::env::var_os("SINGLE").is_some() {
            tok.encode_docs_bytes(&raw, "<|endoftext|>").unwrap()
        } else {
            tok.encode_docs_parallel_bytes(&raw, "<|endoftext|>").unwrap()
        };
        let dt = t.elapsed();
        if i % 5 == 0 {
            eprintln!("iter {i}: {:.0} MB/s cache {:?}", raw.len() as f64 / dt.as_secs_f64() / 1e6, tok.cache_stats());
        }
        drop(b);
    }
}
