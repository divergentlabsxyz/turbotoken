fn main() {
    let raw = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let text = std::str::from_utf8(&raw).unwrap();
    let tok = turbotoken::Tokenizer::gpt2();
    for pass in 0..4 {
        let t = std::time::Instant::now();
        let b = tok.encode_docs(text, "<|endoftext|>");
        eprintln!("pass {pass}: {:.0} MB/s {:?}", text.len() as f64 / t.elapsed().as_secs_f64() / 1e6, tok.cache_stats());
        drop(b);
    }
}
