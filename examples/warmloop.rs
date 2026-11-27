//! Endless warm single-thread encode of the docs API (for sampling profilers).
fn main() {
    let raw = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let iters: usize = std::env::args().nth(2).map(|s| s.parse().unwrap()).unwrap_or(100);
    let tok = turbotoken::Tokenizer::gpt2();
    for _ in 0..iters {
        std::hint::black_box(tok.encode_docs_bytes(&raw, "<|endoftext|>").unwrap());
    }
}
