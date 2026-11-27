//! Per-document and validation overhead of the docs API (warm cache).
use std::time::Instant;
fn best<F: FnMut() -> usize>(mut f: F) -> f64 {
    let mut b = f64::MAX;
    for _ in 0..7 { let t = Instant::now(); std::hint::black_box(f()); b = b.min(t.elapsed().as_secs_f64()); }
    b * 1e3
}
fn main() {
    let raw = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let tok = turbotoken::Tokenizer::gpt2();
    let text = std::str::from_utf8(&raw).unwrap();
    tok.encode_docs(text, "<|endoftext|>");
    let utf8 = best(|| std::str::from_utf8(&raw).unwrap().len());
    let memmem = best(|| memchr::memmem::find_iter(&raw, b"<|endoftext|>").count());
    let docs_bytes = best(|| tok.encode_docs_bytes(&raw, "<|endoftext|>").unwrap().len());
    let docs = best(|| tok.encode_docs(text, "<|endoftext|>").len());
    let whole = best(|| tok.encode_ordinary(text).len());
    let mut v = Vec::new();
    let whole_reuse = best(|| { v.clear(); tok.encode_ordinary_into(text, &mut v); v.len() });
    println!("ms: from_utf8 {utf8:.1} memmem {memmem:.1} | docs_bytes {docs_bytes:.1} docs {docs:.1} whole-text {whole:.1} whole-reuse {whole_reuse:.1}");
}
