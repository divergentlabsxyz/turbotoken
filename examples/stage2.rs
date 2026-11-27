use std::time::Instant;
fn main() {
    let tok = turbotoken::Tokenizer::gpt2();
    let raw = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let text = String::from_utf8_lossy(&raw[..raw.len().min(20 << 20)]).into_owned();
    let t = |label: &str, f: &dyn Fn() -> usize| {
        let s = Instant::now();
        let r = std::hint::black_box(f());
        println!("{label}: {:.0} MB/s ({r})", text.len() as f64 / s.elapsed().as_secs_f64() / 1e6);
    };
    for _ in 0..2 { t("stage1", &|| tok.__stage(&text, 1)); }
    for _ in 0..2 { t("stage2", &|| tok.__stage(&text, 2)); }
    for _ in 0..2 { t("encode", &|| tok.encode_ordinary(&text).len()); }
    for _ in 0..2 { t("stage2", &|| tok.__stage(&text, 2)); }
}
