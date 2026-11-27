//! Corpus benchmark mirroring `gigatoken bench --doc-separator "<|endoftext|>"`:
//! the file is read into memory up front, then each timed pass validates UTF-8,
//! splits on the separator and encodes every document into one flat token
//! array plus offsets.
//!
//!   cargo run --release --example owt -- FILE [--passes N] [--single] [--dump PATH DOCS]
//!       [--tokenizer gpt2|deepseek_v3] [--sep SEPARATOR]
//!
//! Prints one JSON line per pass. Pass 0 is cold (fresh process, empty caches).
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let flag = |f: &str| args.iter().position(|a| a == f);
    let passes: usize = flag("--passes").map(|i| args[i + 1].parse().unwrap()).unwrap_or(3);
    let single = flag("--single").is_some();
    let raw = std::fs::read(path).unwrap();
    let sep = flag("--sep").map(|i| args[i + 1].as_str()).unwrap_or("<|endoftext|>");
    let tok = match flag("--tokenizer").map(|i| args[i + 1].as_str()) {
        None | Some("gpt2") => turbotoken::Tokenizer::gpt2(),
        Some("deepseek_v3") => turbotoken::Tokenizer::deepseek_v3(),
        Some(t) => panic!("unknown tokenizer {t}"),
    };
    let threads = if single { 1 } else { rayon::current_num_threads() };
    for pass in 0..passes {
        let t = Instant::now();
        // Raw bytes in, UTF-8 validated inside the timed region (like gigatoken,
        // which takes bytes).
        let b = if single { tok.encode_docs_bytes(&raw, sep) } else { tok.encode_docs_parallel_bytes(&raw, sep) }
            .expect("input must be UTF-8");
        let (ntok, ndocs, batch) = (b.tokens.len(), b.len(), Some(b));
        let secs = t.elapsed().as_secs_f64();
        println!(
            "{{\"lib\":\"turbotoken\",\"threads\":{threads},\"pass\":{pass},\"secs\":{secs:.4},\"mbs\":{:.1},\"tokens\":{ntok},\"docs\":{ndocs}}}",
            raw.len() as f64 / secs / 1e6
        );
        if let (Some(i), Some(b)) = (flag("--dump"), batch.as_ref()) {
            if pass == 0 {
                let n: usize = args[i + 2].parse().unwrap();
                let end = b.offsets[n.min(b.len())];
                let bytes: Vec<u8> = b.tokens[..end].iter().flat_map(|t| t.to_le_bytes()).collect();
                std::fs::write(&args[i + 1], bytes).unwrap();
            }
        }
        drop(batch);
        if flag("--release-mem").is_some() {
            // Return freed memory to the OS so the next pass faults fresh pages
            // (isolates page-fault cost from cache warm-up).
            #[cfg(target_os = "macos")]
            {
                unsafe extern "C" {
                    fn malloc_zone_pressure_relief(zone: *mut u8, goal: usize) -> usize;
                }
                unsafe { malloc_zone_pressure_relief(std::ptr::null_mut(), 0) };
            }
        }
    }
}
