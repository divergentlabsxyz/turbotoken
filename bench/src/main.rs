//! Throughput benchmark: turbotoken vs tiktoken-rs vs bpe-openai vs HF tokenizers,
//! all on the GPT-2 (r50k_base) vocabulary. Every competitor's output is
//! checked token-for-token against turbotoken.
//!
//! Usage: turbotoken-bench [--quick] [--only NAME[,NAME..]] [--corpus NAME[,NAME..]] [--no-mt]

use rayon::prelude::*;
use std::time::{Duration, Instant};

type EncFn<'a> = Box<dyn Fn(&str) -> Vec<u32> + Sync + 'a>;

struct Contender<'a> {
    name: &'static str,
    enc: EncFn<'a>,
    /// Max bytes to feed in single-thread runs (slow tokenizers get a prefix).
    st_limit: usize,
}

fn load(name: &str) -> Option<String> {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../data");
    let b = std::fs::read(format!("{dir}/{name}")).ok()?;
    Some(String::from_utf8_lossy(&b).into_owned())
}

fn prefix(s: &str, n: usize) -> &str {
    if n >= s.len() {
        return s;
    }
    let mut n = n;
    while !s.is_char_boundary(n) {
        n -= 1;
    }
    &s[..n]
}

/// Best-of throughput in MB/s, running for at least `min_time`.
fn measure(f: &dyn Fn() -> usize, bytes: usize, min_time: Duration, min_iters: usize) -> (f64, usize) {
    let mut best = f64::MAX;
    let mut n = 0;
    let start = Instant::now();
    let mut out = 0;
    while n < min_iters || start.elapsed() < min_time {
        let t = Instant::now();
        out = std::hint::black_box(f());
        best = best.min(t.elapsed().as_secs_f64());
        n += 1;
        if n >= 50 {
            break;
        }
    }
    (bytes as f64 / best / 1e6, out)
}

fn split_docs(text: &str, doc_bytes: usize) -> Vec<&str> {
    let mut docs = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let mut cut = doc_bytes.min(rest.len());
        while !rest.is_char_boundary(cut) {
            cut += 1;
        }
        // Prefer cutting after a newline so documents look natural.
        if cut < rest.len() {
            if let Some(nl) = rest[..cut].rfind('\n') {
                if nl > doc_bytes / 2 {
                    cut = nl + 1;
                }
            }
        }
        docs.push(&rest[..cut]);
        rest = &rest[cut..];
    }
    docs
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let quick = args.iter().any(|a| a == "--quick");
    let no_mt = args.iter().any(|a| a == "--no-mt");
    let list_arg = |flag: &str| -> Option<Vec<String>> {
        args.iter()
            .position(|a| a == flag)
            .map(|i| args[i + 1].split(',').map(|s| s.to_string()).collect())
    };
    let only = list_arg("--only");
    let corpus_filter = list_arg("--corpus");
    let min_time = Duration::from_millis(if quick { 300 } else { 1500 });

    let turbo = turbotoken::Tokenizer::gpt2();
    eprintln!(
        "turbotoken backend: {}  vocab: {}  pairs: {}  piece table: {} KiB",
        turbo.backend().name(),
        turbo.vocab_size(),
        turbo.n_pairs(),
        turbo.piece_table_bytes() / 1024
    );

    let t0 = Instant::now();
    let tiktoken = tiktoken_rs::r50k_base().unwrap();
    eprintln!("tiktoken-rs init {:?}", t0.elapsed());

    let t0 = Instant::now();
    let bpe_tok = {
        use bpe::byte_pair_encoding::{BytePairEncoding, find_hash_factor_for_dictionary, read_tiktoken};
        let data = std::str::from_utf8(turbotoken::internals::R50K_BASE).unwrap();
        let tokens = read_tiktoken(data).unwrap();
        let hf = find_hash_factor_for_dictionary(tokens.clone());
        let bpe = BytePairEncoding::from_dictionary(tokens, Some(hf));
        // r50k pattern as shipped in bpe-openai 0.1 (lookahead emulated).
        let pat1 = "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+$";
        bpe_openai::Tokenizer::new_lookahead(bpe, &[(pat1, false), ("\\s+\\s", true), ("\\s+", false)], false).unwrap()
    };
    eprintln!("bpe-openai init {:?}", t0.elapsed());

    let t0 = Instant::now();
    let hf = tokenizers::Tokenizer::from_file(concat!(env!("CARGO_MANIFEST_DIR"), "/../data/gpt2-tokenizer.json")).unwrap();
    eprintln!("hf tokenizers init {:?}", t0.elapsed());

    let contenders: Vec<Contender> = vec![
        Contender { name: "turbotoken", enc: Box::new(|s| turbo.encode_ordinary(s)), st_limit: usize::MAX },
        Contender { name: "tiktoken-rs", enc: Box::new(|s| tiktoken.encode_ordinary(s)), st_limit: 24 << 20 },
        Contender { name: "bpe-openai", enc: Box::new(|s| bpe_tok.encode(s)), st_limit: 24 << 20 },
        Contender {
            name: "hf-tokenizers",
            enc: Box::new(|s| hf.encode_fast(s, false).unwrap().get_ids().to_vec()),
            st_limit: 8 << 20,
        },
    ];
    let contenders: Vec<&Contender> = contenders
        .iter()
        .filter(|c| only.as_ref().is_none_or(|o| o.iter().any(|n| n == c.name)))
        .collect();

    let corpora: Vec<(&str, String)> = [
        ("enwik8", "enwik8"),
        ("shakespeare", "shakespeare.txt"),
        ("code", "code.txt"),
        ("multilingual", "multilingual.txt"),
        ("chinese", "wiki_zh.txt"),
    ]
    .into_iter()
    .filter(|(n, _)| corpus_filter.as_ref().is_none_or(|o| o.iter().any(|x| x == n)))
    .filter_map(|(n, f)| load(f).map(|t| (n, t)))
    .collect();

    println!("\n## Single-thread throughput (MB/s, best of runs; ✓ = identical tokens to turbotoken)\n");
    print!("| corpus | size |");
    for c in &contenders {
        print!(" {} |", c.name);
    }
    println!(" speedup vs best other |");
    print!("|---|---|");
    for _ in &contenders {
        print!("---|");
    }
    println!("---|");
    for (cname, text) in &corpora {
        let st_text = prefix(text, if quick { 8 << 20 } else { 32 << 20 });
        print!("| {cname} | {:.1} MB |", st_text.len() as f64 / 1e6);
        let mut results = vec![];
        let reference_cache: std::cell::RefCell<std::collections::HashMap<usize, Vec<u32>>> = Default::default();
        for c in &contenders {
            let t = prefix(st_text, c.st_limit);
            let want = reference_cache
                .borrow_mut()
                .entry(t.len())
                .or_insert_with(|| turbo.encode_ordinary(t))
                .clone();
            let got = (c.enc)(t);
            let ok = got == want;
            let (mbs, _) = measure(&|| (c.enc)(t).len(), t.len(), min_time, 2);
            results.push((c.name, mbs));
            print!(" {mbs:.1}{} |", if ok { " ✓" } else { " ✗MISMATCH" });
            use std::io::Write;
            std::io::stdout().flush().ok();
        }
        let ours = results.iter().find(|r| r.0 == "turbotoken").map(|r| r.1);
        let best_other = results.iter().filter(|r| r.0 != "turbotoken").map(|r| r.1).fold(0.0, f64::max);
        match ours {
            Some(o) if best_other > 0.0 => println!(" {:.1}x |", o / best_other),
            _ => println!(" - |"),
        }
    }

    if no_mt {
        return;
    }
    let threads = rayon::current_num_threads();
    println!("\n## Multi-thread throughput, {threads} threads (MB/s)\n");
    println!("Batch = corpus split into ~64 KiB documents, encoded with rayon `par_iter` (same harness for all).");
    println!("Big = one huge string; turbotoken uses `encode_ordinary_parallel` (safe-split chunking).\n");
    print!("| corpus | mode |");
    for c in &contenders {
        print!(" {} |", c.name);
    }
    println!();
    print!("|---|---|");
    for _ in &contenders {
        print!("---|");
    }
    println!();
    for (cname, text) in &corpora {
        let docs = split_docs(text, 64 * 1024);
        print!("| {cname} | batch |");
        for c in &contenders {
            let (mbs, _) = measure(
                &|| docs.par_iter().map(|d| (c.enc)(d).len()).sum::<usize>(),
                text.len(),
                min_time,
                2,
            );
            print!(" {mbs:.0} |");
            use std::io::Write;
            std::io::stdout().flush().ok();
        }
        println!();
        if contenders.iter().any(|c| c.name == "turbotoken") {
            print!("| {cname} | big |");
            let want = turbo.encode_ordinary(text);
            assert_eq!(turbo.encode_ordinary_parallel(text), want, "parallel mismatch");
            let (mbs, _) = measure(&|| turbo.encode_ordinary_parallel(text).len(), text.len(), min_time, 3);
            for c in &contenders {
                if c.name == "turbotoken" {
                    print!(" {mbs:.0} |");
                } else {
                    print!(" - |");
                }
            }
            println!();
        }
    }
}
