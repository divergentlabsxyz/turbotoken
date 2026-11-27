//! A/B microbenchmark of BPE variants on real vocab-miss pieces.
use std::collections::HashSet;
use turbotoken::internals::SMALL_MAX;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text = String::from_utf8_lossy(&std::fs::read(&args[1]).unwrap()).into_owned();
    let tok = turbotoken::Tokenizer::gpt2();
    let ranks = turbotoken::internals::parse_tiktoken(turbotoken::internals::R50K_BASE);
    let vocab: HashSet<&[u8]> = ranks.iter().map(|v| v.as_slice()).collect();
    let b = text.as_bytes();
    let pieces: Vec<&[u8]> = tok.pretokenize(&text).into_iter().map(|(s, e)| &b[s..e])
        .filter(|p| p.len() >= 2 && p.len() <= 16 && !vocab.contains(p)).collect();
    let pieces: Vec<&[u8]> = if let Ok(k) = std::env::var("SUBSET") {
        let k: usize = k.parse().unwrap();
        let mut seen = HashSet::new();
        let uniq: Vec<&[u8]> = pieces.iter().copied().filter(|p| seen.insert(*p)).take(k).collect();
        (0..pieces.len()).map(|i| uniq[i % uniq.len()]).collect()
    } else if std::env::var_os("UNIQ").is_some() {
        let mut seen = HashSet::new();
        pieces.iter().copied().filter(|p| seen.insert(*p)).collect()
    } else { pieces };
    let nbytes: usize = pieces.iter().map(|p| p.len()).sum();
    println!("{} miss pieces, avg {:.1} B; {} pairs", pieces.len(), nbytes as f64 / pieces.len() as f64, tok.n_pairs());
    let mut toks = [0u32; SMALL_MAX];
    let mut rk = [0u32; SMALL_MAX];
    // verify
    for p in &pieces {
        let a = tok.__bpe_variant(p, 0, &mut toks, &mut rk); let ta = toks[..a].to_vec();
        let c = tok.__bpe_variant(p, 1, &mut toks, &mut rk);
        assert_eq!(&toks[..c], &ta[..]);
    }
    let variants: Vec<u8> = args[2..].iter().map(|s| s.parse().unwrap()).collect();
    for round in 0..5 {
        for &v in &variants {
            let t = std::time::Instant::now();
            let mut acc = 0;
            for p in &pieces { acc += tok.__bpe_variant(p, v, &mut toks, &mut rk); }
            std::hint::black_box(acc);
            let dt = t.elapsed();
            println!("round {round} v{v}: {:.1} ns/piece", dt.as_nanos() as f64 / pieces.len() as f64);
        }
    }
}
