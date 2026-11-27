//! Correctness: everything is checked against independent oracles
//!   * the pre-tokenizer against `fancy-regex` running the real GPT-2 pattern,
//!   * full encodings against `tiktoken-rs` (a vendored copy of tiktoken's core),
//!   * every SIMD backend available on this machine against every other.

use turbotoken::reference::pretokenize_reference;
use turbotoken::{Backend, Tokenizer};

const GPT2_PAT: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
const TIKTOKEN_PAT: &str = r"'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s";

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Characters chosen to hit every branch of the pattern and every UTF-8 width,
/// including multi-byte whitespace, combining marks, non-ASCII digits/letters.
const ALPHABET: &[&str] = &[
    "a", "b", "e", "l", "r", "s", "t", "v", "d", "m", "x", "Z", "Q", " ", " ", " ", " ", " ", "  ", "\n", "\n\n",
    "\t", "\r\n", "\x0B", "\x0C", "'", "'", "'s", "'t", "'re", "'ve", "'ll", "'d", "'m", "'S", "0", "7", "42",
    ".", ",", "!", "?", "-", "\"", "(", ")", "<", ">", "#", "_", "/", "\\", "\0", "\x01", "é", "ñ", "ß", "ж",
    "Ж", "中", "文", "日本", "한", "ع", "α", "Ω", "٣", "５", "½", "Ⅻ", "²", "\u{00A0}", "\u{3000}", "\u{2028}",
    "\u{2029}", "\u{0085}", "\u{1680}", "\u{2003}", "\u{202F}", "\u{205F}", "\u{0301}", "\u{200B}", "\u{FEFF}",
    "😀", "👍🏽", "𝔸", "𐍈", "—", "“", "”", "€", "©", "\u{FFFD}", "ﬁ", "ǅ", "ʰ", "々",
];

fn random_string(rng: &mut Rng, max_tokens: usize) -> String {
    let n = rng.below(max_tokens + 1);
    let mut s = String::new();
    // Bias some strings toward one character family to create long runs.
    let mode = rng.below(6);
    for _ in 0..n {
        let pick = match mode {
            0 => ALPHABET[rng.below(13)],                       // letters
            1 => ALPHABET[13 + rng.below(12)],                  // whitespace heavy
            2 => ALPHABET[54 + rng.below(ALPHABET.len() - 54)], // non-ASCII heavy
            _ => ALPHABET[rng.below(ALPHABET.len())],
        };
        s.push_str(pick);
    }
    s
}

fn corpora() -> Vec<(String, String)> {
    let mut v = Vec::new();
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/data");
    for (name, limit) in [
        ("shakespeare.txt", usize::MAX),
        ("multilingual.txt", usize::MAX),
        ("enwik8", 8 << 20),
    ] {
        if let Ok(bytes) = std::fs::read(format!("{dir}/{name}")) {
            let mut b = &bytes[..bytes.len().min(limit)];
            while std::str::from_utf8(b).is_err() {
                b = &b[..b.len() - 1];
            }
            v.push((name.to_string(), String::from_utf8(b.to_vec()).unwrap()));
        }
    }
    assert!(v.len() == 3 || std::env::var("TURBOTOKEN_NO_CORPORA").is_ok(), "corpora missing from {dir}");
    for (n, t) in &v {
        eprintln!("corpus {n}: {} bytes", t.len());
    }
    v
}

fn regex_pieces(re: &fancy_regex::Regex, s: &str) -> Vec<(usize, usize)> {
    re.find_iter(s).map(|m| m.unwrap()).map(|m| (m.start(), m.end())).collect()
}

fn backends() -> Vec<Backend> {
    [Backend::Scalar, Backend::Neon, Backend::Avx2, Backend::Avx512]
        .into_iter()
        .filter(|b| b.supported())
        .collect()
}

fn first_diff<T: PartialEq + std::fmt::Debug>(a: &[T], b: &[T]) -> String {
    let i = a.iter().zip(b).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
    format!(
        "first diff at {i}: got {:?} expected {:?} (lens {} vs {})",
        &a[i.saturating_sub(2)..(i + 3).min(a.len())],
        &b[i.saturating_sub(2)..(i + 3).min(b.len())],
        a.len(),
        b.len()
    )
}

#[test]
fn reference_pretokenizer_matches_regex() {
    let re1 = fancy_regex::Regex::new(GPT2_PAT).unwrap();
    let re2 = fancy_regex::Regex::new(TIKTOKEN_PAT).unwrap();
    let mut rng = Rng(0xDEADBEEF);
    for _ in 0..30000 {
        let s = random_string(&mut rng, 40);
        let want = regex_pieces(&re1, &s);
        assert_eq!(regex_pieces(&re2, &s), want, "patterns disagree on {s:?}");
        assert_eq!(pretokenize_reference(&s), want, "reference wrong on {s:?}");
    }
    for (name, text) in corpora() {
        let t = &text[..text.len().min(2 << 20)];
        let t = &t[..(0..=t.len()).rev().find(|&i| t.is_char_boundary(i)).unwrap()];
        let want = regex_pieces(&re1, t);
        let got = pretokenize_reference(t);
        assert!(got == want, "{name}: {}", first_diff(&got, &want));
    }
}

#[test]
fn simd_pretokenizer_matches_reference() {
    for be in backends() {
        let tok = Tokenizer::new_gpt2().with_backend(be);
        let mut rng = Rng(0x1234567);
        for i in 0..60000 {
            // Long enough to cross several 64-byte blocks.
            let s = random_string(&mut rng, if i % 4 == 0 { 400 } else { 90 });
            let want = pretokenize_reference(&s);
            let got = tok.pretokenize(&s);
            assert!(got == want, "{be:?} on {s:?}: {}", first_diff(&got, &want));
        }
        for (name, text) in corpora() {
            let want = pretokenize_reference(&text);
            let got = tok.pretokenize(&text);
            assert!(got == want, "{be:?} {name}: {}", first_diff(&got, &want));
        }
    }
}

#[test]
fn encode_matches_tiktoken_random() {
    let tt = tiktoken_rs::r50k_base().unwrap();
    for be in backends() {
        let tok = Tokenizer::new_gpt2().with_backend(be);
        let mut rng = Rng(0xABCDEF);
        for i in 0..40000 {
            let s = random_string(&mut rng, if i % 8 == 0 { 600 } else { 60 });
            let want = tt.encode_ordinary(&s);
            let got = tok.encode_ordinary(&s);
            assert!(got == want, "{be:?} on {s:?}: {}", first_diff(&got, &want));
            assert_eq!(tok.count(&s), want.len());
            assert_eq!(tok.decode_bytes(&got), s.as_bytes());
        }
    }
}

#[test]
fn encode_matches_tiktoken_corpora() {
    let tt = tiktoken_rs::r50k_base().unwrap();
    for (name, text) in corpora() {
        let want = tt.encode_ordinary(&text);
        for be in backends() {
            let tok = Tokenizer::new_gpt2().with_backend(be);
            let got = tok.encode_ordinary(&text);
            assert!(got == want, "{be:?} {name}: {}", first_diff(&got, &want));
            assert_eq!(tok.decode_bytes(&got), text.as_bytes(), "{name} roundtrip");
        }
        let par = Tokenizer::gpt2().encode_ordinary_parallel(&text);
        assert!(par == want, "parallel {name}: {}", first_diff(&par, &want));
        assert_eq!(Tokenizer::gpt2().count_parallel(&text), want.len());
    }
}

#[test]
fn every_token_roundtrips() {
    // Each vocab entry, encoded on its own (when valid UTF-8), must match tiktoken.
    let tt = tiktoken_rs::r50k_base().unwrap();
    let tok = Tokenizer::gpt2();
    for id in 0..50256u32 {
        if let Ok(s) = std::str::from_utf8(tok.token_bytes(id)) {
            assert_eq!(tok.encode_ordinary(s), tt.encode_ordinary(s), "token {id} {s:?}");
            // And glued to neighbours.
            let s2 = format!("x{s}{s} {s}");
            assert_eq!(tok.encode_ordinary(&s2), tt.encode_ordinary(&s2), "{s2:?}");
        }
    }
}

#[test]
fn long_pieces_and_pathological_inputs() {
    let tt = tiktoken_rs::r50k_base().unwrap();
    let tok = Tokenizer::gpt2();
    let cases = [
        " ".repeat(5000),
        "a".repeat(10000),
        "ab".repeat(3000),
        "\n".repeat(777),
        " \n".repeat(500),
        "1234567890".repeat(300),
        "中文".repeat(2000),
        "!@#$%^&*()".repeat(400),
        "\u{3000}".repeat(300) + "x",
        "x".to_string() + &"\u{00A0}".repeat(65) + "y",
        "'s".repeat(1000),
        "'".repeat(1000),
        "😀".repeat(1000),
        "a\u{0301}".repeat(1000),
        String::new(),
        " ".into(),
        "'".into(),
        "'s".into(),
        "\n".into(),
    ];
    for s in &cases {
        assert_eq!(tok.encode_ordinary(s), tt.encode_ordinary(s), "{:?}", &s[..s.len().min(40)]);
        assert_eq!(tok.decode_bytes(&tok.encode_ordinary(s)), s.as_bytes());
    }
    // Pathological piece every 64-byte offset to exercise straddling.
    for off in 0..70 {
        for mid in ["\u{3000}", "\u{00A0}", "\u{2028}", "'ll", "'s", "中", "😀", " x", "  x"] {
            let s = format!("{}{mid}{}", "a ".repeat(off / 2) + &"b".repeat(off % 2), "c d");
            assert_eq!(tok.encode_ordinary(&s), tt.encode_ordinary(&s), "{s:?}");
            assert_eq!(tok.pretokenize(&s), pretokenize_reference(&s), "{s:?}");
        }
    }
}

#[test]
fn special_tokens() {
    let tt = tiktoken_rs::r50k_base().unwrap();
    let tok = Tokenizer::gpt2();
    for s in ["hello<|endoftext|>world", "<|endoftext|>", "a <|endoftext|><|endoftext|> b<|endof", "<|x|>"] {
        assert_eq!(tok.encode_with_special(s), tt.encode_with_special_tokens(s), "{s:?}");
    }
    assert_eq!(tok.decode(&[50256]), "<|endoftext|>");
}

#[test]
fn bpe_engines_agree() {
    use turbotoken::internals::*;
    let ranks = parse_tiktoken(R50K_BASE);
    let map: std::collections::HashMap<Vec<u8>, u32> =
        ranks.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
    let rank_of = |b: &[u8]| map.get(b).copied();
    let tok = Tokenizer::gpt2();
    let mut rng = Rng(42);
    let tt = tiktoken_rs::r50k_base().unwrap();
    // Random byte strings drawn from token fragments: compare full encode of
    // single pieces (letters only) with the byte-level reference BPE.
    for _ in 0..20000 {
        let mut s = String::new();
        for _ in 0..1 + rng.below(12) {
            let t = &ranks[rng.below(ranks.len())];
            if let Ok(x) = std::str::from_utf8(t) {
                s.extend(x.chars().filter(|c| c.is_alphabetic()));
            }
        }
        if s.is_empty() {
            continue;
        }
        let want = bpe_reference(&rank_of, s.as_bytes());
        let ours = tok.encode_ordinary(&s);
        if pretokenize_reference(&s).len() == 1 && map.get(s.as_bytes()).is_none() {
            assert_eq!(ours, want, "{s:?}");
        }
        assert_eq!(ours, tt.encode_ordinary(&s), "{s:?}");
    }
}

#[test]
fn every_safe_split_point_is_exact() {
    use turbotoken::internals::find_split;
    let tok = Tokenizer::gpt2();
    let tt = tiktoken_rs::r50k_base().unwrap();
    let mut rng = Rng(0x5EED);
    let mut checked = 0usize;
    for _ in 0..4000 {
        let s = random_string(&mut rng, 50);
        let b = s.as_bytes();
        let want = tt.encode_ordinary(&s);
        let mut from = 0;
        while let Some(p) = find_split(b, from, b.len()) {
            let mut got = tok.encode_ordinary(&s[..p]);
            got.extend(tok.encode_ordinary(&s[p..]));
            assert_eq!(got, want, "split at {p} of {s:?}");
            checked += 1;
            from = p + 1;
        }
    }
    assert!(checked > 10000, "only {checked} split points exercised");
}

#[test]
fn encode_docs_parallel_matches_split() {
    let tok = Tokenizer::gpt2();
    let sep = "<|endoftext|>";
    let mut rng = Rng(77);
    let mut cases: Vec<String> = vec![
        String::new(),
        sep.to_string(),
        format!("{sep}{sep}"),
        format!("a{sep}"),
        format!("{sep}b"),
        format!("x{sep}y{sep}z"),
    ];
    // A large corpus so it is cut into many chunks, with empty docs, docs that
    // contain '<' and near-miss separators.
    let mut big = String::new();
    for i in 0..30000 {
        if i % 97 == 0 {
            big.push_str(sep);
        }
        big.push_str(&random_string(&mut rng, 40));
        big.push_str(if i % 5 == 0 { "<|endoftex" } else { " the " });
        big.push_str(sep);
    }
    cases.push(big.clone());
    cases.push(big[..big.len() - sep.len()].to_string());
    for text in &cases {
        let got = tok.encode_docs_parallel(text, sep);
        let want: Vec<Vec<u32>> = text.split(sep).map(|d| tok.encode_ordinary(d)).collect();
        assert_eq!(got.len(), want.len(), "doc count for text of len {}", text.len());
        for (i, w) in want.iter().enumerate() {
            assert_eq!(got.doc(i), &w[..], "doc {i}");
        }
        assert_eq!(got.tokens.len(), want.iter().map(|w| w.len()).sum::<usize>());
    }
}

#[test]
fn encode_docs_bytes_validates_utf8() {
    let tok = Tokenizer::gpt2();
    let sep = "<|endoftext|>";
    let mut rng = Rng(91);
    let mut big = String::new();
    for _ in 0..20000 {
        big.push_str(&random_string(&mut rng, 40));
        big.push_str(sep);
    }
    // Valid input: same result as the &str APIs.
    let a = tok.encode_docs_bytes(big.as_bytes(), sep).unwrap();
    let b = tok.encode_docs(&big, sep);
    assert_eq!((a.tokens, a.offsets), (b.tokens.clone(), b.offsets.clone()));
    let c = tok.encode_docs_parallel_bytes(big.as_bytes(), sep).unwrap();
    assert_eq!((c.tokens, c.offsets), (b.tokens, b.offsets));
    // Invalid bytes at various places, including inside a separator's
    // neighbourhood and in the last document: the error matches std's.
    let n = big.len();
    for &pos in &[0, 1, n / 3, n / 2 + 7, n - sep.len() - 1, n - 1] {
        for bad in [&[0xFFu8][..], &[0xC3], &[0xE2, 0x82], &[0x80]] {
            let mut v = big.as_bytes().to_vec();
            v.splice(pos..pos, bad.iter().copied());
            let want = std::str::from_utf8(&v).unwrap_err();
            let e1 = tok.encode_docs_bytes(&v, sep).unwrap_err();
            let e2 = tok.encode_docs_parallel_bytes(&v, sep).unwrap_err();
            assert_eq!(e1, want, "seq, pos {pos} bad {bad:?}");
            assert_eq!(e2, want, "par, pos {pos} bad {bad:?}");
        }
    }
}

#[test]
fn fused_utf8_validation_matches_std() {
    // Random byte soup biased towards (in)valid multi-byte sequences, sized
    // to straddle 64-byte block boundaries; the pre-tokenizer's built-in
    // validation must agree with std exactly.
    let tok = Tokenizer::gpt2();
    let mut rng = Rng(1234);
    let atoms: &[&[u8]] = &[
        b"a", b" ", b"\n", b"'s", b"7", "é".as_bytes(), "€".as_bytes(), "😀".as_bytes(), "\u{2003}".as_bytes(),
        &[0x80], &[0xBF], &[0xC0, 0x80], &[0xC1, 0xBF], &[0xC2], &[0xE0, 0x80, 0x80], &[0xE0, 0xA0],
        &[0xED, 0xA0, 0x80], &[0xEF, 0xBF, 0xBF], &[0xF0, 0x8F, 0xBF, 0xBF], &[0xF4, 0x90, 0x80, 0x80],
        &[0xF4, 0x8F, 0xBF, 0xBF], &[0xF5, 0x80, 0x80, 0x80], &[0xFF], &[0xE2, 0x82],
    ];
    let mut checked = 0;
    for case in 0..20000 {
        let len = 1 + (rng.next() % 300) as usize;
        let mut v = Vec::new();
        // Mostly-valid prefixes make the invalid byte land anywhere in a block.
        let valid_only = case % 3 == 0;
        while v.len() < len {
            let a = atoms[(rng.next() % atoms.len() as u64) as usize];
            if valid_only && std::str::from_utf8(a).is_err() {
                continue;
            }
            if case % 2 == 0 && rng.next() % 4 != 0 {
                v.push(b'a' + (rng.next() % 26) as u8);
            } else {
                v.extend_from_slice(a);
            }
        }
        let want = std::str::from_utf8(&v);
        let got = tok.encode_docs_bytes(&v, "<|endoftext|>");
        match (want, got) {
            (Ok(s), Ok(b)) => {
                assert_eq!(b.tokens, tok.encode_ordinary(s), "case {case}");
                checked += 1;
            }
            (Err(e), Err(g)) => assert_eq!(e, g, "case {case}: {v:?}"),
            (w, g) => panic!("case {case}: std {:?} vs ours {:?} for {v:?}", w.is_ok(), g.is_ok()),
        }
    }
    assert!(checked > 1000);
}
