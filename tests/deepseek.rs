//! DeepSeek-V3 correctness, against independent oracles:
//!   * the reference pre-tokenizer against `fancy-regex` running the three
//!     real split patterns in sequence,
//!   * the bit-parallel pre-tokenizer (every backend on this machine) and its
//!     per-character rules against the reference,
//!   * full encodings against a naive Hugging Face BPE (listed merges only,
//!     lowest rank first) over the reference pieces.
//!
//! Hugging Face `tokenizers` itself is compared in `python/tests`.

use std::collections::HashMap;

use turbotoken::internals::{BpeFile, DEEPSEEK_V3, deepseek_pretokenize_rules, parse_bpe};
use turbotoken::reference::pretokenize_deepseek_reference;
use turbotoken::{Backend, Tokenizer};

const STEP1: &str = r"\p{N}{1,3}";
const STEP2: &str = r"[一-龥぀-ゟ゠-ヿ]+";
const STEP3: &str = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";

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

/// Every class and boundary the pattern distinguishes: ASCII and non-ASCII
/// letters, marks (including a kana-range one), digits of all kinds, CJK and
/// kana (and CJK-like characters outside the `K` ranges), ASCII and other
/// punctuation/symbols, every whitespace, `\r\n`, controls, format and
/// private-use and unassigned code points, and every UTF-8 width.
const ALPHABET: &[&str] = &[
    // 0..13: ASCII letters, apostrophe forms
    "a", "b", "e", "s", "t", "x", "Z", "Q", "'", "'s", "'t", "'re", "'ll",
    // 13..28: whitespace and newlines
    " ", " ", " ", "  ", "\n", "\n", "\n\n", "\r", "\r\n", "\t", "\x0B", "\x0C", "\u{00A0}", "\u{3000}", "\u{2028}",
    // 28..: everything else
    "\u{0085}", "\u{1680}", "\u{2003}", "0", "7", "42", "123", "9999", "٣", "５", "½", "Ⅻ", "²", ".", ",", "!", "?", "-",
    "\"", "(", ")", "<", ">", "#", "_", "/", "\\", "`", "~", "$", "+", "=", "|", "\0", "\x01", "\x1F", "\x7F", "é",
    "ñ", "ß", "ж", "Ж", "α", "Ω", "ع", "한", "中", "文", "日本", "語", "一", "龥", "龦", "㐀", "々", "〇", "あ", "が",
    "ア", "ー", "ゟ", "゠", "ヿ", "ㇰ", "ｱ", "\u{3099}", "\u{0301}", "\u{0300}\u{0301}", "\u{200B}", "\u{200D}",
    "\u{FEFF}", "\u{E000}", "\u{0378}", "\u{10FFFF}", "😀", "👍🏽", "𝔸", "𐍈", "𠀀", "—", "“", "”", "€", "©", "™",
    "\u{FFFD}", "ﬁ", "ǅ", "ʰ", "、", "。", "「", "」", "！", "，",
];

fn random_string(rng: &mut Rng, max_tokens: usize) -> String {
    let n = rng.below(max_tokens + 1);
    let mut s = String::new();
    let mode = rng.below(8);
    for _ in 0..n {
        let pick = match mode {
            0 => ALPHABET[rng.below(13)],
            1 => ALPHABET[13 + rng.below(15)],
            2 => ALPHABET[28 + rng.below(ALPHABET.len() - 28)],
            3 => ["中", "文", "あ", "ア", "1", " ", "é", "\u{3099}", "、"][rng.below(9)],
            4 => ["'", "a", "é", " ", "\n", ".", "\r", "\x01", "1"][rng.below(9)],
            _ => ALPHABET[rng.below(ALPHABET.len())],
        };
        s.push_str(pick);
    }
    s
}

fn corpora() -> Vec<(String, String)> {
    let mut v = Vec::new();
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/data");
    for (name, limit) in [("shakespeare.txt", usize::MAX), ("multilingual.txt", usize::MAX), ("enwik8", 4 << 20)] {
        if let Ok(bytes) = std::fs::read(format!("{dir}/{name}")) {
            let mut b = &bytes[..bytes.len().min(limit)];
            while std::str::from_utf8(b).is_err() {
                b = &b[..b.len() - 1];
            }
            v.push((name.to_string(), String::from_utf8(b.to_vec()).unwrap()));
        }
    }
    assert!(v.len() == 3 || std::env::var("TURBOTOKEN_NO_CORPORA").is_ok(), "corpora missing from {dir}");
    v
}

fn backends() -> Vec<Backend> {
    [Backend::Scalar, Backend::Neon, Backend::Avx2, Backend::Avx512].into_iter().filter(|b| b.supported()).collect()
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

/// Hugging Face `Split(behavior="isolated")`: matches and the gaps between them.
fn split_isolated(re: &fancy_regex::Regex, s: &str, (a, b): (usize, usize), out: &mut Vec<(usize, usize)>) {
    let mut last = a;
    for m in re.find_iter(&s[a..b]) {
        let m = m.unwrap();
        let (ms, me) = (a + m.start(), a + m.end());
        assert!(ms < me, "empty match");
        if ms > last {
            out.push((last, ms));
        }
        out.push((ms, me));
        last = me;
    }
    if last < b {
        out.push((last, b));
    }
}

struct RegexPipeline([fancy_regex::Regex; 3]);

impl RegexPipeline {
    fn new() -> Self {
        RegexPipeline([STEP1, STEP2, STEP3].map(|p| fancy_regex::Regex::new(p).unwrap()))
    }
    fn pieces(&self, s: &str) -> Vec<(usize, usize)> {
        let mut cur = if s.is_empty() { vec![] } else { vec![(0, s.len())] };
        for re in &self.0 {
            let mut next = Vec::new();
            for p in cur {
                split_isolated(re, s, p, &mut next);
            }
            cur = next;
        }
        cur
    }
}

#[test]
fn reference_matches_regex_pipeline() {
    let re = RegexPipeline::new();
    let mut rng = Rng(0xDEADBEEF);
    for _ in 0..40000 {
        let s = random_string(&mut rng, 40);
        assert_eq!(pretokenize_deepseek_reference(&s), re.pieces(&s), "reference wrong on {s:?}");
    }
    for (name, text) in corpora() {
        let t = &text[..text.len().min(1 << 20)];
        let t = &t[..(0..=t.len()).rev().find(|&i| t.is_char_boundary(i)).unwrap()];
        let (got, want) = (pretokenize_deepseek_reference(t), re.pieces(t));
        assert!(got == want, "{name}: {}", first_diff(&got, &want));
    }
}

#[test]
fn rules_match_reference() {
    let mut rng = Rng(0xC0FFEE);
    for _ in 0..100000 {
        let s = random_string(&mut rng, 40);
        assert_eq!(deepseek_pretokenize_rules(&s), pretokenize_deepseek_reference(&s), "rules wrong on {s:?}");
    }
}

/// Long runs of one kind, to cross block boundaries inside every run type.
fn run_heavy(rng: &mut Rng) -> String {
    let parts = [
        " ", "\n", "\r\n", "\t", "\u{3000}", "a", "é", "中", "ア", "1", "٣", ".", "—", "'", "\x01", "\u{200B}", "\u{0301}",
    ];
    let mut s = String::new();
    for _ in 0..rng.below(12) {
        let p = parts[rng.below(parts.len())];
        let max = if rng.below(3) == 0 { 150 } else { 6 };
        for _ in 0..1 + rng.below(max) {
            s.push_str(p);
        }
    }
    s
}

#[test]
fn simd_pretokenizer_matches_reference() {
    for be in backends() {
        let tok = Tokenizer::new_deepseek_v3().with_backend(be);
        let mut rng = Rng(0x1234567);
        for i in 0..60000 {
            let s = match i % 5 {
                0 => random_string(&mut rng, 400),
                1 => run_heavy(&mut rng),
                _ => random_string(&mut rng, 90),
            };
            let want = pretokenize_deepseek_reference(&s);
            let got = tok.pretokenize(&s);
            assert!(got == want, "{be:?} on {s:?}: {}", first_diff(&got, &want));
        }
        // Every alignment of a few tricky strings around a block boundary.
        for core in ["'abcé", "a\r\n \n  x", ".\r\n\r\n  \n y", "  \u{3000}x", "\x01é", "中1234", "\u{0301}\u{3099}"] {
            for pad in 40..70 {
                for fill in ["x", " ", "é", "中"] {
                    let s = fill.repeat(pad) + core + &" ".repeat(pad % 7);
                    let want = pretokenize_deepseek_reference(&s);
                    let got = tok.pretokenize(&s);
                    assert!(got == want, "{be:?} on {s:?}: {}", first_diff(&got, &want));
                }
            }
        }
        for (name, text) in corpora() {
            let want = pretokenize_deepseek_reference(&text);
            let got = tok.pretokenize(&text);
            assert!(got == want, "{be:?} {name}: {}", first_diff(&got, &want));
        }
    }
}

/// Naive Hugging Face BPE: repeatedly merge the adjacent pair with the lowest
/// merge rank (leftmost on ties), using only listed merges.
struct NaiveBpe {
    ids: HashMap<Vec<u8>, u32>,
    rank: HashMap<(u32, u32), (usize, u32)>,
}

impl NaiveBpe {
    fn new(f: &BpeFile) -> Self {
        NaiveBpe {
            ids: f.tokens.iter().map(|(id, b)| (b.clone(), *id)).collect(),
            rank: f.merges.iter().enumerate().map(|(r, &(a, b, m))| ((a, b), (r, m))).collect(),
        }
    }
    fn encode_piece(&self, p: &[u8], out: &mut Vec<u32>) {
        let mut t: Vec<u32> = p.iter().map(|&b| self.ids[&vec![b]]).collect();
        loop {
            let best =
                (0..t.len().saturating_sub(1)).filter_map(|i| self.rank.get(&(t[i], t[i + 1])).map(|&r| (r, i))).min();
            let Some(((_, m), i)) = best else { break };
            t[i] = m;
            t.remove(i + 1);
        }
        out.extend(t);
    }
    fn encode(&self, s: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for (a, b) in pretokenize_deepseek_reference(s) {
            self.encode_piece(&s.as_bytes()[a..b], &mut out);
        }
        out
    }
}

#[test]
fn encode_matches_naive_bpe() {
    let naive = NaiveBpe::new(&parse_bpe(DEEPSEEK_V3));
    for be in backends() {
        let tok = Tokenizer::new_deepseek_v3().with_backend(be);
        let mut rng = Rng(0xABCDEF);
        for i in 0..20000 {
            let s = if i % 3 == 0 { run_heavy(&mut rng) } else { random_string(&mut rng, 120) };
            let want = naive.encode(&s);
            assert_eq!(tok.encode_ordinary(&s), want, "{be:?} on {s:?}");
            assert_eq!(tok.count(&s), want.len(), "{be:?} count on {s:?}");
            assert_eq!(tok.decode(&want), s);
        }
    }
    let tok = Tokenizer::deepseek_v3();
    for (name, text) in corpora() {
        let t = &text[..text.len().min(1 << 20)];
        let t = &t[..(0..=t.len()).rev().find(|&i| t.is_char_boundary(i)).unwrap()];
        let (got, want) = (tok.encode_ordinary(t), naive.encode(t));
        assert!(got == want, "{name}: {}", first_diff(&got, &want));
        assert_eq!(tok.encode_ordinary_parallel(&text), tok.encode_ordinary(&text), "{name} parallel");
        assert_eq!(tok.decode(&tok.encode_ordinary(&text)), text);
    }
}

#[test]
fn long_and_pathological_inputs() {
    let naive = NaiveBpe::new(&parse_bpe(DEEPSEEK_V3));
    let tok = Tokenizer::deepseek_v3();
    for s in [
        "a".repeat(5000),
        " ".repeat(5000) + "x",
        "\n".repeat(3000),
        " \n".repeat(2000) + "y",
        "1".repeat(1000),
        "中".repeat(3000),
        "ア".repeat(2000) + "abc",
        "é".repeat(2000),
        "'".repeat(500) + "abc",
        ".\r\n".repeat(1000),
        "\u{0301}".repeat(1000),
        "\x01".repeat(1000) + "a",
        "😀".repeat(1000),
        "\u{3000}".repeat(500) + "\n",
        (0..3000).map(|i| char::from_u32(0x4E00 + (i * 7919) % 20000).unwrap()).collect(),
    ] {
        assert_eq!(tok.pretokenize(&s), pretokenize_deepseek_reference(&s), "{:?}", &s[..20.min(s.len())]);
        assert_eq!(tok.encode_ordinary(&s), naive.encode(&s), "{:?}", &s[..20.min(s.len())]);
        // Twice: the second run hits the caches.
        assert_eq!(tok.encode_ordinary(&s), naive.encode(&s));
    }
}

#[test]
fn special_tokens() {
    let tok = Tokenizer::deepseek_v3();
    assert_eq!(tok.vocab_size(), 128815);
    assert_eq!(tok.special_tokens().len(), 818);
    let bos = turbotoken::DEEPSEEK_BOS;
    let eos = turbotoken::DEEPSEEK_EOS;
    let s = format!("{bos}Hello{eos}<｜place▁holder▁no▁7｜><｜User｜>hi<｜Assistant｜><think>x</think>");
    let ids = tok.encode_with_special(&s);
    assert_eq!(ids[0], 0);
    assert!(ids.contains(&1) && ids.contains(&128007));
    assert_eq!(tok.decode(&ids), s);
    assert!(tok.is_special(0) && tok.is_special(1) && tok.is_special(128814) && !tok.is_special(3));
    assert!(!tok.is_special(127999));
    // As ordinary text, special tokens are split like anything else.
    let plain = tok.encode_ordinary(&s);
    assert!(!plain.iter().any(|&t| tok.is_special(t)));
    assert_eq!(tok.decode(&plain), s);
    // Only allowed ones are recognized.
    let only_eos = tok.encode_with_allowed_special(&s, &|id| id == 1);
    assert!(!only_eos.contains(&0) && only_eos.contains(&1));
    assert_eq!(tok.decode(&only_eos), s);
    assert_eq!(tok.find_special(&format!("ab{eos}"), &|_| true), Some((2, eos.len(), 1)));
    assert_eq!(tok.find_special(&format!("ab{eos}"), &|id| id != 1), None);
}

#[test]
fn custom_added_tokens() {
    // DeepSeek-V3.1-style chat tokens at new ids, plus the placeholder fill.
    let tok = Tokenizer::new_deepseek_v3_with_added_tokens(&[("<｜User｜>", 128803), ("<think>", 128798), ("<x>", 128900)]);
    assert_eq!(tok.vocab_size(), 128901);
    assert_eq!(tok.encode_with_special("<x><think>"), vec![128900, 128798]);
    assert_eq!(tok.encode_with_special(turbotoken::DEEPSEEK_EOS), vec![1]);
    assert_eq!(tok.decode(&[128000]), "<｜place▁holder▁no▁0｜>");
    assert_eq!(tok.decode(&[128899]), "<｜place▁holder▁no▁899｜>");
    // V3's other added tokens stay.
    assert_eq!(tok.encode_with_special("<｜Assistant｜><｜tool▁sep｜>"), vec![128804, 128814]);
    // The placeholder <think> replaced is ordinary text now.
    assert!(!tok.encode_with_special("<｜place▁holder▁no▁798｜>").iter().any(|&t| tok.is_special(t)));
}

#[test]
fn every_token_decodes_and_is_stable() {
    let f = parse_bpe(DEEPSEEK_V3);
    let tok = Tokenizer::deepseek_v3();
    assert!(tok.tokens_stable());
    for (id, b) in &f.tokens {
        assert_eq!(tok.decode_bytes(&[*id]), *b);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn every_safe_split_point_is_exact() {
    let tok = Tokenizer::deepseek_v3();
    let mut rng = Rng(0x5AFE);
    let mut n_safe = 0;
    for _ in 0..4000 {
        let s = random_string(&mut rng, 60);
        let whole = tok.pretokenize(&s);
        for p in 1..s.len() {
            if turbotoken::internals::is_safe_split_for(tok, s.as_bytes(), p) {
                n_safe += 1;
                let mut parts = tok.pretokenize(&s[..p]);
                parts.extend(tok.pretokenize(&s[p..]).into_iter().map(|(a, b)| (a + p, b + p)));
                assert_eq!(parts, whole, "unsafe split at {p} of {s:?}");
            }
        }
    }
    assert!(n_safe > 10000, "too few safe points: {n_safe}");
}

#[test]
fn encode_docs_matches_split() {
    let tok = Tokenizer::deepseek_v3();
    let sep = turbotoken::DEEPSEEK_EOS;
    let mut rng = Rng(77);
    let mut big = String::new();
    for i in 0..30000 {
        if i % 97 == 0 {
            big.push_str(sep);
        }
        big.push_str(&random_string(&mut rng, 40));
        big.push_str(if i % 5 == 0 { "<｜end▁of" } else { " the " });
        big.push_str(sep);
    }
    for text in [String::new(), sep.to_string(), format!("a{sep}b"), big.clone(), big[..big.len() - sep.len()].to_string()] {
        let want: Vec<Vec<u32>> = text.split(sep).map(|d| tok.encode_ordinary(d)).collect();
        for got in [tok.encode_docs(&text, sep), tok.encode_docs_parallel(&text, sep)] {
            assert_eq!(got.len(), want.len());
            for (i, w) in want.iter().enumerate() {
                assert_eq!(got.doc(i), &w[..], "doc {i}");
            }
        }
        let b = tok.encode_docs_parallel_bytes(text.as_bytes(), sep).unwrap();
        assert_eq!(b.tokens, want.concat());
    }
}

#[test]
fn fused_utf8_validation_matches_std() {
    let tok = Tokenizer::deepseek_v3();
    let mut rng = Rng(1234);
    let atoms: &[&[u8]] = &[
        b"a", b" ", b"\n", b"\r", b"'s", b".", b"7", "é".as_bytes(), "中".as_bytes(), "ア".as_bytes(),
        "\u{0301}".as_bytes(), "😀".as_bytes(), "\u{3000}".as_bytes(), &[0x80], &[0xBF], &[0xC0, 0x80],
        &[0xC1, 0xBF], &[0xC2], &[0xE0, 0x80, 0x80], &[0xE0, 0xA0], &[0xED, 0xA0, 0x80], &[0xEF, 0xBF, 0xBF],
        &[0xF0, 0x8F, 0xBF, 0xBF], &[0xF4, 0x90, 0x80, 0x80], &[0xF4, 0x8F, 0xBF, 0xBF], &[0xF5, 0x80, 0x80, 0x80],
        &[0xFF], &[0xE2, 0x82], &[0xE4, 0xB8], &[0xE4],
        // Runs of fast-path characters, and broken ones of the same leads.
        "中文日本語".as_bytes(), "ひらがなカタカナ".as_bytes(), "한국어".as_bytes(), "Русский".as_bytes(),
        &[0xE4, 0x41], &[0xE9, 0xBF], &[0xE3, 0x81], &[0xD0], &[0xD0, 0x41], &[0xEA, 0xB0, 0x41],
        &[0xED, 0x9D], &[0xED, 0xA0, 0x80], &[0xE5, 0xBF, 0xBF, 0xBF], &[0xE3, 0x82, 0x97],
        // The same for the second pass (2-byte letters, U+0800..U+1FFF).
        "हिन्दी".as_bytes(), "ภาษาไทย".as_bytes(), "Tiếng Việt".as_bytes(), "العربية".as_bytes(), "ÀÉÎõü".as_bytes(),
        &[0xC3, 0x41], &[0xD8, 0x41], &[0xE0, 0xA4, 0x41], &[0xE0, 0xA4], &[0xE0, 0x9F, 0xBF], &[0xE1, 0xBA, 0x41],
        &[0xE1, 0x41], &[0xE0, 0xB8, 0x81, 0x81], &[0xC3, 0xA9, 0xA9],
    ];
    let mut checked = 0;
    for case in 0..60000 {
        let len = 1 + (rng.next() % 300) as usize;
        let mut v = Vec::new();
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
        let got = tok.encode_docs_bytes(&v, turbotoken::DEEPSEEK_EOS);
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

#[test]
fn every_code_point_in_context() {
    // All scalar values, in order (long runs of each lead byte, so every
    // lead-byte fast path sees every second and third byte) and shuffled, at
    // several alignments and with ASCII mixed in.
    let all: Vec<char> = (0x80..0x110000u32).filter_map(char::from_u32).collect();
    let mut shuffled = all.clone();
    let mut rng = Rng(0x0C0DE);
    for i in (1..shuffled.len()).rev() {
        shuffled.swap(i, rng.below(i + 1));
    }
    let mixers = [" ", "a", "1", ".", "\n", "'", "中"];
    let mut texts = Vec::new();
    for chars in [&all, &shuffled] {
        for chunk in chars.chunks(20000) {
            for pad in 0..3 {
                texts.push("x".repeat(pad) + &chunk.iter().collect::<String>());
            }
            let mut s = String::new();
            for &c in chunk {
                s.push(c);
                if rng.below(4) == 0 {
                    s.push_str(mixers[rng.below(mixers.len())]);
                }
            }
            texts.push(s);
        }
    }
    for be in backends() {
        let tok = Tokenizer::new_deepseek_v3().with_backend(be);
        for s in &texts {
            let (got, want) = (tok.pretokenize(s), pretokenize_deepseek_reference(s));
            assert!(got == want, "{be:?}: {}", first_diff(&got, &want));
        }
    }
}
