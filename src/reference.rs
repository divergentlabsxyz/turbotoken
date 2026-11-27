//! Deliberately simple, character-at-a-time implementations of the GPT-2 split
//! regex and of DeepSeek-V3's split sequence. They are the oracles the SIMD
//! pre-tokenizers are tested against, and are themselves tested against
//! `fancy-regex` in the test suite.

use crate::unicode::{CLS_L, CLS_N, CLS_O, CLS_W, class_at, ds_class_at};

/// Byte ranges of the pieces matched by
/// `'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
pub fn pretokenize_reference(text: &str) -> Vec<(usize, usize)> {
    let b = text.as_bytes();
    let n = b.len();
    let cls = |i: usize| class_at(b, i);
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let start = i;
        // '(?:[sdmt]|ll|ve|re)
        if b[i] == b'\'' {
            let k = match b.get(i + 1) {
                Some(b's' | b'd' | b'm' | b't') => 2,
                Some(b'l') if b.get(i + 2) == Some(&b'l') => 3,
                Some(b'v' | b'r') if b.get(i + 2) == Some(&b'e') => 3,
                _ => 0,
            };
            if k > 0 {
                out.push((start, i + k));
                i += k;
                continue;
            }
        }
        let (c0, l0) = cls(i);
        // " ?X+" with X in {L, N, O}
        let (run_cls, mut j) = if b[i] == b' ' && i + 1 < n && cls(i + 1).0 != CLS_W {
            (cls(i + 1).0, i + 1)
        } else if c0 != CLS_W {
            (c0, i)
        } else {
            (CLS_W, i)
        };
        if run_cls != CLS_W {
            debug_assert!(run_cls == CLS_L || run_cls == CLS_N || run_cls == CLS_O);
            while j < n {
                let (c, l) = cls(j);
                if c != run_cls {
                    break;
                }
                j += l;
            }
            out.push((start, j));
            i = j;
            continue;
        }
        // \s+(?!\S) | \s+
        let mut j = i + l0;
        let mut last = i; // start of the last whitespace char in the run
        let mut count = 1;
        while j < n {
            let (c, l) = cls(j);
            if c != CLS_W {
                break;
            }
            last = j;
            j += l;
            count += 1;
        }
        let end = if j == n || count == 1 { j } else { last };
        out.push((start, end));
        i = end;
    }
    out
}

/// Byte ranges of the pieces of DeepSeek-V3's pre-tokenizer, a Hugging Face
/// `Sequence` of three `Split(..., behavior="isolated")` steps, each applied
/// to every piece of the one before:
///
/// 1. `\p{N}{1,3}`
/// 2. `[一-龥぀-ゟ゠-ヿ]+`
/// 3. `[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
///
/// "Isolated" keeps both the matches and the text between them as pieces.
/// Each step is simulated literally: leftmost match, alternatives tried in
/// order, greedy quantifiers backtracking as a regex engine would.
pub fn pretokenize_deepseek_reference(text: &str) -> Vec<(usize, usize)> {
    use crate::unicode::ds;
    let b = text.as_bytes();
    let chars: Vec<(usize, u8)> = text.char_indices().map(|(i, _)| (i, ds_class_at(b, i).0)).collect();
    let base = |k: usize| chars[k].1 & ds::BASE;
    let pos = |k: usize| if k < chars.len() { chars[k].0 } else { b.len() };

    // Steps 1 and 2, in char indices.
    let mut step1 = Vec::new();
    let mut k = 0;
    while k < chars.len() {
        let s = k;
        if base(k) == ds::N {
            while k < chars.len() && k - s < 3 && base(k) == ds::N {
                k += 1;
            }
        } else {
            while k < chars.len() && base(k) != ds::N {
                k += 1;
            }
        }
        step1.push((s, k));
    }
    let mut step2 = Vec::new();
    for (s, e) in step1 {
        let mut k = s;
        while k < e {
            let st = k;
            let cjk = chars[k].1 & ds::K != 0;
            while k < e && (chars[k].1 & ds::K != 0) == cjk {
                k += 1;
            }
            step2.push((st, k));
        }
    }

    // Step 3 on each piece [s, e).
    let mut out = Vec::new();
    for (s, e) in step2 {
        let cls = |k: usize| if k < e { Some(base(k)) } else { None };
        let is = |k: usize, c: u8| cls(k) == Some(c);
        let ascii = |k: usize| if k < e { Some(b[chars[k].0]).filter(|c| c.is_ascii()) } else { None };
        let run = |mut k: usize, f: &dyn Fn(usize) -> bool| {
            while k < e && f(k) {
                k += 1;
            }
            k
        };
        let ws = |k: usize| matches!(cls(k), Some(ds::W | ds::R));
        let match_at = |i: usize| -> Option<usize> {
            let c = cls(i).unwrap();
            // [!-/:-@\[-`{-~][A-Za-z]+
            if ascii(i).is_some_and(|c| c.is_ascii_punctuation()) && ascii(i + 1).is_some_and(|c| c.is_ascii_alphabetic()) {
                return Some(run(i + 1, &|k| ascii(k).is_some_and(|c| c.is_ascii_alphabetic())));
            }
            // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ (a leading mark is a letter either way)
            if c != ds::R && c != ds::P && is(i + 1, ds::L) || c == ds::L {
                let from = if c == ds::L { i } else { i + 1 };
                return Some(run(from, &|k| is(k, ds::L)));
            }
            // ` ?[\p{P}\p{S}]+[\r\n]*`
            let from = if b[chars[i].0] == b' ' && is(i + 1, ds::P) { i + 1 } else { i };
            if is(from, ds::P) {
                let j = run(from, &|k| is(k, ds::P));
                return Some(run(j, &|k| is(k, ds::R)));
            }
            if !ws(i) {
                return None;
            }
            let end = run(i, &ws);
            // \s*[\r\n]+: the longest \s* that a newline follows, then the newlines.
            if let Some(last_nl) = (i..end).rev().find(|&k| is(k, ds::R)) {
                return Some(run(last_nl, &|k| is(k, ds::R)));
            }
            // \s+(?!\S): the whole run at the end of the piece, else all but its last char.
            if end == e {
                return Some(end);
            }
            if end - i >= 2 {
                return Some(end - 1);
            }
            // \s+
            Some(end)
        };
        let mut i = s;
        let mut gap = None;
        while i < e {
            match match_at(i) {
                Some(end) => {
                    if let Some(g) = gap.take() {
                        out.push((pos(g), pos(i)));
                    }
                    out.push((pos(i), pos(end)));
                    i = end;
                }
                None => {
                    gap.get_or_insert(i);
                    i += 1;
                }
            }
        }
        if let Some(g) = gap {
            out.push((pos(g), pos(e)));
        }
    }
    out
}
