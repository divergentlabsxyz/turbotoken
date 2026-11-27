//! A deliberately simple, character-at-a-time implementation of the GPT-2 split
//! regex. It is the oracle the SIMD pre-tokenizer is tested against, and is
//! itself tested against `fancy-regex` in the test suite.

use crate::unicode::{CLS_L, CLS_N, CLS_O, CLS_W, class_at};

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
