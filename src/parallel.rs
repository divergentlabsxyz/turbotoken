//! Multi-threaded encoding.
//!
//! Large inputs are cut at *safe split points*: positions where the split
//! pattern is guaranteed to start a new piece no matter what precedes or
//! follows, so encoding the chunks independently and concatenating is exactly
//! equal to encoding the whole text.
//!
//! For GPT-2, a position `p` (a char boundary) is safe when the char before it, `a`, is
//! not whitespace, and either
//!   * the char at `p`, `b`, is whitespace, or
//!   * `b` is not whitespace, `class(a) != class(b)`, and not (`a == '\''` and
//!     `b` is a letter), which could be a contraction such as `'s`.
//!
//! In every case the piece containing `a` ends exactly at `p`: it is a single
//! class run (or a contraction) that cannot absorb `b`, and the only
//! lookaheads in the pattern (`(?!\S)`, `$`) belong to whitespace pieces. The
//! pattern has no lookbehind, so the matches from `p` on depend only on
//! `text[p..]`. (Cf. the safe-cut rules of Zhang & Cao, arXiv:2610.19801.)
//! DeepSeek-V3's rules are in [`crate::deepseek::is_safe_split`].

use crate::encoder::{DocBatch, Pretokenizer, Tokenizer};
use crate::unicode::{CLS_L, CLS_W, class_of, decode_utf8};
use rayon::prelude::*;
use std::cell::UnsafeCell;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::{Mutex, OnceLock};

/// Inputs smaller than this are encoded on the calling thread.
pub const PAR_MIN_BYTES: usize = 256 * 1024;

#[inline]
fn char_class_before(text: &[u8], p: usize) -> Option<u8> {
    // Walk back to the lead byte of the char ending at p.
    let mut s = p.checked_sub(1)?;
    while s > 0 && (text[s] & 0xC0) == 0x80 {
        s -= 1;
    }
    let (cp, _) = unsafe { decode_utf8(text.as_ptr().add(s)) };
    Some(class_of(cp))
}

fn is_safe_split(text: &[u8], p: usize) -> bool {
    if p == 0 || p >= text.len() || (text[p] & 0xC0) == 0x80 {
        return false;
    }
    let Some(ca) = char_class_before(text, p) else { return false };
    if ca == CLS_W {
        return false;
    }
    let (cpb, _) = unsafe { decode_utf8(text.as_ptr().add(p)) };
    let cb = class_of(cpb);
    if cb == CLS_W {
        return true;
    }
    cb != ca && !(text[p - 1] == b'\'' && cb == CLS_L)
}

/// Whether `p` is a safe split point of `text` for `tok`'s pre-tokenizer
/// (GPT-2 rules above, DeepSeek's in [`crate::deepseek::is_safe_split`]).
pub fn is_safe_split_for(tok: &Tokenizer, text: &[u8], p: usize) -> bool {
    match tok.pretokenizer() {
        Pretokenizer::Gpt2 => is_safe_split(text, p),
        Pretokenizer::DeepSeekV3 => crate::deepseek::is_safe_split(text, p),
    }
}

/// Find a safe split point (GPT-2) in `[from, from + max_scan)`, if any.
pub fn find_split(text: &[u8], from: usize, max_scan: usize) -> Option<usize> {
    find_split_with(text, from, max_scan, is_safe_split)
}

fn find_split_with(text: &[u8], from: usize, max_scan: usize, safe: fn(&[u8], usize) -> bool) -> Option<usize> {
    let end = (from + max_scan).min(text.len());
    (from..end).find(|&p| safe(text, p))
}

/// Chunk boundaries (including 0 and len) of roughly `target` bytes each (GPT-2).
pub fn split_points(text: &[u8], target: usize) -> Vec<usize> {
    split_points_with(text, target, is_safe_split)
}

fn split_points_with(text: &[u8], target: usize, safe: fn(&[u8], usize) -> bool) -> Vec<usize> {
    let mut pts = vec![0];
    let mut pos = target;
    while pos < text.len() {
        match find_split_with(text, pos, 1 << 20, safe) {
            Some(p) => {
                pts.push(p);
                pos = p + target;
            }
            None => pos += 1 << 20,
        }
    }
    pts.push(text.len());
    pts
}

impl Tokenizer {
    fn split_points(&self, text: &[u8], target: usize) -> Vec<usize> {
        let safe = match self.pretokenizer() {
            Pretokenizer::Gpt2 => is_safe_split,
            Pretokenizer::DeepSeekV3 => crate::deepseek::is_safe_split,
        };
        split_points_with(text, target, safe)
    }

    /// Encode a large text using all rayon threads. Output is identical to
    /// [`Tokenizer::encode_ordinary`].
    pub fn encode_ordinary_parallel(&self, text: &str) -> Vec<u32> {
        let bytes = text.as_bytes();
        let threads = rayon::current_num_threads();
        if bytes.len() < PAR_MIN_BYTES || threads <= 1 {
            return self.encode_ordinary(text);
        }
        self.presize(bytes.len());
        // ~8 chunks per thread for load balance, but keep chunks >= 64 KiB.
        let target = (bytes.len() / (threads * 8)).max(64 * 1024);
        let pts = self.split_points(bytes, target);
        let (tokens, _) = par_gather(pts.len() - 1, bytes.len(), |i, v| {
            // SAFETY: split points are char boundaries of valid UTF-8.
            unsafe { self.encode_bytes_into(&bytes[pts[i]..pts[i + 1]], v) };
            Some(())
        })
        .expect("chunks never fail");
        tokens
    }

    /// Encode many documents in parallel.
    pub fn encode_ordinary_batch<S: AsRef<str> + Sync>(&self, texts: &[S]) -> Vec<Vec<u32>> {
        texts.par_iter().map(|t| self.encode_ordinary(t.as_ref())).collect()
    }

    /// Encode a corpus of documents joined by `separator` (e.g. `"<|endoftext|>"`)
    /// using all threads. Documents are exactly `text.split(separator)`; the
    /// separator itself is not encoded. Returns the tokens of all documents back
    /// to back plus `offsets` (one more than the number of documents), so
    /// document `i` is `tokens[offsets[i]..offsets[i + 1]]` — the layout training
    /// pipelines want, without one allocation per document.
    pub fn encode_docs_parallel(&self, text: &str, separator: &str) -> DocBatch {
        match self.docs_parallel(text.as_bytes(), separator, false) {
            Ok(b) => b,
            Err(_) => unreachable!("&str is valid UTF-8"),
        }
    }

    /// [`Tokenizer::encode_docs_parallel`] on raw bytes, validating UTF-8
    /// inside the workers (in parallel) instead of up front.
    pub fn encode_docs_parallel_bytes(&self, bytes: &[u8], separator: &str) -> Result<DocBatch, std::str::Utf8Error> {
        self.docs_parallel(bytes, separator, true)
    }

    fn docs_parallel(&self, bytes: &[u8], separator: &str, validate: bool) -> Result<DocBatch, std::str::Utf8Error> {
        let sep = separator.as_bytes();
        assert!(!sep.is_empty(), "empty separator");
        self.presize(bytes.len());
        let finder = memchr::memmem::Finder::new(sep);
        // Cut the corpus into ranges of ~`target` bytes, each ending just after
        // a separator. The separator is a whole UTF-8 string, so in valid input
        // every cut is a char boundary and each range is valid on its own.
        let target = (bytes.len() / (rayon::current_num_threads() * 16)).clamp(64 * 1024, 4 << 20);
        let mut cuts = vec![0usize];
        let mut pos = target;
        while pos < bytes.len() {
            match finder.find(&bytes[pos..]) {
                Some(i) => {
                    let c = pos + i + sep.len();
                    if c < bytes.len() {
                        cuts.push(c);
                    }
                    pos = c + target;
                }
                None => break,
            }
        }
        cuts.push(bytes.len());
        let last = cuts.len() - 2;
        let Some((tokens, lens)) = par_gather(cuts.len() - 1, bytes.len(), |ci, toks| {
            let chunk = &bytes[cuts[ci]..cuts[ci + 1]];
            let mut lens = Vec::new();
            // SAFETY: validated per document, or a range of a &str between
            // separator ends. Every chunk but the last ends right after a
            // separator; the empty tail there is not a document (the next
            // one starts in the next chunk).
            unsafe { self.encode_docs_chunk(chunk, &finder, sep.len(), ci == last, validate, toks, &mut lens) }
                .ok()?;
            Some(lens)
        }) else {
            // Report the exact error position.
            return Err(std::str::from_utf8(bytes).unwrap_err());
        };
        let mut offsets = Vec::with_capacity(lens.iter().map(Vec::len).sum::<usize>() + 1);
        offsets.push(0);
        let mut acc = 0;
        for l in lens.iter().flatten() {
            acc += l;
            offsets.push(acc);
        }
        drop_later(lens);
        Ok(DocBatch { tokens, offsets })
    }

    /// Count tokens of a large text using all threads.
    pub fn count_parallel(&self, text: &str) -> usize {
        let bytes = text.as_bytes();
        if bytes.len() < PAR_MIN_BYTES {
            return self.count(text);
        }
        let threads = rayon::current_num_threads();
        let target = (bytes.len() / (threads * 8)).max(64 * 1024);
        let pts = self.split_points(bytes, target);
        pts.par_windows(2)
            .map(|w| self.count(unsafe { std::str::from_utf8_unchecked(&bytes[w[0]..w[1]]) }))
            .sum()
    }
}

/// Results at least this large free their chunk buffers on a background
/// task: tearing down hundreds of MB (munmap) inside the call would convoy
/// with the page faults of the output buffer.
const DEFERRED_DROP_BYTES: usize = 32 << 20;

fn drop_later<T: Send + 'static>(v: Vec<T>) {
    if v.len() > 1 {
        rayon::spawn(move || drop(v));
    }
}

/// Encode chunks `0..n` with all threads (`f(i, out)` appends chunk `i`'s
/// tokens to `out` and returns its side data, or `None` to fail the whole
/// call) and gather the tokens into one flat buffer, in chunk order.
///
/// Chunks are handed out in index order through an atomic counter, so they
/// complete nearly in order, and whichever worker completes the next chunk
/// in line copies the ready prefix into the output while the rest is still
/// encoding. That spreads the output's first-touch page faults over the
/// encode instead of leaving a serial gather at the end. The output is
/// reserved up front at `cap` tokens (an upper bound: each token covers at
/// least one input byte); untouched reserved pages cost address space only.
fn par_gather<T: Send + Sync + 'static>(
    n: usize,
    cap: usize,
    f: impl Fn(usize, &mut Vec<u32>) -> Option<T> + Sync,
) -> Option<(Vec<u32>, Vec<T>)> {
    if n == 1 {
        let mut v = Vec::new();
        let t = f(0, &mut v)?;
        return Some((v, vec![t]));
    }
    let slots: Vec<OnceLock<(Vec<u32>, Option<T>)>> = (0..n).map(|_| OnceLock::new()).collect();
    let committer = Committer::new(cap);
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let tasks = rayon::current_num_threads().min(n);
    rayon::scope(|s| {
        for _ in 0..tasks {
            s.spawn(|_| {
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= n || failed.load(Relaxed) {
                        break;
                    }
                    let mut v = Vec::new();
                    let t = f(i, &mut v);
                    if t.is_none() {
                        failed.store(true, Relaxed);
                    }
                    let _ = slots[i].set((v, t));
                    if let Some(c) = &committer {
                        c.advance(&slots);
                    }
                }
                // This worker's last chunk may have been skipped while
                // another held the commit lock.
                if let Some(c) = &committer {
                    c.advance(&slots);
                }
            });
        }
    });
    if failed.load(Relaxed) {
        return None;
    }
    let (parts, side): (Vec<Vec<u32>>, Vec<T>) =
        slots.into_iter().map(|s| s.into_inner().expect("every chunk ran")).map(|(v, t)| (v, t.unwrap())).unzip();
    let total: usize = parts.iter().map(Vec::len).sum();
    let tokens = match committer.and_then(|c| c.finish(&parts, total)) {
        Some(t) => t,
        None => concat_parallel(&parts),
    };
    if total * 4 >= DEFERRED_DROP_BYTES {
        drop_later(parts);
    }
    Some((tokens, side))
}

/// The output of [`par_gather`] and the cursor over its committed prefix.
struct Committer {
    /// Only read (to get the buffer pointer) until `finish`.
    flat: UnsafeCell<Vec<u32>>,
    cap: usize,
    cursor: Mutex<Cursor>,
}

struct Cursor {
    /// First chunk not yet copied.
    next: usize,
    /// Tokens copied so far.
    offset: usize,
    overflowed: bool,
}

// SAFETY: the Vec is never reallocated while shared; writes through its
// pointer happen under `cursor` into disjoint in-bounds ranges.
unsafe impl Sync for Committer {}

impl Committer {
    /// Chunks copied per `advance`, so a worker is not kept from encoding.
    const MAX_DRAIN: usize = 8;

    fn new(cap: usize) -> Option<Self> {
        let mut flat = Vec::new();
        flat.try_reserve_exact(cap.max(1)).ok()?;
        crate::cache::advise_huge(flat.as_mut_ptr() as *mut u8, cap * 4);
        Some(Committer { flat: UnsafeCell::new(flat), cap, cursor: Mutex::new(Cursor { next: 0, offset: 0, overflowed: false }) })
    }

    fn advance<T>(&self, slots: &[OnceLock<(Vec<u32>, Option<T>)>]) {
        let Ok(mut cur) = self.cursor.try_lock() else { return };
        // SAFETY: see the Sync impl; this only reads the Vec's pointer.
        let base = unsafe { (*self.flat.get()).as_mut_ptr() };
        for _ in 0..Self::MAX_DRAIN {
            let Some((v, _)) = slots.get(cur.next).and_then(OnceLock::get) else { return };
            if cur.overflowed || self.cap - cur.offset < v.len() {
                cur.overflowed = true;
                return;
            }
            // SAFETY: [offset, offset + len) is within the reservation and
            // after every earlier commit.
            unsafe { core::ptr::copy_nonoverlapping(v.as_ptr(), base.add(cur.offset), v.len()) };
            cur.offset += v.len();
            cur.next += 1;
        }
    }

    /// Copy the chunks not committed yet (in parallel) and return the
    /// buffer, or `None` if the reservation was too small.
    fn finish(self, parts: &[Vec<u32>], total: usize) -> Option<Vec<u32>> {
        let mut flat = self.flat.into_inner();
        let cur = self.cursor.into_inner().unwrap_or_else(|e| e.into_inner());
        if cur.overflowed || total > self.cap {
            return None;
        }
        let rest = &parts[cur.next..];
        let mut offs = Vec::with_capacity(rest.len());
        let mut o = cur.offset;
        for p in rest {
            offs.push(o);
            o += p.len();
        }
        let base = flat.as_mut_ptr() as usize;
        rest.par_iter().zip(offs).with_max_len(1).for_each(|(p, off)| {
            // SAFETY: disjoint ranges below total <= cap.
            unsafe { core::ptr::copy_nonoverlapping(p.as_ptr(), (base as *mut u32).add(off), p.len()) };
        });
        // SAFETY: [0, total) is fully written.
        unsafe { flat.set_len(total) };
        // The unused tail of the reservation is kept: it was never touched,
        // so it costs address space only, and a same-sized reservation by the
        // next call can then reuse this region (already faulted in) once the
        // caller frees it, instead of faulting in fresh pages.
        Some(flat)
    }
}

/// Classic gather: one fresh buffer, chunks copied in parallel.
fn concat_parallel(parts: &[Vec<u32>]) -> Vec<u32> {
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut out: Vec<u32> = Vec::with_capacity(total);
    let mut offsets = Vec::with_capacity(parts.len());
    let mut acc = 0;
    for p in parts {
        offsets.push(acc);
        acc += p.len();
    }
    let base = out.as_mut_ptr() as usize;
    parts.par_iter().zip(offsets.par_iter()).with_max_len(1).for_each(|(p, &off)| {
        // SAFETY: disjoint ranges of an allocation of `total` elements.
        unsafe { core::ptr::copy_nonoverlapping(p.as_ptr(), (base as *mut u32).add(off), p.len()) };
    });
    unsafe { out.set_len(total) };
    out
}
