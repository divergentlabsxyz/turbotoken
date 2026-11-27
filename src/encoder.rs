//! The encoder: bit-parallel pre-tokenizer fused with piece lookup / BPE.
//!
//! # Pre-tokenization as bit arithmetic
//!
//! GPT-2 splits text with
//! `'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
//! Every character matches some alternative, so pieces tile the input and the
//! split is fully described by the set of piece *start* positions. For a block
//! of 64 bytes with per-byte class masks `L, N, O, W` (continuation bytes of a
//! multi-byte character carry that character's class), `SP` (U+0020) and `AP`
//! (apostrophe), the starts are:
//!
//! ```text
//!   B  = L&!prev(L) | N&!prev(N) | O&!prev(O) | W&!prev(W)   // class-run starts
//!   B &= !(nonW & prev(SP))                // " ?X+": a space glues onto the run after it
//!   B |=  lead(W & next(nonW))             // \s+(?!\S): last ws char before \S starts a piece
//!   contractions: at AP & !prev(O) & !prev(SP) check the next 1-2 bytes,
//!                 clear starts inside "'s"/"'ll"/..., force a start after it
//! ```
//!
//! `prev`/`next` are 1-bit shifts with carries from the neighbouring blocks.
//! `lead(..)` maps the last byte of a (multi-byte) whitespace char back to its
//! lead byte; it is the identity unless the block contains multi-byte
//! whitespace. Piece starts are then consumed with `tzcnt`.

use crate::bpe::{SMALL_MAX, bpe_large, bpe_small};
use crate::classify::{Backend, Classifier, Scalar};
use crate::cache::{
    Bucket, CACHE_MAX_LEN, INLINE_TOKS, MAX_CACHED_ID, PieceCache, Probe, Table, cache_hash, pack_value, prefetch_l1,
    prefetch_l2, unpack_into,
};
use crate::table::{LongTable, MAX_INLINE, NOT_FOUND, PairTable, PerfectTable, hash_bytes, hash_key, key_fast, key_from_slice};
use crate::deepseek;
use crate::unicode::{CLS_L, CLS_N, CLS_O, UNI_LEAD_ALL_L, class_nonascii_valid, class_of, decode_utf8};
use crate::vocab::{self, Vocab};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy, Default)]
struct Block {
    l: u64,
    n: u64,
    w: u64,
    o: u64,
    sp: u64,
    ap: u64,
    nonw: u64,
    /// Lead (non-continuation) bytes.
    lead: u64,
    /// Block contains multi-byte whitespace.
    mbw: bool,
}

/// Continuation bytes at the start of the next block that belong to a
/// character which started in the current one.
#[derive(Default)]
struct Carry {
    cls: u8,
    len: u32,
    /// Continuation bytes the next block must start with (a multi-byte char
    /// straddles the boundary).
    vlen: u32,
    /// The input is not valid UTF-8.
    bad: bool,
}

/// Length of the UTF-8 sequence a lead byte starts; 0 for bytes that cannot
/// lead (ASCII is never asked; 0x80-0xC1 and 0xF5-0xFF are invalid leads).
static UTF8_LEN: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut b = 0xC2;
    while b < 0xF5 {
        t[b] = if b < 0xE0 { 2 } else if b < 0xF0 { 3 } else { 4 };
        b += 1;
    }
    t
};

#[inline(always)]
unsafe fn load_block<C: Classifier, const CHECK: bool>(c: C, text: &[u8], off: usize, carry: &mut Carry) -> Block {
    let n = text.len();
    let ptr = text.as_ptr().add(off);
    let (raw, valid) = if off + 64 <= n {
        (c.classify(ptr), u64::MAX)
    } else {
        let rem = n - off;
        let mut buf = [0u8; 64];
        // Inline small copy avoids libc bzero + memcpy calls on every document tail.
        let mut i = 0usize;
        while i + 8 <= rem {
            core::ptr::write_unaligned(
                buf.as_mut_ptr().add(i) as *mut u64,
                core::ptr::read_unaligned(ptr.add(i) as *const u64),
            );
            i += 8;
        }
        while i < rem {
            *buf.get_unchecked_mut(i) = *ptr.add(i);
            i += 1;
        }
        (c.classify(buf.as_ptr()), (1u64 << rem) - 1)
    };
    let mut l = raw.l;
    let mut nn = raw.n;
    let mut w = raw.w;
    let mut mbw = false;
    let mut lead = valid;
    if raw.hi != 0 {
        fixup_unicode::<CHECK>(ptr, n - off, &raw, valid, carry, &mut l, &mut nn, &mut w, &mut mbw);
        lead = !raw.cont & valid;
    } else if CHECK && carry.vlen != 0 {
        // A multi-byte char is cut short by ASCII.
        carry.bad = true;
        carry.vlen = 0;
        carry.len = 0;
    }
    let l = l & valid;
    let nn = nn & valid;
    let w = w & valid;
    Block {
        l,
        n: nn,
        w,
        o: valid & !(l | nn | w),
        sp: raw.sp & valid,
        ap: raw.ap & valid,
        nonw: valid & !w,
        lead,
        mbw,
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
unsafe fn scan_all_l_avx512vbmi(ptr: *const u8, leads: u64) -> (u64, u64) {
    use core::arch::x86_64::*;
    let v = _mm512_loadu_si512(ptr as *const _);
    let lut = _mm512_loadu_si512(UNI_LEAD_ALL_L.as_ptr() as *const _);
    let idx = _mm512_sub_epi8(v, _mm512_set1_epi8(0xC0u8 as i8));
    let t = _mm512_maskz_permutexvar_epi8(leads, idx, lut);
    let f2 = _mm512_cmpeq_epi8_mask(t, _mm512_set1_epi8(1));
    let f3 = _mm512_cmpeq_epi8_mask(t, _mm512_set1_epi8(2));
    (f2, f3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_all_l_avx2(ptr: *const u8, leads: u64) -> (u64, u64) {
    use core::arch::x86_64::*;
    #[inline(always)]
    unsafe fn le(x: __m256i, c: __m256i) -> __m256i {
        _mm256_cmpeq_epi8(_mm256_min_epu8(x, c), x)
    }
    let v0 = _mm256_loadu_si256(ptr as *const __m256i);
    let v1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
    let cd0 = _mm256_set1_epi8(0xD0u8 as i8);
    let cfe = _mm256_set1_epi8(0xFEu8 as i8);
    let ce5 = _mm256_set1_epi8(0xE5u8 as i8);
    let c3 = _mm256_set1_epi8(3);
    let ceb = _mm256_set1_epi8(0xEBu8 as i8);
    let c1 = _mm256_set1_epi8(1);
    let mm = |a: __m256i, b: __m256i| -> u64 {
        (_mm256_movemask_epi8(a) as u32 as u64) | ((_mm256_movemask_epi8(b) as u32 as u64) << 32)
    };
    // Cyrillic 0xD0..=0xD1 (2-byte all-L)
    let f2 = mm(
        _mm256_cmpeq_epi8(_mm256_and_si256(v0, cfe), cd0),
        _mm256_cmpeq_epi8(_mm256_and_si256(v1, cfe), cd0),
    ) & leads;
    // CJK 0xE5..=0xE8 and Hangul 0xEB..=0xEC (3-byte all-L)
    let is3 = |v: __m256i| _mm256_or_si256(le(_mm256_sub_epi8(v, ce5), c3), le(_mm256_sub_epi8(v, ceb), c1));
    let f3 = mm(is3(v0), is3(v1)) & leads;
    (f2, f3)
}

/// Classify the non-ASCII characters of a block by code point.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn fixup_unicode<const CHECK: bool>(
    ptr: *const u8,
    avail: usize,
    raw: &crate::classify::RawMasks,
    valid: u64,
    carry: &mut Carry,
    l: &mut u64,
    n: &mut u64,
    w: &mut u64,
    mbw: &mut bool,
) {
    if carry.len != 0 {
        let m = (1u64 << carry.len) - 1;
        match carry.cls {
            CLS_L => *l |= m,
            CLS_N => *n |= m,
            _ => {
                *w |= m;
                *mbw = true;
            }
        }
        carry.len = 0;
    }
    // With CHECK, UTF-8 validation rides along: every lead must start a
    // complete, shortest-form sequence of a scalar value, and the continuation
    // bytes must be exactly those the leads claim. Without it the input is
    // known to be valid.
    let mut expect = (1u64 << carry.vlen) - 1;
    carry.vlen = 0;
    let mut bad = false;
    let mut leads = raw.hi & !raw.cont & valid;
    // Fast SIMD pass for valid interior blocks: mark all 2-byte and 3-byte
    // characters whose lead byte is 100% CLS_L (Cyrillic, CJK 0xE5..=0xE8,
    // Hangul 0xEB..=0xEC, Latin-Ext) in one sweep, removing 70-98% of scalar
    // loop iterations on multilingual text.
    #[cfg(target_arch = "aarch64")]
    if !CHECK && avail >= 64 && leads != 0 {
        use crate::classify::neon_impl::movemask4;
        use core::arch::aarch64::*;
        let lp = UNI_LEAD_ALL_L.as_ptr();
        let lut = uint8x16x4_t(vld1q_u8(lp), vld1q_u8(lp.add(16)), vld1q_u8(lp.add(32)), vld1q_u8(lp.add(48)));
        let cc0 = vdupq_n_u8(0xC0);
        let c1 = vdupq_n_u8(1);
        let c2 = vdupq_n_u8(2);
        let t0 = vqtbl4q_u8(lut, vsubq_u8(vld1q_u8(ptr), cc0));
        let t1 = vqtbl4q_u8(lut, vsubq_u8(vld1q_u8(ptr.add(16)), cc0));
        let t2 = vqtbl4q_u8(lut, vsubq_u8(vld1q_u8(ptr.add(32)), cc0));
        let t3 = vqtbl4q_u8(lut, vsubq_u8(vld1q_u8(ptr.add(48)), cc0));
        let f2 = movemask4(vceqq_u8(t0, c1), vceqq_u8(t1, c1), vceqq_u8(t2, c1), vceqq_u8(t3, c1));
        let f3 = movemask4(vceqq_u8(t0, c2), vceqq_u8(t1, c2), vceqq_u8(t2, c2), vceqq_u8(t3, c2));
        if f2 != 0 {
            *l |= f2 | (f2 << 1);
            if (f2 >> 63) != 0 {
                carry.cls = CLS_L;
                carry.len = 1;
            }
        }
        if f3 != 0 {
            *l |= f3 | (f3 << 1) | (f3 << 2);
            let tail = f3 >> 62;
            if tail != 0 {
                carry.cls = CLS_L;
                carry.len = if (tail & 2) != 0 { 2 } else { 1 };
            }
        }
        leads &= !(f2 | f3);
    }
    #[cfg(target_arch = "x86_64")]
    if !CHECK && avail >= 64 && leads != 0 {
        let (f2, f3) = if std::is_x86_feature_detected!("avx512vbmi")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512f")
        {
            scan_all_l_avx512vbmi(ptr, leads)
        } else if std::is_x86_feature_detected!("avx2") {
            scan_all_l_avx2(ptr, leads)
        } else {
            (0, 0)
        };
        if f2 != 0 {
            *l |= f2 | (f2 << 1);
            if (f2 >> 63) != 0 {
                carry.cls = CLS_L;
                carry.len = 1;
            }
        }
        if f3 != 0 {
            *l |= f3 | (f3 << 1) | (f3 << 2);
            let tail = f3 >> 62;
            if tail != 0 {
                carry.cls = CLS_L;
                carry.len = if (tail & 2) != 0 { 2 } else { 1 };
            }
        }
        leads &= !(f2 | f3);
    }
    while leads != 0 {
        let p = leads.trailing_zeros() as usize;
        leads &= leads - 1;
        let (cls, clen) = if CHECK {
            let clen = UTF8_LEN[*ptr.add(p) as usize] as usize;
            if clen == 0 || p + clen > avail {
                // Invalid lead, or a sequence running past the end of the
                // input: do not decode (it would read out of bounds).
                bad = true;
                continue;
            }
            let (cp, _) = decode_utf8(ptr.add(p));
            const MIN_CP: [u32; 5] = [0, 0, 0x80, 0x800, 0x10000];
            bad |= (cp < MIN_CP[clen]) | ((cp >> 11) == 0x1B) | (cp > 0x10FFFF);
            if p + 1 < 64 {
                expect |= ((1u64 << (clen - 1)) - 1) << (p + 1);
            }
            if p + clen > 64 {
                carry.vlen = (p + clen - 64) as u32;
            }
            (class_of(cp), clen)
        } else {
            class_nonascii_valid(ptr.add(p))
        };
        if cls != CLS_O {
            let end = p + clen;
            let bits = if end >= 64 { !0u64 << p } else { ((1u64 << clen) - 1) << p };
            match cls {
                CLS_L => *l |= bits,
                CLS_N => *n |= bits,
                _ => {
                    *w |= bits;
                    *mbw = true;
                }
            }
            if end > 64 {
                carry.cls = cls;
                carry.len = (end - 64) as u32;
            }
        }
    }
    if CHECK {
        carry.bad |= bad | (expect != raw.cont & valid);
    }
}

/// Move "last byte of a whitespace char" bits to that char's lead byte.
/// Uses the first two bytes of the next block for chars that straddle blocks.
#[inline(never)]
fn lead_fix(cur: &Block, next: &Block, e: u64) -> u64 {
    let e_next = next.w & (next.nonw >> 1) & 0b11;
    let e = e as u128 | ((e_next as u128) << 64);
    let lead = cur.lead as u128 | ((next.lead as u128) << 64);
    let ec = e & !lead;
    let l0 = e & lead;
    let l1 = (ec >> 1) & lead;
    let r1 = (ec >> 1) & !lead;
    let l2 = (r1 >> 1) & lead;
    (l0 | l1 | l2) as u64
}

#[inline(always)]
fn contraction_len(text: &[u8], pos: usize) -> usize {
    match text.get(pos + 1) {
        Some(b's' | b'd' | b'm' | b't') => 2,
        Some(b'l') if text.get(pos + 2) == Some(&b'l') => 3,
        Some(b'v' | b'r') if text.get(pos + 2) == Some(&b'e') => 3,
        _ => 0,
    }
}

#[inline(never)]
fn apply_contractions(text: &[u8], base: usize, mut aps: u64, b: &mut u64, pend_set: &mut u64, pend_clr: &mut u64) {
    while aps != 0 {
        let q = aps.trailing_zeros() as usize;
        let k = contraction_len(text, base + q);
        if k != 0 {
            for j in 1..k {
                let i = q + j;
                if i < 64 {
                    *b &= !(1u64 << i);
                } else {
                    *pend_clr |= 1u64 << (i - 64);
                }
            }
            let i = q + k;
            if base + i < text.len() {
                if i < 64 {
                    *b |= 1u64 << i;
                } else {
                    *pend_set |= 1u64 << (i - 64);
                }
            }
        }
        aps &= aps - 1;
    }
}

/// Receives the pre-tokenizer's output: for each 64-byte block, in order, the
/// bitmask of piece starts in it (the start at offset 0 is implicit).
pub(crate) trait Sink {
    fn block(&mut self, tok: &Tokenizer, text: &[u8], base: usize, starts: u64);
    /// Called once after the last block (only for non-empty text).
    fn finish(&mut self, tok: &Tokenizer, text: &[u8]);
}

/// Adapter turning block masks into one callback per piece.
struct PerPiece<F: FnMut(&Tokenizer, &[u8], usize, usize)> {
    start: usize,
    f: F,
}

impl<F: FnMut(&Tokenizer, &[u8], usize, usize)> PerPiece<F> {
    fn new(f: F) -> Self {
        PerPiece { start: 0, f }
    }
}

impl<F: FnMut(&Tokenizer, &[u8], usize, usize)> Sink for PerPiece<F> {
    #[inline(always)]
    fn block(&mut self, tok: &Tokenizer, text: &[u8], base: usize, mut b: u64) {
        while b != 0 {
            let pos = base + b.trailing_zeros() as usize;
            (self.f)(tok, text, self.start, pos);
            self.start = pos;
            b &= b - 1;
        }
    }

    #[inline(always)]
    fn finish(&mut self, tok: &Tokenizer, text: &[u8]) {
        (self.f)(tok, text, self.start, text.len());
    }
}

/// The shared pre-tokenizer loop; `C` picks the SIMD classifier.
#[inline(always)]
/// Pre-tokenize `text`, feeding piece starts to `sink`. Returns whether
/// `text` is valid UTF-8; if it is not, the pieces are unspecified (but every
/// access stays in bounds).
///
/// # Safety
/// Without `CHECK`, `text` must be valid UTF-8.
unsafe fn pretokenize<C: Classifier, S: Sink, const CHECK: bool>(c: C, tok: &Tokenizer, text: &[u8], sink: &mut S) -> bool {
    let n = text.len();
    if n == 0 {
        return true;
    }
    let nblocks = n.div_ceil(64);
    let mut carry = Carry::default();
    let mut cur = load_block::<C, CHECK>(c, text, 0, &mut carry);
    let (mut pl, mut pn, mut po, mut pw, mut psp) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let mut pend_set = 0u64;
    let mut pend_clr = 0u64;
    for k in 0..nblocks {
        let base = k * 64;
        let next = if k + 1 < nblocks { load_block::<C, CHECK>(c, text, base + 64, &mut carry) } else { Block::default() };

        let prev_l = (cur.l << 1) | pl;
        let prev_n = (cur.n << 1) | pn;
        let prev_o = (cur.o << 1) | po;
        let prev_w = (cur.w << 1) | pw;
        let prev_sp = (cur.sp << 1) | psp;

        let mut b = (cur.l & !prev_l) | (cur.n & !prev_n) | (cur.o & !prev_o) | (cur.w & !prev_w);
        b &= !(cur.nonw & prev_sp);
        let next_nonw = (cur.nonw >> 1) | (next.nonw << 63);
        let e = cur.w & next_nonw;
        if !(cur.mbw | next.mbw) {
            b |= e;
        } else {
            b |= lead_fix(&cur, &next, e);
        }
        b = (b & !pend_clr) | pend_set;
        pend_set = 0;
        pend_clr = 0;
        let aps = cur.ap & !prev_o & !prev_sp;
        if aps != 0 {
            apply_contractions(text, base, aps, &mut b, &mut pend_set, &mut pend_clr);
        }
        if k == 0 {
            b &= !1;
        }
        sink.block(tok, text, base, b);
        pl = cur.l >> 63;
        pn = cur.n >> 63;
        po = cur.o >> 63;
        pw = cur.w >> 63;
        psp = cur.sp >> 63;
        cur = next;
    }
    sink.finish(tok, text);
    !carry.bad
}

/// Direct NEON pre-tokenizer: computes piece-start masks in SIMD registers
/// for pure-ASCII interior blocks (1 `movemask4` instead of 5, no `Block`
/// carry-over), falling back seamlessly to the full Unicode classifier on
/// non-ASCII or tail blocks.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn pretokenize_neon<S: Sink, const CHECK: bool>(tok: &Tokenizer, text: &[u8], sink: &mut S) -> bool {
    use crate::classify::Neon;
    use crate::classify::neon_impl::{ASCII_LUT, movemask4};
    use core::arch::aarch64::*;

    let n = text.len();
    if n <= 64 {
        return pretokenize::<Neon, S, CHECK>(Neon, tok, text, sink);
    }
    let nblocks = n.div_ceil(64);
    let mut carry = Carry::default();
    let mut pend_set = 0u64;
    let mut pend_clr = 0u64;

    let lp = ASCII_LUT.as_ptr();
    let lut0 = uint8x16x4_t(vld1q_u8(lp), vld1q_u8(lp.add(16)), vld1q_u8(lp.add(32)), vld1q_u8(lp.add(48)));
    let lut1 = uint8x16x4_t(
        vld1q_u8(lp.add(64)),
        vld1q_u8(lp.add(80)),
        vld1q_u8(lp.add(96)),
        vld1q_u8(lp.add(112)),
    );
    let c64 = vdupq_n_u8(64);
    let c0f = vdupq_n_u8(0x0F);
    let c04 = vdupq_n_u8(0x04);
    let c10 = vdupq_n_u8(0x10);
    let c18 = vdupq_n_u8(0x18);
    let c20 = vdupq_n_u8(0x20);
    let mut prev_vec = vdupq_n_u8(0);

    let mut k = 0usize;
    while k < nblocks {
        // Fast ASCII loop: interior 64-byte blocks with no active multi-byte carry.
        while k + 1 < nblocks && carry.len == 0 && carry.vlen == 0 {
            let base = k * 64;
            let ptr = text.as_ptr().add(base);
            let v0 = vld1q_u8(ptr);
            let v1 = vld1q_u8(ptr.add(16));
            let v2 = vld1q_u8(ptr.add(32));
            let v3 = vld1q_u8(ptr.add(48));
            let next_b = *ptr.add(64);
            let any_hi = vmaxvq_u8(vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3)));
            if (any_hi | next_b) >= 0x80 {
                break;
            }
            let m0 = vorrq_u8(vqtbl4q_u8(lut0, v0), vqtbl4q_u8(lut1, vsubq_u8(v0, c64)));
            let m1 = vorrq_u8(vqtbl4q_u8(lut0, v1), vqtbl4q_u8(lut1, vsubq_u8(v1, c64)));
            let m2 = vorrq_u8(vqtbl4q_u8(lut0, v2), vqtbl4q_u8(lut1, vsubq_u8(v2, c64)));
            let m3 = vorrq_u8(vqtbl4q_u8(lut0, v3), vqtbl4q_u8(lut1, vsubq_u8(v3, c64)));

            let p0 = vextq_u8(prev_vec, m0, 15);
            let p1 = vextq_u8(m0, m1, 15);
            let p2 = vextq_u8(m1, m2, 15);
            let p3 = vextq_u8(m2, m3, 15);

            let w0 = vtstq_u8(m0, c04);
            let w1 = vtstq_u8(m1, c04);
            let w2 = vtstq_u8(m2, c04);
            let w3 = vtstq_u8(m3, c04);
            let next_w_byte = if (*lp.add(next_b as usize) & 0x04) != 0 { 0xFF } else { 0 };
            let nw0 = vextq_u8(w0, w1, 1);
            let nw1 = vextq_u8(w1, w2, 1);
            let nw2 = vextq_u8(w2, w3, 1);
            let nw3 = vextq_u8(w3, vdupq_n_u8(next_w_byte), 1);

            let calc = |m, p, w, nw| {
                let same = vtstq_u8(vandq_u8(m, c0f), p);
                let glue = vbicq_u8(vtstq_u8(p, c10), w);
                let start = vmvnq_u8(vorrq_u8(same, glue));
                vorrq_u8(start, vbicq_u8(w, nw))
            };
            let bv0 = calc(m0, p0, w0, nw0);
            let bv1 = calc(m1, p1, w1, nw1);
            let bv2 = calc(m2, p2, w2, nw2);
            let bv3 = calc(m3, p3, w3, nw3);

            let mut b = movemask4(bv0, bv1, bv2, bv3);
            b = (b & !pend_clr) | pend_set;
            pend_set = 0;
            pend_clr = 0;
            let m_all = vorrq_u8(vorrq_u8(m0, m1), vorrq_u8(m2, m3));
            if vmaxvq_u8(m_all) >= 0x20 {
                let apc = |m, p| vbicq_u8(vtstq_u8(m, c20), vtstq_u8(p, c18));
                let aps = movemask4(apc(m0, p0), apc(m1, p1), apc(m2, p2), apc(m3, p3));
                if aps != 0 {
                    apply_contractions(text, base, aps, &mut b, &mut pend_set, &mut pend_clr);
                }
            }
            if k == 0 {
                b &= !1;
            }
            sink.block(tok, text, base, b);
            prev_vec = m3;
            k += 1;
        }
        if k >= nblocks {
            break;
        }

        // General / Unicode / tail path.
        let last_m = vgetq_lane_u8::<15>(prev_vec);
        let mut pl = (last_m & 1) as u64;
        let mut pn = ((last_m >> 1) & 1) as u64;
        let mut pw = ((last_m >> 2) & 1) as u64;
        let mut po = ((last_m >> 3) & 1) as u64;
        let mut psp = ((last_m >> 4) & 1) as u64;
        let mut cur = load_block::<Neon, CHECK>(Neon, text, k * 64, &mut carry);
        while k < nblocks {
            let base = k * 64;
            let prev_l = (cur.l << 1) | pl;
            let prev_n = (cur.n << 1) | pn;
            let prev_o = (cur.o << 1) | po;
            let prev_w = (cur.w << 1) | pw;
            let prev_sp = (cur.sp << 1) | psp;

            let mut b = (cur.l & !prev_l) | (cur.n & !prev_n) | (cur.o & !prev_o) | (cur.w & !prev_w);
            b &= !(cur.nonw & prev_sp);

            // If `cur` has no multi-byte whitespace, no carry exits into the next block,
            // and the next block starts with ASCII, we don't need to load `next` at all —
            // finish `cur` with a 1-byte peek and jump right back to the ASCII fast loop.
            let can_resume_ascii = k + 1 < nblocks
                && !cur.mbw
                && carry.len == 0
                && carry.vlen == 0
                && *text.as_ptr().add(base + 64) < 0x80;
            if can_resume_ascii {
                let next_b = *text.as_ptr().add(base + 64) as usize;
                let next_nonw_bit = ((*lp.add(next_b) & 0x04) == 0) as u64;
                let next_nonw = (cur.nonw >> 1) | (next_nonw_bit << 63);
                b |= cur.w & next_nonw;
                b = (b & !pend_clr) | pend_set;
                pend_set = 0;
                pend_clr = 0;
                let aps = cur.ap & !prev_o & !prev_sp;
                if aps != 0 {
                    apply_contractions(text, base, aps, &mut b, &mut pend_set, &mut pend_clr);
                }
                if k == 0 {
                    b &= !1;
                }
                sink.block(tok, text, base, b);
                let lm = ((cur.l >> 63) as u8)
                    | (((cur.n >> 63) as u8) << 1)
                    | (((cur.w >> 63) as u8) << 2)
                    | (((cur.o >> 63) as u8) << 3)
                    | (((cur.sp >> 63) as u8) << 4);
                prev_vec = vdupq_n_u8(lm);
                k += 1;
                break;
            }

            let next = if k + 1 < nblocks {
                load_block::<Neon, CHECK>(Neon, text, base + 64, &mut carry)
            } else {
                Block::default()
            };
            let next_nonw = (cur.nonw >> 1) | (next.nonw << 63);
            let e = cur.w & next_nonw;
            if !(cur.mbw | next.mbw) {
                b |= e;
            } else {
                b |= lead_fix(&cur, &next, e);
            }
            b = (b & !pend_clr) | pend_set;
            pend_set = 0;
            pend_clr = 0;
            let aps = cur.ap & !prev_o & !prev_sp;
            if aps != 0 {
                apply_contractions(text, base, aps, &mut b, &mut pend_set, &mut pend_clr);
            }
            if k == 0 {
                b &= !1;
            }
            sink.block(tok, text, base, b);
            pl = cur.l >> 63;
            pn = cur.n >> 63;
            po = cur.o >> 63;
            pw = cur.w >> 63;
            psp = cur.sp >> 63;
            cur = next;
            k += 1;
        }
    }
    sink.finish(tok, text);
    !carry.bad
}

// ---------------------------------------------------------------------------
// Batched encoding: pre-tokenize a chunk, prefetch, then probe + emit
// ---------------------------------------------------------------------------

/// Pieces per batch. Phase 1 (pre-tokenize) prefetches each piece's cache
/// bucket; phase 2 probes them a whole batch later, so even DRAM-resident
/// buckets have arrived.
const CHUNK: usize = 256;
/// Slack entries past a full batch.
const PF_DIST: usize = 16;

/// Per-piece key waiting for phase 2. `key == [0, 0]` marks a piece longer
/// than [`CACHE_MAX_LEN`] (it never matches a filled slot).
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct BatchKey([u64; 2]);

/// Pre-tokens longer than [`CACHE_MAX_LEN`] bytes or encoding to more than
/// [`INLINE_TOKS`] tokens: thread-local open-addressed table backed by a single
/// contiguous arena storing `(byte_len: u16, tok_len: u16, bytes, tokens)`
/// back-to-back so a lookup touches one cache line with inline compare/copy.
/// Tokens are u16, or u32 for vocabularies with ids past 0xFFFF (`wide`).
struct LongCache {
    /// Open-addressed `(hash, arena_offset)`; `u32::MAX` = empty slot.
    slots: Vec<(u64, u32)>,
    mask: usize,
    count: usize,
    arena: Vec<u8>,
    wide: bool,
}

impl LongCache {
    fn new(wide: bool) -> Self {
        LongCache { slots: Vec::new(), mask: 0, count: 0, arena: Vec::new(), wide }
    }
}

#[inline(always)]
unsafe fn bytes_eq_inline(mut a: *const u8, mut b: *const u8, mut n: usize) -> bool {
    while n >= 8 {
        if core::ptr::read_unaligned(a as *const u64) != core::ptr::read_unaligned(b as *const u64) {
            return false;
        }
        a = a.add(8);
        b = b.add(8);
        n -= 8;
    }
    if n >= 4 {
        if core::ptr::read_unaligned(a as *const u32) != core::ptr::read_unaligned(b as *const u32) {
            return false;
        }
        a = a.add(4);
        b = b.add(4);
        n -= 4;
    }
    while n > 0 {
        if *a != *b {
            return false;
        }
        a = a.add(1);
        b = b.add(1);
        n -= 1;
    }
    true
}

impl LongCache {
    const MAX_ARENA: usize = 16 << 20;
    const EMPTY: u32 = u32::MAX;

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    fn emit(&self, h: u64, p: &[u8], out: &mut Vec<u32>) -> bool {
        if self.count == 0 {
            return false;
        }
        let plen = p.len();
        let mask = self.mask;
        let slots = self.slots.as_ptr();
        let arena = self.arena.as_ptr();
        let mut idx = (h as usize) & mask;
        loop {
            // SAFETY: idx <= mask < slots.len().
            let (sh, off) = unsafe { *slots.add(idx) };
            if off == Self::EMPTY {
                return false;
            }
            if sh == h {
                // SAFETY: off points to a valid header + bytes + u16 tokens in arena.
                unsafe {
                    let hdr = arena.add(off as usize);
                    let bl = core::ptr::read_unaligned(hdr as *const u16) as usize;
                    if bl == plen && bytes_eq_inline(hdr.add(4), p.as_ptr(), bl) {
                        let tl = core::ptr::read_unaligned(hdr.add(2) as *const u16) as usize;
                        out.reserve(tl);
                        let old = out.len();
                        let dst = out.as_mut_ptr().add(old);
                        if self.wide {
                            core::ptr::copy_nonoverlapping(hdr.add(4 + bl), dst as *mut u8, tl * 4);
                            out.set_len(old + tl);
                            return true;
                        }
                        let tsrc = hdr.add(4 + bl) as *const u16;
                        let mut j = 0usize;
                        #[cfg(target_arch = "aarch64")]
                        {
                            use core::arch::aarch64::*;
                            while j + 4 <= tl {
                                let v = vld1_u16(tsrc.add(j));
                                vst1q_u32(dst.add(j), vmovl_u16(v));
                                j += 4;
                            }
                        }
                        #[cfg(target_arch = "x86_64")]
                        {
                            use core::arch::x86_64::*;
                            let z = _mm_setzero_si128();
                            while j + 8 <= tl {
                                let v = _mm_loadu_si128(tsrc.add(j) as *const __m128i);
                                _mm_storeu_si128(dst.add(j) as *mut __m128i, _mm_unpacklo_epi16(v, z));
                                _mm_storeu_si128(dst.add(j + 4) as *mut __m128i, _mm_unpackhi_epi16(v, z));
                                j += 8;
                            }
                        }
                        while j < tl {
                            *dst.add(j) = core::ptr::read_unaligned(tsrc.add(j)) as u32;
                            j += 1;
                        }
                        out.set_len(old + tl);
                        return true;
                    }
                }
            }
            idx = (idx + 1) & mask;
        }
    }

    fn grow(&mut self) {
        let new_cap = if self.slots.is_empty() { 1024 } else { self.slots.len() * 2 };
        let new_mask = new_cap - 1;
        let mut new_slots = vec![(0u64, Self::EMPTY); new_cap];
        for &(sh, off) in &self.slots {
            if off != Self::EMPTY {
                let mut idx = (sh as usize) & new_mask;
                while new_slots[idx].1 != Self::EMPTY {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = (sh, off);
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    fn insert(&mut self, h: u64, p: &[u8], toks: &[u32]) {
        if p.len() > u16::MAX as usize || toks.len() > u16::MAX as usize {
            return;
        }
        let need = 4 + p.len() + toks.len() * if self.wide { 4 } else { 2 };
        if self.arena.len() + need > Self::MAX_ARENA {
            self.slots.fill((0, Self::EMPTY));
            self.count = 0;
            self.arena.clear();
        }
        if self.count * 3 >= self.slots.len() {
            self.grow();
        }
        let off = self.arena.len() as u32;
        self.arena.reserve(need);
        self.arena.extend_from_slice(&(p.len() as u16).to_ne_bytes());
        self.arena.extend_from_slice(&(toks.len() as u16).to_ne_bytes());
        self.arena.extend_from_slice(p);
        for &t in toks {
            if self.wide {
                self.arena.extend_from_slice(&t.to_ne_bytes());
            } else {
                self.arena.extend_from_slice(&(t as u16).to_ne_bytes());
            }
        }
        let mask = self.mask;
        let mut idx = (h as usize) & mask;
        while self.slots[idx].1 != Self::EMPTY {
            if self.slots[idx].0 == h {
                // Overwrite same-hash slot only if identical bytes; otherwise keep probing.
                let o = self.slots[idx].1 as usize;
                let bl = u16::from_ne_bytes([self.arena[o], self.arena[o + 1]]) as usize;
                if bl == p.len() && &self.arena[o + 4..o + 4 + bl] == p {
                    self.slots[idx].1 = off;
                    return;
                }
            }
            idx = (idx + 1) & mask;
        }
        self.slots[idx] = (h, off);
        self.count += 1;
    }
}

/// Per-thread state used by the slow paths.
pub(crate) struct Scratch {
    toks: [u32; SMALL_MAX],
    ranks: [u32; SMALL_MAX],
    long: LongCache,
    /// Shared-cache inserts not yet reported to the table's load counter.
    pending: usize,
    /// The cache the current encode call uses.
    cache: *const PieceCache,
}

/// Most piece starts buffered before a batch is processed (plus one block of slack).
const PCAP: usize = CHUNK + 64;

/// Per-thread scratch: slow-path state and the batch buffers.
pub(crate) struct Local {
    owner: usize,
    scratch: Scratch,
    starts: Box<[usize; PCAP + 1]>,
    keys: Box<[BatchKey; PCAP + PF_DIST]>,
    buckets: Box<[*const Bucket; PCAP + PF_DIST]>,
}

impl Local {
    fn new(owner: usize, wide: bool) -> Self {
        Local {
            owner,
            scratch: Scratch {
                toks: [0; SMALL_MAX],
                ranks: [0; SMALL_MAX],
                long: LongCache::new(wide),
                pending: 0,
                cache: core::ptr::null(),
            },
            starts: Box::new([0; PCAP + 1]),
            keys: Box::new([BatchKey::default(); PCAP + PF_DIST]),
            buckets: Box::new([core::ptr::null(); PCAP + PF_DIST]),
        }
    }
}

thread_local! {
    static LOCAL: RefCell<Option<Local>> = const { RefCell::new(None) };
}

#[doc(hidden)]
/// Slow-path counters (slow, long, displaced hit, spare); only updated in
/// builds with `--cfg tt_stats`.
pub static SLOW_STATS: [AtomicUsize; 4] = [AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0)];

static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

/// Tokens of many documents stored back to back (see [`Tokenizer::encode_docs`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocBatch {
    pub tokens: Vec<u32>,
    pub offsets: Vec<usize>,
}

impl DocBatch {
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn doc(&self, i: usize) -> &[u32] {
        &self.tokens[self.offsets[i]..self.offsets[i + 1]]
    }
}


/// The split pattern a [`Tokenizer`]'s pre-tokenizer implements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pretokenizer {
    /// GPT-2 / r50k_base: `'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
    Gpt2,
    /// DeepSeek-V3 (and V3.1, V3.2, R1, V4): see [`crate::reference::pretokenize_deepseek_reference`].
    DeepSeekV3,
}

/// Special (added) tokens, matched leftmost-longest like Hugging Face's
/// added vocabulary.
struct Specials {
    list: Vec<(Vec<u8>, u32)>,
    /// Distinct token lengths, longest first, each with its tokens.
    by_len: Vec<(usize, HashMap<Vec<u8>, u32>)>,
    /// Distinct first bytes.
    firsts: Vec<u8>,
    first: [bool; 256],
}

impl Specials {
    fn new(list: Vec<(Vec<u8>, u32)>) -> Self {
        let mut by_len: Vec<(usize, HashMap<Vec<u8>, u32>)> = Vec::new();
        let mut first = [false; 256];
        for (b, id) in &list {
            assert!(!b.is_empty(), "empty special token");
            assert!(std::str::from_utf8(b).is_ok(), "special tokens must be UTF-8");
            first[b[0] as usize] = true;
            match by_len.iter_mut().find(|(l, _)| *l == b.len()) {
                Some((_, m)) => {
                    assert!(m.insert(b.clone(), *id).is_none(), "duplicate special token");
                }
                None => by_len.push((b.len(), HashMap::from([(b.clone(), *id)]))),
            }
        }
        by_len.sort_by_key(|(l, _)| std::cmp::Reverse(*l));
        let firsts = (0..=255u8).filter(|&b| first[b as usize]).collect();
        Specials { list, by_len, firsts, first }
    }

    /// The leftmost-longest special token in `text[from..]` that `allowed`
    /// accepts: (start, length, id).
    fn find(&self, text: &[u8], from: usize, allowed: &dyn Fn(u32) -> bool) -> Option<(usize, usize, u32)> {
        let hay = &text[from..];
        let at = |i: usize| {
            self.by_len.iter().find_map(|(len, m)| {
                let id = *m.get(hay.get(i..i + len)?)?;
                allowed(id).then_some((from + i, *len, id))
            })
        };
        match self.firsts.as_slice() {
            [] => None,
            [a] => memchr::memchr_iter(*a, hay).find_map(at),
            [a, b] => memchr::memchr2_iter(*a, *b, hay).find_map(at),
            [a, b, c] => memchr::memchr3_iter(*a, *b, *c, hay).find_map(at),
            _ => (0..hay.len()).filter(|&i| self.first[hay[i] as usize]).find_map(at),
        }
    }
}

/// What a [`Tokenizer`] is built from.
pub(crate) struct Spec {
    /// Mergeable tokens: (id, bytes). Every byte must be one.
    pub tokens: Vec<(u32, Vec<u8>)>,
    /// Hugging Face-style merges `(left, right, merged)`: only these pairs
    /// merge, in increasing order of the merged token's id (which must be
    /// the order of the merge list). `None` means tiktoken's rule: every
    /// split of a token into two tokens is a merge, ranked by the token's id.
    pub merges: Option<Vec<(u32, u32, u32)>>,
    pub special: Vec<(Vec<u8>, u32)>,
    pub pretok: Pretokenizer,
}

/// A byte-level BPE tokenizer: GPT-2 (r50k_base) or DeepSeek-V3.
pub struct Tokenizer {
    id: usize,
    /// Perfect hash over all tokens of <= 16 bytes.
    pieces: PerfectTable,
    /// Shared pre-token -> tokens cache (vocabulary preloaded).
    cache: PieceCache,
    long: LongTable,
    pairs: PairTable,
    byte_tok: [u32; 256],
    /// Bitset over byte pairs (a << 8 | b) that occur adjacently inside some token.
    join: Box<[u64; 1024]>,
    /// Every token BPE-encodes to itself (enables whole-segment shortcuts).
    tokens_stable: bool,
    pub(crate) vocab: Vocab,
    /// Ids of the special tokens, sorted.
    special_ids: Vec<u32>,
    special: Specials,
    pretok: Pretokenizer,
    /// Some token id exceeds 0xFFFF (cache values then carry 17-bit ids).
    pub(crate) wide: bool,
    backend: Backend,
}

/// The encoder's sink: batches piece starts, then per batch
///   (a) block masks -> piece start offsets (branch-light bit flattening),
///   (b) pieces -> key, hash, home bucket, L2 prefetch,
///   (c) probe + emit, prefetching L1 a few pieces ahead.
/// Each phase is a tight loop of its own, which keeps the pre-tokenizer's
/// state in registers and gives every bucket a whole batch of latency.
struct BatchSink<'t, 'a> {
    /// Valid entries of `starts`; `starts[0]` is the start of a piece whose end is not known yet.
    ns: usize,
    cache: &'t PieceCache,
    table: &'t Table,
    out: &'a mut Vec<u32>,
    starts: &'a mut [usize; PCAP + 1],
    keys: &'a mut [BatchKey; PCAP + PF_DIST],
    buckets: &'a mut [*const Bucket; PCAP + PF_DIST],
    scratch: &'a mut Scratch,
    count_only: bool,
    counted: usize,
    /// Benchmark hook: 1 = phase (a) only, 2 = phases (a)+(b), else all.
    stage: u8,
}

impl Sink for BatchSink<'_, '_> {
    #[inline(always)]
    fn block(&mut self, tok: &Tokenizer, text: &[u8], base: usize, b: u64) {
        if b == 0 {
            return;
        }
        let cnt = b.count_ones() as usize;
        // SAFETY: ns <= CHUNK < PCAP - 64, so up to 64 writes fit.
        unsafe {
            let p = self.starts.as_mut_ptr().add(self.ns);
            let mut bb = b;
            // Unconditional writes; entries past `cnt` are junk, overwritten later.
            for i in 0..16 {
                *p.add(i) = base + bb.trailing_zeros() as usize;
                bb &= bb.wrapping_sub(1);
            }
            if cnt > 16 {
                for i in 16..cnt {
                    *p.add(i) = base + bb.trailing_zeros() as usize;
                    bb &= bb.wrapping_sub(1);
                }
            }
        }
        self.ns += cnt;
        if self.ns > CHUNK {
            self.process(tok, text);
        }
    }

    #[inline(always)]
    fn finish(&mut self, tok: &Tokenizer, text: &[u8]) {
        self.starts[self.ns] = text.len();
        self.ns += 1;
        self.process(tok, text);
    }
}

impl BatchSink<'_, '_> {
    /// Encode the `ns - 1` complete pieces buffered in `starts`.
    #[inline(never)]
    fn process(&mut self, tok: &Tokenizer, text: &[u8]) {
        if tok.wide { self.process_w::<true>(tok, text) } else { self.process_w::<false>(tok, text) }
    }

    /// `WIDE`: token ids may exceed 16 bits (see [`crate::cache`]).
    #[inline(always)]
    fn process_w<const WIDE: bool>(&mut self, tok: &Tokenizer, text: &[u8]) {
        #[cfg(target_arch = "x86_64")]
        match tok.backend {
            Backend::Avx512 => unsafe { self.process_avx512::<WIDE>(tok, text) },
            Backend::Avx2 => unsafe { self.process_avx2::<WIDE>(tok, text) },
            _ => self.process_generic::<WIDE>(tok, text),
        }
        #[cfg(not(target_arch = "x86_64"))]
        self.process_generic::<WIDE>(tok, text);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,bmi1,bmi2,popcnt,lzcnt")]
    unsafe fn process_avx512<const WIDE: bool>(&mut self, tok: &Tokenizer, text: &[u8]) {
        self.process_impl(tok, text, |half, kptr, dst| Table::probe_half_avx512::<WIDE>(half, kptr, dst));
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,popcnt,lzcnt")]
    unsafe fn process_avx2<const WIDE: bool>(&mut self, tok: &Tokenizer, text: &[u8]) {
        self.process_impl(tok, text, |half, kptr, dst| Table::probe_half_avx2::<WIDE>(half, kptr, dst));
    }

    #[inline(always)]
    fn process_generic<const WIDE: bool>(&mut self, tok: &Tokenizer, text: &[u8]) {
        unsafe { self.process_impl(tok, text, |half, kptr, dst| Table::probe_half::<WIDE>(half, kptr, dst)) };
    }

    #[inline(always)]
    unsafe fn process_impl(
        &mut self,
        tok: &Tokenizer,
        text: &[u8],
        probe_half: impl Fn(*const u8, *const u64, *mut u32) -> usize,
    ) {
        let np = self.ns - 1;
        if self.stage == 1 {
            self.counted += np;
            self.starts[0] = self.starts[np];
            self.ns = 1;
            return;
        }
        let table = self.table;
        let starts = self.starts.as_ptr();
        let keys = self.keys.as_mut_ptr();
        let buckets = self.buckets.as_mut_ptr();
        // (b) key, hash and prefetch every piece.
        // Hoist the `s + 16 <= text.len()` check out of the hot loop so LLVM
        // keeps the mask table base pointer in a register with zero calls.
        let tbase = table.base();
        let shift = table.shift();
        let text_ptr = text.as_ptr();
        let safe_end = text.len().saturating_sub(16);
        let mut fast_np = np;
        while fast_np > 0 && *starts.add(fast_np - 1) > safe_end {
            fast_np -= 1;
        }
        for i in 0..fast_np {
            // SAFETY: i + 1 < ns <= PCAP + 1; starts[i] + 16 <= text.len().
            let s = *starts.add(i);
            let len = *starts.add(i + 1) - s;
            if len <= CACHE_MAX_LEN {
                let (k0, k1) = key_fast(text_ptr.add(s), len);
                let key0 = !k0;
                let key1 = k1 | ((len as u64) << 56);
                let bucket = tbase.add((cache_hash(key0, key1) >> shift) as usize);
                prefetch_l2(bucket as *const u8);
                *keys.add(i) = BatchKey([key0, key1]);
                *buckets.add(i) = bucket;
            } else {
                *keys.add(i) = BatchKey([0, 0]);
                *buckets.add(i) = tbase;
            }
        }
        for i in fast_np..np {
            // SAFETY: i + 1 < ns <= PCAP + 1.
            let s = *starts.add(i);
            let len = *starts.add(i + 1) - s;
            if len <= CACHE_MAX_LEN {
                let (k0, k1) = key_from_slice(&text[s..s + len]);
                let key0 = !k0;
                let key1 = k1 | ((len as u64) << 56);
                let bucket = tbase.add((cache_hash(key0, key1) >> shift) as usize);
                prefetch_l2(bucket as *const u8);
                *keys.add(i) = BatchKey([key0, key1]);
                *buckets.add(i) = bucket;
            } else {
                *keys.add(i) = BatchKey([0, 0]);
                *buckets.add(i) = tbase;
            }
        }
        if self.stage == 2 {
            self.counted += np + (*keys).0[0] as usize;
            self.starts[0] = self.starts[np];
            self.ns = 1;
            return;
        }
        // (c) probe and emit. Branch-free in the common case: store the
        // probed value's 8 lanes at the cursor and advance by its token count
        // only if the home bucket held the key; everything else takes the cold
        // slow path. Invariant: capacity >= w + 8 * (iterations left + 1).
        let out = &mut *self.out;
        out.reserve(8 * np + 8);
        let mut w = out.len();
        let mut dst = out.as_mut_ptr();
        // Prime L1 with the first PF_DIST buckets and pad the tail so the loop
        // issues branch-free L1 prefetches PF_DIST pieces ahead.
        for j in 0..PF_DIST {
            *buckets.add(np + j) = tbase;
        }
        for j in 0..PF_DIST.min(np) {
            prefetch_l1(*buckets.add(j) as *const u8);
        }
        for i in 0..np {
            // SAFETY: see the capacity invariant; `keys[i]`/`buckets[i]` are filled,
            // and `buckets[i + PF_DIST]` is valid (padded with `tbase`).
            prefetch_l1(*buckets.add(i + PF_DIST) as *const u8);
            let kptr = (*keys.add(i)).0.as_ptr();
            let half = *buckets.add(i) as *const u8;
            let cnt = {
                let c = probe_half(half, kptr, dst.add(w));
                if c != 0 { c } else { probe_half(half.add(64), kptr, dst.add(w)) }
            };
            w += cnt;
            if cnt == 0 {
                out.set_len(w);
                let start = *starts.add(i);
                let end = *starts.add(i + 1);
                let [key0, key1] = (*keys.add(i)).0;
                tok.emit_slow(text, start, end, key0, key1, out, table, self.scratch);
                out.reserve(8 * (np - i) + 8);
                w = out.len();
                dst = out.as_mut_ptr();
            }
        }
        // SAFETY: every element below w was written.
        out.set_len(w);
        if self.count_only {
            self.counted += out.len();
            out.clear();
        }
        self.starts[0] = self.starts[np];
        self.ns = 1;
        // Pick up a grown table for the next batch.
        self.table = self.cache.table();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn run_avx2<S: Sink, const CHECK: bool>(t: &Tokenizer, text: &[u8], sink: &mut S) -> bool {
    pretokenize::<_, S, CHECK>(crate::classify::Avx2, t, text, sink)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn run_avx512<S: Sink, const CHECK: bool>(t: &Tokenizer, text: &[u8], sink: &mut S) -> bool {
    pretokenize::<_, S, CHECK>(crate::classify::Avx512, t, text, sink)
}

impl Tokenizer {
    /// Build the GPT-2 tokenizer (r50k_base ranks, `<|endoftext|>` = 50256).
    pub fn new_gpt2() -> Self {
        let tokens = vocab::parse_tiktoken(vocab::R50K_BASE);
        Self::from_ranks(tokens, vec![(vocab::ENDOFTEXT.as_bytes().to_vec(), vocab::ENDOFTEXT_ID)])
    }

    /// Build the DeepSeek-V3 tokenizer: 127,997 mergeable tokens (ids 3 to
    /// 127,999) and the 818 added tokens of `deepseek-ai/DeepSeek-V3`
    /// (`<｜begin▁of▁sentence｜>` = 0, `<｜end▁of▁sentence｜>` = 1, ...).
    /// Output is identical to Hugging Face `tokenizers` with that
    /// checkpoint's `tokenizer.json` (and `add_special_tokens=False`).
    ///
    /// DeepSeek-V3.1, V3.2, R1 and V4 use the same BPE and pre-tokenizer;
    /// only some of their added tokens differ (see
    /// [`Tokenizer::new_deepseek_v3_with_added_tokens`]).
    pub fn new_deepseek_v3() -> Self {
        let f = vocab::parse_bpe(vocab::DEEPSEEK_V3);
        Self::build(Spec { tokens: f.tokens, merges: Some(f.merges), special: f.added, pretok: Pretokenizer::DeepSeekV3 })
    }

    /// [`Tokenizer::new_deepseek_v3`] with other added tokens, for later
    /// DeepSeek checkpoints (same BPE, some different added tokens). Each
    /// `(content, id)` replaces DeepSeek-V3's added token with that id or that
    /// content, or adds one; ids above 128,814 left out up to the largest one
    /// given get placeholders (`<｜place▁holder▁no▁{id - 128000}｜>`, like
    /// V3's). Pass a checkpoint's `tokenizer.json` `added_tokens` as is, or
    /// just the ones that changed:
    ///
    /// ```
    /// // DeepSeek-R1: V3's added tokens with <think> and </think> at 128798-9.
    /// let r1 = turbotoken::Tokenizer::new_deepseek_v3_with_added_tokens(&[("<think>", 128798), ("</think>", 128799)]);
    /// assert_eq!(r1.encode_with_special("<｜Assistant｜><think>"), [128804, 128798]);
    /// ```
    ///
    /// # Panics
    /// If an id collides with a mergeable token (3..=127999) or the ids are
    /// not dense.
    pub fn new_deepseek_v3_with_added_tokens(added: &[(&str, u32)]) -> Self {
        let f = vocab::parse_bpe(vocab::DEEPSEEK_V3);
        let ids: std::collections::HashSet<u32> = added.iter().map(|&(_, id)| id).collect();
        let contents: std::collections::HashSet<&[u8]> = added.iter().map(|&(s, _)| s.as_bytes()).collect();
        let mut special: Vec<(Vec<u8>, u32)> =
            f.added.into_iter().filter(|(b, id)| !ids.contains(id) && !contents.contains(b.as_slice())).collect();
        special.extend(added.iter().map(|&(s, id)| (s.as_bytes().to_vec(), id)));
        let have: std::collections::HashSet<u32> = special.iter().map(|&(_, id)| id).collect();
        let max = special.iter().map(|&(_, id)| id).max().unwrap_or(0);
        for id in 128_815..=max {
            if !have.contains(&id) {
                special.push((format!("<｜place▁holder▁no▁{}｜>", id - 128_000).into_bytes(), id));
            }
        }
        Self::build(Spec { tokens: f.tokens, merges: Some(f.merges), special, pretok: Pretokenizer::DeepSeekV3 })
    }

    /// Build from a dense rank table (rank == token id) plus special tokens,
    /// with tiktoken's BPE rule and the GPT-2 pre-tokenizer.
    pub fn from_ranks(tokens: Vec<Vec<u8>>, special: Vec<(Vec<u8>, u32)>) -> Self {
        let tokens = tokens.into_iter().enumerate().map(|(i, t)| (i as u32, t)).collect();
        Self::build(Spec { tokens, merges: None, special, pretok: Pretokenizer::Gpt2 })
    }

    pub(crate) fn build(spec: Spec) -> Self {
        let Spec { tokens, merges, special, pretok } = spec;
        let max_id = tokens.iter().map(|&(id, _)| id).max().expect("no tokens");
        assert!(max_id <= MAX_CACHED_ID, "token ids must be below {}", MAX_CACHED_ID + 1);
        let wide = max_id >= 0xFFFF;
        let map: HashMap<&[u8], u32> = tokens.iter().map(|(i, t)| (t.as_slice(), *i)).collect();
        assert_eq!(map.len(), tokens.len(), "duplicate tokens");

        let mut byte_tok = [0u32; 256];
        for b in 0..=255u8 {
            byte_tok[b as usize] = *map.get(&[b][..]).expect("every byte must be a token");
        }

        let pieces = PerfectTable::build(
            tokens.iter().filter(|(_, t)| t.len() <= MAX_INLINE).map(|(i, t)| (t.as_slice(), *i)),
        );
        let long = LongTable::build(tokens.iter().filter(|(_, t)| t.len() > MAX_INLINE).map(|(i, t)| (t.as_slice(), *i)));

        let pairs = match &merges {
            Some(m) => {
                let bytes: HashMap<u32, &[u8]> = tokens.iter().map(|(i, t)| (*i, t.as_slice())).collect();
                for &(a, b, id) in m {
                    let cat = [bytes[&a], bytes[&b]].concat();
                    assert_eq!(cat, bytes[&id], "merge ({a}, {b}) does not make token {id}");
                }
                m.clone()
            }
            None => {
                // Every (a, b) whose concatenation is a token, under any split.
                let mut pairs = Vec::new();
                for (id, t) in &tokens {
                    for k in 1..t.len() {
                        if let (Some(&a), Some(&b)) = (map.get(&t[..k]), map.get(&t[k..])) {
                            pairs.push((a, b, *id));
                        }
                    }
                }
                pairs
            }
        };
        let pairs = PairTable::build(&pairs, &byte_tok);

        let mut join = Box::new([0u64; 1024]);
        for (_, t) in &tokens {
            for w in t.windows(2) {
                let i = ((w[0] as usize) << 8) | w[1] as usize;
                join[i >> 6] |= 1 << (i & 63);
            }
        }

        // Check that BPE(bytes(t)) == [t] for every token.
        let tokens_stable = {
            let mut toks = [0u32; SMALL_MAX];
            let mut ranks = [0u32; SMALL_MAX];
            let mut big = Vec::new();
            tokens.iter().all(|(id, t)| {
                if t.len() < 2 {
                    true
                } else if t.len() <= SMALL_MAX {
                    let m = bpe_small(&pairs, &byte_tok, t, &mut toks, &mut ranks);
                    m == 1 && toks[0] == *id
                } else {
                    big.clear();
                    bpe_large(&pairs, &byte_tok, t, &mut big);
                    big == [*id]
                }
            })
        };
        // With a merge list, a piece that is a token is still BPE-encoded
        // (Hugging Face's `ignore_merges = false`), which equals the token
        // only if every token is stable; the encoder looks whole pieces up.
        assert!(merges.is_none() || tokens_stable, "unsupported vocabulary: some token does not BPE-encode to itself");

        let preload: Vec<(u64, u64, u64, u64)> = tokens
            .iter()
            .filter(|(_, t)| (1..=CACHE_MAX_LEN).contains(&t.len()))
            .map(|(i, t)| {
                let (k0, k1) = key_from_slice(t);
                let (w2, w3) = pack_value(&[*i]);
                (!k0, k1 | ((t.len() as u64) << 56), w2, w3)
            })
            .collect();
        let cache = PieceCache::new(&preload);

        // Decoding table over all ids, which must be 0..n without gaps.
        let n_vocab = tokens.len() + special.len();
        let mut all: Vec<Option<Vec<u8>>> = vec![None; n_vocab];
        for (id, b) in tokens.into_iter().chain(special.iter().cloned().map(|(b, id)| (id, b))) {
            let slot = all.get_mut(id as usize).unwrap_or_else(|| panic!("token ids must be 0..{n_vocab} without gaps"));
            assert!(slot.is_none(), "token id {id} used twice");
            *slot = Some(b);
        }
        let all: Vec<Vec<u8>> = all.into_iter().map(Option::unwrap).collect();
        let vocab = Vocab::new(&all);
        let mut special_ids: Vec<u32> = special.iter().map(|&(_, id)| id).collect();
        special_ids.sort_unstable();

        Tokenizer {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            pieces,
            cache,
            long,
            pairs,
            byte_tok,
            join,
            tokens_stable,
            vocab,
            special_ids,
            special: Specials::new(special),
            pretok,
            wide,
            backend: Backend::detect(),
        }
    }

    /// The process-wide shared GPT-2 tokenizer.
    pub fn gpt2() -> &'static Tokenizer {
        static T: std::sync::OnceLock<Tokenizer> = std::sync::OnceLock::new();
        T.get_or_init(Tokenizer::new_gpt2)
    }

    /// The process-wide shared DeepSeek-V3 tokenizer (see [`Tokenizer::new_deepseek_v3`]).
    pub fn deepseek_v3() -> &'static Tokenizer {
        static T: std::sync::OnceLock<Tokenizer> = std::sync::OnceLock::new();
        T.get_or_init(Tokenizer::new_deepseek_v3)
    }

    pub fn pretokenizer(&self) -> Pretokenizer {
        self.pretok
    }

    /// The special (added) tokens as `(bytes, id)`.
    pub fn special_tokens(&self) -> &[(Vec<u8>, u32)] {
        &self.special.list
    }

    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// Force a specific backend (panics if unsupported on this CPU).
    pub fn with_backend(mut self, b: Backend) -> Self {
        assert!(b.supported(), "backend {b:?} not supported on this CPU");
        self.backend = b;
        self
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.n_tokens()
    }

    pub fn n_pairs(&self) -> usize {
        self.pairs.len
    }

    /// Benchmark hook: run BPE variant `v` on `piece` (len 2..=SMALL_MAX).
    #[doc(hidden)]
    pub fn __bpe_variant(&self, piece: &[u8], v: u8, toks: &mut [u32; SMALL_MAX], ranks: &mut [u32; SMALL_MAX]) -> usize {
        match v {
            0 => crate::bpe::bpe_small_shift(&self.pairs, &self.byte_tok, piece, toks, ranks),
            2 => {
                let d = self.exp_dense();
                crate::bpe::bpe_small_with(&self.pairs, |a, b| {
                    if (a | b) < 1024 {
                        let v = unsafe { *d.get_unchecked(((a as usize) << 10) | b as usize) };
                        if v == 0xFFFF { u32::MAX } else { v as u32 }
                    } else {
                        self.pairs.get(a, b)
                    }
                }, &self.byte_tok, piece, toks, ranks)
            }
            3 => {
                let pp = self.exp_perfect();
                crate::bpe::bpe_small_with(&self.pairs, |a, b| pp.get(a, b), &self.byte_tok, piece, toks, ranks)
            }
            4 => {
                let d = self.exp_dense2k();
                crate::bpe::bpe_small_with(&self.pairs, |a, b| {
                    if (a | b) < 2048 {
                        let v = unsafe { *d.get_unchecked(((a as usize) << 11) | b as usize) };
                        if v == 0xFFFF { u32::MAX } else { v as u32 }
                    } else {
                        self.pairs.get(a, b)
                    }
                }, &self.byte_tok, piece, toks, ranks)
            }
            _ => {
                #[cfg(target_arch = "x86_64")]
                if matches!(self.backend, Backend::Avx2 | Backend::Avx512) {
                    return unsafe { crate::bpe::bpe_small_avx2(&self.pairs, &self.byte_tok, piece, toks, ranks) };
                }
                bpe_small(&self.pairs, &self.byte_tok, piece, toks, ranks)
            }
        }
    }

    fn exp_dense(&self) -> &'static [u16] {
        static D: std::sync::OnceLock<Box<[u16]>> = std::sync::OnceLock::new();
        D.get_or_init(|| {
            let mut d = vec![0xFFFFu16; 1 << 20];
            for a in 0..1024u32 { for b in 0..1024u32 {
                let r = self.pairs.get(a, b);
                if r != u32::MAX { d[((a as usize) << 10) | b as usize] = r as u16; }
            }}
            d.into_boxed_slice()
        })
    }

    fn exp_dense2k(&self) -> &'static [u16] {
        static D: std::sync::OnceLock<Box<[u16]>> = std::sync::OnceLock::new();
        D.get_or_init(|| {
            let mut d = vec![0xFFFFu16; 1 << 22];
            for a in 0..2048u32 { for b in 0..2048u32 {
                let r = self.pairs.get(a, b);
                if r != u32::MAX { d[((a as usize) << 11) | b as usize] = r as u16; }
            }}
            d.into_boxed_slice()
        })
    }

    fn exp_perfect(&self) -> &'static crate::table::PerfectPairs {
        static P: std::sync::OnceLock<crate::table::PerfectPairs> = std::sync::OnceLock::new();
        P.get_or_init(|| crate::table::PerfectPairs::build(&self.pairs.entries()))
    }

    /// Whether every token BPE-encodes to itself (true for GPT-2 and DeepSeek-V3).
    pub fn tokens_stable(&self) -> bool {
        self.tokens_stable
    }

    /// Bytes used by the whole-piece lookup table.
    pub fn piece_table_bytes(&self) -> usize {
        self.pieces.memory_bytes()
    }

    #[inline(always)]
    /// Pre-tokenize `text` into `sink`. With `CHECK`, returns whether `text`
    /// is valid UTF-8 (any bytes are fine); without, `text` must be UTF-8.
    unsafe fn run<S: Sink, const CHECK: bool>(&self, text: &[u8], sink: &mut S) -> bool {
        match self.pretok {
            Pretokenizer::Gpt2 => match self.backend {
                #[cfg(target_arch = "aarch64")]
                Backend::Neon => pretokenize_neon::<S, CHECK>(self, text, sink),
                #[cfg(target_arch = "x86_64")]
                Backend::Avx512 => run_avx512::<S, CHECK>(self, text, sink),
                #[cfg(target_arch = "x86_64")]
                Backend::Avx2 => run_avx2::<S, CHECK>(self, text, sink),
                _ => pretokenize::<_, S, CHECK>(Scalar, self, text, sink),
            },
            Pretokenizer::DeepSeekV3 => match self.backend {
                #[cfg(target_arch = "aarch64")]
                Backend::Neon => deepseek::pretokenize::<_, S, CHECK>(crate::classify::Neon, self, text, sink),
                #[cfg(target_arch = "x86_64")]
                Backend::Avx512 => deepseek::run_avx512::<S, CHECK>(self, text, sink),
                #[cfg(target_arch = "x86_64")]
                Backend::Avx2 => deepseek::run_avx2::<S, CHECK>(self, text, sink),
                _ => deepseek::pretokenize::<_, S, CHECK>(Scalar, self, text, sink),
            },
        }
    }

    fn with_local<R>(&self, f: impl FnOnce(&mut Local) -> R) -> R {
        let mut f = Some(f);
        let r = LOCAL.try_with(|c| {
            let mut slot = c.try_borrow_mut().ok()?;
            let local = match slot.as_mut() {
                Some(l) if l.owner == self.id => l,
                _ => {
                    *slot = Some(Local::new(self.id, self.wide));
                    slot.as_mut().unwrap()
                }
            };
            Some((f.take().unwrap())(local))
        });
        match r {
            Ok(Some(r)) => r,
            _ => (f.take().unwrap())(&mut Local::new(self.id, self.wide)),
        }
    }

    /// Run the batched pipeline over `text`; returns the token count if `count_only`.
    ///
    /// # Safety
    /// `text` must be valid UTF-8.
    unsafe fn encode_batched(&self, text: &[u8], out: &mut Vec<u32>, count_only: bool) -> usize {
        self.encode_staged::<false>(text, out, count_only, 0).0
    }

    /// Benchmark hook: run only the first `stage` phases of the batched pipeline (0 = all).
    #[doc(hidden)]
    pub fn __stage(&self, text: &str, stage: u8) -> usize {
        let mut v = Vec::new();
        unsafe { self.encode_staged::<false>(text.as_bytes(), &mut v, true, stage).0 }
    }

    /// Returns (token count if `count_only`, whether `text` is valid UTF-8).
    ///
    /// # Safety
    /// Without `CHECK`, `text` must be valid UTF-8. With it any bytes are
    /// fine (the output is unspecified for invalid ones).
    unsafe fn encode_staged<const CHECK: bool>(
        &self,
        text: &[u8],
        out: &mut Vec<u32>,
        count_only: bool,
        stage: u8,
    ) -> (usize, bool) {
        self.with_local(|local| {
            if text.is_empty() {
                return (0, true);
            }
            let cache = &self.cache;
            local.scratch.cache = cache;
            let table = cache.table();
            local.starts[0] = 0;
            let mut sink = BatchSink {
                ns: 1,
                cache,
                table,
                out,
                starts: &mut local.starts,
                keys: &mut local.keys,
                buckets: &mut local.buckets,
                scratch: &mut local.scratch,
                count_only,
                counted: 0,
                stage,
            };
            let valid = self.run::<_, CHECK>(text, &mut sink);
            let counted = sink.counted;
            let sc = &mut local.scratch;
            if sc.pending > 0 {
                cache.note_inserts(table, sc.pending);
                sc.pending = 0;
            }
            (counted, valid)
        })
    }

    /// Presize the piece cache for an input of `bytes` bytes.
    ///
    /// The number of distinct pre-tokens grows sublinearly with corpus size
    /// (Heaps' law); on English web text about 20 * bytes^0.53 (340K for
    /// 100 MB, 1.4M for 1.5 GB). Other text may need more, and then the
    /// cache still grows as usual.
    pub(crate) fn presize(&self, bytes: usize) {
        if bytes >= 4 << 20 && std::env::var_os("TT_NO_RESERVE").is_none() {
            self.cache.reserve((20.0 * (bytes as f64).powf(0.53)) as usize);
        }
    }

    /// (entries, slots) of the shared piece cache.
    pub fn cache_stats(&self) -> (usize, usize) {
        self.cache.stats()
    }

    /// Encode `text` as ordinary text (special tokens are not recognised),
    /// appending token ids to `out`. Equivalent to tiktoken's `encode_ordinary`.
    pub fn encode_ordinary_into(&self, text: &str, out: &mut Vec<u32>) {
        // SAFETY: &str is valid UTF-8, which the pre-tokenizer relies on.
        unsafe { self.encode_bytes_into(text.as_bytes(), out) }
    }

    /// # Safety
    /// `text` must be valid UTF-8.
    pub(crate) unsafe fn encode_bytes_into(&self, text: &[u8], out: &mut Vec<u32>) {
        out.reserve(text.len() / 4 + 16);
        self.encode_batched(text, out, false);
    }

    /// Encode arbitrary bytes, appending to `out`; returns whether they are
    /// valid UTF-8 (validated during pre-tokenization, at no extra pass). If
    /// not, what was appended is unspecified.
    #[allow(dead_code)]
    pub(crate) fn encode_bytes_checked(&self, text: &[u8], out: &mut Vec<u32>) -> bool {
        out.reserve(text.len() / 4 + 16);
        // SAFETY: CHECK makes any input acceptable.
        unsafe { self.encode_staged::<true>(text, out, false, 0).1 }
    }

    /// Encode a corpus of documents joined by `separator` (e.g. `"<|endoftext|>"`)
    /// on the calling thread. Documents are exactly `text.split(separator)`; the
    /// separator itself is not encoded. See [`DocBatch`] for the layout, and
    /// `encode_docs_parallel` for the multi-threaded version.
    pub fn encode_docs(&self, text: &str, separator: &str) -> DocBatch {
        match self.docs_seq(text.as_bytes(), separator, false) {
            Ok(b) => b,
            Err(_) => unreachable!("&str is valid UTF-8"),
        }
    }

    /// [`Tokenizer::encode_docs`] on raw bytes, validating UTF-8 as it goes.
    pub fn encode_docs_bytes(&self, bytes: &[u8], separator: &str) -> Result<DocBatch, std::str::Utf8Error> {
        self.docs_seq(bytes, separator, true)
    }

    fn docs_seq(&self, text: &[u8], separator: &str, validate: bool) -> Result<DocBatch, std::str::Utf8Error> {
        assert!(!separator.is_empty(), "empty separator");
        self.presize(text.len());
        let finder = memchr::memmem::Finder::new(separator.as_bytes());
        let mut tokens = Vec::with_capacity(text.len() / 3 + 16);
        let mut lens = Vec::new();
        // SAFETY: validated as we go, or `text` came from a &str.
        if unsafe { self.encode_docs_chunk(text, &finder, separator.len(), true, validate, &mut tokens, &mut lens) }
            .is_err()
        {
            return Err(std::str::from_utf8(text).unwrap_err());
        }
        let mut offsets = Vec::with_capacity(lens.len() + 1);
        offsets.push(0);
        let mut acc = 0;
        for l in lens {
            acc += l;
            offsets.push(acc);
        }
        Ok(DocBatch { tokens, offsets })
    }

    /// Encode the documents of `chunk` (split by the separator `finder`
    /// finds), appending tokens to `toks` and each document's token count to
    /// `lens`. If `keep_empty_tail` is false, an empty remainder after a final
    /// separator is not a document. With `validate`, each document is checked
    /// to be UTF-8 right before it is encoded (while it is in L1), and
    /// `Err(())` is returned at the first invalid one.
    ///
    /// # Safety
    /// Without `validate`, `chunk` must be valid UTF-8. The separator must be
    /// a whole UTF-8 string.
    pub(crate) unsafe fn encode_docs_chunk(
        &self,
        chunk: &[u8],
        finder: &memchr::memmem::Finder<'_>,
        sep_len: usize,
        keep_empty_tail: bool,
        validate: bool,
        toks: &mut Vec<u32>,
        lens: &mut Vec<usize>,
    ) -> Result<(), ()> {
        toks.reserve(chunk.len() / 3 + 64);
        self.with_local(|local| {
            let cache = &self.cache;
            local.scratch.cache = cache;
            let mut table = cache.table();
            {
                let mut encode_doc = |d: &[u8]| -> Result<(), ()> {
                    let before = toks.len();
                    if !d.is_empty() {
                        local.starts[0] = 0;
                        let mut sink = BatchSink {
                            ns: 1,
                            cache,
                            table,
                            out: toks,
                            starts: &mut local.starts,
                            keys: &mut local.keys,
                            buckets: &mut local.buckets,
                            scratch: &mut local.scratch,
                            count_only: false,
                            counted: 0,
                            stage: 0,
                        };
                        let valid = if validate {
                            self.run::<_, true>(d, &mut sink)
                        } else {
                            self.run::<_, false>(d, &mut sink)
                        };
                        table = sink.table;
                        if validate && !valid {
                            return Err(());
                        }
                    }
                    lens.push(toks.len() - before);
                    Ok(())
                };
                let mut start = 0;
                for i in finder.find_iter(chunk) {
                    encode_doc(&chunk[start..i])?;
                    start = i + sep_len;
                }
                if keep_empty_tail || start < chunk.len() {
                    encode_doc(&chunk[start..])?;
                }
            }
            let sc = &mut local.scratch;
            if sc.pending > 0 {
                cache.note_inserts(table, sc.pending);
                sc.pending = 0;
            }
            Ok(())
        })
    }

    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        self.encode_ordinary_into(text, &mut out);
        out
    }

    /// Encode, recognising special tokens (`<|endoftext|>`) anywhere in `text`.
    /// Equivalent to tiktoken's `encode(text, allowed_special="all")`, and to
    /// Hugging Face's `encode(text, add_special_tokens=False)` (which always
    /// splits out added tokens, leftmost-longest).
    pub fn encode_with_special(&self, text: &str) -> Vec<u32> {
        self.encode_with_allowed_special(text, &|_| true)
    }

    /// Encode, recognising the special tokens whose id `allowed` accepts;
    /// any others are ordinary text.
    pub fn encode_with_allowed_special(&self, text: &str, allowed: &dyn Fn(u32) -> bool) -> Vec<u32> {
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let mut seg = 0;
        // SAFETY (both calls): special tokens are whole UTF-8 strings, so the
        // segments between them are char boundaries of `text`.
        while let Some((i, len, id)) = self.special.find(bytes, seg, allowed) {
            unsafe { self.encode_bytes_into(&bytes[seg..i], &mut out) };
            out.push(id);
            seg = i + len;
        }
        unsafe { self.encode_bytes_into(&bytes[seg..], &mut out) };
        out
    }

    /// The first special token in `text` whose id `allowed` accepts, as
    /// (start byte, length, id); leftmost-longest, like the encoders.
    pub fn find_special(&self, text: &str, allowed: &dyn Fn(u32) -> bool) -> Option<(usize, usize, u32)> {
        self.special.find(text.as_bytes(), 0, allowed)
    }

    /// Number of tokens `encode_ordinary(text)` would produce.
    pub fn count(&self, text: &str) -> usize {
        let mut scratch = Vec::with_capacity(8 * CHUNK + 8);
        // SAFETY: &str is valid UTF-8.
        unsafe { self.encode_batched(text.as_bytes(), &mut scratch, true) }
    }

    /// Benchmark hook: pre-tokenize only (mode 0) or pre-tokenize + vocab lookup (mode 1).
    #[doc(hidden)]
    pub fn __scan(&self, text: &str, mode: u8) -> usize {
        unsafe {
            let mut acc = 0usize;
            if mode == 0 {
                // data dependency on every piece so the loop is not elided
                let mut s = PerPiece::new(|_: &Tokenizer, _: &[u8], a: usize, b: usize| acc += b - a);
                self.run::<_, false>(text.as_bytes(), &mut s);
            } else {
                let mut s = PerPiece::new(|tok: &Tokenizer, text: &[u8], start: usize, end: usize| {
                    let len = end - start;
                    if len <= MAX_INLINE {
                        let (k0, k1) = Tokenizer::key_at(text, start, len);
                        let h = hash_key(k0, k1, len);
                        acc += (tok.pieces.get(h, k0, k1, len) != NOT_FOUND) as usize;
                    }
                });
                self.run::<_, false>(text.as_bytes(), &mut s);
            }
            acc
        }
    }

    /// Pre-tokenize only: byte ranges of the regex pieces.
    pub fn pretokenize(&self, text: &str) -> Vec<(usize, usize)> {
        let mut v = Vec::new();
        let mut sink = PerPiece::new(|_: &Tokenizer, _: &[u8], a: usize, b: usize| v.push((a, b)));
        unsafe { self.run::<_, false>(text.as_bytes(), &mut sink) };
        drop(sink);
        v
    }

    /// Decode token ids to bytes.
    pub fn decode_bytes(&self, toks: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(toks.len() * 6 + 32);
        self.decode_into(toks, &mut out);
        out
    }

    /// Decode token ids, appending to `out`.
    pub fn decode_into(&self, toks: &[u32], out: &mut Vec<u8>) {
        let offs = &self.vocab.offsets;
        let arena = self.vocab.bytes.as_ptr();
        let ntok = offs.len() - 1;
        for &t in toks {
            let t = t as usize;
            assert!(t < ntok, "invalid token id {t}");
            // SAFETY: t < ntok; the arena carries 32 bytes of tail padding, so a
            // 16-byte over-read past any token stays in bounds.
            unsafe {
                let a = *offs.get_unchecked(t) as usize;
                let len = *offs.get_unchecked(t + 1) as usize - a;
                out.reserve(len.max(16));
                let dst = out.as_mut_ptr().add(out.len());
                if len <= 16 {
                    core::ptr::copy_nonoverlapping(arena.add(a), dst, 16);
                } else {
                    core::ptr::copy_nonoverlapping(arena.add(a), dst, len);
                }
                out.set_len(out.len() + len);
            }
        }
    }

    /// Decode to a `String` (lossy on invalid UTF-8, like tiktoken's `decode`).
    pub fn decode(&self, toks: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(toks)).into_owned()
    }

    /// Bytes of one token.
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.vocab.token(id)
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_ids.binary_search(&id).is_ok()
    }

    // -- piece emission -----------------------------------------------------

    #[inline(always)]
    fn key_at(text: &[u8], start: usize, len: usize) -> (u64, u64) {
        if start + 16 <= text.len() {
            // SAFETY: 16 bytes readable from start.
            unsafe { key_fast(text.as_ptr().add(start), len) }
        } else {
            key_from_slice(&text[start..start + len])
        }
    }

    /// Everything the phase-2 fast path rejects: misses, pieces displaced past
    /// their home bucket, half-written slots and pieces > [`CACHE_MAX_LEN`].
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn emit_slow(
        &self,
        text: &[u8],
        start: usize,
        end: usize,
        key0: u64,
        key1: u64,
        out: &mut Vec<u32>,
        table: &Table,
        local: &mut Scratch,
    ) {
        let len = end - start;
        let h = cache_hash(key0, key1);
        // Diagnostics, compiled in only with `--cfg tt_stats`.
        #[cfg(tt_stats)]
        {
            SLOW_STATS[0].fetch_add(1, Ordering::Relaxed);
            if len > CACHE_MAX_LEN {
                SLOW_STATS[1].fetch_add(1, Ordering::Relaxed);
            } else if let Probe::Hit(..) = table.lookup(key0, key1, h) {
                SLOW_STATS[2].fetch_add(1, Ordering::Relaxed);
            }
        }
        if len > CACHE_MAX_LEN {
            return self.emit_long(text, start, end, out, table, local);
        }
        let p = &text[start..end];
        // Short pieces that encode to more than INLINE_TOKS tokens (e.g. code
        // indentation, non-ASCII runs) live in the thread-local overflow cache.
        // Check it before walking the full shared-cache probe chain!
        if len > INLINE_TOKS && !local.long.is_empty() && local.long.emit(h, p, out) {
            return;
        }
        let (ins_start, ins_end) = match table.lookup(key0, key1, h) {
            Probe::Hit(w2, w3) => return unpack_into(w2, w3, out),
            Probe::Miss(s, e) => (s, e),
        };
        let before = out.len();
        if !table.vocab_complete() {
            let (k0, k1) = (!key0, key1 & ((1 << 56) - 1));
            let t = self.pieces.get(hash_key(k0, k1, len), k0, k1, len);
            if t != NOT_FOUND {
                out.push(t);
            } else {
                self.bpe_split(text, start, end, out, table, local);
            }
        } else {
            self.bpe_split(text, start, end, out, table, local);
        }
        if out.len() - before > INLINE_TOKS {
            local.long.insert(h, p, &out[before..]);
        } else {
            self.cache_insert_at(ins_start, ins_end, key0, key1, &out[before..], table, local);
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn cache_insert_at(
        &self,
        start: usize,
        end: usize,
        key0: u64,
        key1: u64,
        toks: &[u32],
        table: &Table,
        local: &mut Scratch,
    ) {
        if toks.len() <= INLINE_TOKS && start < end {
            let (w2, w3) = pack_value(toks);
            if table.insert_at(start, end, key0, key1, w2, w3) {
                local.pending += 1;
                if local.pending >= 64 {
                    // SAFETY: set by encode_staged for the duration of the call.
                    unsafe { (*local.cache).note_inserts(table, local.pending) };
                    local.pending = 0;
                }
            }
        }
    }

    /// A piece of more than [`CACHE_MAX_LEN`] bytes.
    fn emit_long(&self, text: &[u8], start: usize, end: usize, out: &mut Vec<u32>, table: &Table, local: &mut Scratch) {
        let p = &text[start..end];
        let h = hash_bytes(p);
        if local.long.emit(h, p, out) {
            return;
        }
        let before = out.len();
        if p.len() <= MAX_INLINE {
            let (k0, k1) = Self::key_at(text, start, p.len());
            let t = self.pieces.get(hash_key(k0, k1, p.len()), k0, k1, p.len());
            if t != NOT_FOUND {
                out.push(t);
                local.long.insert(h, p, &out[before..]);
                return;
            }
        } else if let Some(t) = self.long.get_with_hash(h, p, &self.vocab) {
            out.push(t);
            local.long.insert(h, p, &out[before..]);
            return;
        }
        self.bpe_split(text, start, end, out, table, local);
        local.long.insert(h, p, &out[before..]);
    }

    #[inline(always)]
    fn joinable(&self, a: u8, b: u8) -> bool {
        let i = ((a as usize) << 8) | b as usize;
        // SAFETY: i < 65536 = 1024 * 64.
        unsafe { (*self.join.get_unchecked(i >> 6) >> (i & 63)) & 1 != 0 }
    }

    /// Exact BPE of a piece known not to be a single token.
    ///
    /// No merge can ever produce a part spanning bytes (a, b) unless some token
    /// contains `a b` adjacently, so the piece is cut at every pair that occurs
    /// in no token and the segments are encoded independently. For GPT-2 only
    /// 2689 of the 65536 byte pairs occur inside tokens, so long CJK / Cyrillic
    /// runs collapse into tiny segments that hit the lookup tables.
    fn bpe_split(&self, text: &[u8], start: usize, end: usize, out: &mut Vec<u32>, table: &Table, local: &mut Scratch) {
        let p = &text[start..end];
        let mut s = 0;
        for i in 1..p.len() {
            if !self.joinable(p[i - 1], p[i]) {
                self.emit_segment(text, start + s, start + i, out, table, local);
                s = i;
            }
        }
        if s == 0 {
            self.bpe_plain(p, out, local);
        } else {
            self.emit_segment(text, start + s, end, out, table, local);
        }
    }

    /// Encode an unsplittable segment (may itself be a token).
    #[inline]
    fn emit_segment(&self, text: &[u8], start: usize, end: usize, out: &mut Vec<u32>, table: &Table, local: &mut Scratch) {
        let len = end - start;
        if len == 1 {
            out.push(self.byte_tok[text[start] as usize]);
            return;
        }
        if !self.tokens_stable {
            // Some token does not BPE to itself: no whole-segment shortcut.
            self.bpe_plain(&text[start..end], out, local);
            return;
        }
        if len <= CACHE_MAX_LEN {
            let (k0, k1) = Self::key_at(text, start, len);
            let key0 = !k0;
            let key1 = k1 | ((len as u64) << 56);
            let h = cache_hash(key0, key1);
            let (ins_start, ins_end) = match table.lookup(key0, key1, h) {
                Probe::Hit(w2, w3) => return unpack_into(w2, w3, out),
                Probe::Miss(s, e) => (s, e),
            };
            if !table.vocab_complete() {
                let t = self.pieces.get(hash_key(k0, k1, len), k0, k1, len);
                if t != NOT_FOUND {
                    out.push(t);
                    return;
                }
            }
            let before = out.len();
            self.bpe_plain(&text[start..end], out, local);
            self.cache_insert_at(ins_start, ins_end, key0, key1, &out[before..], table, local);
            return;
        }
        if len <= MAX_INLINE {
            let (k0, k1) = Self::key_at(text, start, len);
            let t = self.pieces.get(hash_key(k0, k1, len), k0, k1, len);
            if t != NOT_FOUND {
                out.push(t);
                return;
            }
        } else if let Some(t) = self.long.get(&text[start..end], &self.vocab) {
            out.push(t);
            return;
        }
        self.bpe_plain(&text[start..end], out, local);
    }

    #[inline]
    fn bpe_plain(&self, p: &[u8], out: &mut Vec<u32>, local: &mut Scratch) {
        if p.len() == 1 {
            out.push(self.byte_tok[p[0] as usize]);
        } else if p.len() <= SMALL_MAX {
            #[cfg(target_arch = "x86_64")]
            let m = if matches!(self.backend, Backend::Avx2 | Backend::Avx512) {
                unsafe { crate::bpe::bpe_small_avx2(&self.pairs, &self.byte_tok, p, &mut local.toks, &mut local.ranks) }
            } else {
                bpe_small(&self.pairs, &self.byte_tok, p, &mut local.toks, &mut local.ranks)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let m = bpe_small(&self.pairs, &self.byte_tok, p, &mut local.toks, &mut local.ranks);
            out.extend_from_slice(&local.toks[..m]);
        } else {
            bpe_large(&self.pairs, &self.byte_tok, p, out);
        }
    }
}
