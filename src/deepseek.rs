//! The DeepSeek-V3 pre-tokenizer, bit-parallel.
//!
//! DeepSeek-V3 (and V3.1, V3.2, R1, V4: the same BPE) splits text with a
//! Hugging Face `Sequence` of three isolating `Split`s, each applied to every
//! piece of the one before (see [`crate::reference::pretokenize_deepseek_reference`]):
//!
//! ```text
//!   1. \p{N}{1,3}
//!   2. [一-龥぀-ゟ゠-ヿ]+
//!   3. [!-/:-@\[-`{-~][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ | ?[\p{P}\p{S}]+[\r\n]*
//!      | \s*[\r\n]+ | \s+(?!\S) | \s+
//! ```
//!
//! As for GPT-2, the pieces tile the input, so the split is its set of piece
//! starts, and that set is a function of each character's class and its
//! neighbours'. Classes (see [`crate::unicode::ds`]): `L` (letters and
//! marks), `N`, `P` (punctuation and symbols), `W` (whitespace but `\r\n`),
//! `R` (`\r\n`), `C` (the rest), plus the CJK/kana flag `K`.
//!
//! Steps 1 and 2 cut wherever `N`-ness or `K`-ness changes, and every third
//! character of an `N` run. These *cuts* end pieces outright: step 3 sees
//! each step-2 piece as a separate string. Inside a piece, with `p` = class
//! of the previous character (none at a cut), a character starts a piece iff
//!
//! ```text
//!   L:  p is not L, W or C (a W or C before a letter run is its optional prefix),
//!       except right after `'abc` (ASCII punct + ASCII letters, alternative 1):
//!       its letters do not start a piece, and the first non-ASCII letter after does
//!   P:  p is not P and not ' ' (`' '` + punctuation is one piece)
//!   W/R, in a whitespace run:
//!       the run's first char, unless it is an R right after P (P+ takes [\r\n]*);
//!       the first W after the run's last R (\s*[\r\n]+ ends there), or after
//!         R's that punctuation took;
//!       the last char, if two W's end the run and a non-space follows in the
//!         same piece (\s+(?!\S) gives it back, to prefix what follows or
//!         stand alone)
//!   C:  p is not C, or a letter follows (a prefix); else it extends a gap
//! ```
//!
//! The run conditions ("the letters after `'`", "R's that punctuation took")
//! are carry-propagating additions on the masks; "after the run's last R" is
//! checked per candidate (a W right after an R), which is rare.

use crate::classify::{DsClassifier, DsRawMasks};
use crate::encoder::{Sink, Tokenizer};
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use crate::unicode::{DS_2B_LBITS, DS_E0_LBITS, DS_E1_ROWS, DS_LEAD_FAST};
use crate::unicode::{decode_utf8, ds, ds_class_at, ds_class_nonascii_valid, ds_class_of};

#[derive(Clone, Copy, Default)]
struct Block {
    l: u64,
    n: u64,
    p: u64,
    w: u64,
    r: u64,
    c: u64,
    k: u64,
    /// `' '`
    sp: u64,
    /// ASCII letters / ASCII punctuation (`[!-/:-@\[-`{-~]`).
    al: u64,
    ap: u64,
    /// Lead (non-continuation) bytes.
    lead: u64,
    valid: u64,
}

/// UTF-8 state carried to the next block (see `encoder::Carry`).
#[derive(Default)]
struct Utf8Carry {
    cls: u8,
    len: u32,
    vlen: u32,
    bad: bool,
}

/// Rule state carried to the next block.
#[derive(Default)]
struct State {
    /// Classes of the previous block's last byte (0 or 1).
    l: u64,
    n: u64,
    p: u64,
    w: u64,
    r: u64,
    c: u64,
    k: u64,
    sp: u64,
    /// An ASCII punct ending the previous block starts `'abc` (alternative 1).
    a1c: u64,
    /// Carries out of the run additions.
    al_carry: u64,
    r_carry: u64,
    /// Characters of the current (unfinished) group of three digits.
    n_phase: u32,
}

static UTF8_LEN: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut b = 0xC2;
    while b < 0xF5 {
        t[b] = if b < 0xE0 { 2 } else if b < 0xF0 { 3 } else { 4 };
        b += 1;
    }
    t
};

impl Block {
    #[inline(always)]
    fn set(&mut self, cls: u8, bits: u64) {
        match cls & ds::BASE {
            ds::L => self.l |= bits,
            ds::N => self.n |= bits,
            ds::P => self.p |= bits,
            ds::W => self.w |= bits,
            ds::R => self.r |= bits,
            _ => self.c |= bits,
        }
        if cls & ds::K != 0 {
            self.k |= bits;
        }
    }
}

#[inline(always)]
unsafe fn load<C: DsClassifier, const CHECK: bool>(c: C, text: &[u8], off: usize, carry: &mut Utf8Carry) -> Block {
    let n = text.len();
    let ptr = text.as_ptr().add(off);
    let (raw, valid) = if off + 64 <= n {
        (c.classify_ds(ptr), u64::MAX)
    } else {
        let rem = n - off;
        let mut buf = [0u8; 64];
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
        (c.classify_ds(buf.as_ptr()), (1u64 << rem) - 1)
    };
    let p = !(raw.hi | raw.l | raw.n | raw.ws | raw.ctl) & valid;
    let mut b = Block {
        l: raw.l & valid,
        n: raw.n & valid,
        p,
        w: raw.ws & !raw.r & valid,
        r: raw.r & valid,
        c: raw.ctl & !raw.ws & valid,
        k: 0,
        sp: raw.sp & valid,
        al: raw.l & valid,
        ap: p,
        lead: valid,
        valid,
    };
    if raw.hi != 0 {
        fixup::<CHECK>(ptr, n - off, &raw, valid, carry, &mut b);
        b.lead = !raw.cont & valid;
    } else if CHECK && carry.vlen != 0 {
        carry.bad = true;
        carry.vlen = 0;
        carry.len = 0;
    }
    b
}

/// Classify the non-ASCII characters of a block (and validate them, with `CHECK`).
#[inline(never)]
unsafe fn fixup<const CHECK: bool>(
    ptr: *const u8,
    avail: usize,
    raw: &DsRawMasks,
    valid: u64,
    carry: &mut Utf8Carry,
    b: &mut Block,
) {
    if carry.len != 0 {
        b.set(carry.cls, (1u64 << carry.len) - 1);
        carry.len = 0;
    }
    let mut expect = (1u64 << carry.vlen) - 1;
    carry.vlen = 0;
    let mut bad = false;
    let mut leads = raw.hi & !raw.cont & valid;
    // Letters in bulk: first those whose class follows from the lead byte
    // and, for CJK, kana and Hangul, the next one or two (`lead_fast`: most
    // of Cyrillic, CJK, kana and Hangul); then, if enough leads are left,
    // the other 2-byte letters, those of U+0800..U+0FFF, and those of
    // U+1000..U+1FFF in rows of letters (`lead_rows`: Latin-1 and other
    // Latin, Greek, Arabic, Hebrew, Indic scripts, Thai, Vietnamese, ...). (Worth it from a few characters
    // on: blocks of mostly-ASCII text often have just a quote mark or two,
    // left to the loop.)
    //
    // With `CHECK`, these characters are validated by the continuation-byte
    // check below alone: none of their leads (C2-DF; E0 with a second byte
    // from 0xA0; E1-E9, EA-EC, ED with a second byte below 0x9E) starts an
    // overlong form or a surrogate. On invalid input the classes may be
    // wrong, which is allowed.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    if avail >= 66 && leads.count_ones() >= 4 {
        let (mut f2, f3, f3k) = lead_fast(ptr, leads);
        let mut f3a = f3 | f3k;
        let rest = leads & !(f2 | f3a);
        if rest.count_ones() >= 4 {
            let (g2, g3) = lead_rows(ptr, rest);
            f2 |= g2;
            f3a |= g3;
        }
        b.l |= f2 | (f2 << 1) | f3a | (f3a << 1) | (f3a << 2);
        b.k |= f3k | (f3k << 1) | (f3k << 2);
        if (f2 >> 63) != 0 {
            carry.cls = ds::L;
            carry.len = 1;
        }
        let tail = f3a >> 62;
        if tail != 0 {
            carry.cls = if (f3k >> 62) != 0 { ds::K | ds::L } else { ds::L };
            carry.len = if (tail & 2) != 0 { 2 } else { 1 };
        }
        if CHECK {
            expect |= (f2 << 1) | (f3a << 1) | (f3a << 2);
            carry.vlen = carry.len;
        }
        leads &= !(f2 | f3a);
    }
    while leads != 0 {
        let p = leads.trailing_zeros() as usize;
        leads &= leads - 1;
        let (cls, clen) = if CHECK {
            let clen = UTF8_LEN[*ptr.add(p) as usize] as usize;
            if clen == 0 || p + clen > avail {
                bad = true;
                continue;
            }
            let (cp, _) = decode_utf8(ptr.add(p));
            const MIN_CP: [u32; 5] = [0, 0, 0x80, 0x800, 0x10000];
            let invalid = (cp < MIN_CP[clen]) | ((cp >> 11) == 0x1B) | (cp > 0x10FFFF);
            bad |= invalid;
            if p + 1 < 64 {
                expect |= ((1u64 << (clen - 1)) - 1) << (p + 1);
            }
            if p + clen > 64 {
                carry.vlen = (p + clen - 64) as u32;
            }
            (if invalid { ds::C } else { ds_class_of(cp) }, clen)
        } else {
            ds_class_nonascii_valid(ptr.add(p))
        };
        let end = p + clen;
        b.set(cls, if end >= 64 { !0u64 << p } else { ((1u64 << clen) - 1) << p });
        if end > 64 {
            carry.cls = cls;
            carry.len = (end - 64) as u32;
        }
    }
    if CHECK {
        carry.bad |= bad | (expect != raw.cont & valid);
    }
}

/// Lead bytes (of `leads`) at `ptr..ptr + 64` of characters whose class is
/// known from the lead byte ([`DS_LEAD_FAST`]) or, for the rest of CJK,
/// Hangul and kana (leads 0xE3, 0xE4, 0xE9, 0xEA, 0xED), from the next one or
/// two bytes (checked in `build.rs`): (2-byte letters, 3-byte letters,
/// 3-byte `K` letters). Reads `ptr..ptr + 66`. On invalid UTF-8 the result
/// is unspecified (but only ever flags bytes of `leads` with a fast-path
/// lead value, see `fixup`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn lead_fast(ptr: *const u8, leads: u64) -> (u64, u64, u64) {
    use crate::classify::neon_impl::movemask4;
    use core::arch::aarch64::*;
    let lp = DS_LEAD_FAST.as_ptr();
    let lut = uint8x16x4_t(vld1q_u8(lp), vld1q_u8(lp.add(16)), vld1q_u8(lp.add(32)), vld1q_u8(lp.add(48)));
    let d = vdupq_n_u8;
    let code = |o: usize| vqtbl4q_u8(lut, vsubq_u8(vld1q_u8(ptr.add(o)), d(0xC0)));
    let z0 = d(0);
    let (mut a2, mut a3, mut a3k) = ([z0; 4], [z0; 4], [z0; 4]);
    for i in 0..4 {
        let x = vld1q_u8(ptr.add(16 * i));
        let y = vld1q_u8(ptr.add(16 * i + 1));
        let z = vld1q_u8(ptr.add(16 * i + 2));
        let t = code(16 * i);
        let is = |c: u8| vceqq_u8(x, d(c));
        let (e3, e4, e9, ea, ed) = (is(0xE3), is(0xE4), is(0xE9), is(0xEA), is(0xED));
        // CJK: E4 B8-BF and E9 80-BD are K letters, E4 80-B6 and E9 BF letters.
        let k = vorrq_u8(vandq_u8(e4, vcgeq_u8(y, d(0xB8))), vandq_u8(e9, vcltq_u8(y, d(0xBE))));
        let l = vorrq_u8(vandq_u8(e4, vcltq_u8(y, d(0xB7))), vandq_u8(e9, vceqq_u8(y, d(0xBF))));
        // Hangul: EA B0-BF, ED 80-9D.
        let l = vorrq_u8(l, vorrq_u8(vandq_u8(ea, vcgeq_u8(y, d(0xB0))), vandq_u8(ed, vcltq_u8(y, d(0x9E)))));
        // Kana: E3 81-83, but for third bytes 80 (after 81); 97 98 9B 9C A0 (82); BB (83).
        let zx82 = vorrq_u8(
            vorrq_u8(vcltq_u8(vsubq_u8(z, d(0x97)), d(2)), vcltq_u8(vsubq_u8(z, d(0x9B)), d(2))),
            vceqq_u8(z, d(0xA0)),
        );
        let k81 = vbicq_u8(vceqq_u8(y, d(0x81)), vceqq_u8(z, d(0x80)));
        let k82 = vbicq_u8(vceqq_u8(y, d(0x82)), zx82);
        let k83 = vbicq_u8(vceqq_u8(y, d(0x83)), vceqq_u8(z, d(0xBB)));
        let k = vorrq_u8(k, vandq_u8(e3, vorrq_u8(vorrq_u8(k81, k82), k83)));
        a2[i] = vceqq_u8(t, d(1));
        a3[i] = vorrq_u8(vceqq_u8(t, d(2)), l);
        a3k[i] = vorrq_u8(vceqq_u8(t, d(3)), k);
    }
    let mm = |a: [uint8x16_t; 4]| movemask4(a[0], a[1], a[2], a[3]) & leads;
    (mm(a2), mm(a3), mm(a3k))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn lead_fast(ptr: *const u8, leads: u64) -> (u64, u64, u64) {
    if std::is_x86_feature_detected!("avx512vbmi")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512f")
    {
        lead_fast_avx512vbmi(ptr, leads)
    } else if std::is_x86_feature_detected!("avx2") {
        lead_fast_avx2(ptr, leads)
    } else {
        (0, 0, 0)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
unsafe fn lead_fast_avx512vbmi(ptr: *const u8, leads: u64) -> (u64, u64, u64) {
    use core::arch::x86_64::*;
    let set = |c: u8| _mm512_set1_epi8(c as i8);
    let x = _mm512_loadu_si512(ptr as *const _);
    let y = _mm512_loadu_si512(ptr.add(1) as *const _);
    let lut = _mm512_loadu_si512(DS_LEAD_FAST.as_ptr() as *const _);
    let t = _mm512_maskz_permutexvar_epi8(leads, _mm512_sub_epi8(x, set(0xC0)), lut);
    let e4 = _mm512_cmpeq_epi8_mask(x, set(0xE4));
    let e9 = _mm512_cmpeq_epi8_mask(x, set(0xE9));
    let z = _mm512_loadu_si512(ptr.add(2) as *const _);
    let e3 = _mm512_cmpeq_epi8_mask(x, set(0xE3));
    let ea = _mm512_cmpeq_epi8_mask(x, set(0xEA));
    let ed = _mm512_cmpeq_epi8_mask(x, set(0xED));
    let yeq = |c: u8| _mm512_cmpeq_epi8_mask(y, set(c));
    let zeq = |c: u8| _mm512_cmpeq_epi8_mask(z, set(c));
    let zx82 = zeq(0x97) | zeq(0x98) | zeq(0x9B) | zeq(0x9C) | zeq(0xA0);
    let kana = e3 & ((yeq(0x81) & !zeq(0x80)) | (yeq(0x82) & !zx82) | (yeq(0x83) & !zeq(0xBB)));
    let k = (e4 & _mm512_cmpge_epu8_mask(y, set(0xB8))) | (e9 & _mm512_cmplt_epu8_mask(y, set(0xBE))) | kana;
    let l = (e4 & _mm512_cmplt_epu8_mask(y, set(0xB7)))
        | (e9 & yeq(0xBF))
        | (ea & _mm512_cmpge_epu8_mask(y, set(0xB0)))
        | (ed & _mm512_cmplt_epu8_mask(y, set(0x9E)));
    let f2 = _mm512_cmpeq_epi8_mask(t, set(1));
    let f3 = _mm512_cmpeq_epi8_mask(t, set(2)) | (l & leads);
    let f3k = _mm512_cmpeq_epi8_mask(t, set(3)) | (k & leads);
    (f2, f3, f3k)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::needless_range_loop)]
unsafe fn lead_fast_avx2(ptr: *const u8, leads: u64) -> (u64, u64, u64) {
    use core::arch::x86_64::*;
    let set = |c: u8| _mm256_set1_epi8(c as i8);
    // Unsigned a >= b.
    let ge = |a: __m256i, b: __m256i| _mm256_cmpeq_epi8(_mm256_max_epu8(a, b), a);
    let lp = DS_LEAD_FAST.as_ptr() as *const __m128i;
    let luts = [0, 1, 2, 3].map(|i| _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(i))));
    let mm = |a: __m256i, b: __m256i| -> u64 {
        (_mm256_movemask_epi8(a) as u32 as u64) | ((_mm256_movemask_epi8(b) as u32 as u64) << 32)
    };
    let mut out = [[set(0); 2]; 3];
    for h in 0..2 {
        let x = _mm256_loadu_si256(ptr.add(32 * h) as *const __m256i);
        let y = _mm256_loadu_si256(ptr.add(32 * h + 1) as *const __m256i);
        // 64-entry lookup by `x - 0xC0`: one 16-entry table per value of bits 4-5.
        let idx = _mm256_sub_epi8(x, set(0xC0));
        let lo = _mm256_and_si256(idx, set(0x0F));
        let hi = _mm256_and_si256(idx, set(0x30));
        let mut t = set(0);
        for (q, lut) in luts.iter().enumerate() {
            let sel = _mm256_cmpeq_epi8(hi, set((q as u8) << 4));
            t = _mm256_or_si256(t, _mm256_and_si256(sel, _mm256_shuffle_epi8(*lut, lo)));
        }
        let z = _mm256_loadu_si256(ptr.add(32 * h + 2) as *const __m256i);
        let is = |c: u8| _mm256_cmpeq_epi8(x, set(c));
        let (e3, e4, e9, ea, ed) = (is(0xE3), is(0xE4), is(0xE9), is(0xEA), is(0xED));
        let yeq = |c: u8| _mm256_cmpeq_epi8(y, set(c));
        let zeq = |c: u8| _mm256_cmpeq_epi8(z, set(c));
        let or = _mm256_or_si256;
        let zx82 = or(or(or(zeq(0x97), zeq(0x98)), or(zeq(0x9B), zeq(0x9C))), zeq(0xA0));
        let kana = _mm256_and_si256(
            e3,
            or(
                or(_mm256_andnot_si256(zeq(0x80), yeq(0x81)), _mm256_andnot_si256(zx82, yeq(0x82))),
                _mm256_andnot_si256(zeq(0xBB), yeq(0x83)),
            ),
        );
        let k = or(
            or(_mm256_and_si256(e4, ge(y, set(0xB8))), _mm256_andnot_si256(ge(y, set(0xBE)), e9)),
            kana,
        );
        let l = or(
            or(_mm256_andnot_si256(ge(y, set(0xB7)), e4), _mm256_and_si256(e9, yeq(0xBF))),
            or(_mm256_and_si256(ea, ge(y, set(0xB0))), _mm256_andnot_si256(ge(y, set(0x9E)), ed)),
        );
        out[0][h] = _mm256_cmpeq_epi8(t, set(1));
        out[1][h] = _mm256_or_si256(_mm256_cmpeq_epi8(t, set(2)), l);
        out[2][h] = _mm256_or_si256(_mm256_cmpeq_epi8(t, set(3)), k);
    }
    // Non-lead bytes may index the table too: mask by `leads`.
    let m = |v: [__m256i; 2]| mm(v[0], v[1]) & leads;
    (m(out[0]), m(out[1]), m(out[2]))
}

/// Lead bytes (of `leads`) at `ptr..ptr + 64` of letters by the bitsets
/// [`DS_2B_LBITS`] (2-byte characters) and [`DS_E0_LBITS`] (U+0800..U+0FFF),
/// or in a row of 32 letters of U+1000..U+1FFF ([`DS_E1_ROWS`]): (2-byte,
/// 3-byte). Reads `ptr..ptr + 66`. On invalid UTF-8 the result is
/// unspecified, but only ever flags leads 0xC2-0xDF, 0xE0 with a second byte
/// from 0xA0, and 0xE1 (see `fixup`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn lead_rows(ptr: *const u8, leads: u64) -> (u64, u64) {
    use crate::classify::neon_impl::movemask4;
    use core::arch::aarch64::*;
    let d = vdupq_n_u8;
    let ld4 = |p: *const u8| uint8x16x4_t(vld1q_u8(p), vld1q_u8(p.add(16)), vld1q_u8(p.add(32)), vld1q_u8(p.add(48)));
    let pieces = |t: *const u8, n: usize| -> [uint8x16x4_t; 4] { core::array::from_fn(|k| ld4(t.add(64 * k.min(n - 1)))) };
    let (t2, t0, t1) = (pieces(DS_2B_LBITS.as_ptr(), 4), pieces(DS_E0_LBITS.as_ptr(), 4), pieces(DS_E1_ROWS.as_ptr(), 2));
    // Lookups in tables of 64-byte pieces: `tbl` gives 0 out of range.
    let tbl = |t: &[uint8x16x4_t], i: uint8x16_t| {
        t.iter().enumerate().fold(d(0), |a, (k, t)| vorrq_u8(a, vqtbl4q_u8(*t, vsubq_u8(i, d(64 * k as u8)))))
    };
    let (mut a2, mut a3) = ([d(0); 4], [d(0); 4]);
    for i in 0..4 {
        let x = vld1q_u8(ptr.add(16 * i));
        let y = vld1q_u8(ptr.add(16 * i + 1));
        let z = vld1q_u8(ptr.add(16 * i + 2));
        let is2 = vcltq_u8(vsubq_u8(x, d(0xC0)), d(0x20));
        let e0 = vandq_u8(vceqq_u8(x, d(0xE0)), vcgeq_u8(y, d(0xA0)));
        // Bitsets: bit b & 7 of byte (a & 0x1F) << 3 | (b >> 3) & 7, with
        // (a, b) = (x, y) for 2-byte characters and (y, z) after 0xE0.
        let (a, b) = (vbslq_u8(e0, y, x), vbslq_u8(e0, z, y));
        let idx = vorrq_u8(vshlq_n_u8(a, 3), vandq_u8(vshrq_n_u8(b, 3), d(7)));
        let byte = vbslq_u8(e0, tbl(&t0, idx), tbl(&t2, idx));
        let hit = vtstq_u8(byte, vshlq_u8(d(1), vreinterpretq_s8_u8(vandq_u8(b, d(7)))));
        // 0xE1: row (y & 0x3F) << 1 | (z >> 5) & 1.
        let r = vorrq_u8(vshlq_n_u8(vandq_u8(y, d(0x3F)), 1), vandq_u8(vshrq_n_u8(z, 5), d(1)));
        let e1 = vandq_u8(tbl(&t1[..2], r), vceqq_u8(x, d(0xE1)));
        a2[i] = vandq_u8(hit, is2);
        a3[i] = vorrq_u8(vandq_u8(hit, e0), e1);
    }
    let mm = |a: [uint8x16_t; 4]| movemask4(a[0], a[1], a[2], a[3]) & leads;
    (mm(a2), mm(a3))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn lead_rows(ptr: *const u8, leads: u64) -> (u64, u64) {
    if std::is_x86_feature_detected!("avx512vbmi")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512f")
    {
        lead_rows_avx512vbmi(ptr, leads)
    } else {
        (0, 0)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
unsafe fn lead_rows_avx512vbmi(ptr: *const u8, leads: u64) -> (u64, u64) {
    use core::arch::x86_64::*;
    let set = |c: u8| _mm512_set1_epi8(c as i8);
    let and = _mm512_and_si512;
    let or = _mm512_or_si512;
    let ld = |p: *const u8| _mm512_loadu_si512(p as *const _);
    let (x, y, z) = (ld(ptr), ld(ptr.add(1)), ld(ptr.add(2)));
    let is2 = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(x, set(0xC0)), set(0x20));
    let e0 = _mm512_cmpeq_epi8_mask(x, set(0xE0)) & _mm512_cmpge_epu8_mask(y, set(0xA0));
    // Bitsets, as for NEON (16-bit shifts, masked to stay within each byte).
    let (a, b) = (_mm512_mask_blend_epi8(e0, x, y), _mm512_mask_blend_epi8(e0, y, z));
    let idx = or(and(_mm512_slli_epi16(a, 3), set(0xF8)), and(_mm512_srli_epi16(b, 3), set(7)));
    let lookup256 = |t: *const u8| {
        let lo = _mm512_permutex2var_epi8(ld(t), idx, ld(t.add(64)));
        let hi = _mm512_permutex2var_epi8(ld(t.add(128)), idx, ld(t.add(192)));
        _mm512_mask_blend_epi8(_mm512_movepi8_mask(idx), lo, hi)
    };
    let byte = _mm512_mask_blend_epi8(e0, lookup256(DS_2B_LBITS.as_ptr()), lookup256(DS_E0_LBITS.as_ptr()));
    let bit = _mm512_shuffle_epi8(_mm512_set1_epi64(0x8040_2010_0804_0201u64 as i64), and(b, set(7)));
    let hit = _mm512_test_epi8_mask(byte, bit);
    // 0xE1: row (y & 0x3F) << 1 | (z >> 5) & 1.
    let r = or(and(_mm512_slli_epi16(y, 1), set(0x7E)), and(_mm512_srli_epi16(z, 5), set(1)));
    let t1 = DS_E1_ROWS.as_ptr();
    let row = _mm512_permutex2var_epi8(ld(t1), r, ld(t1.add(64)));
    let e1 = _mm512_test_epi8_mask(row, row) & _mm512_cmpeq_epi8_mask(x, set(0xE1));
    ((hit & is2) & leads, ((hit & e0) | e1) & leads)
}

/// Move bits on the last byte of a character to its lead byte. `e`/`lead` are
/// the current block's, `e_next`/`lead_next` the next block's (for characters
/// straddling the boundary).
#[inline(always)]
fn lead_fix(e: u64, e_next: u64, lead: u64, lead_next: u64) -> u64 {
    let lead = lead as u128 | ((lead_next as u128) << 64);
    let mut r = e as u128 | ((e_next as u128) << 64);
    let mut out = r & lead;
    r &= !lead;
    for _ in 0..3 {
        r >>= 1;
        out |= r & lead;
        r &= !lead;
    }
    out as u64
}

/// Starts of every third digit of the digit runs of `cur` (step 1), past
/// the first (which is a cut anyway).
#[inline(always)]
fn triples(cur: &Block, st: &mut State) -> u64 {
    let n = cur.n;
    if n & !cur.lead != 0 {
        return triples_mb(cur, st);
    }
    // All digits are one byte. x is a cut iff x - 3 is one and x - 2..=x
    // are digits; seed with the run starts and, for a run continuing from
    // the previous block, its next cut.
    let n2 = n & (n << 1);
    let n3 = n2 & (n << 2);
    let starts = n & !((n << 1) | st.n);
    let seed = if (n & st.n) & 1 == 0 {
        0
    } else {
        match st.n_phase {
            0 => 1,
            1 => n3 & 0b100,
            _ => n2 & 0b10,
        }
    };
    let mut c = starts | seed;
    let mut cuts = seed;
    loop {
        c = (c << 3) & n3;
        if c == 0 {
            break;
        }
        cuts |= c;
    }
    // Digits of the last group so far, if the last run reaches the end.
    st.n_phase = if (n >> 63) != 0 { (1 + (cuts | starts).leading_zeros()) % 3 } else { 0 };
    cuts
}

/// [`triples`] for blocks with multi-byte digits.
#[inline(never)]
#[allow(clippy::manual_isolate_lowest_one)] // std's is newer than our MSRV
fn triples_mb(cur: &Block, st: &mut State) -> u64 {
    const PAT3: u64 = 0x9249_2492_4924_9249; // bits 0, 3, 6, ...
    let mut out = 0u64;
    let mut nm = cur.n;
    let continuing = (cur.n & 1) != 0 && st.n != 0;
    let mut phase = if continuing { st.n_phase } else { 0 };
    let mut first = true;
    while nm != 0 {
        let s = nm.trailing_zeros();
        if !(first && continuing) {
            phase = 0;
        }
        first = false;
        let len = (!(nm >> s)).trailing_zeros();
        let seg = if len >= 64 { u64::MAX } else { ((1u64 << len) - 1) << s };
        let leads = cur.lead & seg;
        if leads == seg {
            let j0 = (3 - phase) % 3;
            if s + j0 < 64 {
                out |= (PAT3 << (s + j0)) & seg;
            }
            phase = (phase + len) % 3;
        } else {
            let mut ls = leads;
            while ls != 0 {
                if phase == 0 {
                    out |= ls & ls.wrapping_neg();
                }
                phase = (phase + 1) % 3;
                ls &= ls - 1;
            }
        }
        nm &= !seg;
    }
    st.n_phase = phase;
    out
}

/// Whether the run of W characters starting at bit `t` of `cur` ends at an R.
#[inline(never)]
fn w_run_ends_in_r(text: &[u8], base: usize, t: u32, cur: &Block, next: &Block) -> bool {
    let e = t + (!(cur.w >> t)).trailing_zeros();
    if e < 64 {
        return (cur.r >> e) & 1 != 0;
    }
    let e = (!next.w).trailing_zeros();
    if e < 64 {
        return (next.r >> e) & 1 != 0;
    }
    // The run covers the whole next block: walk the text (from the next
    // char boundary; the char straddling into it is whitespace too).
    let mut i = base + 128;
    while i < text.len() && (text[i] & 0xC0) == 0x80 {
        i += 1;
    }
    while i < text.len() {
        let Some((c, len)) = class_at_checked(text, i) else { return false };
        match c & ds::BASE {
            ds::W => i += len,
            ds::R => return true,
            _ => return false,
        }
    }
    false
}

/// [`ds_class_at`] that tolerates invalid UTF-8 (returns `None`).
fn class_at_checked(text: &[u8], i: usize) -> Option<(u8, usize)> {
    let b = text[i];
    if b < 0x80 {
        return Some(ds_class_at(text, i));
    }
    let len = UTF8_LEN[b as usize] as usize;
    let s = std::str::from_utf8(text.get(i..i + len.max(1))?).ok()?;
    Some((ds_class_of(s.chars().next()? as u32), len))
}

/// Piece starts of one block.
#[inline(always)]
fn block_starts(text: &[u8], base: usize, cur: &Block, next: &Block, st: &mut State) -> u64 {
    let prev = |x: u64, last: u64| (x << 1) | last;
    let nxt = |x: u64, x_next: u64| (x >> 1) | (x_next << 63);

    // Steps 1 and 2.
    let mut cut = ((cur.n ^ prev(cur.n, st.n)) | (cur.k ^ prev(cur.k, st.k))) & cur.valid;
    if cur.n != 0 {
        cut |= triples(cur, st);
    }
    let inp = !cut;
    let pl = prev(cur.l, st.l) & inp;
    let pp = prev(cur.p, st.p) & inp;
    let pw = prev(cur.w, st.w) & inp;
    let pr = prev(cur.r, st.r) & inp;
    let pc = prev(cur.c, st.c) & inp;
    let psp = prev(cur.sp, st.sp) & inp;

    // L, with alternative 1: `'` + ASCII letters is one piece, and the first
    // other letter after it starts the next.
    let a1 = cur.ap & nxt(cur.al, next.al) & !(pp | psp);
    let a1c = (a1 << 1) | st.a1c;
    let (t, o1) = cur.al.overflowing_add(a1c);
    let (t, o2) = t.overflowing_add(st.al_carry);
    let ls = (cur.l & !(pl | pw | pc) & !a1c) | (t & !cur.al & cur.l);

    let ps = cur.p & !(pp | psp);

    // Whitespace runs.
    let s1 = (cur.w | cur.r) & !(pw | pr) & !(cur.r & pp);
    let (t, o3) = cur.r.overflowing_add(cur.r & pp);
    let (t, o4) = t.overflowing_add(st.r_carry);
    let mut s2 = t & !cur.r & cur.w;
    let mut cand = cur.w & pr & cur.lead & !s2;
    while cand != 0 {
        let i = cand.trailing_zeros();
        if !w_run_ends_in_r(text, base, i, cur, next) {
            s2 |= 1u64 << i;
        }
        cand &= cand - 1;
    }

    // Conditions on the next character, evaluated at a character's last byte.
    let x = (cur.l | cur.p | cur.c) & !cur.k;
    let x_next = (next.l | next.p | next.c) & !next.k;
    let e3 = cur.w & nxt(x, x_next);
    let ec = cur.c & nxt(cur.l, next.l) & !(cur.k ^ nxt(cur.k, next.k));
    // Bits on the last byte of multi-byte W or C characters (in this block, or
    // straddling into the next) must move to their lead; ASCII ones are there.
    let mb_wc = ((cur.w | cur.c) & !cur.lead) | ((next.w | next.c) & !next.lead & 7);
    let (e3, ec) = if mb_wc == 0 {
        (e3, ec)
    } else {
        let e3n = next.w & (x_next >> 1) & 7;
        let ecn = next.c & (next.l >> 1) & !(next.k ^ (next.k >> 1)) & 7;
        (lead_fix(e3, e3n, cur.lead, next.lead), lead_fix(ec, ecn, cur.lead, next.lead))
    };
    let s3 = e3 & pw;
    let cs = (cur.c & !pc) | ec;

    st.l = cur.l >> 63;
    st.n = cur.n >> 63;
    st.p = cur.p >> 63;
    st.w = cur.w >> 63;
    st.r = cur.r >> 63;
    st.c = cur.c >> 63;
    st.k = cur.k >> 63;
    st.sp = cur.sp >> 63;
    st.a1c = a1 >> 63;
    st.al_carry = (o1 | o2) as u64;
    st.r_carry = (o3 | o4) as u64;
    (ls | ps | s1 | s2 | s3 | cs | cut) & cur.lead & cur.valid
}

/// Pre-tokenize `text`, feeding piece starts to `sink`; returns whether it is
/// valid UTF-8 (with `CHECK`; if not, the pieces are unspecified).
///
/// # Safety
/// Without `CHECK`, `text` must be valid UTF-8.
#[inline(always)]
pub(crate) unsafe fn pretokenize<C: DsClassifier, S: Sink, const CHECK: bool>(
    c: C,
    tok: &Tokenizer,
    text: &[u8],
    sink: &mut S,
) -> bool {
    let n = text.len();
    if n == 0 {
        return true;
    }
    let nblocks = n.div_ceil(64);
    let mut carry = Utf8Carry::default();
    let mut st = State::default();
    let mut cur = load::<C, CHECK>(c, text, 0, &mut carry);
    for k in 0..nblocks {
        let base = k * 64;
        let next = if k + 1 < nblocks { load::<C, CHECK>(c, text, base + 64, &mut carry) } else { Block::default() };
        let mut b = block_starts(text, base, &cur, &next, &mut st);
        if k == 0 {
            b &= !1;
        }
        sink.block(tok, text, base, b);
        cur = next;
    }
    sink.finish(tok, text);
    !carry.bad
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt,lzcnt")]
pub(crate) unsafe fn run_avx2<S: Sink, const CHECK: bool>(t: &Tokenizer, text: &[u8], sink: &mut S) -> bool {
    pretokenize::<_, S, CHECK>(crate::classify::Avx2, t, text, sink)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,bmi1,bmi2,popcnt,lzcnt")]
pub(crate) unsafe fn run_avx512<S: Sink, const CHECK: bool>(t: &Tokenizer, text: &[u8], sink: &mut S) -> bool {
    pretokenize::<_, S, CHECK>(crate::classify::Avx512, t, text, sink)
}

// ---------------------------------------------------------------------------
// The same rules, one character at a time (a test oracle for the bit logic)
// ---------------------------------------------------------------------------

/// Piece ranges by the start rules of the module docs, evaluated per character.
#[doc(hidden)]
#[allow(clippy::needless_range_loop)] // reads like the rules it checks
pub fn pretokenize_rules(text: &str) -> Vec<(usize, usize)> {
    let b = text.as_bytes();
    let ch: Vec<(usize, u8)> = text.char_indices().map(|(i, _)| (i, ds_class_at(b, i).0)).collect();
    let n = ch.len();
    let base = |i: usize| ch[i].1 & ds::BASE;
    let kf = |i: usize| ch[i].1 & ds::K != 0;
    let byte = |i: usize| b[ch[i].0];
    let al = |i: usize| byte(i).is_ascii_alphabetic();
    let ap = |i: usize| byte(i).is_ascii_punctuation();
    // Cuts (steps 1 and 2).
    let mut cut = vec![false; n];
    let mut run = 0;
    for i in 0..n {
        let is_n = base(i) == ds::N;
        run = if is_n { if i > 0 && base(i - 1) == ds::N { run + 1 } else { 0 } } else { 0 };
        cut[i] = i == 0 || (is_n != (base(i - 1) == ds::N)) || kf(i) != kf(i - 1) || (is_n && run % 3 == 0);
    }
    let prev = |i: usize| if cut[i] { None } else { Some(base(i - 1)) };
    let next = |i: usize| if i + 1 < n && !cut[i + 1] { Some(base(i + 1)) } else { None };
    let a1 = |q: usize| {
        ap(q) && i_next_al(q, n, &cut, &al) && !(prev(q) == Some(ds::P) || (!cut[q] && byte(q - 1) == b' '))
    };
    fn i_next_al(q: usize, n: usize, cut: &[bool], al: &dyn Fn(usize) -> bool) -> bool {
        q + 1 < n && !cut[q + 1] && al(q + 1)
    }
    let mut start = vec![false; n];
    for i in 0..n {
        start[i] = cut[i]
            || match base(i) {
                ds::L => {
                    let a1_cont = al(i) && !cut[i] && a1(i - 1);
                    // First non-ASCII-letter L after an alternative-1 letter run.
                    let a1_end = !al(i) && !cut[i] && al(i - 1) && {
                        let mut j = i - 1;
                        while j > 0 && !cut[j] && al(j - 1) {
                            j -= 1;
                        }
                        !cut[j] && a1(j - 1)
                    };
                    (!matches!(prev(i), Some(ds::L | ds::W | ds::C)) && !a1_cont) || a1_end
                }
                ds::P => !(prev(i) == Some(ds::P) || (!cut[i] && byte(i - 1) == b' ')),
                ds::W | ds::R => {
                    let p = prev(i);
                    let s1 = !matches!(p, Some(ds::W | ds::R)) && !(base(i) == ds::R && p == Some(ds::P));
                    let s2 = base(i) == ds::W && p == Some(ds::R) && {
                        // R's taken by punctuation?
                        let mut j = i - 1;
                        while !cut[j] && base(j - 1) == ds::R {
                            j -= 1;
                        }
                        let absorbed = !cut[j] && base(j - 1) == ds::P;
                        let mut e = i;
                        while e < n && base(e) == ds::W {
                            e += 1;
                        }
                        absorbed || !(e < n && base(e) == ds::R)
                    };
                    let s3 = base(i) == ds::W
                        && p == Some(ds::W)
                        && matches!(next(i), Some(c) if c != ds::W && c != ds::R);
                    s1 || s2 || s3
                }
                ds::C => prev(i) != Some(ds::C) || next(i) == Some(ds::L),
                _ => false, // N: cuts only
            };
    }
    let mut out = Vec::new();
    let mut s = 0;
    for i in 1..n {
        if start[i] {
            out.push((ch[s].0, ch[i].0));
            s = i;
        }
    }
    if n > 0 {
        out.push((ch[s].0, b.len()));
    }
    out
}

// ---------------------------------------------------------------------------
// Safe split points (for parallel encoding)
// ---------------------------------------------------------------------------

/// Whether every piece ends at `p` whatever surrounds it, and the pieces
/// after `p` depend only on `text[p..]`, so that `text[..p]` and `text[p..]`
/// can be encoded independently. `text` must be valid UTF-8.
///
/// Steps 1 and 2 cut at every edge of a digit run or a CJK/kana run, and
/// the pieces on either side of a cut do not depend on the other side. Within
/// a step-2 piece, with `a` the character before `p` and `b` the one at it:
///   * `a` must not be whitespace: the whitespace alternatives look ahead to
///     the end of the run and one character past it;
///   * every other match examines no character past the one after it, and a
///     gap (a run of `C`s) ends where the next match starts;
///   * so `p` is safe iff `b` cannot continue `a`'s match or gap: `a` a
///     letter and `b` not; `a` punctuation and `b` whitespace other than
///     `\r\n` (which punctuation takes), a `C` or a letter (unless both are
///     ASCII: `.abc` may be one piece, alternative 1); `a` a `C` and `b`
///     neither a letter (`a` would be its prefix) nor a `C`.
pub(crate) fn is_safe_split(text: &[u8], p: usize) -> bool {
    if p == 0 || p >= text.len() || (text[p] & 0xC0) == 0x80 {
        return false;
    }
    let mut s = p - 1;
    while s > 0 && (text[s] & 0xC0) == 0x80 {
        s -= 1;
    }
    let (a, _) = ds_class_at(text, s);
    let (b, _) = ds_class_at(text, p);
    if ((a & ds::BASE == ds::N) != (b & ds::BASE == ds::N)) || (a & ds::K) != (b & ds::K) {
        return true;
    }
    match (a & ds::BASE, b & ds::BASE) {
        (ds::L, ds::P | ds::W | ds::R | ds::C) => true,
        (ds::P, ds::W | ds::C) => true,
        (ds::P, ds::L) => !(text[s].is_ascii_punctuation() && text[p].is_ascii_alphabetic()),
        (ds::C, ds::P | ds::W | ds::R) => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lead_fix_maps_last_bytes_to_leads() {
        // chars: [0] ascii, [1..3] 3-byte, [4..7] 4-byte (last byte 7), [8] ascii
        let lead = 0b1_0001_0011u64;
        assert_eq!(lead_fix(1 << 3, 0, lead, 0), 1 << 1);
        assert_eq!(lead_fix(1 << 7, 0, lead, 0), 1 << 4);
        assert_eq!(lead_fix(1 << 8 | 1, 0, lead, 0), 1 << 8 | 1);
        // straddling: lead at 62, last byte at next block's bit 1
        assert_eq!(lead_fix(0, 1 << 1, 1 << 62, 1 << 2), 1 << 62);
    }

    /// What `lead_fast` should report for the character at `p`: 1 (2-byte
    /// letter), 2 (3-byte letter), 3 (3-byte K letter) or 0 (left to the loop).
    fn lead_fast_model(t: &[u8], p: usize) -> u8 {
        let (x, y, z) = (t[p], t[p + 1], t.get(p + 2).copied().unwrap_or(0));
        let code = if x >= 0xC0 { DS_LEAD_FAST[x as usize - 0xC0] } else { 0 };
        match (code, x) {
            (1..=3, _) => code,
            (4, 0xE4) => match y { 0xB8.. => 3, 0xB7 => 0, _ => 2 },
            (4, 0xE9) => match y { 0xBF => 2, 0xBE => 0, _ => 3 },
            (5, 0xEA) => if y >= 0xB0 { 2 } else { 0 },
            (5, 0xED) => if y < 0x9E { 2 } else { 0 },
            (5, 0xE3) => match (y, z) {
                (0x81, 0x80) | (0x83, 0xBB) | (0x82, 0x97 | 0x98 | 0x9B | 0x9C | 0xA0) => 0,
                (0x81..=0x83, _) => 3,
                _ => 0,
            },
            _ => 0,
        }
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn lead_fast_matches_model() {
        type F = unsafe fn(*const u8, u64) -> (u64, u64, u64);
        let mut fns: Vec<(&str, F)> = Vec::new();
        #[cfg(target_arch = "aarch64")]
        fns.push(("neon", |p, l| unsafe { lead_fast(p, l) }));
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                fns.push(("avx2", |p, l| unsafe { lead_fast_avx2(p, l) }));
            }
            if std::is_x86_feature_detected!("avx512vbmi") && std::is_x86_feature_detected!("avx512bw") {
                fns.push(("avx512vbmi", |p, l| unsafe { lead_fast_avx512vbmi(p, l) }));
            }
        }
        // Characters around every boundary the fast path draws, plus others.
        let mut pool: Vec<char> = Vec::new();
        for base in [0x0100u32, 0x0300, 0x0400, 0x0480, 0x04C0, 0x0600, 0x0680, 0x3000, 0x3040, 0x3080, 0x30C0, 0x3400, 0x4000,
                     0x4DC0, 0x4E00, 0x9000, 0x9F80, 0x9FC0, 0xA000, 0xAC00, 0xD000, 0xD780, 0xE000] {
            pool.extend((base..base + 0x80).filter_map(char::from_u32));
        }
        pool.extend(['a', ' ', '1', 'é', '😀', '\u{2019}']);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..20000 {
            let mut s = String::new();
            while s.len() < 80 {
                s.push(pool[(next() % pool.len() as u64) as usize]);
            }
            let t = s.as_bytes();
            // Start mid-character half the time: those bytes are not leads.
            let off = if next() % 2 == 0 { 0 } else { 1 + (next() % 3) as usize };
            let blk = &t[off..];
            let mut leads = 0u64;
            let mut want = (0u64, 0u64, 0u64);
            for p in 0..64 {
                if blk[p] >= 0x80 && (blk[p] & 0xC0) != 0x80 {
                    leads |= 1 << p;
                    match lead_fast_model(blk, p) {
                        1 => want.0 |= 1 << p,
                        2 => want.1 |= 1 << p,
                        3 => want.2 |= 1 << p,
                        _ => {}
                    }
                    // The model only claims true classes.
                    let (cls, len) = unsafe { ds_class_nonascii_valid(blk.as_ptr().add(p)) };
                    let claim = lead_fast_model(blk, p);
                    let expect = match (claim, len) {
                        (0, _) => cls,
                        (1, 2) | (2, 3) => ds::L,
                        (3, 3) => ds::K | ds::L,
                        _ => panic!("claim {claim} for a {len}-byte char"),
                    };
                    assert_eq!(cls, expect, "char {:?}", std::str::from_utf8(&blk[p..p + len]));
                }
            }
            for (name, f) in &fns {
                assert_eq!(unsafe { f(blk.as_ptr(), leads) }, want, "{name} on {s:?} at {off}");
            }
        }
    }

    /// What `lead_rows` flags at `p` (valid UTF-8): 1 = a 2-byte letter, 2 = a 3-byte one.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn lead_rows_model(t: &[u8], p: usize) -> u8 {
        let (x, y, z) = (t[p] as usize, t[p + 1] as usize, t.get(p + 2).copied().unwrap_or(0) as usize);
        let bit = |set: &[u8], a: usize, b: usize| (set[((a & 0x1F) << 3) | ((b >> 3) & 7)] >> (b & 7)) & 1 != 0;
        match x {
            0xC0..=0xDF if bit(&DS_2B_LBITS, x, y) => 1,
            0xE0 if y >= 0xA0 && bit(&DS_E0_LBITS, y, z) => 2,
            0xE1 if DS_E1_ROWS[((y & 0x3F) << 1) | ((z >> 5) & 1)] != 0 => 2,
            _ => 0,
        }
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn lead_rows_matches_model() {
        let claim = |c: char| {
            let mut t = c.to_string().into_bytes();
            t.extend([0, 0]);
            lead_rows_model(&t, 0)
        };
        // The model only claims true classes, over its whole range.
        for c in (0x80..0x2000).filter_map(char::from_u32) {
            let s = c.to_string();
            let (cls, len) = unsafe { ds_class_nonascii_valid(s.as_ptr()) };
            match claim(c) {
                0 => {}
                k => assert!(cls == ds::L && len == k as usize + 1, "{c:?} claimed {k}"),
            }
        }
        // And covers what it is for.
        for (c, k) in [('é', 1), ('ß', 1), ('Ж', 1), ('ع', 1), ('א', 1), ('क', 2), ('ि', 2), ('्', 2), ('ก', 2), ('ế', 2)] {
            assert_eq!(claim(c), k, "{c:?}");
        }
        for c in ['×', '÷', '\u{00A0}', '٣', '।', '५'] {
            assert_eq!(claim(c), 0, "{c:?}");
        }

        type F = unsafe fn(*const u8, u64) -> (u64, u64);
        let mut fns: Vec<(&str, F)> = Vec::new();
        #[cfg(target_arch = "aarch64")]
        fns.push(("neon", |p, l| unsafe { lead_rows(p, l) }));
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx512vbmi") && std::is_x86_feature_detected!("avx512bw") {
            fns.push(("avx512vbmi", |p, l| unsafe { lead_rows_avx512vbmi(p, l) }));
        }
        let mut pool: Vec<char> = (0x80..0x2000).filter_map(char::from_u32).collect();
        pool.extend(['a', ' ', '1', '中', '😀', '\u{2019}', '\u{3000}']);
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..20000 {
            let mut s = String::new();
            // Sometimes from one narrow range, so rows and their edges repeat.
            let lo = (next() % pool.len() as u64) as usize;
            let narrow = next() % 2 == 0;
            while s.len() < 80 {
                let i = if narrow { (lo + (next() % 96) as usize) % pool.len() } else { (next() % pool.len() as u64) as usize };
                s.push(pool[i]);
            }
            let t = s.as_bytes();
            let off = if next() % 2 == 0 { 0 } else { 1 + (next() % 3) as usize };
            let blk = &t[off..];
            let (mut leads, mut want) = (0u64, (0u64, 0u64));
            for p in 0..64 {
                if blk[p] >= 0x80 && (blk[p] & 0xC0) != 0x80 {
                    leads |= 1 << p;
                    match lead_rows_model(blk, p) {
                        1 => want.0 |= 1 << p,
                        2 => want.1 |= 1 << p,
                        _ => {}
                    }
                }
            }
            // Also with some leads masked off, as `fixup` passes them.
            let some = leads & next();
            for (name, f) in &fns {
                assert_eq!(unsafe { f(blk.as_ptr(), leads) }, want, "{name} on {s:?} at {off}");
                assert_eq!(unsafe { f(blk.as_ptr(), some) }, (want.0 & some, want.1 & some), "{name} on {s:?} at {off}");
            }
        }
    }

    #[test]
    fn safe_split_examples() {
        let t = "ab, cd 12日本'x.y";
        let safe: Vec<usize> = (0..t.len()).filter(|&p| is_safe_split(t.as_bytes(), p)).collect();
        assert_eq!(safe, [2, 3, 6, 7, 9, 15, 17]);
        // ab|,| cd| |12|日本|'x.y: whitespace before `c` ends nothing, `'x` and
        // `.y` may be alternative 1, and 日本 -> ' is a CJK edge.
    }
}
