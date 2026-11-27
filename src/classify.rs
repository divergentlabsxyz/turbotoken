//! Per-backend 64-byte block classifiers.
//!
//! Every backend turns 64 input bytes into a set of u64 bitmasks (bit i =
//! byte i). All the pre-tokenizer logic downstream is shared, branch-light
//! integer bit arithmetic on these masks, so a backend only needs to get this
//! tiny function right.
//!
//! The masks are ASCII-level; bytes >= 0x80 are reported in `hi` (and
//! continuation bytes in `cont`) and are classified per code point by the
//! caller.

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct RawMasks {
    /// ASCII letters `[A-Za-z]`
    pub l: u64,
    /// ASCII digits
    pub n: u64,
    /// ASCII whitespace `[\t\n\x0B\x0C\r ]`
    pub w: u64,
    /// `' '`
    pub sp: u64,
    /// `'\''`
    pub ap: u64,
    /// bytes >= 0x80
    pub hi: u64,
    /// UTF-8 continuation bytes (0x80..=0xBF). Only valid when `hi != 0`.
    pub cont: u64,
}

pub trait Classifier: Copy {
    /// Classify the 64 bytes at `ptr`.
    ///
    /// # Safety
    /// `ptr..ptr+64` must be readable and the CPU must support the backend.
    unsafe fn classify(self, ptr: *const u8) -> RawMasks;
}

/// Which SIMD backend is in use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Scalar,
    Neon,
    Avx2,
    Avx512,
}

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Backend::Scalar => "scalar",
            Backend::Neon => "neon",
            Backend::Avx2 => "avx2",
            Backend::Avx512 => "avx512",
        }
    }

    /// Whether this backend can run on the current CPU.
    pub fn supported(self) -> bool {
        match self {
            Backend::Scalar => true,
            #[cfg(target_arch = "aarch64")]
            Backend::Neon => true,
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2 => {
                // Rosetta 2 executes AVX2/BMI but does not advertise them in CPUID;
                // this lets the AVX2 backend be tested on Apple Silicon.
                std::env::var_os("TURBOTOKEN_ASSUME_AVX2").is_some()
                    || std::is_x86_feature_detected!("avx2")
                    && std::is_x86_feature_detected!("bmi1")
                    && std::is_x86_feature_detected!("bmi2")
                    && std::is_x86_feature_detected!("popcnt")
                    && std::is_x86_feature_detected!("lzcnt")
            }
            #[cfg(target_arch = "x86_64")]
            Backend::Avx512 => {
                Backend::Avx2.supported()
                    && std::is_x86_feature_detected!("avx512f")
                    && std::is_x86_feature_detected!("avx512bw")
                    && std::is_x86_feature_detected!("avx512vl")
            }
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    /// Best backend for this CPU. Override with `TURBOTOKEN_BACKEND=scalar|neon|avx2|avx512`.
    pub fn detect() -> Backend {
        if let Ok(v) = std::env::var("TURBOTOKEN_BACKEND") {
            let b = match v.as_str() {
                "scalar" => Some(Backend::Scalar),
                "neon" => Some(Backend::Neon),
                "avx2" => Some(Backend::Avx2),
                "avx512" => Some(Backend::Avx512),
                _ => None,
            };
            if let Some(b) = b {
                if b.supported() {
                    return b;
                }
            }
        }
        for b in [Backend::Avx512, Backend::Avx2, Backend::Neon] {
            if b.supported() {
                return b;
            }
        }
        Backend::Scalar
    }
}

// ---------------------------------------------------------------------------
// Portable scalar (SWAR) backend
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct Scalar;

/// Collect the high bit of each byte of `x` into an 8-bit mask.
#[inline(always)]
fn swar_movemask(x: u64) -> u64 {
    ((x & 0x8080_8080_8080_8080).wrapping_mul(0x0002_0408_1020_4081)) >> 56
}

/// High bit set in each byte where `x_byte < c` (requires all bytes of x < 0x80 and c <= 0x80).
#[inline(always)]
fn swar_lt(x: u64, c: u8) -> u64 {
    // (0x80 | x) - c keeps bit7 iff x >= c; invert.
    !((x | 0x8080_8080_8080_8080).wrapping_sub(0x0101_0101_0101_0101 * c as u64)) & 0x8080_8080_8080_8080
}

#[inline(always)]
fn swar_eq(x: u64, c: u8) -> u64 {
    let y = x ^ (0x0101_0101_0101_0101 * c as u64);
    // zero byte detection (exact, no false positives)
    !(((y & 0x7F7F_7F7F_7F7F_7F7F) + 0x7F7F_7F7F_7F7F_7F7F) | y | 0x7F7F_7F7F_7F7F_7F7F)
}

impl Classifier for Scalar {
    #[inline(always)]
    unsafe fn classify(self, ptr: *const u8) -> RawMasks {
        let mut m = RawMasks::default();
        for i in 0..8 {
            let x = u64::from_le(core::ptr::read_unaligned(ptr.add(8 * i) as *const u64));
            let hi = x & 0x8080_8080_8080_8080;
            let a = x & 0x7F7F_7F7F_7F7F_7F7F; // ASCII part (hi bytes masked out below)
            let not_hi = !hi & 0x8080_8080_8080_8080;
            let lower = a | 0x2020_2020_2020_2020;
            // lower - 'a' < 26  <=>  'a' <= lower < 'a'+26
            let l = !swar_lt(lower, b'a') & swar_lt(lower, b'a' + 26) & 0x8080_8080_8080_8080;
            let n = !swar_lt(a, b'0') & swar_lt(a, b'9' + 1) & 0x8080_8080_8080_8080;
            let sp = swar_eq(a, b' ');
            let ctl = !swar_lt(a, 9) & swar_lt(a, 14) & 0x8080_8080_8080_8080;
            let ap = swar_eq(a, b'\'');
            let cont = hi & !((x & 0x4040_4040_4040_4040) << 1);
            let sh = 8 * i;
            m.l |= swar_movemask(l & not_hi) << sh;
            m.n |= swar_movemask(n & not_hi) << sh;
            m.sp |= swar_movemask(sp & not_hi) << sh;
            m.w |= swar_movemask((sp | ctl) & not_hi) << sh;
            m.ap |= swar_movemask(ap & not_hi) << sh;
            m.hi |= swar_movemask(hi) << sh;
            m.cont |= swar_movemask(cont) << sh;
        }
        m
    }
}

// ---------------------------------------------------------------------------
// AArch64 NEON backend (Apple Silicon)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
pub struct Neon;

#[cfg(target_arch = "aarch64")]
pub(crate) mod neon_impl {
    use core::arch::aarch64::*;

    /// Pairwise byte add forced to a single `addp.16b` instruction (LLVM
    /// otherwise lowers `vpaddq_u8` on disjoint bitmasks to `uzp1+uzp2+orr`).
    #[inline(always)]
    unsafe fn addp_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        let r: uint8x16_t;
        core::arch::asm!(
            "addp {r:v}.16b, {a:v}.16b, {b:v}.16b",
            a = in(vreg) a,
            b = in(vreg) b,
            r = lateout(vreg) r,
            options(pure, nomem, nostack, preserves_flags),
        );
        r
    }

    /// 4 x 16 lanes of 0x00/0xFF -> u64 bitmask (8 NEON instructions).
    #[inline(always)]
    pub unsafe fn movemask4(a: uint8x16_t, b: uint8x16_t, c: uint8x16_t, d: uint8x16_t) -> u64 {
        const W: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let w = vld1q_u8(W.as_ptr());
        let ab = addp_u8(vandq_u8(a, w), vandq_u8(b, w));
        let cd = addp_u8(vandq_u8(c, w), vandq_u8(d, w));
        let s = addp_u8(ab, cd);
        let s = addp_u8(s, s);
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(s))
    }

    /// Per-ASCII-byte class/flag table for the direct NEON ASCII pre-tokenizer:
    ///   bit 0 (0x01): L (`A-Z`, `a-z`)
    ///   bit 1 (0x02): N (`0-9`)
    ///   bit 2 (0x04): W (`\t\n\x0B\x0C\r` and `' '`)
    ///   bit 3 (0x08): O (everything else)
    ///   bit 4 (0x10): SP (`' '`, combined with W = 0x14)
    ///   bit 5 (0x20): AP (`'\''`, combined with O = 0x28)
    pub static ASCII_LUT: [u8; 128] = {
        let mut t = [0x08u8; 128]; // default O
        let mut i = 0usize;
        while i < 128 {
            let b = i as u8;
            if b.is_ascii_alphabetic() {
                t[i] = 0x01;
            } else if b.is_ascii_digit() {
                t[i] = 0x02;
            } else if b == b' ' {
                t[i] = 0x04 | 0x10;
            } else if b >= 9 && b <= 13 {
                t[i] = 0x04;
            } else if b == b'\'' {
                t[i] = 0x08 | 0x20;
            }
            i += 1;
        }
        t
    };
}

#[cfg(target_arch = "aarch64")]
impl Classifier for Neon {
    #[inline(always)]
    unsafe fn classify(self, ptr: *const u8) -> RawMasks {
        use core::arch::aarch64::*;
        use neon_impl::movemask4;
        let v = [
            vld1q_u8(ptr),
            vld1q_u8(ptr.add(16)),
            vld1q_u8(ptr.add(32)),
            vld1q_u8(ptr.add(48)),
        ];
        let c20 = vdupq_n_u8(0x20);
        let ca = vdupq_n_u8(b'a');
        let c26 = vdupq_n_u8(26);
        let c0 = vdupq_n_u8(b'0');
        let c10 = vdupq_n_u8(10);
        let c9 = vdupq_n_u8(9);
        let c5 = vdupq_n_u8(5);
        let cap = vdupq_n_u8(b'\'');
        let mut l = [vdupq_n_u8(0); 4];
        let mut n = l;
        let mut w = l;
        let mut sp = l;
        let mut ap = l;
        for i in 0..4 {
            let x = v[i];
            l[i] = vcltq_u8(vsubq_u8(vorrq_u8(x, c20), ca), c26);
            n[i] = vcltq_u8(vsubq_u8(x, c0), c10);
            sp[i] = vceqq_u8(x, c20);
            w[i] = vorrq_u8(sp[i], vcltq_u8(vsubq_u8(x, c9), c5));
            ap[i] = vceqq_u8(x, cap);
        }
        let any_hi = vmaxvq_u8(vorrq_u8(vorrq_u8(v[0], v[1]), vorrq_u8(v[2], v[3])));
        let (hi, cont) = if any_hi >= 0x80 {
            let c80 = vdupq_n_u8(0x80);
            let cc0 = vdupq_n_u8(0xC0);
            let h = |x: uint8x16_t| vcgeq_u8(x, c80);
            let k = |x: uint8x16_t| vceqq_u8(vandq_u8(x, cc0), c80);
            (
                movemask4(h(v[0]), h(v[1]), h(v[2]), h(v[3])),
                movemask4(k(v[0]), k(v[1]), k(v[2]), k(v[3])),
            )
        } else {
            (0, 0)
        };
        RawMasks {
            l: movemask4(l[0], l[1], l[2], l[3]),
            n: movemask4(n[0], n[1], n[2], n[3]),
            w: movemask4(w[0], w[1], w[2], w[3]),
            sp: movemask4(sp[0], sp[1], sp[2], sp[3]),
            ap: movemask4(ap[0], ap[1], ap[2], ap[3]),
            hi,
            cont,
        }
    }
}

// ---------------------------------------------------------------------------
// x86-64 AVX2 backend
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub struct Avx2;

#[cfg(target_arch = "x86_64")]
impl Classifier for Avx2 {
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,popcnt,lzcnt")]
    unsafe fn classify(self, ptr: *const u8) -> RawMasks {
        use core::arch::x86_64::*;
        #[inline(always)]
        unsafe fn le(x: __m256i, c: __m256i) -> __m256i {
            // unsigned x <= c
            _mm256_cmpeq_epi8(_mm256_min_epu8(x, c), x)
        }
        let v0 = _mm256_loadu_si256(ptr as *const __m256i);
        let v1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
        let c20 = _mm256_set1_epi8(0x20);
        let ca = _mm256_set1_epi8(b'a' as i8);
        let c25 = _mm256_set1_epi8(25);
        let c0 = _mm256_set1_epi8(b'0' as i8);
        let c9v = _mm256_set1_epi8(9);
        let c4 = _mm256_set1_epi8(4);
        let cap = _mm256_set1_epi8(b'\'' as i8);
        let cc0 = _mm256_set1_epi8(0xC0u8 as i8);
        let c80 = _mm256_set1_epi8(0x80u8 as i8);
        let mm = |x: __m256i, y: __m256i| -> u64 {
            (_mm256_movemask_epi8(x) as u32 as u64) | ((_mm256_movemask_epi8(y) as u32 as u64) << 32)
        };
        let l = |x| le(_mm256_sub_epi8(_mm256_or_si256(x, c20), ca), c25);
        let n = |x| le(_mm256_sub_epi8(x, c0), c9v);
        let sp = |x| _mm256_cmpeq_epi8(x, c20);
        let w = |x| _mm256_or_si256(_mm256_cmpeq_epi8(x, c20), le(_mm256_sub_epi8(x, c9v), c4));
        let ap = |x| _mm256_cmpeq_epi8(x, cap);
        let cont = |x| _mm256_cmpeq_epi8(_mm256_and_si256(x, cc0), c80);
        let hi = mm(v0, v1);
        RawMasks {
            l: mm(l(v0), l(v1)),
            n: mm(n(v0), n(v1)),
            w: mm(w(v0), w(v1)),
            sp: mm(sp(v0), sp(v1)),
            ap: mm(ap(v0), ap(v1)),
            hi,
            cont: if hi != 0 { mm(cont(v0), cont(v1)) } else { 0 },
        }
    }
}

// ---------------------------------------------------------------------------
// x86-64 AVX-512BW backend (Xeon 6 / Granite Rapids, Sapphire Rapids, Zen4+)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub struct Avx512;

#[cfg(target_arch = "x86_64")]
impl Classifier for Avx512 {
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx2,bmi1,bmi2,popcnt,lzcnt")]
    unsafe fn classify(self, ptr: *const u8) -> RawMasks {
        use core::arch::x86_64::*;
        let v = _mm512_loadu_si512(ptr as *const _);
        let lower = _mm512_or_si512(v, _mm512_set1_epi8(0x20));
        let l = _mm512_cmple_epu8_mask(_mm512_sub_epi8(lower, _mm512_set1_epi8(b'a' as i8)), _mm512_set1_epi8(25));
        let n = _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, _mm512_set1_epi8(b'0' as i8)), _mm512_set1_epi8(9));
        let sp = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(0x20));
        let ctl = _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, _mm512_set1_epi8(9)), _mm512_set1_epi8(4));
        let ap = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(b'\'' as i8));
        let hi = _mm512_movepi8_mask(v);
        let cont = if hi != 0 {
            _mm512_cmpeq_epi8_mask(
                _mm512_and_si512(v, _mm512_set1_epi8(0xC0u8 as i8)),
                _mm512_set1_epi8(0x80u8 as i8),
            )
        } else {
            0
        };
        RawMasks { l, n, w: sp | ctl, sp, ap, hi, cont }
    }
}

// ---------------------------------------------------------------------------
// DeepSeek-V3 classifiers
// ---------------------------------------------------------------------------

/// ASCII-level masks for the DeepSeek pre-tokenizer (bit i = byte i).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct DsRawMasks {
    /// `[A-Za-z]`
    pub l: u64,
    /// `[0-9]`
    pub n: u64,
    /// ASCII whitespace `[\t\n\x0B\x0C\r ]`
    pub ws: u64,
    /// `\r` or `\n`
    pub r: u64,
    /// Controls: `< 0x20` or `0x7F` (whitespace included)
    pub ctl: u64,
    /// `' '`
    pub sp: u64,
    /// bytes >= 0x80
    pub hi: u64,
    /// UTF-8 continuation bytes (0x80..=0xBF). Only valid when `hi != 0`.
    pub cont: u64,
}

pub trait DsClassifier: Copy {
    /// Classify the 64 bytes at `ptr`.
    ///
    /// # Safety
    /// `ptr..ptr+64` must be readable and the CPU must support the backend.
    unsafe fn classify_ds(self, ptr: *const u8) -> DsRawMasks;
}

impl DsClassifier for Scalar {
    #[inline(always)]
    unsafe fn classify_ds(self, ptr: *const u8) -> DsRawMasks {
        let mut m = DsRawMasks::default();
        const H: u64 = 0x8080_8080_8080_8080;
        for i in 0..8 {
            let x = u64::from_le(core::ptr::read_unaligned(ptr.add(8 * i) as *const u64));
            let hi = x & H;
            let a = x & 0x7F7F_7F7F_7F7F_7F7F;
            let not_hi = !hi & H;
            let lower = a | 0x2020_2020_2020_2020;
            let l = !swar_lt(lower, b'a') & swar_lt(lower, b'a' + 26) & H;
            let n = !swar_lt(a, b'0') & swar_lt(a, b'9' + 1) & H;
            let sp = swar_eq(a, b' ');
            let ws = sp | (!swar_lt(a, 9) & swar_lt(a, 14) & H);
            let r = swar_eq(a, b'\n') | swar_eq(a, b'\r');
            let ctl = swar_lt(a, 0x20) | swar_eq(a, 0x7F);
            let cont = hi & !((x & 0x4040_4040_4040_4040) << 1);
            let sh = 8 * i;
            m.l |= swar_movemask(l & not_hi) << sh;
            m.n |= swar_movemask(n & not_hi) << sh;
            m.ws |= swar_movemask(ws & not_hi) << sh;
            m.r |= swar_movemask(r & not_hi) << sh;
            m.ctl |= swar_movemask(ctl & not_hi) << sh;
            m.sp |= swar_movemask(sp & not_hi) << sh;
            m.hi |= swar_movemask(hi) << sh;
            m.cont |= swar_movemask(cont) << sh;
        }
        m
    }
}

#[cfg(target_arch = "aarch64")]
impl DsClassifier for Neon {
    #[inline(always)]
    unsafe fn classify_ds(self, ptr: *const u8) -> DsRawMasks {
        use core::arch::aarch64::*;
        use neon_impl::movemask4;
        let v = [vld1q_u8(ptr), vld1q_u8(ptr.add(16)), vld1q_u8(ptr.add(32)), vld1q_u8(ptr.add(48))];
        let c20 = vdupq_n_u8(0x20);
        let ca = vdupq_n_u8(b'a');
        let c26 = vdupq_n_u8(26);
        let c0 = vdupq_n_u8(b'0');
        let c10 = vdupq_n_u8(10);
        let c9 = vdupq_n_u8(9);
        let c5 = vdupq_n_u8(5);
        let c13 = vdupq_n_u8(13);
        let c7f = vdupq_n_u8(0x7F);
        let z = vdupq_n_u8(0);
        let (mut l, mut n, mut ws, mut r, mut ctl, mut sp) = ([z; 4], [z; 4], [z; 4], [z; 4], [z; 4], [z; 4]);
        for i in 0..4 {
            let x = v[i];
            l[i] = vcltq_u8(vsubq_u8(vorrq_u8(x, c20), ca), c26);
            n[i] = vcltq_u8(vsubq_u8(x, c0), c10);
            sp[i] = vceqq_u8(x, c20);
            ws[i] = vorrq_u8(sp[i], vcltq_u8(vsubq_u8(x, c9), c5));
            r[i] = vorrq_u8(vceqq_u8(x, c10), vceqq_u8(x, c13));
            ctl[i] = vorrq_u8(vcltq_u8(x, c20), vceqq_u8(x, c7f));
        }
        let any_hi = vmaxvq_u8(vorrq_u8(vorrq_u8(v[0], v[1]), vorrq_u8(v[2], v[3])));
        let (hi, cont) = if any_hi >= 0x80 {
            let c80 = vdupq_n_u8(0x80);
            let cc0 = vdupq_n_u8(0xC0);
            let h = |x: uint8x16_t| vcgeq_u8(x, c80);
            let k = |x: uint8x16_t| vceqq_u8(vandq_u8(x, cc0), c80);
            (movemask4(h(v[0]), h(v[1]), h(v[2]), h(v[3])), movemask4(k(v[0]), k(v[1]), k(v[2]), k(v[3])))
        } else {
            (0, 0)
        };
        let mm = |a: [uint8x16_t; 4]| movemask4(a[0], a[1], a[2], a[3]);
        DsRawMasks { l: mm(l), n: mm(n), ws: mm(ws), r: mm(r), ctl: mm(ctl), sp: mm(sp), hi, cont }
    }
}

#[cfg(target_arch = "x86_64")]
impl DsClassifier for Avx2 {
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,popcnt,lzcnt")]
    unsafe fn classify_ds(self, ptr: *const u8) -> DsRawMasks {
        use core::arch::x86_64::*;
        #[inline(always)]
        unsafe fn le(x: __m256i, c: __m256i) -> __m256i {
            _mm256_cmpeq_epi8(_mm256_min_epu8(x, c), x)
        }
        let v0 = _mm256_loadu_si256(ptr as *const __m256i);
        let v1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
        let c20 = _mm256_set1_epi8(0x20);
        let ca = _mm256_set1_epi8(b'a' as i8);
        let c25 = _mm256_set1_epi8(25);
        let c0 = _mm256_set1_epi8(b'0' as i8);
        let c9v = _mm256_set1_epi8(9);
        let c4 = _mm256_set1_epi8(4);
        let c10 = _mm256_set1_epi8(10);
        let c13 = _mm256_set1_epi8(13);
        let c1f = _mm256_set1_epi8(0x1F);
        let c7f = _mm256_set1_epi8(0x7F);
        let cc0 = _mm256_set1_epi8(0xC0u8 as i8);
        let c80 = _mm256_set1_epi8(0x80u8 as i8);
        let mm = |x: __m256i, y: __m256i| -> u64 {
            (_mm256_movemask_epi8(x) as u32 as u64) | ((_mm256_movemask_epi8(y) as u32 as u64) << 32)
        };
        let l = |x| le(_mm256_sub_epi8(_mm256_or_si256(x, c20), ca), c25);
        let n = |x| le(_mm256_sub_epi8(x, c0), c9v);
        let sp = |x| _mm256_cmpeq_epi8(x, c20);
        let ws = |x| _mm256_or_si256(_mm256_cmpeq_epi8(x, c20), le(_mm256_sub_epi8(x, c9v), c4));
        let r = |x| _mm256_or_si256(_mm256_cmpeq_epi8(x, c10), _mm256_cmpeq_epi8(x, c13));
        let ctl = |x| _mm256_or_si256(le(x, c1f), _mm256_cmpeq_epi8(x, c7f));
        let cont = |x| _mm256_cmpeq_epi8(_mm256_and_si256(x, cc0), c80);
        let hi = mm(v0, v1);
        DsRawMasks {
            l: mm(l(v0), l(v1)),
            n: mm(n(v0), n(v1)),
            ws: mm(ws(v0), ws(v1)),
            r: mm(r(v0), r(v1)),
            ctl: mm(ctl(v0), ctl(v1)),
            sp: mm(sp(v0), sp(v1)),
            hi,
            cont: if hi != 0 { mm(cont(v0), cont(v1)) } else { 0 },
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl DsClassifier for Avx512 {
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx2,bmi1,bmi2,popcnt,lzcnt")]
    unsafe fn classify_ds(self, ptr: *const u8) -> DsRawMasks {
        use core::arch::x86_64::*;
        let v = _mm512_loadu_si512(ptr as *const _);
        let set = |c: u8| _mm512_set1_epi8(c as i8);
        let lower = _mm512_or_si512(v, set(0x20));
        let l = _mm512_cmple_epu8_mask(_mm512_sub_epi8(lower, set(b'a')), set(25));
        let n = _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, set(b'0')), set(9));
        let sp = _mm512_cmpeq_epi8_mask(v, set(b' '));
        let ws = sp | _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, set(9)), set(4));
        let r = _mm512_cmpeq_epi8_mask(v, set(b'\n')) | _mm512_cmpeq_epi8_mask(v, set(b'\r'));
        let ctl = _mm512_cmple_epu8_mask(v, set(0x1F)) | _mm512_cmpeq_epi8_mask(v, set(0x7F));
        let hi = _mm512_movepi8_mask(v);
        let cont = if hi != 0 { _mm512_cmpeq_epi8_mask(_mm512_and_si512(v, set(0xC0)), set(0x80)) } else { 0 };
        DsRawMasks { l, n, ws, r, ctl, sp, hi, cont }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(bytes: &[u8; 64]) -> RawMasks {
        let mut m = RawMasks::default();
        for (i, &b) in bytes.iter().enumerate() {
            let bit = 1u64 << i;
            if b.is_ascii_alphabetic() {
                m.l |= bit;
            }
            if b.is_ascii_digit() {
                m.n |= bit;
            }
            if b == b' ' || (9..=13).contains(&b) {
                m.w |= bit;
            }
            if b == b' ' {
                m.sp |= bit;
            }
            if b == b'\'' {
                m.ap |= bit;
            }
            if b >= 0x80 {
                m.hi |= bit;
            }
            if (0x80..0xC0).contains(&b) {
                m.cont |= bit;
            }
        }
        if m.hi == 0 {
            m.cont = 0;
        }
        m
    }

    fn check<C: Classifier>(c: C) {
        let mut seed = 0x1234_5678_9abc_def0u64;
        for round in 0..20000 {
            let mut buf = [0u8; 64];
            for b in buf.iter_mut() {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *b = if round % 3 == 0 { (seed % 128) as u8 } else { seed as u8 };
            }
            let got = unsafe { c.classify(buf.as_ptr()) };
            assert_eq!(got, reference(&buf), "buf={buf:?}");
        }
        // every byte value at every position
        for v in 0..=255u8 {
            let buf = [v; 64];
            assert_eq!(unsafe { c.classify(buf.as_ptr()) }, reference(&buf), "byte {v}");
        }
    }

    fn reference_ds(bytes: &[u8; 64]) -> DsRawMasks {
        let mut m = DsRawMasks::default();
        for (i, &b) in bytes.iter().enumerate() {
            let bit = 1u64 << i;
            let set = |f: &mut u64, c: bool| if c { *f |= bit };
            set(&mut m.l, b.is_ascii_alphabetic());
            set(&mut m.n, b.is_ascii_digit());
            set(&mut m.ws, b == b' ' || (9..=13).contains(&b));
            set(&mut m.r, b == b'\n' || b == b'\r');
            set(&mut m.ctl, b < 0x20 || b == 0x7F);
            set(&mut m.sp, b == b' ');
            set(&mut m.hi, b >= 0x80);
            set(&mut m.cont, (0x80..0xC0).contains(&b));
        }
        if m.hi == 0 {
            m.cont = 0;
        }
        m
    }

    fn check_ds<C: DsClassifier>(c: C) {
        let mut seed = 0x1234_5678_9abc_def0u64;
        for round in 0..20000 {
            let mut buf = [0u8; 64];
            for b in buf.iter_mut() {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *b = if round % 3 == 0 { (seed % 128) as u8 } else { seed as u8 };
            }
            assert_eq!(unsafe { c.classify_ds(buf.as_ptr()) }, reference_ds(&buf), "buf={buf:?}");
        }
        for v in 0..=255u8 {
            let buf = [v; 64];
            assert_eq!(unsafe { c.classify_ds(buf.as_ptr()) }, reference_ds(&buf), "byte {v}");
        }
    }

    #[test]
    fn ds_classifiers_match_reference() {
        check_ds(Scalar);
        #[cfg(target_arch = "aarch64")]
        check_ds(Neon);
        #[cfg(target_arch = "x86_64")]
        if Backend::Avx2.supported() {
            check_ds(Avx2);
        }
        #[cfg(target_arch = "x86_64")]
        if Backend::Avx512.supported() {
            check_ds(Avx512);
        }
    }

    #[test]
    fn scalar_matches_reference() {
        check(Scalar);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_matches_reference() {
        check(Neon);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_matches_reference() {
        if Backend::Avx2.supported() {
            check(Avx2);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_matches_reference() {
        if Backend::Avx512.supported() {
            check(Avx512);
        }
    }
}
