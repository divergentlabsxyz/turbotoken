//! Process-wide piece cache shared by all threads: pre-token bytes -> tokens.
//!
//! Every pre-token of at most [`CACHE_MAX_LEN`] bytes that the encoder has seen
//! (vocabulary tokens are preloaded) maps to its BPE encoding of up to
//! [`INLINE_TOKS`] tokens, stored inline. One slot is 32 bytes and four slots
//! form a 128-byte bucket (one cache line on Apple Silicon, an adjacent-line
//! pair on x86), so the common lookup — key in its home bucket — touches one
//! line and resolves without a branch.
//!
//! The table is shared, not per thread: on a many-core Xeon one table sized to
//! sit in L3 serves every core, instead of each core warming (and evicting)
//! its own copy.
//!
//! # Concurrency
//!
//! Slots are written once and never modified, and readers take no locks and
//! issue no fences. A writer claims an empty slot by CAS on word 1 (the key's
//! second half, nonzero because it carries the length), then stores the other
//! three words with plain relaxed stores. A reader may see any subset of those
//! stores, so every word is made nonzero when written and a reader trusts a
//! slot only when all four words match/are nonzero:
//!
//! * word 0 stores `!k0`: `k0` is 8 bytes of UTF-8 text (zero padded), never
//!   eight `0xFF` bytes, so `!k0 != 0`;
//! * word 1 stores `k1 | len << 56`, `len >= 1`;
//! * words 2-3 store 16-bit lanes `(tok & 0xFFFF) ^ 0xFFFF` and, in the last
//!   lane, the count `n >= 1` in bits 0-2 and bit 16 of token `i` in bit
//!   `3 + i` (17-bit ids, for vocabularies past 65535 tokens such as
//!   DeepSeek's). Unused lanes are 0xFFFF, so word 2 is nonzero unless four
//!   tokens all have their low 16 bits set; such a value just never hits.
//!
//! A reader that sees a half-written slot treats it as a miss and recomputes
//! the (identical) answer, so results are exact regardless of timing.
//!
//! When the table passes 3/4 load it is replaced by one twice the size (up to
//! a cap). Readers hold the table they started with; old tables stay alive
//! until the tokenizer is dropped (their total size is bounded by the current
//! table's, since sizes double).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering::*};

/// Longest pre-token held in the shared cache (the length lives in the top byte of word 1).
pub const CACHE_MAX_LEN: usize = 15;
/// Most tokens a cached pre-token may encode to.
pub const INLINE_TOKS: usize = 7;
/// Slots probed before an insert gives up.
const MAX_PROBE: usize = 32;

const SLOTS_PER_BUCKET: usize = 4;
/// Default load (percent of slots filled) at which the table doubles.
const GROW_PCT: usize = 50;

thread_local! {
    static RESERVE_LOAD_PCT: usize = std::env::var("TT_RESERVE_PCT").ok().and_then(|v| v.parse().ok()).unwrap_or(33usize).clamp(5, 100);
}
const DEFAULT_INITIAL_BUCKETS: usize = 1 << 15; // 4 MiB
const DEFAULT_MAX_BYTES: usize = 256 << 20;

#[repr(C, align(128))]
pub(crate) struct Bucket {
    w: [AtomicU64; 16],
}

pub(crate) struct Table {
    buckets: Box<[Bucket]>,
    shift: u32,
    mask: usize,
    count: AtomicUsize,
    /// True if every vocabulary token of length 1..=CACHE_MAX_LEN is guaranteed
    /// to be present in this table (so a miss can skip PerfectTable).
    vocab_complete: bool,
}

/// Bucket hash; the bucket index is its top bits.
#[inline(always)]
pub(crate) fn cache_hash(key0: u64, key1: u64) -> u64 {
    (key0 ^ key1.rotate_left(31)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Largest token id a cache value can hold.
pub(crate) const MAX_CACHED_ID: u32 = 0x1FFFF;

/// Pack 1..=7 tokens (ids <= [`MAX_CACHED_ID`]) into value words 2 and 3.
#[inline]
pub(crate) fn pack_value(toks: &[u32]) -> (u64, u64) {
    debug_assert!((1..=INLINE_TOKS).contains(&toks.len()));
    let mut lanes = [0xFFFFu16; 8];
    let mut hi = 0u16;
    for (i, (l, &t)) in lanes.iter_mut().zip(toks).enumerate() {
        debug_assert!(t <= MAX_CACHED_ID);
        *l = (t as u16) ^ 0xFFFF;
        hi |= ((t >> 16) as u16 & 1) << (3 + i);
    }
    lanes[7] = toks.len() as u16 | hi;
    let w2 = lanes[..4].iter().rev().fold(0u64, |a, &l| (a << 16) | l as u64);
    let w3 = lanes[4..].iter().rev().fold(0u64, |a, &l| (a << 16) | l as u64);
    (w2, w3)
}

/// Token count stored in a value (0 if the value word is not yet visible).
#[inline(always)]
pub(crate) fn value_len(w3: u64) -> usize {
    ((w3 >> 48) & 7) as usize
}

/// Token `i` of a value.
#[inline(always)]
fn value_tok(w2: u64, w3: u64, i: usize) -> u32 {
    let w = if i < 4 { w2 >> (16 * i) } else { w3 >> (16 * (i - 4)) };
    (w as u16 ^ 0xFFFF) as u32 | ((((w3 >> 48) >> (3 + i)) as u32 & 1) << 16)
}

/// Append the tokens of a value to `out`.
#[inline]
pub(crate) fn unpack_into(w2: u64, w3: u64, out: &mut Vec<u32>) {
    let n = value_len(w3);
    for i in 0..n {
        out.push(value_tok(w2, w3, i));
    }
}

/// Per-lane left shifts moving bit `3 + i` of the last lane to bit 16.
#[allow(dead_code)]
static HI_SHIFTS: [i32; 8] = [13, 12, 11, 10, 9, 8, 7, 6];

/// Write all 8 lanes of a value as u32 at `dst` (lanes past the count are
/// junk). Without `WIDE`, bit 16 of the ids is taken to be 0.
///
/// # Safety
/// `dst` must be valid for 8 u32 writes.
#[inline(always)]
#[cfg(not(target_arch = "aarch64"))]
unsafe fn store_lanes<const WIDE: bool>(dst: *mut u32, w2: u64, w3: u64) {
    #[cfg(target_arch = "x86_64")]
    if !WIDE {
        use core::arch::x86_64::*;
        let v = _mm_xor_si128(_mm_set_epi64x(w3 as i64, w2 as i64), _mm_set1_epi32(-1));
        let z = _mm_setzero_si128();
        _mm_storeu_si128(dst as *mut __m128i, _mm_unpacklo_epi16(v, z));
        _mm_storeu_si128(dst.add(4) as *mut __m128i, _mm_unpackhi_epi16(v, z));
        return;
    }
    for i in 0..8 {
        *dst.add(i) = value_tok(w2, w3, i);
    }
}

#[inline(always)]
pub(crate) fn prefetch_l1(p: *const u8) {
    // SAFETY: prefetches never fault.
    unsafe {
        #[cfg(target_arch = "aarch64")]
        core::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
        #[cfg(target_arch = "x86_64")]
        core::arch::x86_64::_mm_prefetch(p as *const i8, core::arch::x86_64::_MM_HINT_T0);
    }
}

#[inline(always)]
pub(crate) fn prefetch_l2(p: *const u8) {
    // SAFETY: prefetches never fault.
    unsafe {
        #[cfg(target_arch = "aarch64")]
        core::arch::asm!("prfm pldl2keep, [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
        #[cfg(target_arch = "x86_64")]
        core::arch::x86_64::_mm_prefetch(p as *const i8, core::arch::x86_64::_MM_HINT_T1);
    }
}

pub(crate) enum Probe {
    Hit(u64, u64),
    /// Miss; carries `(first_empty_slot, probe_end)` so a subsequent insert can
    /// start directly at the empty slot without re-walking from `home`.
    Miss(usize, usize),
}

impl Table {
    fn new(nbuckets: usize) -> Box<Table> {
        assert!(nbuckets.is_power_of_two() && nbuckets >= 2);
        let buckets = new_zeroed_buckets(nbuckets);
        Box::new(Table {
            buckets,
            shift: 64 - nbuckets.trailing_zeros(),
            mask: nbuckets - 1,
            count: AtomicUsize::new(0),
            vocab_complete: false,
        })
    }

    #[inline(always)]
    pub(crate) fn vocab_complete(&self) -> bool {
        self.vocab_complete
    }

    #[inline(always)]
    pub(crate) fn base(&self) -> *const Bucket {
        self.buckets.as_ptr()
    }

    #[inline(always)]
    pub(crate) fn shift(&self) -> u32 {
        self.shift
    }

    /// Probe two adjacent slots (one 64-byte half of a bucket, `half` = its
    /// address) for `key`, storing the matching value's 8 lanes at `dst`
    /// unconditionally; returns its token count, or 0 if neither slot holds
    /// the key (or the value is not visible yet).
    ///
    /// # Safety
    /// `half` must be the first or second half of a bucket of this table,
    /// `key` must point to 16 readable bytes and `dst` must be valid for 8
    /// u32 writes.
    #[inline(always)]
    #[cfg(target_arch = "aarch64")]
    pub(crate) unsafe fn probe_half<const WIDE: bool>(half: *const u8, key: *const u64, dst: *mut u32) -> usize {
        use core::arch::aarch64::*;
        let (k0, v0, k1, v1): (uint64x2_t, uint16x8_t, uint64x2_t, uint16x8_t);
        core::arch::asm!(
            "ldp {a:q}, {b:q}, [{p}]",
            "ldp {c:q}, {d:q}, [{p}, #32]",
            p = in(reg) half,
            a = out(vreg) k0,
            b = out(vreg) v0,
            c = out(vreg) k1,
            d = out(vreg) v1,
            options(nostack, readonly, preserves_flags, pure),
        );
        let k = vld1q_u64(key);
        let c0 = vreinterpretq_u32_u64(vceqq_u64(k0, k));
        let c1 = vreinterpretq_u32_u64(vceqq_u64(k1, k));
        // lanes: [slot0 all-eq, slot1 all-eq, junk, junk]
        let m = vpminq_u32(vpminq_u32(c0, c1), vpminq_u32(c0, c1));
        let s0 = vreinterpretq_u16_u32(vdupq_laneq_u32::<0>(m));
        let v = vbslq_u16(s0, v0, v1);
        let found = vgetq_lane_u64::<0>(vreinterpretq_u64_u32(m)) != 0;
        let lo_word = vgetq_lane_u64::<0>(vreinterpretq_u64_u16(v));
        let last = vgetq_lane_u16::<7>(v);
        let nv = vmvnq_u16(v);
        let (lo, hi) = (vmovl_u16(vget_low_u16(nv)), vmovl_high_u16(nv));
        let cnt = if WIDE {
            let l = vdupq_n_u32(last as u32);
            let bit = vdupq_n_u32(0x1_0000);
            let sh = HI_SHIFTS.as_ptr();
            vst1q_u32(dst, vorrq_u32(lo, vandq_u32(vshlq_u32(l, vld1q_s32(sh)), bit)));
            vst1q_u32(dst.add(4), vorrq_u32(hi, vandq_u32(vshlq_u32(l, vld1q_s32(sh.add(4))), bit)));
            (last & 7) as usize
        } else {
            vst1q_u32(dst, lo);
            vst1q_u32(dst.add(4), hi);
            last as usize
        };
        if found & (lo_word != 0) { cnt } else { 0 }
    }

    /// AVX-512BW+VL [`Table::probe_half`]: single 64-byte aligned load,
    /// `vpcmpeqq` mask compare, and single 256-bit `vpmovzxwd` store.
    ///
    /// # Safety
    /// Caller must ensure `avx512f,avx512bw,avx512vl,avx2` are available,
    /// `half` is 64-byte aligned, `key` points to 16 readable bytes, and
    /// `dst` is valid for 8 u32 writes.
    #[inline]
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
    pub(crate) unsafe fn probe_half_avx512<const WIDE: bool>(half: *const u8, key: *const u64, dst: *mut u32) -> usize {
        use core::arch::x86_64::*;
        let z = _mm512_load_si512(half as *const _);
        let k = _mm_loadu_si128(key as *const __m128i);
        let kk = _mm512_broadcast_i32x4(k);
        let eq = _mm512_cmpeq_epi64_mask(z, kk);
        let m0 = (eq & 0b0000_0011) == 0b0000_0011;
        let m1 = (eq & 0b0011_0000) == 0b0011_0000;
        let v0 = _mm512_extracti32x4_epi32::<1>(z);
        let v1 = _mm512_extracti32x4_epi32::<3>(z);
        let sel = (m0 as u8).wrapping_neg() & 0b11;
        let v = _mm_mask_mov_epi64(v1, sel, v0);
        let lo_word = _mm_cvtsi128_si64(v) as u64;
        let last = _mm_extract_epi16::<7>(v) as u16;
        let nv = _mm_xor_si128(v, _mm_set1_epi32(-1));
        let mut toks = _mm256_cvtepu16_epi32(nv);
        let cnt = if WIDE {
            let sh = _mm256_loadu_si256(HI_SHIFTS.as_ptr() as *const __m256i);
            let hi = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(last as i32), sh), _mm256_set1_epi32(0x1_0000));
            toks = _mm256_or_si256(toks, hi);
            (last & 7) as usize
        } else {
            last as usize
        };
        _mm256_storeu_si256(dst as *mut __m256i, toks);
        if (m0 | m1) & (lo_word != 0) { cnt } else { 0 }
    }

    /// AVX2 [`Table::probe_half`]: two 32-byte aligned loads, SIMD key compare,
    /// and single 256-bit `vpmovzxwd` store.
    ///
    /// # Safety
    /// Caller must ensure `avx2` is available; other preconditions as above.
    #[inline]
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn probe_half_avx2<const WIDE: bool>(half: *const u8, key: *const u64, dst: *mut u32) -> usize {
        use core::arch::x86_64::*;
        let s0 = _mm256_load_si256(half as *const __m256i);
        let s1 = _mm256_load_si256(half.add(32) as *const __m256i);
        let kk = _mm256_broadcastsi128_si256(_mm_loadu_si128(key as *const __m128i));
        let ks = _mm256_permute2x128_si256::<0x20>(s0, s1);
        let eq = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(ks, kk)));
        let m0 = (eq & 0b0011) == 0b0011;
        let m1 = (eq & 0b1100) == 0b1100;
        let v0 = _mm256_extracti128_si256::<1>(s0);
        let v1 = _mm256_extracti128_si256::<1>(s1);
        let v = if m0 { v0 } else { v1 };
        let lo_word = _mm_cvtsi128_si64(v) as u64;
        let last = _mm_extract_epi16::<7>(v) as u16;
        let nv = _mm_xor_si128(v, _mm_set1_epi32(-1));
        let mut toks = _mm256_cvtepu16_epi32(nv);
        let cnt = if WIDE {
            let sh = _mm256_loadu_si256(HI_SHIFTS.as_ptr() as *const __m256i);
            let hi = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(last as i32), sh), _mm256_set1_epi32(0x1_0000));
            toks = _mm256_or_si256(toks, hi);
            (last & 7) as usize
        } else {
            last as usize
        };
        _mm256_storeu_si256(dst as *mut __m256i, toks);
        if (m0 | m1) & (lo_word != 0) { cnt } else { 0 }
    }

    /// Portable [`Table::probe_half`].
    ///
    /// # Safety
    /// As for the NEON version.
    #[inline(always)]
    #[cfg(not(target_arch = "aarch64"))]
    pub(crate) unsafe fn probe_half<const WIDE: bool>(half: *const u8, key: *const u64, dst: *mut u32) -> usize {
        let w = half as *const AtomicU64;
        let (key0, key1) = (*key, *key.add(1));
        let ld = |i: usize| (*w.add(i)).load(Relaxed);
        let m0 = (ld(0) == key0) & (ld(1) == key1);
        let m1 = (ld(4) == key0) & (ld(5) == key1);
        let (a2, a3, b2, b3) = (ld(2), ld(3), ld(6), ld(7));
        let w2 = if m0 { a2 } else { b2 };
        let w3 = if m0 { a3 } else { b3 };
        store_lanes::<WIDE>(dst, w2, w3);
        if (m0 | m1) & (w2 != 0) { value_len(w3) } else { 0 }
    }

    #[inline(always)]
    fn slot(&self, i: usize) -> &[AtomicU64] {
        let b = &self.buckets[(i / SLOTS_PER_BUCKET) & self.mask];
        let o = (i % SLOTS_PER_BUCKET) * 4;
        &b.w[o..o + 4]
    }

    /// Full lookup, walking past the home bucket.
    pub(crate) fn lookup(&self, key0: u64, key1: u64, h: u64) -> Probe {
        let home = ((h >> self.shift) as usize) * SLOTS_PER_BUCKET;
        let end = home + MAX_PROBE;
        for i in home..end {
            let s = self.slot(i);
            let w1 = s[1].load(Relaxed);
            if w1 == 0 {
                return Probe::Miss(i, end);
            }
            if w1 == key1 && s[0].load(Relaxed) == key0 {
                let (w2, w3) = (s[2].load(Relaxed), s[3].load(Relaxed));
                if w2 != 0 && value_len(w3) != 0 {
                    return Probe::Hit(w2, w3);
                }
                return Probe::Miss(end, end); // being written right now; don't insert duplicate
            }
        }
        Probe::Miss(end, end)
    }

    /// Insert starting from slot `start` up to `end` (returned by `lookup`).
    #[inline]
    pub(crate) fn insert_at(&self, start: usize, end: usize, key0: u64, key1: u64, w2: u64, w3: u64) -> bool {
        for i in start..end {
            let s = self.slot(i);
            let mut w1 = s[1].load(Relaxed);
            if w1 == 0 {
                match s[1].compare_exchange(0, key1, Relaxed, Relaxed) {
                    Ok(_) => {
                        s[0].store(key0, Relaxed);
                        s[2].store(w2, Relaxed);
                        s[3].store(w3, Relaxed);
                        return true;
                    }
                    Err(cur) => w1 = cur,
                }
            }
            if w1 == key1 && s[0].load(Relaxed) == key0 {
                return false;
            }
        }
        false
    }

    /// Insert unless present or the probe sequence is full. Returns true if a slot was claimed.
    pub(crate) fn insert(&self, key0: u64, key1: u64, h: u64, w2: u64, w3: u64) -> bool {
        let home = ((h >> self.shift) as usize) * SLOTS_PER_BUCKET;
        self.insert_at(home, home + MAX_PROBE, key0, key1, w2, w3)
    }

    fn slots(&self) -> usize {
        self.buckets.len() * SLOTS_PER_BUCKET
    }
}

fn new_zeroed_buckets(n: usize) -> Box<[Bucket]> {
    let layout = std::alloc::Layout::array::<Bucket>(n).unwrap();
    // SAFETY: an all-zero Bucket is a valid value (atomics of 0), layout is nonzero.
    unsafe {
        let p = alloc_zeroed_huge(layout) as *mut Bucket;
        if p.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Box::from_raw(core::ptr::slice_from_raw_parts_mut(p, n))
    }
}

/// Ask for transparent huge pages for `[p, p + len)` before it is touched
/// (Linux; a no-op elsewhere).
#[allow(dead_code, unused_variables)]
pub(crate) fn advise_huge(p: *mut u8, len: usize) {
    #[cfg(target_os = "linux")]
    {
        const PAGE: usize = 4096;
        let start = (p as usize + PAGE - 1) & !(PAGE - 1);
        let end = (p as usize + len) & !(PAGE - 1);
        if end >= start + (2 << 20) {
            // SAFETY: advisory only, on memory this process owns.
            unsafe { libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_HUGEPAGE) };
        }
    }
}

/// Zeroed allocation; on Linux, ask for transparent huge pages before first
/// touch (a 100+ MiB table otherwise thrashes the dTLB on 4 KiB pages).
unsafe fn alloc_zeroed_huge(layout: std::alloc::Layout) -> *mut u8 {
    #[cfg(target_os = "linux")]
    {
        const HUGE: usize = 2 << 20;
        if layout.size() >= HUGE {
            let big = std::alloc::Layout::from_size_align(layout.size(), HUGE).unwrap();
            let p = std::alloc::alloc(big);
            if !p.is_null() {
                libc::madvise(p as *mut libc::c_void, big.size(), libc::MADV_HUGEPAGE);
                #[cfg(feature = "parallel")]
                if big.size() >= (8 << 20) && rayon::current_num_threads() > 1 {
                    use rayon::prelude::*;
                    let slice = core::slice::from_raw_parts_mut(p, big.size());
                    slice.par_chunks_mut(HUGE).for_each(|c| c.fill(0));
                    return p;
                }
                core::ptr::write_bytes(p, 0, big.size());
            }
            return p;
        }
    }
    std::alloc::alloc_zeroed(layout)
}

impl Drop for Table {
    fn drop(&mut self) {
        // Box<[Bucket]> was allocated with a possibly larger alignment on Linux;
        // free it with the layout it was allocated with.
        let buckets = std::mem::take(&mut self.buckets);
        let n = buckets.len();
        if n == 0 {
            return;
        }
        let layout = std::alloc::Layout::array::<Bucket>(n).unwrap();
        let p = Box::into_raw(buckets) as *mut u8;
        #[cfg(target_os = "linux")]
        {
            if layout.size() >= (2 << 20) {
                let big = std::alloc::Layout::from_size_align(layout.size(), 2 << 20).unwrap();
                unsafe { std::alloc::dealloc(p, big) };
                return;
            }
        }
        unsafe { std::alloc::dealloc(p, layout) };
    }
}

/// The growable shared cache owned by a [`crate::Tokenizer`].
pub(crate) struct PieceCache {
    current: AtomicPtr<Table>,
    all: Mutex<Vec<Box<Table>>>,
    growing: AtomicBool,
    max_buckets: usize,
    /// Grow when this percentage of slots is filled.
    grow_pct: usize,
}

impl PieceCache {
    /// `preload`: (key0, key1, value) of vocabulary tokens.
    pub(crate) fn new(preload: &[(u64, u64, u64, u64)]) -> Self {
        let max_bytes = std::env::var("TURBOTOKEN_CACHE_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|mb| mb << 20)
            .unwrap_or(DEFAULT_MAX_BYTES);
        let max_buckets = (max_bytes / core::mem::size_of::<Bucket>()).next_power_of_two().max(1024);
        let init_buckets = std::env::var("TURBOTOKEN_CACHE_INIT_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|mb| ((mb << 20) / core::mem::size_of::<Bucket>()).next_power_of_two())
            .unwrap_or(DEFAULT_INITIAL_BUCKETS);
        let mut init = init_buckets.min(max_buckets);
        while preload.len() * 2 > init * SLOTS_PER_BUCKET && init < max_buckets {
            init *= 2;
        }
        let mut t = Table::new(init);
        let mut inserted = 0usize;
        for &(k0, k1, w2, w3) in preload {
            if t.insert(k0, k1, cache_hash(k0, k1), w2, w3) {
                inserted += 1;
            }
        }
        t.count.store(inserted, Relaxed);
        t.vocab_complete = inserted == preload.len();
        let ptr = &*t as *const Table as *mut Table;
        let grow_pct = std::env::var("TURBOTOKEN_CACHE_GROW_PCT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(GROW_PCT)
            .clamp(10, 90);
        PieceCache {
            current: AtomicPtr::new(ptr),
            all: Mutex::new(vec![t]),
            growing: AtomicBool::new(false),
            max_buckets,
            grow_pct,
        }
    }

    /// The current table. It stays valid for the lifetime of `self`.
    #[inline]
    pub(crate) fn table(&self) -> &Table {
        // SAFETY: tables are only freed when `self` drops.
        unsafe { &*self.current.load(Acquire) }
    }

    /// Record `n` successful inserts into `t`; doubles the table once it is
    /// `grow_pct` percent full.
    pub(crate) fn note_inserts(&self, t: &Table, n: usize) {
        let c = t.count.fetch_add(n, Relaxed) + n;
        if c * 100 >= t.slots() * self.grow_pct {
            self.grow_to(t, t.buckets.len() * 2);
        }
    }

    /// Size the table up front for about `pieces` distinct pieces, so that a
    /// large input does not pay for repeated doubling (each one re-fetches
    /// every hot entry from memory at its new address).
    pub(crate) fn reserve(&self, pieces: usize) {
        let pct = RESERVE_LOAD_PCT.with(|p| *p);
        let want = (pieces * 100 / pct / SLOTS_PER_BUCKET).next_power_of_two();
        self.grow_to(self.table(), want);
    }

    /// Replace `t`, if it is still the current table, by a copy with
    /// `nbuckets` buckets (clamped to the maximum). Inserts racing with the
    /// copy may be lost, which only costs a later miss.
    fn grow_to(&self, t: &Table, nbuckets: usize) {
        let nbuckets = nbuckets.min(self.max_buckets);
        if nbuckets <= t.buckets.len() || !core::ptr::eq(t, self.table()) {
            return;
        }
        if self.growing.swap(true, Acquire) {
            return;
        }
        if !core::ptr::eq(t, self.table()) {
            // Another thread finished a grow in between.
            self.growing.store(false, Release);
            return;
        }
        let mut new = Table::new(nbuckets);
        #[cfg(feature = "parallel")]
        let (copied, all_copied) = if t.buckets.len() >= 16384 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            let ok = AtomicBool::new(t.vocab_complete);
            let copied: usize = t
                .buckets
                .par_chunks(1024)
                .map(|chunk| {
                    let mut local_copied = 0usize;
                    let mut local_ok = true;
                    for b in chunk {
                        for s in 0..SLOTS_PER_BUCKET {
                            let w = &b.w[s * 4..s * 4 + 4];
                            let (k0, k1) = (w[0].load(Relaxed), w[1].load(Relaxed));
                            let (w2, w3) = (w[2].load(Relaxed), w[3].load(Relaxed));
                            if k0 != 0 && k1 != 0 && w2 != 0 && value_len(w3) != 0 {
                                if new.insert(k0, k1, cache_hash(k0, k1), w2, w3) {
                                    local_copied += 1;
                                } else {
                                    local_ok = false;
                                }
                            }
                        }
                    }
                    if !local_ok {
                        ok.store(false, Relaxed);
                    }
                    local_copied
                })
                .sum();
            (copied, ok.load(Relaxed))
        } else {
            let mut copied = 0;
            let mut all_copied = t.vocab_complete;
            for b in t.buckets.iter() {
                for s in 0..SLOTS_PER_BUCKET {
                    let w = &b.w[s * 4..s * 4 + 4];
                    let (k0, k1) = (w[0].load(Relaxed), w[1].load(Relaxed));
                    let (w2, w3) = (w[2].load(Relaxed), w[3].load(Relaxed));
                    if k0 != 0 && k1 != 0 && w2 != 0 && value_len(w3) != 0 {
                        if new.insert(k0, k1, cache_hash(k0, k1), w2, w3) {
                            copied += 1;
                        } else {
                            all_copied = false;
                        }
                    }
                }
            }
            (copied, all_copied)
        };
        #[cfg(not(feature = "parallel"))]
        let (copied, all_copied) = {
            let mut copied = 0;
            let mut all_copied = t.vocab_complete;
            for b in t.buckets.iter() {
                for s in 0..SLOTS_PER_BUCKET {
                    let w = &b.w[s * 4..s * 4 + 4];
                    let (k0, k1) = (w[0].load(Relaxed), w[1].load(Relaxed));
                    let (w2, w3) = (w[2].load(Relaxed), w[3].load(Relaxed));
                    if k0 != 0 && k1 != 0 && w2 != 0 && value_len(w3) != 0 {
                        if new.insert(k0, k1, cache_hash(k0, k1), w2, w3) {
                            copied += 1;
                        } else {
                            all_copied = false;
                        }
                    }
                }
            }
            (copied, all_copied)
        };
        new.vocab_complete = all_copied;
        new.count.store(copied, Relaxed);
        let ptr = &*new as *const Table as *mut Table;
        self.all.lock().unwrap().push(new);
        self.current.store(ptr, Release);
        self.growing.store(false, Release);
    }

    pub(crate) fn stats(&self) -> (usize, usize) {
        let t = self.table();
        (t.count.load(Relaxed), t.slots())
    }
}
