//! Byte-pair merging on token ids.
//!
//! Semantics are identical to tiktoken's `_byte_pair_merge`: repeatedly merge
//! the adjacent pair whose concatenation has the lowest rank, ties broken
//! leftmost. Because a pair's rank equals the id of the merged token, the pair
//! table lookup returns the new token directly.

use crate::table::PairTable;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Pieces up to this length use the stack-allocated O(n^2) merger, which is
/// faster than anything heap-based for the short pieces that dominate real text.
pub const SMALL_MAX: usize = 128;

const POS_BITS: u32 = 7; // SMALL_MAX = 128 positions
const POS_MASK: u32 = (1 << POS_BITS) - 1;
const NO_KEY: u32 = u32::MAX;

/// Pack (rank, position) so that a plain `min` yields the lowest rank with
/// leftmost tie-breaking, exactly tiktoken's merge order.
#[inline(always)]
fn mk(rank: u32, pos: usize) -> u32 {
    if rank == u32::MAX { NO_KEY } else { (rank << POS_BITS) | pos as u32 }
}

#[inline(always)]
#[cfg(target_arch = "aarch64")]
unsafe fn min_key(keys: *const u32, n4: usize) -> u32 {
    use core::arch::aarch64::*;
    if n4 <= 4 {
        return vminvq_u32(vld1q_u32(keys));
    }
    if n4 <= 8 {
        let a = vld1q_u32(keys);
        let b = vld1q_u32(keys.add(4));
        return vminvq_u32(vminq_u32(a, b));
    }
    if n4 <= 12 {
        let a = vminq_u32(vld1q_u32(keys), vld1q_u32(keys.add(4)));
        return vminvq_u32(vminq_u32(a, vld1q_u32(keys.add(8))));
    }
    if n4 <= 16 {
        let a = vminq_u32(vld1q_u32(keys), vld1q_u32(keys.add(4)));
        let b = vminq_u32(vld1q_u32(keys.add(8)), vld1q_u32(keys.add(12)));
        return vminvq_u32(vminq_u32(a, b));
    }
    let mut acc0 = vld1q_u32(keys);
    let mut acc1 = vld1q_u32(keys.add(4));
    let mut i = 8usize;
    while i + 8 <= n4 {
        acc0 = vminq_u32(acc0, vld1q_u32(keys.add(i)));
        acc1 = vminq_u32(acc1, vld1q_u32(keys.add(i + 4)));
        i += 8;
    }
    let mut acc = vminq_u32(acc0, acc1);
    if i < n4 {
        acc = vminq_u32(acc, vld1q_u32(keys.add(i)));
    }
    vminvq_u32(acc)
}

#[inline(always)]
#[cfg(not(target_arch = "aarch64"))]
unsafe fn min_key(keys: *const u32, n4: usize) -> u32 {
    let mut m = NO_KEY;
    let mut i = 0usize;
    while i < n4 {
        let a = (*keys.add(i)).min(*keys.add(i + 1));
        let b = (*keys.add(i + 2)).min(*keys.add(i + 3));
        m = m.min(a.min(b));
        i += 4;
    }
    m
}

#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hmin_epi32_128(v: core::arch::x86_64::__m128i) -> u32 {
    use core::arch::x86_64::*;
    let v = _mm_min_epu32(v, _mm_shuffle_epi32::<0b01_00_11_10>(v));
    let v = _mm_min_epu32(v, _mm_shuffle_epi32::<0b10_11_00_01>(v));
    _mm_cvtsi128_si32(v) as u32
}

#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn min_key_avx2(keys: *const u32, n4: usize) -> u32 {
    use core::arch::x86_64::*;
    if n4 <= 4 {
        return hmin_epi32_128(_mm_loadu_si128(keys as *const __m128i));
    }
    if n4 <= 8 {
        let a = _mm_loadu_si128(keys as *const __m128i);
        let b = _mm_loadu_si128(keys.add(4) as *const __m128i);
        return hmin_epi32_128(_mm_min_epu32(a, b));
    }
    if n4 <= 12 {
        let a = _mm_min_epu32(
            _mm_loadu_si128(keys as *const __m128i),
            _mm_loadu_si128(keys.add(4) as *const __m128i),
        );
        return hmin_epi32_128(_mm_min_epu32(a, _mm_loadu_si128(keys.add(8) as *const __m128i)));
    }
    let mut acc = _mm256_loadu_si256(keys as *const __m256i);
    let mut i = 8usize;
    while i + 8 <= n4 {
        acc = _mm256_min_epu32(acc, _mm256_loadu_si256(keys.add(i) as *const __m256i));
        i += 8;
    }
    let mut v = _mm_min_epu32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc));
    if i < n4 {
        v = _mm_min_epu32(v, _mm_loadu_si128(keys.add(i) as *const __m128i));
    }
    hmin_epi32_128(v)
}

/// AVX2-accelerated [`bpe_small`]: uses `_mm_min_epu32`/`_mm256_min_epu32` for
/// argmin and BMI/POPCNT instructions.
///
/// # Safety
/// Caller must ensure `avx2,bmi1,bmi2` are supported on this CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2")]
pub unsafe fn bpe_small_avx2(
    pairs: &PairTable,
    byte_tok: &[u32; 256],
    piece: &[u8],
    toks: &mut [u32; SMALL_MAX],
    keys: &mut [u32; SMALL_MAX],
) -> usize {
    bpe_small_core(pairs, |a, b| pairs.get(a, b), |p, n4| min_key_avx2(p, n4), byte_tok, piece, toks, keys)
}

/// BPE-encode `piece` (2 <= len <= SMALL_MAX) into `toks`; returns token count.
///
/// Parts stay at their original byte positions; a merge tombstones the right
/// part and relinks, so nothing is shifted, and the argmin is a vectorised
/// `min` over packed (rank, position) keys.
#[inline]
pub fn bpe_small(
    pairs: &PairTable,
    byte_tok: &[u32; 256],
    piece: &[u8],
    toks: &mut [u32; SMALL_MAX],
    keys: &mut [u32; SMALL_MAX],
) -> usize {
    bpe_small_with(pairs, |a, b| pairs.get(a, b), byte_tok, piece, toks, keys)
}

/// [`bpe_small`] with a custom pair lookup for merged tokens.
#[inline(always)]
pub fn bpe_small_with(
    pairs: &PairTable,
    get: impl Fn(u32, u32) -> u32,
    byte_tok: &[u32; 256],
    piece: &[u8],
    toks: &mut [u32; SMALL_MAX],
    keys: &mut [u32; SMALL_MAX],
) -> usize {
    unsafe { bpe_small_core(pairs, get, |p, n4| min_key(p, n4), byte_tok, piece, toks, keys) }
}

#[inline(always)]
unsafe fn bpe_small_core(
    pairs: &PairTable,
    get: impl Fn(u32, u32) -> u32,
    find_min: impl Fn(*const u32, usize) -> u32,
    byte_tok: &[u32; 256],
    piece: &[u8],
    toks: &mut [u32; SMALL_MAX],
    keys: &mut [u32; SMALL_MAX],
) -> usize {
    use core::mem::MaybeUninit;
    const NONE: u8 = u8::MAX;
    let n = piece.len();
    debug_assert!((2..=SMALL_MAX).contains(&n));
    debug_assert!(pairs.max_rank() < (1 << (32 - POS_BITS)) - 1);
    // Number of valid initial keys is n - 1; round up to a multiple of 4 (<= SMALL_MAX).
    let n4 = (n + 2) & !3;
    let mut next = [MaybeUninit::<u8>::uninit(); SMALL_MAX];
    let mut prev = [MaybeUninit::<u8>::uninit(); SMALL_MAX];
    let p_ptr = piece.as_ptr();
    let t_ptr = toks.as_mut_ptr();
    let k_ptr = keys.as_mut_ptr();
    let next_ptr = next.as_mut_ptr() as *mut u8;
    let prev_ptr = prev.as_mut_ptr() as *mut u8;
    let mut b_cur = *p_ptr;
    for i in 0..n - 1 {
        let b_nxt = *p_ptr.add(i + 1);
        *t_ptr.add(i) = *byte_tok.get_unchecked(b_cur as usize);
        *next_ptr.add(i) = (i + 1) as u8;
        *prev_ptr.add(i) = (i as u8).wrapping_sub(1);
        *k_ptr.add(i) = mk(pairs.get_bytes(b_cur, b_nxt), i);
        b_cur = b_nxt;
    }
    *t_ptr.add(n - 1) = *byte_tok.get_unchecked(b_cur as usize);
    *next_ptr.add(n - 1) = n as u8;
    *prev_ptr.add(n - 1) = (n - 2) as u8;
    let mut z = n - 1;
    while z < n4 {
        *k_ptr.add(z) = NO_KEY;
        z += 1;
    }
    loop {
        let key = find_min(k_ptr, n4);
        if key == NO_KEY {
            break;
        }
        let i = (key & POS_MASK) as usize;
        let best = key >> POS_BITS;
        let j = *next_ptr.add(i) as usize;
        let k = *next_ptr.add(j) as usize;
        *t_ptr.add(i) = best;
        *k_ptr.add(j) = NO_KEY;
        *next_ptr.add(i) = k as u8;
        let p = *prev_ptr.add(i);
        if k < n {
            *prev_ptr.add(k) = i as u8;
            if p != NONE {
                pairs.prefetch(*t_ptr.add(p as usize), best);
            }
            *k_ptr.add(i) = mk(get(best, *t_ptr.add(k)), i);
        } else {
            *k_ptr.add(i) = NO_KEY;
        }
        if p != NONE {
            let pu = p as usize;
            *k_ptr.add(pu) = mk(get(*t_ptr.add(pu), best), pu);
        }
    }
    let mut m = 0;
    let mut i = 0;
    while i < n {
        *t_ptr.add(m) = *t_ptr.add(i);
        m += 1;
        i = *next_ptr.add(i) as usize;
    }
    m
}

/// Previous shifting implementation (kept for A/B benchmarking).
#[doc(hidden)]
pub fn bpe_small_shift(
    pairs: &PairTable,
    byte_tok: &[u32; 256],
    piece: &[u8],
    toks: &mut [u32; SMALL_MAX],
    ranks: &mut [u32; SMALL_MAX],
) -> usize {
    let n = piece.len();
    for i in 0..n {
        toks[i] = byte_tok[piece[i] as usize];
    }
    for i in 0..n - 1 {
        ranks[i] = pairs.get(toks[i], toks[i + 1]);
    }
    let mut m = n;
    loop {
        let mut best = u32::MAX;
        let mut bi = 0usize;
        for (i, &r) in ranks[..m - 1].iter().enumerate() {
            if r < best {
                best = r;
                bi = i;
            }
        }
        if best == u32::MAX {
            break;
        }
        toks[bi] = best;
        toks.copy_within(bi + 2..m, bi + 1);
        if bi + 2 < m - 1 {
            ranks.copy_within(bi + 2..m - 1, bi + 1);
        }
        m -= 1;
        if bi > 0 {
            ranks[bi - 1] = pairs.get(toks[bi - 1], toks[bi]);
        }
        ranks[bi] = if bi + 1 < m { pairs.get(toks[bi], toks[bi + 1]) } else { u32::MAX };
    }
    m
}

/// O(n log n) merger for long pieces (e.g. long CJK runs, huge whitespace runs).
pub fn bpe_large(pairs: &PairTable, byte_tok: &[u32; 256], piece: &[u8], out: &mut Vec<u32>) {
    const NONE: u32 = u32::MAX;
    const DEAD: u32 = u32::MAX;
    let n = piece.len();
    let mut toks: Vec<u32> = piece.iter().map(|&b| byte_tok[b as usize]).collect();
    let mut next: Vec<u32> = (1..=n as u32).collect();
    let mut prev: Vec<u32> = (0..n as u32).map(|i| i.wrapping_sub(1)).collect();
    let mut heap: BinaryHeap<Reverse<u64>> = BinaryHeap::with_capacity(n);
    for i in 0..n - 1 {
        let r = pairs.get(toks[i], toks[i + 1]);
        if r != u32::MAX {
            heap.push(Reverse(((r as u64) << 32) | i as u64));
        }
    }
    while let Some(Reverse(key)) = heap.pop() {
        let r = (key >> 32) as u32;
        let i = key as u32 as usize;
        if toks[i] == DEAD {
            continue;
        }
        let j = next[i] as usize;
        if j >= n || pairs.get(toks[i], toks[j]) != r {
            continue; // stale
        }
        toks[i] = r;
        toks[j] = DEAD;
        let k = next[j];
        next[i] = k;
        if (k as usize) < n {
            prev[k as usize] = i as u32;
        }
        let p = prev[i];
        if p != NONE {
            let r2 = pairs.get(toks[p as usize], r);
            if r2 != u32::MAX {
                heap.push(Reverse(((r2 as u64) << 32) | p as u64));
            }
        }
        if (k as usize) < n {
            let r3 = pairs.get(r, toks[k as usize]);
            if r3 != u32::MAX {
                heap.push(Reverse(((r3 as u64) << 32) | i as u64));
            }
        }
    }
    let mut i = 0usize;
    while i < n {
        out.push(toks[i]);
        i = next[i] as usize;
    }
}

/// Reference implementation operating on byte strings, a direct port of
/// tiktoken's `_byte_pair_merge`. Used only by tests.
pub fn bpe_reference(rank_of: &dyn Fn(&[u8]) -> Option<u32>, piece: &[u8]) -> Vec<u32> {
    if piece.len() == 1 {
        return vec![rank_of(piece).unwrap()];
    }
    let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
    let mut min_rank = (u32::MAX, usize::MAX);
    for i in 0..piece.len() - 1 {
        let r = rank_of(&piece[i..i + 2]).unwrap_or(u32::MAX);
        if r < min_rank.0 {
            min_rank = (r, i);
        }
        parts.push((i, r));
    }
    parts.push((piece.len() - 1, u32::MAX));
    parts.push((piece.len(), u32::MAX));
    let get_rank = |parts: &Vec<(usize, u32)>, i: usize| {
        if i + 3 < parts.len() {
            rank_of(&piece[parts[i].0..parts[i + 3].0]).unwrap_or(u32::MAX)
        } else {
            u32::MAX
        }
    };
    while min_rank.0 != u32::MAX {
        let i = min_rank.1;
        if i > 0 {
            parts[i - 1].1 = get_rank(&parts, i - 1);
        }
        parts[i].1 = get_rank(&parts, i);
        parts.remove(i + 1);
        min_rank = (u32::MAX, usize::MAX);
        for (i, &(_, r)) in parts[..parts.len() - 1].iter().enumerate() {
            if r < min_rank.0 {
                min_rank = (r, i);
            }
        }
    }
    parts
        .windows(2)
        .map(|w| rank_of(&piece[w[0].0..w[1].0]).unwrap())
        .collect()
}
