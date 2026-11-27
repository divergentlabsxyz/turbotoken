//! Cache-conscious open-addressing tables.
//!
//! * [`PerfectTable`]: whole pre-token -> token id, for pieces of <= 16 bytes.
//!   A perfect hash (bucket displacement by XOR) maps every token to its own
//!   32-byte slot holding the key inline (two little-endian u64 words, zero
//!   padded), the length and the id: a lookup is one L1-resident displacement
//!   load plus one slot load and a branch-free compare, with no probe loop.
//! * [`LongTable`]: the (rare) tokens longer than 16 bytes.
//! * [`PairTable`]: (left token, right token) -> merged token id. In tiktoken's
//!   BPE the rank of a merge *is* the id of the merged token, so this single u64
//!   per slot is all the BPE inner loop needs.

pub const MAX_INLINE: usize = 16;

/// Lookup result for an absent key.
pub const NOT_FOUND: u32 = u32::MAX;

/// Combined 16-byte aligned mask table: `M128[len] = [M0[len], M1[len]]`, so a
/// single `ldp` loads both masks from one base pointer.
#[repr(C, align(16))]
pub struct MaskTable(pub [[u64; 2]; 17]);

pub static M128: MaskTable = {
    let mut m = [[0u64; 2]; 17];
    let mut i = 0;
    while i <= 16 {
        let n0 = if i > 8 { 8 } else { i };
        let n1 = if i > 8 { i - 8 } else { 0 };
        m[i][0] = if n0 == 8 { u64::MAX } else { (1u64 << (8 * n0)) - 1 };
        m[i][1] = if n1 == 8 { u64::MAX } else { (1u64 << (8 * n1)) - 1 };
        i += 1;
    }
    MaskTable(m)
};

const K0: u64 = 0x9E37_79B9_7F4A_7C15;
const K1: u64 = 0xC2B2_AE3D_27D4_EB4F;

#[inline(always)]
pub fn hash_key(k0: u64, k1: u64, len: usize) -> u64 {
    (k0 ^ len as u64).wrapping_mul(K0) ^ k1.wrapping_mul(K1)
}

/// Build the inline key of a piece of length <= 16 without calling libc memcpy.
#[inline]
pub fn key_from_slice(s: &[u8]) -> (u64, u64) {
    let len = s.len();
    debug_assert!(len <= MAX_INLINE);
    let mut buf = [0u8; 16];
    for i in 0..len {
        // SAFETY: i < len <= 16.
        unsafe { *buf.get_unchecked_mut(i) = *s.get_unchecked(i) };
    }
    (
        u64::from_le_bytes(buf[..8].try_into().unwrap()),
        u64::from_le_bytes(buf[8..].try_into().unwrap()),
    )
}

/// Build the inline key of the piece `ptr[..len]`; requires 16 readable bytes at `ptr`.
#[inline(always)]
pub unsafe fn key_fast(ptr: *const u8, len: usize) -> (u64, u64) {
    let a = u64::from_le(core::ptr::read_unaligned(ptr as *const u64));
    let b = u64::from_le(core::ptr::read_unaligned(ptr.add(8) as *const u64));
    let m = M128.0.get_unchecked(len);
    (a & m[0], b & m[1])
}

#[repr(C, align(32))]
#[derive(Clone, Copy, Default)]
struct Slot {
    k0: u64,
    k1: u64,
    len: u32, // 0 = empty
    tok: u32,
}

/// Hash for arbitrary-length byte strings (only used for pieces > 16 bytes).
#[inline]
pub fn hash_bytes(s: &[u8]) -> u64 {
    let mut h = (s.len() as u64).wrapping_mul(K1);
    let mut chunks = s.chunks_exact(8);
    for c in &mut chunks {
        let v = u64::from_le_bytes(c.try_into().unwrap());
        h = (h ^ v).wrapping_mul(K0).rotate_left(29);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut buf = [0u8; 8];
        buf[..rem.len()].copy_from_slice(rem);
        h = (h ^ u64::from_le_bytes(buf)).wrapping_mul(K0).rotate_left(29);
    }
    h ^ (h >> 31)
}

/// Tokens longer than 16 bytes. Stores (hash, token) and verifies against the vocab.
pub struct LongTable {
    slots: Box<[(u64, u32)]>,
    mask: usize,
}

impl LongTable {
    pub fn build<'a>(entries: impl Iterator<Item = (&'a [u8], u32)>) -> Self {
        let entries: Vec<_> = entries.collect();
        let size = (entries.len() * 4).next_power_of_two().max(16);
        let mut slots = vec![(0u64, u32::MAX); size].into_boxed_slice();
        let mask = size - 1;
        for (bytes, tok) in entries {
            let h = hash_bytes(bytes);
            let mut i = (h as usize) & mask;
            while slots[i].1 != u32::MAX {
                i = (i + 1) & mask;
            }
            slots[i] = (h, tok);
        }
        LongTable { slots, mask }
    }

    #[inline]
    pub fn get(&self, piece: &[u8], vocab: &crate::vocab::Vocab) -> Option<u32> {
        self.get_with_hash(hash_bytes(piece), piece, vocab)
    }

    #[inline]
    pub fn get_with_hash(&self, h: u64, piece: &[u8], vocab: &crate::vocab::Vocab) -> Option<u32> {
        let mut i = (h as usize) & self.mask;
        loop {
            let (sh, tok) = self.slots[i];
            if tok == u32::MAX {
                return None;
            }
            if sh == h && vocab.token(tok) == piece {
                return Some(tok);
            }
            i = (i + 1) & self.mask;
        }
    }
}

const PAIR_EMPTY: u64 = u64::MAX;
const KP: u64 = 0x9FB2_1C65_1E98_DF25;
/// Bits per token id in a pair key and slot (ids must be below `1 << ID_BITS`).
pub const ID_BITS: u32 = 21;
const ID_MASK: u64 = (1 << ID_BITS) - 1;

#[inline(always)]
fn pair_key(a: u32, b: u32) -> u64 {
    ((a as u64) << ID_BITS) | b as u64
}

/// (a, b) -> id(bytes(a) ++ bytes(b)) if that pair is a merge, else `u32::MAX`.
///
/// A slot is `key << ID_BITS | merged` with `key = a << ID_BITS | b`: 63 bits,
/// so it never equals the empty marker.
pub struct PairTable {
    /// Direct table for the first BPE step: raw bytes (x << 8 | y) -> merged
    /// id (0xFFFF = none), when every such id fits in 16 bits.
    bytepair16: Box<[u16]>,
    /// The same with 32-bit ids, used instead when some do not.
    bytepair32: Box<[u32]>,
    slots: Box<[u64]>,
    shift: u32,
    mask: usize,
    pub len: usize,
    max_rank: u32,
}

impl PairTable {
    pub fn build(pairs: &[(u32, u32, u32)], byte_tok: &[u32; 256]) -> Self {
        let bits = ((pairs.len() * 2).next_power_of_two().trailing_zeros()).max(4);
        let size = 1usize << bits;
        let mut slots = vec![PAIR_EMPTY; size].into_boxed_slice();
        let mask = size - 1;
        let shift = 64 - bits;
        for &(a, b, m) in pairs {
            assert!((a | b | m) as u64 <= ID_MASK, "token id too large for the pair table");
            let key = pair_key(a, b);
            let mut i = (key.wrapping_mul(KP) >> shift) as usize;
            while slots[i] != PAIR_EMPTY {
                assert_ne!(slots[i] >> ID_BITS, key, "duplicate pair");
                i = (i + 1) & mask;
            }
            slots[i] = (key << ID_BITS) | m as u64;
        }
        let max_rank = pairs.iter().map(|p| p.2).max().unwrap_or(0);
        let mut t = PairTable {
            bytepair16: Box::new([]),
            bytepair32: Box::new([]),
            slots,
            shift,
            mask,
            len: pairs.len(),
            max_rank,
        };
        let direct: Vec<u32> = (0..65536usize).map(|i| t.get(byte_tok[i >> 8], byte_tok[i & 255])).collect();
        if direct.iter().all(|&m| m == u32::MAX || m < 0xFFFF) {
            t.bytepair16 = direct.iter().map(|&m| if m == u32::MAX { 0xFFFF } else { m as u16 }).collect();
        } else {
            t.bytepair32 = direct.into_boxed_slice();
        }
        t
    }

    /// Merge of two single-byte tokens, by raw byte values.
    #[inline(always)]
    pub fn get_bytes(&self, x: u8, y: u8) -> u32 {
        let i = ((x as usize) << 8) | y as usize;
        if self.bytepair32.is_empty() {
            // SAFETY: i < 65536 = bytepair16.len().
            let v = unsafe { *self.bytepair16.get_unchecked(i) };
            if v == 0xFFFF { u32::MAX } else { v as u32 }
        } else {
            // SAFETY: i < 65536 = bytepair32.len().
            unsafe { *self.bytepair32.get_unchecked(i) }
        }
    }

    pub fn max_rank(&self) -> u32 {
        self.max_rank
    }

    /// All (a, b, merged) entries.
    pub fn entries(&self) -> Vec<(u32, u32, u32)> {
        self.slots
            .iter()
            .filter(|&&s| s != PAIR_EMPTY)
            .map(|&s| ((s >> (2 * ID_BITS)) as u32, ((s >> ID_BITS) & ID_MASK) as u32, (s & ID_MASK) as u32))
            .collect()
    }

    #[inline(always)]
    pub fn prefetch(&self, a: u32, b: u32) {
        let i = (pair_key(a, b).wrapping_mul(KP) >> self.shift) as usize;
        // SAFETY: i < slots.len(); prefetches never fault.
        unsafe {
            let p = self.slots.as_ptr().add(i) as *const u8;
            #[cfg(target_arch = "aarch64")]
            core::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
            #[cfg(target_arch = "x86_64")]
            core::arch::x86_64::_mm_prefetch(p as *const i8, core::arch::x86_64::_MM_HINT_T0);
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            let _ = p;
        }
    }

    #[inline(always)]
    pub fn get(&self, a: u32, b: u32) -> u32 {
        let key = pair_key(a, b);
        let mut i = (key.wrapping_mul(KP) >> self.shift) as usize;
        loop {
            // SAFETY: masked index.
            let s = unsafe { *self.slots.get_unchecked(i) };
            if s >> ID_BITS == key {
                return (s & ID_MASK) as u32;
            }
            if s == PAIR_EMPTY {
                return u32::MAX;
            }
            i = (i + 1) & self.mask;
        }
    }
}

// ---------------------------------------------------------------------------
// XOR-displacement perfect hashing: branch-free, probe-free lookups
// ---------------------------------------------------------------------------

/// Placement of `n` hashed keys into `2^slot_bits` slots such that key `i`
/// lives at `((h >> 24) ^ disp[h >> (64 - bucket_bits)]) & mask`.
/// Lookups are: one L1-resident displacement load, XOR/AND, one slot load.
pub struct XorPlacement {
    pub disp: Box<[u32]>,
    pub bucket_shift: u32,
    pub mask: u64,
    /// slot index for each input key
    pub slot_of: Vec<u32>,
}

#[inline(always)]
pub fn xor_slot(h: u64, disp: &[u32], bucket_shift: u32, mask: u64) -> usize {
    // SAFETY: h >> bucket_shift < disp.len() by construction.
    let d = unsafe { *disp.get_unchecked((h >> bucket_shift) as usize) } as u64;
    (((h >> 24) ^ d) & mask) as usize
}

impl XorPlacement {
    /// Returns None if two keys of one bucket share their slot bits (caller re-seeds).
    pub fn build(hashes: &[u64], slot_bits: u32, keys_per_bucket: f64) -> Option<Self> {
        let n = hashes.len();
        let mask = (1u64 << slot_bits) - 1;
        let bucket_bits = ((n as f64 / keys_per_bucket).log2().ceil() as u32).clamp(1, 24);
        let bucket_shift = 64 - bucket_bits;
        let nb = 1usize << bucket_bits;
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); nb];
        for (i, &h) in hashes.iter().enumerate() {
            buckets[(h >> bucket_shift) as usize].push(i as u32);
        }
        let mut order: Vec<usize> = (0..nb).filter(|&b| !buckets[b].is_empty()).collect();
        order.sort_by_key(|&b| std::cmp::Reverse(buckets[b].len()));
        let mut taken = vec![false; 1 << slot_bits];
        let mut disp = vec![0u32; nb];
        let mut slot_of = vec![0u32; n];
        let mut cand: Vec<usize> = Vec::new();
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for &b in &order {
            let base: Vec<u64> = buckets[b].iter().map(|&k| (hashes[k as usize] >> 24) & mask).collect();
            for i in 0..base.len() {
                if base[i + 1..].contains(&base[i]) {
                    return None;
                }
            }
            let mut placed = false;
            for _ in 0..(1usize << slot_bits) * 4 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let d = rng & mask;
                cand.clear();
                if base.iter().all(|&x| {
                    let s = (x ^ d) as usize;
                    cand.push(s);
                    !taken[s]
                }) {
                    for (&k, &s) in buckets[b].iter().zip(&cand) {
                        taken[s] = true;
                        slot_of[k as usize] = s as u32;
                    }
                    disp[b] = d as u32;
                    placed = true;
                    break;
                }
            }
            if !placed {
                return None;
            }
        }
        Some(XorPlacement { disp: disp.into_boxed_slice(), bucket_shift, mask, slot_of })
    }
}

/// Seed multiplier search for a key set: returns (seed, placement).
fn place_with_seeds(raw: &[u64], slot_bits: u32, kpb: f64) -> (u64, XorPlacement) {
    let mut seed = 0xA076_1D64_78BD_642Fu64;
    for _ in 0..64 {
        let hs: Vec<u64> = raw.iter().map(|&r| (r ^ (r >> 32)).wrapping_mul(seed)).collect();
        if let Some(p) = XorPlacement::build(&hs, slot_bits, kpb) {
            return (seed, p);
        }
        seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F) | 1;
    }
    panic!("perfect hash construction failed");
}

/// Experiment: branch-free perfect-hash pair table, (a, b) -> merged.
pub struct PerfectPairs {
    disp: Box<[u32]>,
    bucket_shift: u32,
    mask: u64,
    seed: u64,
    slots: Box<[u64]>, // key << ID_BITS | merged; empty = u64::MAX
}

impl PerfectPairs {
    pub fn build(pairs: &[(u32, u32, u32)]) -> Self {
        let raw: Vec<u64> = pairs.iter().map(|&(a, b, _)| pair_key(a, b).wrapping_mul(KP)).collect();
        let slot_bits = ((pairs.len() as f64 / 0.80).log2().ceil() as u32).max(4);
        let (seed, pl) = place_with_seeds(&raw, slot_bits, 4.0);
        let mut slots = vec![u64::MAX; 1 << slot_bits].into_boxed_slice();
        for (i, &(a, b, m)) in pairs.iter().enumerate() {
            slots[pl.slot_of[i] as usize] = (pair_key(a, b) << ID_BITS) | m as u64;
        }
        PerfectPairs { disp: pl.disp, bucket_shift: pl.bucket_shift, mask: pl.mask, seed, slots }
    }

    #[inline(always)]
    pub fn get(&self, a: u32, b: u32) -> u32 {
        let key = pair_key(a, b);
        let r = key.wrapping_mul(KP);
        let h = (r ^ (r >> 32)).wrapping_mul(self.seed);
        let i = xor_slot(h, &self.disp, self.bucket_shift, self.mask);
        // SAFETY: i <= mask < slots.len().
        let s = unsafe { *self.slots.get_unchecked(i) };
        if (s >> ID_BITS) == key { (s & ID_MASK) as u32 } else { u32::MAX }
    }
}

/// Branch-free perfect-hash table over all tokens of <= 16 bytes.
pub struct PerfectTable {
    disp: Box<[u32]>,
    bucket_shift: u32,
    mask: u64,
    seed: u64,
    slots: Box<[Slot]>,
}

impl PerfectTable {
    pub fn build<'a>(entries: impl Iterator<Item = (&'a [u8], u32)>) -> Self {
        let keys: Vec<(u64, u64, usize, u32)> = entries
            .map(|(b, t)| {
                let (k0, k1) = key_from_slice(b);
                (k0, k1, b.len(), t)
            })
            .collect();
        let slot_bits = ((keys.len() as f64 / 0.80).log2().ceil() as u32).max(4);
        let raw: Vec<u64> = keys.iter().map(|&(k0, k1, l, _)| hash_key(k0, k1, l)).collect();
        let (seed, pl) = place_with_seeds(&raw, slot_bits, 4.0);
        let mut slots = vec![Slot::default(); 1 << slot_bits].into_boxed_slice();
        for (i, &(k0, k1, len, tok)) in keys.iter().enumerate() {
            slots[pl.slot_of[i] as usize] = Slot { k0, k1, len: len as u32, tok };
        }
        PerfectTable { disp: pl.disp, bucket_shift: pl.bucket_shift, mask: pl.mask, seed, slots }
    }

    #[inline(always)]
    pub fn mix(&self, h: u64) -> u64 {
        (h ^ (h >> 32)).wrapping_mul(self.seed)
    }

    /// Token id for the key (h = `hash_key(k0, k1, len)`), or `u32::MAX`. Branch-free.
    #[inline(always)]
    pub fn get(&self, h: u64, k0: u64, k1: u64, len: usize) -> u32 {
        let i = xor_slot(self.mix(h), &self.disp, self.bucket_shift, self.mask);
        // SAFETY: i <= mask < slots.len().
        let s = unsafe { self.slots.get_unchecked(i) };
        let hit = (s.k0 == k0) & (s.k1 == k1) & (s.len == len as u32);
        if hit { s.tok } else { NOT_FOUND }
    }

    pub fn memory_bytes(&self) -> usize {
        self.disp.len() * 4 + self.slots.len() * core::mem::size_of::<Slot>()
    }
}

