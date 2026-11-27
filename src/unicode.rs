//! Unicode character classes for the GPT-2 split pattern and DeepSeek-V3's.

include!(concat!(env!("OUT_DIR"), "/unicode_tables.rs"));

/// "Other": not a letter, number or whitespace (`[^\s\p{L}\p{N}]`).
pub const CLS_O: u8 = 0;
/// `\p{L}`
pub const CLS_L: u8 = 1;
/// `\p{N}`
pub const CLS_N: u8 = 2;
/// `\s` (Unicode White_Space)
pub const CLS_W: u8 = 3;

/// Class of a Unicode scalar value.
#[inline(always)]
pub fn class_of(cp: u32) -> u8 {
    debug_assert!(cp < 0x110000);
    // SAFETY: cp < 0x110000 so cp >> 7 < STAGE1.len(); STAGE1 values index valid blocks.
    unsafe {
        let blk = *UNI_STAGE1.get_unchecked((cp >> UNI_BLOCK_SHIFT) as usize) as usize;
        *UNI_STAGE2.get_unchecked((blk << UNI_BLOCK_SHIFT) | (cp as usize & 127))
    }
}

/// Decode one UTF-8 scalar starting at `p`. `p` must point at a lead byte of a
/// valid UTF-8 sequence that is fully inside the allocation.
/// Returns (code point, encoded length).
#[inline(always)]
pub unsafe fn decode_utf8(p: *const u8) -> (u32, usize) {
    let b0 = *p as u32;
    if b0 < 0x80 {
        (b0, 1)
    } else if b0 < 0xE0 {
        (((b0 & 0x1F) << 6) | (*p.add(1) as u32 & 0x3F), 2)
    } else if b0 < 0xF0 {
        (
            ((b0 & 0x0F) << 12) | ((*p.add(1) as u32 & 0x3F) << 6) | (*p.add(2) as u32 & 0x3F),
            3,
        )
    } else {
        (
            ((b0 & 0x07) << 18)
                | ((*p.add(1) as u32 & 0x3F) << 12)
                | ((*p.add(2) as u32 & 0x3F) << 6)
                | (*p.add(3) as u32 & 0x3F),
            4,
        )
    }
}

/// Fast class + length lookup for a valid non-ASCII UTF-8 sequence starting at `p`.
/// Avoids full codepoint decoding and 2-level stage lookups for all 2-byte
/// sequences and uniform 3-byte blocks (CJK, Hangul, Kana, etc.).
#[inline(always)]
pub unsafe fn class_nonascii_valid(p: *const u8) -> (u8, usize) {
    let b0 = *p as usize;
    if b0 < 0xE0 {
        let idx = ((b0 - 0xC2) << 6) | (*p.add(1) as usize & 0x3F);
        (*UNI_2B.get_unchecked(idx), 2)
    } else if b0 < 0xF0 {
        let idx = ((b0 & 0x0F) << 6) | (*p.add(1) as usize & 0x3F);
        let c = *UNI_3B_FAST.get_unchecked(idx);
        if c != 0xFF {
            (c, 3)
        } else {
            let cp = ((idx << 6) | (*p.add(2) as usize & 0x3F)) as u32;
            (class_of(cp), 3)
        }
    } else {
        let cp = (((b0 & 0x07) << 18)
            | ((*p.add(1) as usize & 0x3F) << 12)
            | ((*p.add(2) as usize & 0x3F) << 6)
            | (*p.add(3) as usize & 0x3F)) as u32;
        (class_of(cp), 4)
    }
}

/// Class of the character starting at byte offset `i` of a valid UTF-8 slice.
#[inline]
pub fn class_at(text: &[u8], i: usize) -> (u8, usize) {
    debug_assert!(i < text.len());
    let (cp, len) = unsafe { decode_utf8(text.as_ptr().add(i)) };
    (class_of(cp), len)
}

/// Character classes of the DeepSeek-V3 pre-tokenizer: a base class in bits
/// 0-2 plus the [`ds::K`] flag.
pub mod ds {
    /// None of the others: controls (other than whitespace), format
    /// characters, private use, unassigned.
    pub const C: u8 = 0;
    /// `\p{L}` or `\p{M}` (the pattern never tells them apart).
    pub const L: u8 = 1;
    /// `\p{N}`
    pub const N: u8 = 2;
    /// `\p{P}` or `\p{S}`
    pub const P: u8 = 3;
    /// `\s` other than `\r` and `\n`
    pub const W: u8 = 4;
    /// `\r` or `\n`
    pub const R: u8 = 5;
    /// Flag: in `[一-龥぀-ゟ゠-ヿ]` (U+4E00..=U+9FA5, U+3040..=U+30FF).
    pub const K: u8 = 8;
    /// Mask of the base class.
    pub const BASE: u8 = 7;
}

/// DeepSeek class of a Unicode scalar value.
#[inline(always)]
pub fn ds_class_of(cp: u32) -> u8 {
    debug_assert!(cp < 0x110000);
    // SAFETY: as in `class_of`.
    unsafe {
        let blk = *DS_STAGE1.get_unchecked((cp >> UNI_BLOCK_SHIFT) as usize) as usize;
        *DS_STAGE2.get_unchecked((blk << UNI_BLOCK_SHIFT) | (cp as usize & 127))
    }
}

/// DeepSeek class + length of a valid non-ASCII UTF-8 sequence at `p`.
///
/// # Safety
/// `p` must point at the lead byte of a complete, valid UTF-8 sequence.
#[inline(always)]
pub unsafe fn ds_class_nonascii_valid(p: *const u8) -> (u8, usize) {
    let b0 = *p as usize;
    if b0 < 0xE0 {
        let idx = ((b0 - 0xC2) << 6) | (*p.add(1) as usize & 0x3F);
        (*DS_2B.get_unchecked(idx), 2)
    } else if b0 < 0xF0 {
        let idx = ((b0 & 0x0F) << 6) | (*p.add(1) as usize & 0x3F);
        let c = *DS_3B_FAST.get_unchecked(idx);
        if c != 0xFF {
            (c, 3)
        } else {
            let cp = ((idx << 6) | (*p.add(2) as usize & 0x3F)) as u32;
            (ds_class_of(cp), 3)
        }
    } else {
        let cp = (((b0 & 0x07) << 18)
            | ((*p.add(1) as usize & 0x3F) << 12)
            | ((*p.add(2) as usize & 0x3F) << 6)
            | (*p.add(3) as usize & 0x3F)) as u32;
        (ds_class_of(cp), 4)
    }
}

/// DeepSeek class + length of the character at byte offset `i` of valid UTF-8.
#[inline]
pub fn ds_class_at(text: &[u8], i: usize) -> (u8, usize) {
    debug_assert!(i < text.len());
    let b = text[i];
    if b < 0x80 {
        (DS_ASCII[b as usize], 1)
    } else {
        // SAFETY: `text` is valid UTF-8 and `i` is a char boundary.
        unsafe { ds_class_nonascii_valid(text.as_ptr().add(i)) }
    }
}
