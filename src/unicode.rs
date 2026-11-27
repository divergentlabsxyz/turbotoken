//! Unicode character classes for the GPT-2 split pattern.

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
