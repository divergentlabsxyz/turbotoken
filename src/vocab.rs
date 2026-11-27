//! Vocabulary loading: tiktoken's `.tiktoken` format (`base64(token) rank`
//! per line) and turbotoken's `.bpe` format for Hugging Face byte-level BPEs
//! (see `scripts/make_bpe_asset.py`).

pub static R50K_BASE: &[u8] = include_bytes!("../assets/r50k_base.tiktoken");
pub static DEEPSEEK_V3: &[u8] = include_bytes!("../assets/deepseek_v3.bpe");

pub const ENDOFTEXT: &str = "<|endoftext|>";
pub const ENDOFTEXT_ID: u32 = 50256;

fn b64_val(c: u8) -> u32 {
    match c {
        b'A'..=b'Z' => (c - b'A') as u32,
        b'a'..=b'z' => (c - b'a') as u32 + 26,
        b'0'..=b'9' => (c - b'0') as u32 + 52,
        b'+' => 62,
        b'/' => 63,
        _ => panic!("invalid base64 byte {c:#x}"),
    }
}

fn b64_decode(s: &[u8]) -> Vec<u8> {
    let s: Vec<u8> = s.iter().copied().filter(|&c| c != b'=').collect();
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    for chunk in s.chunks(4) {
        let mut acc = 0u32;
        for (i, &c) in chunk.iter().enumerate() {
            acc |= b64_val(c) << (18 - 6 * i);
        }
        let nbytes = chunk.len() * 6 / 8;
        for i in 0..nbytes {
            out.push((acc >> (16 - 8 * i)) as u8);
        }
    }
    out
}

/// Parse a `.tiktoken` file into a dense `rank -> bytes` table.
pub fn parse_tiktoken(data: &[u8]) -> Vec<Vec<u8>> {
    let mut pairs: Vec<(u32, Vec<u8>)> = Vec::new();
    for line in data.split(|&b| b == b'\n') {
        if line.is_empty() {
            continue;
        }
        let sp = line.iter().position(|&b| b == b' ').expect("malformed line");
        let tok = b64_decode(&line[..sp]);
        let rank: u32 = std::str::from_utf8(&line[sp + 1..])
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        pairs.push((rank, tok));
    }
    pairs.sort_by_key(|p| p.0);
    for (i, p) in pairs.iter().enumerate() {
        assert_eq!(p.0 as usize, i, "ranks must be dense");
    }
    pairs.into_iter().map(|p| p.1).collect()
}

/// A parsed `.bpe` file.
pub struct BpeFile {
    /// Mergeable tokens `(id, bytes)`, in id order.
    pub tokens: Vec<(u32, Vec<u8>)>,
    /// `(left, right, merged)`, in merge order (= increasing `merged`).
    pub merges: Vec<(u32, u32, u32)>,
    /// Added tokens `(bytes, id)`, special or not.
    pub added: Vec<(Vec<u8>, u32)>,
}

/// Parse a `.bpe` file: `<base64 bytes> <id> <split | s | a>` per line,
/// `#` comments.
pub fn parse_bpe(data: &[u8]) -> BpeFile {
    use std::collections::HashMap;
    let mut tokens = Vec::new();
    let mut splits = Vec::new();
    let mut added = Vec::new();
    for line in data.split(|&b| b == b'\n') {
        if line.is_empty() || line[0] == b'#' {
            continue;
        }
        let line = std::str::from_utf8(line).expect("malformed .bpe line");
        let mut f = line.split(' ');
        let (Some(b64), Some(id), Some(kind), None) = (f.next(), f.next(), f.next(), f.next()) else {
            panic!("malformed .bpe line: {line}");
        };
        let bytes = b64_decode(b64.as_bytes());
        let id: u32 = id.parse().expect("malformed .bpe id");
        match kind {
            "s" | "a" => added.push((bytes, id)),
            k => {
                let split: usize = k.parse().expect("malformed .bpe split");
                assert!(split < bytes.len() && (split == 0) == (bytes.len() == 1), "bad split in .bpe line: {line}");
                splits.push(split);
                tokens.push((id, bytes));
            }
        }
    }
    let ids: HashMap<&[u8], u32> = tokens.iter().map(|(id, b)| (b.as_slice(), *id)).collect();
    let mut merges = Vec::new();
    for ((id, b), &k) in tokens.iter().zip(&splits) {
        if k > 0 {
            let (l, r) = b.split_at(k);
            merges.push((ids[l], ids[r], *id));
        }
    }
    assert!(merges.windows(2).all(|w| w[0].2 < w[1].2), "merge results must increase with merge order");
    BpeFile { tokens, merges, added }
}

/// Flat arena of token byte strings, indexed by token id (used for decoding).
pub struct Vocab {
    pub bytes: Vec<u8>,
    pub offsets: Vec<u32>,
}

impl Vocab {
    pub fn new(tokens: &[Vec<u8>]) -> Self {
        let mut bytes = Vec::new();
        let mut offsets = Vec::with_capacity(tokens.len() + 1);
        offsets.push(0);
        for t in tokens {
            bytes.extend_from_slice(t);
            offsets.push(bytes.len() as u32);
        }
        // Padding so decoders may over-read 16 bytes past any token.
        bytes.extend_from_slice(&[0u8; 32]);
        Vocab { bytes, offsets }
    }

    #[inline(always)]
    pub fn n_tokens(&self) -> usize {
        self.offsets.len() - 1
    }

    #[inline(always)]
    pub fn token(&self, id: u32) -> &[u8] {
        let a = self.offsets[id as usize] as usize;
        let b = self.offsets[id as usize + 1] as usize;
        &self.bytes[a..b]
    }
}
