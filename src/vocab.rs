//! Vocabulary loading (tiktoken `.tiktoken` format: `base64(token) rank` per line).

pub static R50K_BASE: &[u8] = include_bytes!("../assets/r50k_base.tiktoken");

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
