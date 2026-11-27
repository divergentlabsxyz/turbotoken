//! # turbotoken
//!
//! A very fast byte-level BPE tokenizer, output-identical to OpenAI's tiktoken.
//!
//! * The split regex is replaced by a bit-parallel pre-tokenizer: 64-byte
//!   blocks are classified with SIMD (NEON on Apple Silicon, AVX-512BW on Xeon
//!   6 / Granite Rapids, AVX2 elsewhere on x86-64, SWAR fallback) into u64
//!   masks, and piece boundaries fall out of a handful of shifts and ANDs.
//! * Pieces are looked up whole in an inline-key hash table (one cache line
//!   per hit). Misses run BPE on token ids with a precomputed pair table and
//!   are memoised in a thread-local, L2-sized cache.
//! * Large inputs are split at provably safe points and encoded in parallel.
//!
//! ```
//! let tok = turbotoken::Tokenizer::gpt2();
//! let ids = tok.encode_ordinary("Hello world");
//! assert_eq!(ids, vec![15496, 995]);
//! assert_eq!(tok.decode(&ids), "Hello world");
//! ```

#![allow(unsafe_op_in_unsafe_fn)]

mod bpe;
mod cache;
mod classify;
mod encoder;
#[cfg(feature = "parallel")]
mod parallel;
mod table;
mod unicode;
mod vocab;

pub mod reference;

pub use classify::Backend;
pub use encoder::{DocBatch, Tokenizer};
pub use vocab::{ENDOFTEXT, ENDOFTEXT_ID};

#[cfg(all(doctest, feature = "parallel"))]
#[doc = include_str!("../README.md")]
mod readme_doctests {}

/// Internals exposed for testing and benchmarking.
#[doc(hidden)]
pub mod internals {
    pub use crate::encoder::SLOW_STATS;
    pub use crate::bpe::{bpe_large, bpe_reference, bpe_small, SMALL_MAX};
    pub use crate::classify::{Classifier, RawMasks};
    pub use crate::unicode::{class_of, CLS_L, CLS_N, CLS_O, CLS_W};
    pub use crate::vocab::{parse_tiktoken, R50K_BASE};
    #[cfg(feature = "parallel")]
    pub use crate::parallel::{find_split, split_points};
}
