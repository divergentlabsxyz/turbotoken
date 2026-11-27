//! # turbotoken
//!
//! A very fast byte-level BPE tokenizer with two encodings:
//!
//! * GPT-2 / `r50k_base` ([`Tokenizer::gpt2`]), output-identical to OpenAI's
//!   tiktoken;
//! * DeepSeek-V3 ([`Tokenizer::deepseek_v3`]; V3.1, V3.2, R1 and V4 share its
//!   BPE), output-identical to Hugging Face `tokenizers` with the model's
//!   `tokenizer.json`.
//!
//! * The split regex (DeepSeek: a sequence of three) is replaced by a
//!   bit-parallel pre-tokenizer: 64-byte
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
//!
//! let ds = turbotoken::Tokenizer::deepseek_v3();
//! let ids = ds.encode_with_special("<｜begin▁of▁sentence｜>Hello world");
//! assert_eq!(ids[0], turbotoken::DEEPSEEK_BOS_ID);
//! assert_eq!(ds.decode(&ids), "<｜begin▁of▁sentence｜>Hello world");
//! ```

#![allow(unsafe_op_in_unsafe_fn)]

mod bpe;
mod cache;
mod classify;
mod deepseek;
mod encoder;
#[cfg(feature = "parallel")]
mod parallel;
mod table;
mod unicode;
mod vocab;

pub mod reference;

pub use classify::Backend;
pub use encoder::{DocBatch, Pretokenizer, Tokenizer};
pub use vocab::{ENDOFTEXT, ENDOFTEXT_ID};

/// DeepSeek-V3's `<｜begin▁of▁sentence｜>`.
pub const DEEPSEEK_BOS: &str = "<｜begin▁of▁sentence｜>";
pub const DEEPSEEK_BOS_ID: u32 = 0;
/// DeepSeek-V3's `<｜end▁of▁sentence｜>`.
pub const DEEPSEEK_EOS: &str = "<｜end▁of▁sentence｜>";
pub const DEEPSEEK_EOS_ID: u32 = 1;

#[cfg(all(doctest, feature = "parallel"))]
#[doc = include_str!("../README.md")]
mod readme_doctests {}

/// Internals exposed for testing and benchmarking.
#[doc(hidden)]
pub mod internals {
    pub use crate::encoder::SLOW_STATS;
    pub use crate::bpe::{bpe_large, bpe_reference, bpe_small, SMALL_MAX};
    pub use crate::classify::{Classifier, DsClassifier, DsRawMasks, RawMasks};
    pub use crate::deepseek::pretokenize_rules as deepseek_pretokenize_rules;
    pub use crate::unicode::{ds, ds_class_of};
    pub use crate::unicode::{class_of, CLS_L, CLS_N, CLS_O, CLS_W};
    pub use crate::vocab::{parse_bpe, parse_tiktoken, BpeFile, DEEPSEEK_V3, R50K_BASE};
    #[cfg(feature = "parallel")]
    pub use crate::parallel::{find_split, is_safe_split_for, split_points};
}
