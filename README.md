# turbotoken

A high-throughput byte-level BPE tokenizer in Rust with Python bindings, **output-identical to OpenAI's [`tiktoken`](https://github.com/openai/tiktoken)** for GPT-2 and to **Hugging Face [`tokenizers`](https://github.com/huggingface/tokenizers)** for DeepSeek-V3.

- **Two encodings, exact:** GPT-2 / `r50k_base` gives byte-for-byte the token IDs of `tiktoken`. DeepSeek-V3 gives those of Hugging Face `tokenizers` with `deepseek-ai/DeepSeek-V3`'s `tokenizer.json`. Both hold across arbitrary Unicode, whitespace lookaheads and special tokens. DeepSeek-V3.1, V3.2, R1 and V4 share V3's BPE and pre-tokenizer, and their own added tokens can be supplied.
- **Multi-GB/s throughput:** Reaches **12.7 GB/s** (warm) / **6.5 GB/s** (cold) on an Apple M5 Pro and **6.1 GB/s** (warm) / **5.3 GB/s** (cold) on an Intel Xeon 6776P.
- **SIMD across architectures:** Runtime-dispatched **ARM NEON**, **x86-64 AVX-512BW**, **AVX2**, and portable **SWAR** scalar backends.
- **Zero-copy corpus encoding:** Tokenizes `<|endoftext|>`-separated datasets (from `&[u8]`, `bytes`, or `mmap`) across all cores into flat token + offset buffers ready for LLM training pipelines.

---

## Benchmarks

![turbotoken Encoding Throughput Benchmarks](assets/benchmarks.svg)

End-to-end throughput (MB/s, median across rotating fresh-process rounds) splitting `<|endoftext|>`-separated OpenWebText corpora, validating UTF-8, and encoding every document into a flat token array.

| Machine | Encoding | Corpus & Threads | Pass | `HF tokenizers` | `gigatoken` | `turbotoken` | vs `gigatoken` | vs `HF` |
|---|---|---|---|---:|---:|---:|---:|---:|
| **Apple M5 Pro** (15 threads) | GPT-2 | 100 MB, all threads | cold | 65 | 2,837 | **4,863** | **1.71×** | **82×** |
| | GPT-2 | 100 MB, all threads | warm | 65 | 5,116 | **12,730** | **2.49×** | **199×** |
| | GPT-2 | 620 MB, all threads | cold | 62 | 4,493 | **6,539** | **1.46×** | **113×** |
| | GPT-2 | 620 MB, all threads | warm | 56 | 5,654 | **11,943** | **2.11×** | **205×** |
| | GPT-2 | 100 MB, 1 thread | cold / warm | 8 / 8 | 684 / 1,266 | **730 / 1,429** | **1.07× / 1.13×** | **91× / 183×** |
| | DeepSeek-V3 | 100 MB, all threads | cold | 56 | 1,626 | **4,422** | **2.72×** | **79×** |
| | DeepSeek-V3 | 100 MB, all threads | warm | 55 | 3,462 | **9,631** | **2.78×** | **175×** |
| | DeepSeek-V3 | 620 MB, all threads | cold | 56 | 3,423 | **6,298** | **1.84×** | **112×** |
| | DeepSeek-V3 | 620 MB, all threads | warm | 50 | 4,540 | **10,280** | **2.26×** | **206×** |
| | DeepSeek-V3 | 100 MB, 1 thread | cold / warm | 7 / 7 | 410 / 662 | **544 / 1,233** | **1.33× / 1.86×** | **78× / 176×** |
| **Intel Xeon 6776P** (24 threads) | GPT-2 | 100 MB, all threads | cold | 44 | 1,729 | **3,713** | **2.15×** | **84×** |
| | GPT-2 | 100 MB, all threads | warm | 45 | 3,050 | **6,134** | **2.01×** | **135×** |
| | GPT-2 | 620 MB, all threads | cold / warm | 40 / 41 | 3,497 / 4,715 | **5,215 / 6,060** | **1.49× / 1.29×** | **121× / 146×** |
| | GPT-2 | 1.5 GB, all threads | cold | 36 | 4,050 | **5,337** | **1.32×** | **152×** |
| | GPT-2 | 1.5 GB, all threads | warm | 38 | 4,735 | **5,987** | **1.26×** | **159×** |
| | GPT-2 | 100 MB, 1 thread | cold / warm | 3 / 3 | 363 / 669 | **349 / 655** | 0.96× / 0.98× | **~120× / ~220×** |
| | DeepSeek-V3 | 100 MB, all threads | cold | 38 | 996 | **3,242** | **3.26×** | **85×** |
| | DeepSeek-V3 | 100 MB, all threads | warm | 40 | 2,513 | **5,654** | **2.25×** | **141×** |
| | DeepSeek-V3 | 620 MB, all threads | cold / warm | 36 / 38 | 2,259 / 3,385 | **4,595 / 6,317** | **2.03× / 1.87×** | **128× / 166×** |
| | DeepSeek-V3 | 1.5 GB, all threads | cold | 33 | 2,741 | **4,613** | **1.68×** | **140×** |
| | DeepSeek-V3 | 1.5 GB, all threads | warm | 34 | 3,338 | **6,336** | **1.90×** | **186×** |
| | DeepSeek-V3 | 100 MB, 1 thread | cold / warm | 3 / 3 | 238 / 380 | **304 / 609** | **1.28× / 1.60×** | **~100× / ~200×** |

- **Single thread vs all cores:** A single `turbotoken` thread outperforms `HF tokenizers` running on *all* cores by **8×** on the Xeon (356 vs 44 MB/s cold) and **11×** on the M5 Pro (725 vs 65 MB/s cold).
- **DeepSeek-V3:** `HF tokenizers` runs `deepseek-ai/DeepSeek-V3`'s `tokenizer.json`. All three libraries produce identical tokens (checked on the first 20,000 documents of each corpus).
- **Python bindings (`python/`):** Calling `enc.encode_docs(raw_bytes)` from Python has zero measurable overhead single-threaded or on macOS, and stays within ~4–5% of native Rust on 24-thread Linux (~2× faster than `gigatoken`'s Python API).

Full hardware specs, methodology, per-round numbers, and reproduction commands are in **[benchmarks.md](benchmarks.md)**.

---

## Quick Start

### Rust

Add `turbotoken` to your `Cargo.toml`:

```toml
[dependencies]
turbotoken = "0.1"
```

*(Multi-threaded APIs via `rayon` are enabled by default under the `parallel` feature; set `default-features = false` for a single-threaded build.)*

```rust
use turbotoken::{Tokenizer, ENDOFTEXT};

let tok = Tokenizer::gpt2();

// Ordinary text encoding & decoding (ignores special tokens)
let ids = tok.encode_ordinary("Hello world");
assert_eq!(ids, vec![15496, 995]);
assert_eq!(tok.decode(&ids), "Hello world");

// Recognise `<|endoftext|>` (50256), matching tiktoken's `allowed_special="all"`
let with_eot = tok.encode_with_special("first<|endoftext|>second");
assert_eq!(with_eot, vec![11085, 50256, 12227]);

// Token counting without materialising the output Vec
assert_eq!(tok.count("Hello world"), 2);

// Multi-threaded encoding of a single large string (identical output to `encode_ordinary`)
let big_ids = tok.encode_ordinary_parallel(&"Hello world ".repeat(50_000));

// Dataset tokenization: flat token buffer + document offsets, validated in parallel
let corpus = b"doc one<|endoftext|>doc two<|endoftext|>doc three";
let batch = tok.encode_docs_parallel_bytes(corpus, ENDOFTEXT).unwrap();
assert_eq!(batch.len(), 3);
assert_eq!(tok.decode(batch.doc(1)), "doc two");
```

DeepSeek-V3 has the same API:

```rust
use turbotoken::{Tokenizer, DEEPSEEK_BOS_ID, DEEPSEEK_EOS};

let ds = Tokenizer::deepseek_v3();

// Same ids as Hugging Face's `tokenizer.encode(text, add_special_tokens=False)`
let ids = ds.encode_with_special("<｜begin▁of▁sentence｜>Hello world");
assert_eq!(ids[0], DEEPSEEK_BOS_ID);
assert_eq!(ds.decode(&ids), "<｜begin▁of▁sentence｜>Hello world");

// Training data: documents separated by <｜end▁of▁sentence｜>
let batch = ds.encode_docs_parallel_bytes("第一篇文档<｜end▁of▁sentence｜>second".as_bytes(), DEEPSEEK_EOS).unwrap();
assert_eq!(batch.len(), 2);

// Later checkpoints: same BPE, some other added tokens (e.g. R1's <think>)
let r1 = Tokenizer::new_deepseek_v3_with_added_tokens(&[("<think>", 128798), ("</think>", 128799)]);
assert_eq!(r1.encode_with_special("<think>"), vec![128798]);
```

### Python

Build and install the Python package from [`python/`](python/) using [`maturin`](https://github.com/PyO3/maturin):

```sh
pip install maturin
maturin develop --release --manifest-path python/Cargo.toml
```

`turbotoken.Encoding` is a drop-in replacement for `tiktoken.get_encoding("gpt2")`:

```python
import mmap
import numpy as np
import turbotoken

enc = turbotoken.get_encoding("gpt2")

enc.encode("Hello world")                                  # [15496, 995]
enc.decode([15496, 995])                                   # 'Hello world'
enc.encode("a<|endoftext|>b", allowed_special="all")       # [64, 50256, 65]
enc.encode_ordinary_batch(["one doc", "another doc"])      # parallel, releases the GIL

# Zero-copy dataset tokenization from bytes or mmap -> (uint32 tokens, uint64 offsets)
with open("corpus.txt", "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
    tokens, offsets = enc.encode_docs(mm)                  # separator="<|endoftext|>"

doc_0 = tokens[offsets[0]:offsets[1]]
tokens.astype(np.uint16).tofile("corpus.bin")              # r50k_base IDs fit in uint16
```

DeepSeek-V3 is `get_encoding("deepseek_v3")`. Its ids go up to 128,814, so store them as `uint32`. `encode(text, allowed_special="all")` equals Hugging Face's `encode(text, add_special_tokens=False)`. Plain `encode(text)` raises if the text contains one of the 818 added tokens, as `tiktoken` does for `<|endoftext|>`.

See **[python/README.md](python/README.md)** for full Python API details, GIL release behavior, and pickling support for `multiprocessing` / PyTorch `DataLoader` workers.

---

## How It Works

1. **Bit-parallel SIMD pre-tokenization (`src/classify.rs`, `src/encoder.rs`):** Instead of running a backtracking regex engine for the split pattern (`'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`), `turbotoken` classifies 64-byte blocks into `u64` bitmasks (`L`, `N`, `W`, `O`, spaces, apostrophes, and UTF-8 continuations) using NEON, AVX-512BW, AVX2, or SWAR. Piece start positions are computed in a handful of bit shifts and bitwise operations with cross-block carries, backed by exact Unicode category tables generated from `regex-syntax` in `build.rs`.
2. **Staged batching & software prefetching (`src/encoder.rs`):** Piece boundaries are buffered in batches and processed in three tight loops: (a) branch-light `tzcnt` offset extraction, (b) inline 16-byte key packing, hashing, and L2 bucket prefetching, and (c) L1-prefetched home-bucket probing that emits up to 7 cached tokens per piece without branches on the hot path.
3. **Lock-free shared piece cache & perfect hash tables (`src/cache.rs`, `src/table.rs`, `src/bpe.rs`):** Vocabulary tokens up to 16 bytes sit in an XOR-displacement perfect hash table (`PerfectTable`). A process-wide, lock-free 128-byte-bucket piece cache memoizes pre-tokens across all threads in L3—avoiding per-thread cold misses. Uncached pieces cut at byte pairs that never co-occur inside any vocabulary token (collapsing long CJK/Cyrillic runs) and run a stack-allocated SIMD min-rank BPE merger.
4. **DeepSeek-V3's pre-tokenizer (`src/deepseek.rs`):** DeepSeek splits with three regexes in sequence: digit triples, then CJK/kana runs, then a six-alternative pattern with backtracking and a lookahead. This reduces to start rules on the classes of neighbouring characters, evaluated with the same 64-byte bitmasks. The three run-dependent cases use carry-propagating additions or a short loop over rare candidates: letters after `'abc`, newlines taken by punctuation, and whitespace runs that end in a newline. Uniform-class lead bytes (most of CJK, kana, Hangul, Cyrillic) are classified in bulk with a SIMD table lookup. Because only the listed merges apply in Hugging Face's BPE, the merge list is stored with the vocabulary ([`assets/deepseek_v3.bpe`](assets/deepseek_v3.bpe), made by [`scripts/make_bpe_asset.py`](scripts/make_bpe_asset.py)). Token ids double as merge ranks, and ids past 65,535 are packed into the same cache entries.
5. **Safe-split parallel chunking & concurrent gather (`src/parallel.rs`):** Inputs of 256 KiB or larger are cut at provably safe character-class transitions where the split regex cannot match across chunk boundaries, guaranteeing token-identical output to single-threaded encoding. Workers stream completed chunk prefixes into a pre-reserved output buffer to overlap page faults with encoding.

---

## Testing & Verification

Correctness is verified against multiple independent oracles in [`tests/correctness.rs`](tests/correctness.rs), [`tests/deepseek.rs`](tests/deepseek.rs) and [`python/tests/`](python/tests/):

- Pre-tokenization boundaries checked against `fancy-regex` running the reference split pattern(s) on adversarial Unicode, contractions, and random fuzz inputs.
- Full BPE encodings checked token-for-token against `tiktoken-rs` and Python `tiktoken` (GPT-2), and against Hugging Face `tokenizers` (DeepSeek-V3): on corpora in nine languages, on fuzz inputs, and on every Unicode code point in context.
- Cross-backend equivalence verified across every SIMD backend supported by the host CPU (`scalar`, `neon`, `avx2`, `avx512`) as well as single-threaded vs parallel chunking.

```sh
# Run the Rust test suite (set TURBOTOKEN_NO_CORPORA=1 if local data/ corpora are not downloaded)
TURBOTOKEN_NO_CORPORA=1 cargo test

# Run the Python test suite (the DeepSeek tests need `tokenizers`; they rebuild
# the reference from the vendored vocabulary, or use
# TURBOTOKEN_DEEPSEEK_TOKENIZER_JSON=path/to/tokenizer.json)
pytest python/tests
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

Includes `assets/r50k_base.tiktoken` from OpenAI's [`tiktoken`](https://github.com/openai/tiktoken) (MIT License), and `assets/deepseek_v3.bpe`, converted from the `tokenizer.json` of [`deepseek-ai/DeepSeek-V3`](https://huggingface.co/deepseek-ai/DeepSeek-V3).
