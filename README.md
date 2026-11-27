# turbotoken

A high-throughput byte-level BPE tokenizer in Rust with Python bindings, **output-identical to OpenAI's [`tiktoken`](https://github.com/openai/tiktoken)**.

- **Exact `tiktoken` compatibility:** Produces byte-for-byte identical token IDs to `tiktoken` across arbitrary Unicode, contractions, whitespace lookaheads, and special tokens.
- **Multi-GB/s throughput:** Reaches **12.7 GB/s** (warm) / **6.5 GB/s** (cold) on an Apple M5 Pro and **6.1 GB/s** (warm) / **5.3 GB/s** (cold) on an Intel Xeon 6776P.
- **SIMD across architectures:** Runtime-dispatched **ARM NEON**, **x86-64 AVX-512BW**, **AVX2**, and portable **SWAR** scalar backends.
- **Zero-copy corpus encoding:** Tokenizes `<|endoftext|>`-separated datasets (from `&[u8]`, `bytes`, or `mmap`) across all cores into flat token + offset buffers ready for LLM training pipelines.

---

## Benchmarks

![turbotoken Encoding Throughput Benchmarks](assets/benchmarks.svg)

End-to-end throughput (MB/s, median across rotating fresh-process rounds) splitting `<|endoftext|>`-separated OpenWebText corpora (`r50k_base`), validating UTF-8, and encoding every document into a flat token array:

| Machine | Corpus & Threads | Pass | `HF tokenizers` | `gigatoken` | `turbotoken` | vs `gigatoken` | vs `HF` |
|---|---|---|---:|---:|---:|---:|---:|
| **Apple M5 Pro** (15 threads) | 100 MB, all threads | cold | 65 | 2,837 | **4,863** | **1.71×** | **82×** |
| | 100 MB, all threads | warm | 65 | 5,116 | **12,730** | **2.49×** | **199×** |
| | 620 MB, all threads | cold | 62 | 4,493 | **6,539** | **1.46×** | **113×** |
| | 620 MB, all threads | warm | 56 | 5,654 | **11,943** | **2.11×** | **205×** |
| | 100 MB, 1 thread | cold / warm | 8 / 8 | 684 / 1,266 | **730 / 1,429** | **1.07× / 1.13×** | **91× / 183×** |
| **Intel Xeon 6776P** (24 threads) | 100 MB, all threads | cold | 44 | 1,729 | **3,713** | **2.15×** | **84×** |
| | 100 MB, all threads | warm | 45 | 3,050 | **6,134** | **2.01×** | **135×** |
| | 620 MB, all threads | cold / warm | 40 / 41 | 3,497 / 4,715 | **5,215 / 6,060** | **1.49× / 1.29×** | **121× / 146×** |
| | 1.5 GB, all threads | cold | 36 | 4,050 | **5,337** | **1.32×** | **152×** |
| | 1.5 GB, all threads | warm | 38 | 4,735 | **5,987** | **1.26×** | **159×** |
| | 100 MB, 1 thread | cold / warm | 3 / 3 | 363 / 669 | **349 / 655** | 0.96× / 0.98× | **~120× / ~220×** |

- **Single thread vs all cores:** A single `turbotoken` thread outperforms `HF tokenizers` running on *all* cores by **8×** on the Xeon (356 vs 44 MB/s cold) and **11×** on the M5 Pro (725 vs 65 MB/s cold).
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

See **[python/README.md](python/README.md)** for full Python API details, GIL release behavior, and pickling support for `multiprocessing` / PyTorch `DataLoader` workers.

---

## How It Works

1. **Bit-parallel SIMD pre-tokenization (`src/classify.rs`, `src/encoder.rs`):** Instead of running a backtracking regex engine for the split pattern (`'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`), `turbotoken` classifies 64-byte blocks into `u64` bitmasks (`L`, `N`, `W`, `O`, spaces, apostrophes, and UTF-8 continuations) using NEON, AVX-512BW, AVX2, or SWAR. Piece start positions are computed in a handful of bit shifts and bitwise operations with cross-block carries, backed by exact Unicode category tables generated from `regex-syntax` in `build.rs`.
2. **Staged batching & software prefetching (`src/encoder.rs`):** Piece boundaries are buffered in batches and processed in three tight loops: (a) branch-light `tzcnt` offset extraction, (b) inline 16-byte key packing, hashing, and L2 bucket prefetching, and (c) L1-prefetched home-bucket probing that emits up to 7 cached tokens per piece without branches on the hot path.
3. **Lock-free shared piece cache & perfect hash tables (`src/cache.rs`, `src/table.rs`, `src/bpe.rs`):** Vocabulary tokens up to 16 bytes sit in an XOR-displacement perfect hash table (`PerfectTable`). A process-wide, lock-free 128-byte-bucket piece cache memoizes pre-tokens across all threads in L3—avoiding per-thread cold misses. Uncached pieces cut at byte pairs that never co-occur inside any vocabulary token (collapsing long CJK/Cyrillic runs) and run a stack-allocated SIMD min-rank BPE merger.
4. **Safe-split parallel chunking & concurrent gather (`src/parallel.rs`):** Inputs of 256 KiB or larger are cut at provably safe character-class transitions where the split regex cannot match across chunk boundaries, guaranteeing token-identical output to single-threaded encoding. Workers stream completed chunk prefixes into a pre-reserved output buffer to overlap page faults with encoding.

---

## Testing & Verification

Correctness is verified against multiple independent oracles in [`tests/correctness.rs`](tests/correctness.rs) and [`python/tests/`](python/tests/):

- Pre-tokenization boundaries checked against `fancy-regex` running the reference split pattern on adversarial Unicode, contractions, and random fuzz inputs.
- Full BPE encodings checked token-for-token against `tiktoken-rs` and Python `tiktoken`.
- Cross-backend equivalence verified across every SIMD backend supported by the host CPU (`scalar`, `neon`, `avx2`, `avx512`) as well as single-threaded vs parallel chunking.

```sh
# Run the Rust test suite (set TURBOTOKEN_NO_CORPORA=1 if local data/ corpora are not downloaded)
TURBOTOKEN_NO_CORPORA=1 cargo test

# Run the Python test suite
pytest python/tests
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

Includes `assets/r50k_base.tiktoken` from OpenAI's [`tiktoken`](https://github.com/openai/tiktoken) (MIT License).
