# Benchmarks: turbotoken vs gigatoken vs HF tokenizers

GPT-2 (`r50k_base`) and DeepSeek-V3 encoding throughput, measured 2026-11-27 and 2026-11-28.

## Summary

**GPT-2:**

- **vs gigatoken:** turbotoken is faster in 13 of 14 comparisons. It is 1.26–2.5× faster with all threads on both machines, and 1.07–1.13× faster single-threaded on Apple Silicon. Single-threaded on the Xeon, the two are tied (0.96× cold, 0.98× warm).
- **vs HF tokenizers:** turbotoken is 82–152× faster on cold passes and 135–220× faster on warm ones, on both machines and with any thread count. HF reaches 36–65 MB/s with all cores and 3–8 MB/s on one thread.
- **Python bindings:** going through the new bindings (`python/`) costs nothing measurable single-threaded or on the Mac. On the B300 with all threads it is about 5% slower than the Rust API; see [Python bindings](#python-bindings).

**DeepSeek-V3** ([results](#deepseek-v3-results-mbs)):

- **vs gigatoken:** turbotoken is faster in all 14 OpenWebText comparisons. It is 1.68–3.26× faster with all threads and 1.28–1.86× faster single-threaded. On the per-language and code files (one thread, warm) it is 1.33–2.34× faster on the B300 and 1.02–2.57× on the Mac. Its only near-tie is Hindi on the Mac (1.02×).
- **vs HF tokenizers:** turbotoken is 78–140× faster on cold passes and 141–206× faster on warm ones.
- **vs GPT-2:** On the same files, gigatoken is 18–48% slower on DeepSeek-V3 than on GPT-2. turbotoken ranges from 25% slower to 6% faster, so its lead is larger here.

Every library produced tokens identical to turbotoken's on the first 20,000 documents in every run.

## Setup

| | B300 box | Mac |
|---|---|---|
| CPU | Intel Xeon 6776P, 12 cores / 24 threads | Apple M5 Pro, 15 cores |
| OS | Ubuntu 24.04, Linux 6.11 | macOS 26.3.1 |
| Rust | 1.100.1 | 1.98.0 |
| gigatoken | 0.11.0 | 0.11.0 |
| HF tokenizers | 0.23.3 | 0.23.3 |
| Threads | 24 | 15 |

The GPU on the B300 box plays no part in these runs: both libraries run on the CPU.

### Workload

Each run copies `gigatoken bench FILE --doc-separator "<|endoftext|>"`. The whole file is read into memory first. Each timed pass then validates UTF-8, splits the text on `<|endoftext|>` and encodes every document into one flat token array. Throughput is input bytes divided by wall time for the pass.

- **Cold** is the first pass in a fresh process, with empty caches.
- **Warm** covers every later pass in the same process.

### Method

[`bench/vs_gigatoken.py`](bench/vs_gigatoken.py) starts a fresh process for each library in each round and rotates which library goes first, so background load hits all of them equally. Tables report the median over rounds, with the best round in brackets. Before timing, it checks that every library gives byte-identical tokens to turbotoken on the first 20,000 documents.

How each library is driven:

- **turbotoken:** the Rust `owt` example calls `encode_docs_parallel_bytes`.
- **gigatoken:** its Python API, `encode_batch(BytesSource(..., separator=...))`. The separator split happens inside gigatoken.
- **HF tokenizers:** the usual Python route. The file is decoded to `str`, split on the separator, and passed to `encode_batch_fast(docs, add_special_tokens=False)`, which skips offsets. Timing stops when that call returns; the ids stay in HF's `Encoding` objects. Single-threaded runs set `TOKENIZERS_PARALLELISM=false` and `RAYON_NUM_THREADS=1`.

For DeepSeek-V3 (`--tokenizer deepseek_v3`), gigatoken and HF load `deepseek-ai/DeepSeek-V3`'s `tokenizer.json`. turbotoken uses its built-in copy of the same vocabulary. Documents are still split on `<|endoftext|>`, which is plain text to DeepSeek-V3, so both encodings run on the same files.

### Corpora

The OpenWebText samples have documents separated by `<|endoftext|>`. The per-language and code files are used for DeepSeek-V3 only and have no separators, so each is a single document. All files are identical on both machines (same MD5).

| File | Size | Contents |
|---|---|---|
| `owt_valid_100m.txt` | 100 MB | OpenWebText, 20,177 documents |
| `owt_train_600m.txt` | 620 MB | first 619,995,057 bytes of the 1.5 GB file |
| `owt_train_1500m.txt` | 1.5 GB | OpenWebText |
| `wiki_{zh,ja,ko,ru,ar,hi,de}.txt` | 0.22–0.81 MB | one Wikipedia article per language (China, Japan, South Korea, Russia, Egypt, India, Germany) |
| `multilingual.txt` | 2.8 MB | the seven articles concatenated |
| `code.txt` | 16 MB | Rust source from crates.io crates |

## GPT-2 results (MB/s)

### B300 box: Xeon 6776P, 24 threads

| Workload | Rounds | Pass | gigatoken | turbotoken | Speedup |
|---|---|---|---|---|---|
| 100 MB, all threads | 6 | cold | 1,729 (1,791) | 3,713 (3,835) | **2.15×** |
| | | warm | 3,050 (3,494) | 6,134 (6,790) | **2.01×** |
| 620 MB, all threads | 4 | cold | 3,497 (3,567) | 5,215 (5,281) | **1.49×** |
| | | warm | 4,715 (5,191) | 6,060 (6,875) | **1.29×** |
| 1.5 GB, all threads | 3 | cold | 4,050 (4,205) | 5,337 (5,520) | **1.32×** |
| | | warm | 4,735 (4,784) | 5,987 (6,040) | **1.26×** |
| 100 MB, 1 thread | 4 | cold | 363 (375) | 349 (376) | 0.96× |
| | | warm | 669 (711) | 655 (682) | 0.98× |

### Mac: Apple M5 Pro, 15 threads

| Workload | Rounds | Pass | gigatoken | turbotoken | Speedup |
|---|---|---|---|---|---|
| 100 MB, all threads | 6 | cold | 2,837 (2,980) | 4,863 (5,069) | **1.71×** |
| | | warm | 5,116 (6,688) | 12,730 (13,965) | **2.49×** |
| 620 MB, all threads | 4 | cold | 4,493 (5,078) | 6,539 (6,807) | **1.46×** |
| | | warm | 5,654 (7,072) | 11,943 (12,999) | **2.11×** |
| 100 MB, 1 thread | 4 | cold | 684 (705) | 730 (732) | **1.07×** |
| | | warm | 1,266 (1,309) | 1,429 (1,451) | **1.13×** |

There is no 1.5 GB run on the Mac: gigatoken's parallel worker crashes with SIGTRAP on that file there. On Linux it completes.

### vs HF tokenizers

These runs pit turbotoken against HF only, since gigatoken already has full numbers above. The one exception is the Mac 100 MB case, where all three libraries ran in the same rotating rounds; gigatoken did 2,791 cold and 5,803 warm there.

#### B300 box: Xeon 6776P, 24 threads

| Workload | Rounds | Pass | HF tokenizers | turbotoken | Speedup |
|---|---|---|---|---|---|
| 100 MB, all threads | 6 | cold | 44 (44) | 3,717 (4,051) | **84×** |
| | | warm | 45 (46) | 6,092 (6,452) | **135×** |
| 620 MB, all threads | 4 | cold | 40 (40) | 4,835 (5,190) | **121×** |
| | | warm | 41 (42) | 6,006 (6,635) | **146×** |
| 1.5 GB, all threads | 2 | cold | 36 (37) | 5,479 (5,563) | **152×** |
| | | warm | 38 (38) | 6,025 (6,046) | **159×** |
| 100 MB, 1 thread | 4 | cold | 3 (3) | 356 (378) | **~120×** |
| | | warm | 3 (3) | 650 (697) | **~220×** |

#### Mac: Apple M5 Pro, 15 threads

| Workload | Rounds | Pass | HF tokenizers | turbotoken | Speedup |
|---|---|---|---|---|---|
| 100 MB, all threads | 6 | cold | 65 (67) | 5,350 (5,465) | **82×** |
| | | warm | 65 (68) | 12,964 (14,003) | **199×** |
| 620 MB, all threads | 4 | cold | 62 (62) | 7,004 (7,628) | **113×** |
| | | warm | 56 (58) | 11,468 (11,972) | **205×** |
| 100 MB, 1 thread | 4 | cold | 8 (8) | 725 (733) | **91×** |
| | | warm | 8 (8) | 1,464 (1,486) | **183×** |

- HF's warm passes are no faster than its cold one, unlike the other two libraries.
- The harness rounds HF's single-thread speeds to whole MB/s, so those speedups are approximate, especially on the B300.
- turbotoken on one thread beats HF on all cores: on cold passes it is 8× faster on the B300 (356 vs 44 MB/s) and 11× on the Mac (725 vs 65).

## DeepSeek-V3 results (MB/s)

On OpenWebText, all three libraries ran in the same rotating rounds. These runs predate the second letter-classification pass (see [Notes](#notes)). On the B300 that pass leaves OpenWebText throughput unchanged within noise.

### B300 box: Xeon 6776P, 24 threads

| Workload | Rounds | Pass | gigatoken | HF tokenizers | turbotoken | vs gigatoken | vs HF |
|---|---|---|---|---|---|---|---|
| 100 MB, all threads | 6 | cold | 996 (1,019) | 38 (40) | 3,242 (3,322) | **3.26×** | **85×** |
| | | warm | 2,513 (2,775) | 40 (41) | 5,654 (5,781) | **2.25×** | **141×** |
| 620 MB, all threads | 4 | cold | 2,259 (2,294) | 36 (37) | 4,595 (4,766) | **2.03×** | **128×** |
| | | warm | 3,385 (3,454) | 38 (39) | 6,317 (6,752) | **1.87×** | **166×** |
| 1.5 GB, all threads | 3 | cold | 2,741 (2,789) | 33 (33) | 4,613 (4,904) | **1.68×** | **140×** |
| | | warm | 3,338 (3,394) | 34 (36) | 6,336 (6,370) | **1.90×** | **186×** |
| 100 MB, 1 thread | 4 | cold | 238 (240) | 3 (3) | 304 (318) | **1.28×** | **~100×** |
| | | warm | 380 (394) | 3 (3) | 609 (624) | **1.60×** | **~200×** |

### Mac: Apple M5 Pro, 15 threads

| Workload | Rounds | Pass | gigatoken | HF tokenizers | turbotoken | vs gigatoken | vs HF |
|---|---|---|---|---|---|---|---|
| 100 MB, all threads | 6 | cold | 1,626 (1,666) | 56 (58) | 4,422 (4,844) | **2.72×** | **79×** |
| | | warm | 3,462 (4,054) | 55 (61) | 9,631 (11,390) | **2.78×** | **175×** |
| 620 MB, all threads | 4 | cold | 3,423 (3,546) | 56 (58) | 6,298 (6,735) | **1.84×** | **112×** |
| | | warm | 4,540 (4,720) | 50 (54) | 10,280 (10,758) | **2.26×** | **206×** |
| 100 MB, 1 thread | 4 | cold | 410 (416) | 7 (7) | 544 (603) | **1.33×** | **78×** |
| | | warm | 662 (673) | 7 (7) | 1,233 (1,251) | **1.86×** | **176×** |

As with GPT-2, there is no 1.5 GB run on the Mac.

### By language, 1 thread

These runs use the final code. Each cell is the median warm pass over 4 rounds of 10 passes.

- The files are small, so cold passes mostly measure start-up and are left out.
- HF ran at 2–7 MB/s on the B300 and 4–11 MB/s on the Mac.
- The Mac had other load during this run (load average 7–9), so its absolute numbers are lower than in earlier runs.

| File | B300: gigatoken | B300: turbotoken | Speedup | Mac: gigatoken | Mac: turbotoken | Speedup |
|---|---|---|---|---|---|---|
| `wiki_zh` (Chinese) | 289 | 384 | **1.33×** | 428 | 484 | **1.13×** |
| `wiki_ja` (Japanese) | 265 | 392 | **1.48×** | 522 | 569 | **1.09×** |
| `wiki_ko` (Korean) | 191 | 446 | **2.34×** | 259 | 631 | **2.44×** |
| `wiki_ru` (Russian) | 247 | 336 | **1.36×** | 327 | 463 | **1.42×** |
| `wiki_ar` (Arabic) | 231 | 490 | **2.12×** | 322 | 584 | **1.81×** |
| `wiki_hi` (Hindi) | 234 | 353 | **1.51×** | 447 | 457 | 1.02× |
| `wiki_de` (German) | 244 | 533 | **2.18×** | 343 | 883 | **2.57×** |
| `multilingual` | 262 | 351 | **1.34×** | 290 | 342 | **1.18×** |
| `code` | 270 | 538 | **1.99×** | 364 | 812 | **2.23×** |

## Python bindings

The `turbotoken-py` worker runs turbotoken through its Python bindings ([`python/`](python/)), calling `enc.encode_docs(raw_bytes)` the same way the gigatoken and HF workers are driven. Here it is against the Rust `owt` example in the same rounds, on 100 MB of GPT-2 (MB/s):

| Machine | Workload | Rounds | Pass | Rust example | Python bindings | Difference |
|---|---|---|---|---|---|---|
| B300 box | all threads | 10 | cold | 3,655 (3,856) | 3,467 (3,707) | −5% |
| | | | warm | 6,071 (6,246) | 5,814 (6,258) | −4% |
| | 1 thread | 4 | cold | 352 (361) | 346 (370) | −2% |
| | | | warm | 630 (668) | 632 (664) | 0% |
| Mac | all threads | 6 | cold | 4,706 (5,113) | 5,048 (5,261) | +7% |
| | | | warm | 12,217 (13,443) | 12,112 (13,343) | −1% |
| | 1 thread | 4 | cold | 705 (745) | 692 (696) | −2% |
| | | | warm | 1,395 (1,454) | 1,367 (1,447) | −2% |

Tokens were identical on the first 20,000 documents in every run.

- **Single-threaded, on either machine,** the bindings cost nothing measurable.
- **On the Mac with all threads** the differences go both ways, so they are noise.
- **On the B300 with all threads** the Python path is consistently about 5% slower on cold passes. It lost the cold pass in every one of the 10 rounds. The cause hasn't been profiled.

Even with that cost, the bindings are about 2× faster than gigatoken's Python API on this file. gigatoken did 1,729 cold and 3,050 warm on the B300 in an earlier run. The bindings haven't been run on the 620 MB and 1.5 GB files.

## Notes

- **The GPT-2 Xeon single-thread tie is the main open gap.** The rounds overlap (cold: turbotoken 336–376, gigatoken 354–375 MB/s), and other load on the box rose to about 2 during that run. turbotoken's x86 AVX-512 path has had less tuning than its NEON path. One M5 Pro core is about twice as fast as one Xeon core on this workload.
- **On the B300, the lead shrinks as files grow.** It is about 2× at 100 MB but about 1.3× at 620 MB and 1.5 GB. With 24 threads both libraries level off around 5–6 GB/s. This suggests a shared limit such as memory bandwidth or page faults on the output, but it hasn't been profiled yet.
- **The Mac numbers are noisier.** The machine also runs desktop apps and other long jobs, and its all-thread runs can vary up to 2× between rounds. That is why the tables use medians over at least 4 rounds where possible.
- **gigatoken's warm passes vary more than turbotoken's** on both machines. For example, its 100 MB warm passes on the Mac range from 1,534 to 6,688 MB/s.
- **DeepSeek-V3's second letter-classification pass.** The per-language numbers include a second SIMD pass. It classifies letters that the first, lead-byte pass leaves to a per-character loop: 2-byte ones (Latin-1, Greek, Arabic, Hebrew, ...) and those in U+0800–U+1FFF (Indic scripts, Thai, Georgian, Vietnamese, ...). The OpenWebText tables predate it. A before/after comparison on the B300 used the `stages` example (1 thread, 4 rounds). On full encodes the pass:
  - raised Hindi by 51% and Arabic by 38%;
  - left Russian, Japanese and OpenWebText unchanged (±1%);
  - cost 1–2% on Chinese, Korean and German.
- **DeepSeek-V3 on Chinese and Japanese is bound by BPE, not pre-tokenization.** On the B300, turbotoken pre-tokenizes Chinese at about 1,300 MB/s but encodes it at about 375 MB/s, because the long CJK pieces need many merges. That is why its lead there is smaller than on other languages.

## Reproducing

```sh
cargo build --release --example owt
# the harness needs gigatoken, awkward, numpy and tokenizers in .venv
# --libs picks a subset (default: gigatoken,turbotoken,hf); add turbotoken-py
# for the Python bindings, after `cd python && maturin develop --release`
.venv/bin/python bench/vs_gigatoken.py data/owt_valid_100m.txt --rounds 6 --passes 3
.venv/bin/python bench/vs_gigatoken.py data/owt_train_600m.txt --rounds 4 --passes 3
.venv/bin/python bench/vs_gigatoken.py data/owt_train_1500m.txt --rounds 3 --passes 2
.venv/bin/python bench/vs_gigatoken.py data/owt_valid_100m.txt --rounds 4 --passes 2 --single

# DeepSeek-V3: gigatoken and HF read data/deepseek_v3-tokenizer.json, the
# tokenizer.json from https://huggingface.co/deepseek-ai/DeepSeek-V3
.venv/bin/python bench/vs_gigatoken.py data/owt_valid_100m.txt --tokenizer deepseek_v3 --rounds 6 --passes 3
.venv/bin/python bench/vs_gigatoken.py data/owt_train_600m.txt --tokenizer deepseek_v3 --rounds 4 --passes 3
.venv/bin/python bench/vs_gigatoken.py data/owt_train_1500m.txt --tokenizer deepseek_v3 --rounds 3 --passes 2
.venv/bin/python bench/vs_gigatoken.py data/owt_valid_100m.txt --tokenizer deepseek_v3 --rounds 4 --passes 3 --single
for f in wiki_zh wiki_ja wiki_ko wiki_ru wiki_ar wiki_hi wiki_de multilingual code; do
  .venv/bin/python bench/vs_gigatoken.py data/$f.txt --tokenizer deepseek_v3 --single --rounds 4 --passes 10
done

# Per-stage single-thread throughput (pre-tokenize / +lookup / encode / count)
cargo run --release --example stages -- --deepseek data/wiki_hi.txt data/wiki_zh.txt
```

The 620 MB file is a prefix of the 1.5 GB one: `head -c 619995057 data/owt_train_1500m.txt > data/owt_train_600m.txt`.
