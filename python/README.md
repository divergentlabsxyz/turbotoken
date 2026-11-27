# turbotoken (Python)

A very fast byte-level BPE tokenizer whose output is identical to tiktoken's (GPT-2) and Hugging Face `tokenizers`' (DeepSeek-V3). The `Encoding` class mirrors `tiktoken.Encoding`, so in most code switching is a one-line change:

```python
import turbotoken
enc = turbotoken.get_encoding("gpt2")      # was: tiktoken.get_encoding("gpt2")

enc.encode("Hello world")                   # [15496, 995]
enc.decode([15496, 995])                    # 'Hello world'
enc.encode("a<|endoftext|>b", allowed_special="all")
enc.encode_ordinary_batch(["one doc", "another doc"])   # parallel
```

## DeepSeek-V3

```python
ds = turbotoken.get_encoding("deepseek_v3")

ds.encode("Hello world")                     # [19923, 2058]
ds.encode("<｜User｜>hi", allowed_special="all")   # [128803, 6366]
ds.n_vocab, ds.eot_token                     # (128815, 1): eot is <｜end▁of▁sentence｜>
```

- **Hugging Face equivalence:** `ds.encode(text, allowed_special="all")` returns the ids of `tokenizers.Tokenizer.from_pretrained("deepseek-ai/DeepSeek-V3").encode(text, add_special_tokens=False)`, and `decode` matches its `decode`. Hugging Face always splits out the 818 added tokens (`<｜begin▁of▁sentence｜>`, `<｜User｜>`, the `<｜place▁holder▁no▁N｜>` series, ...). With the default arguments, `encode` raises `ValueError` if the text contains any of them, as tiktoken does for `<|endoftext|>`. `encode_ordinary` treats them as text.
- **Ids need `uint32`:** they go up to 128,814.
- **`encode_docs`** splits on `<｜end▁of▁sentence｜>` by default. Pass `separator="<|endoftext|>"` for corpora joined that way.
- **Later checkpoints:** DeepSeek-V3.1, V3.2, R1 and V4 use the same BPE and pre-tokenizer, so `encode_ordinary` and `encode_docs` give their ids too. Some of their added tokens differ: R1 has `<think>` at 128798, for example, and V4 has 1,283 added tokens. The Rust API takes those (`Tokenizer::new_deepseek_v3_with_added_tokens`); the Python bindings only ship V3's.

## Datasets

`encode_docs` encodes a whole corpus of `<|endoftext|>`-separated documents on all cores in one call. It returns two numpy arrays: all tokens back to back, and the offsets of each document. The input can be a `str`, `bytes`, or any byte buffer. An `mmap` lets you tokenize a file larger than you would want to read into Python:

```python
import mmap, numpy as np

with open("corpus.txt", "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
    tokens, offsets = enc.encode_docs(mm)           # separator="<|endoftext|>" by default

doc_3 = tokens[offsets[3]:offsets[4]]
tokens.astype(np.uint16).tofile("corpus.bin")       # r50k_base ids fit in uint16 (DeepSeek's don't)
```

Documents are exactly `data.split(separator)`. The separator itself is not encoded, and invalid UTF-8 raises `ValueError`. The separator defaults to the encoding's end-of-text token.

## Behaviour

- **GIL:** released while encoding, so Python threads can encode concurrently.
- **Large inputs:** inputs of 256 KiB or more go through the multi-threaded encoder automatically. The output is the same. Set the thread count with `RAYON_NUM_THREADS`.
- **`num_threads`:** accepted on the batch methods for tiktoken compatibility, and ignored.
- **Pickling:** `Encoding` objects pickle, so they work in `multiprocessing` and PyTorch `DataLoader` workers.

## Building

```sh
pip install maturin
cd python && maturin develop --release     # or: maturin build --release
pytest tests
```
