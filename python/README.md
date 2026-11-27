# turbotoken (Python)

A very fast byte-level BPE tokenizer whose output is identical to tiktoken's. The `Encoding` class mirrors `tiktoken.Encoding`, so in most code switching is a one-line change:

```python
import turbotoken
enc = turbotoken.get_encoding("gpt2")      # was: tiktoken.get_encoding("gpt2")

enc.encode("Hello world")                   # [15496, 995]
enc.decode([15496, 995])                    # 'Hello world'
enc.encode("a<|endoftext|>b", allowed_special="all")
enc.encode_ordinary_batch(["one doc", "another doc"])   # parallel
```

## Datasets

`encode_docs` encodes a whole corpus of `<|endoftext|>`-separated documents on all cores in one call. It returns two numpy arrays: all tokens back to back, and the offsets of each document. The input can be a `str`, `bytes`, or any byte buffer. An `mmap` lets you tokenize a file larger than you would want to read into Python:

```python
import mmap, numpy as np

with open("corpus.txt", "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
    tokens, offsets = enc.encode_docs(mm)           # separator="<|endoftext|>" by default

doc_3 = tokens[offsets[3]:offsets[4]]
tokens.astype(np.uint16).tofile("corpus.bin")       # r50k_base ids fit in uint16
```

Documents are exactly `data.split(separator)`. The separator itself is not encoded, and invalid UTF-8 raises `ValueError`.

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
