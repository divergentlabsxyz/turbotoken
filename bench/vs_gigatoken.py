"""Head-to-head: turbotoken vs gigatoken vs HF tokenizers on a <|endoftext|>-separated corpus.

All run the same workload as `gigatoken bench FILE --doc-separator "<|endoftext|>"`:
file bytes in memory, split on the separator and encode every document, all
inside the timed region. Each round starts a fresh process per library (so
pass 0 is cold for all) and the starting library rotates, so background load
hits all equally. Also checks that every library produces the same tokens as
turbotoken on a prefix.

HF tokenizers is driven the usual way from Python: decode the bytes, split on
the separator, `encode_batch_fast` (no offsets). Its timed region ends when
`encode_batch_fast` returns; ids are left in the Encoding objects.

`turbotoken-py` runs turbotoken through its Python bindings (`encode_docs` on
the raw bytes), to compare like-for-like with the Python-driven libraries; it
needs `maturin develop --release` in python/ first.

`--tokenizer deepseek_v3` benchmarks DeepSeek-V3 instead of GPT-2 (reading
data/deepseek_v3-tokenizer.json, the `deepseek-ai/DeepSeek-V3` tokenizer.json,
for gigatoken and HF); documents are still split on `<|endoftext|>`.

usage: .venv/bin/python bench/vs_gigatoken.py FILE [--rounds R] [--passes P] [--single]
                                              [--libs gigatoken,turbotoken,hf,turbotoken-py]
                                              [--tokenizer gpt2|deepseek_v3]
"""
import json, os, statistics, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENIZERS = {
    "gpt2": os.path.join(ROOT, "data", "gpt2-tokenizer.json"),
    "deepseek_v3": os.path.join(ROOT, "data", "deepseek_v3-tokenizer.json"),
}
SEP = b"<|endoftext|>"
DUMP_DOCS = 20000


def report(lib, single, p, secs, nbytes, ntok, ndocs):
    print(json.dumps({"lib": lib, "threads": 1 if single else os.cpu_count(), "pass": p,
                      "secs": round(secs, 4), "mbs": round(nbytes / secs / 1e6, 1),
                      "tokens": ntok, "docs": ndocs}), flush=True)


def gigatoken_worker(name, path, passes, single, dump=None, dump_docs=0):
    import time
    import awkward as ak
    import numpy as np
    import gigatoken as gt

    tok = gt.Tokenizer(TOKENIZERS[name])
    raws = [open(path, "rb").read()]
    nbytes = len(raws[0])
    for p in range(passes):
        t = time.perf_counter()
        enc = tok.encode_batch(gt.BytesSource(raws, separator=SEP), parallel=not single)
        secs = time.perf_counter() - t
        report("gigatoken", single, p, secs, nbytes, int(ak.count(enc)), len(enc))
        if dump and p == 0:
            flat = ak.to_numpy(ak.flatten(enc[:dump_docs])).astype(np.uint32)
            flat.tofile(dump)
        del enc


def hf_worker(name, path, passes, single, dump=None, dump_docs=0):
    if single:
        # Must be set before tokenizers is imported.
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["RAYON_NUM_THREADS"] = "1"
    import time
    import numpy as np
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(TOKENIZERS[name])
    raw = open(path, "rb").read()
    sep = SEP.decode()
    for p in range(passes):
        t = time.perf_counter()
        docs = raw.decode("utf-8").split(sep)
        encs = tok.encode_batch_fast(docs, add_special_tokens=False)
        secs = time.perf_counter() - t
        report("hf", single, p, secs, len(raw), sum(len(e) for e in encs), len(encs))
        if dump and p == 0:
            parts = [np.asarray(e.ids, dtype=np.uint32) for e in encs[:dump_docs]]
            np.concatenate(parts).tofile(dump)
        del encs, docs


def turbotoken_py_worker(name, path, passes, single, dump=None, dump_docs=0):
    """turbotoken through its Python bindings (python/), like the other workers."""
    import time
    import numpy as np
    import turbotoken

    enc = turbotoken.get_encoding(name)
    raw = open(path, "rb").read()
    for p in range(passes):
        t = time.perf_counter()
        tokens, offsets = enc.encode_docs(raw, SEP.decode(), parallel=not single)
        secs = time.perf_counter() - t
        report("turbotoken-py", single, p, secs, len(raw), len(tokens), len(offsets) - 1)
        if dump and p == 0:
            tokens[: offsets[min(dump_docs, len(offsets) - 1)]].astype(np.uint32).tofile(dump)
        del tokens, offsets


WORKERS = {"gigatoken": gigatoken_worker, "hf": hf_worker, "turbotoken-py": turbotoken_py_worker}


def run(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return [json.loads(l) for l in out.splitlines() if l.startswith("{")]


def main():
    a = sys.argv[1:]
    if a[0] == "--worker":
        lib, name, path, passes, single = a[1], a[2], a[3], int(a[4]), a[5] == "1"
        dump = a[6] if len(a) > 6 else None
        return WORKERS[lib](name, path, passes, single, dump, int(a[7]) if dump else 0)
    path = a[0]
    rounds = int(a[a.index("--rounds") + 1]) if "--rounds" in a else 5
    passes = int(a[a.index("--passes") + 1]) if "--passes" in a else 3
    single = "--single" in a
    libs = a[a.index("--libs") + 1].split(",") if "--libs" in a else ["gigatoken", "turbotoken", "hf"]
    name = a[a.index("--tokenizer") + 1] if "--tokenizer" in a else "gpt2"
    assert name in TOKENIZERS, name
    turbo = os.path.join(ROOT, "target", "release", "examples", "owt")

    def cmd(lib, passes, dump=None):
        if lib == "turbotoken":
            c = [turbo, path, "--passes", str(passes), "--tokenizer", name] + (["--single"] if single else [])
            return c + (["--dump", dump, str(DUMP_DOCS)] if dump else [])
        c = [sys.executable, __file__, "--worker", lib, name, path, str(passes), "1" if single else "0"]
        return c + ([dump, str(DUMP_DOCS)] if dump else [])

    # Correctness on the first DUMP_DOCS documents, against turbotoken.
    tmp = os.environ.get("TMPDIR", "/tmp")
    td = os.path.join(tmp, "tt_dump.bin")
    run(cmd("turbotoken", 1, td))
    ref = open(td, "rb").read()
    for lib in libs:
        if lib == "turbotoken":
            continue
        d = os.path.join(tmp, f"{lib}_dump.bin")
        run(cmd(lib, 1, d))
        same = open(d, "rb").read() == ref
        print(f"{lib}: identical tokens to turbotoken on first {DUMP_DOCS} docs: {same} ({len(ref) // 4} tokens)")

    res = {lib: {} for lib in libs}
    for r in range(rounds):
        k = r % len(libs)
        for lib in libs[k:] + libs[:k]:
            rows = run(cmd(lib, passes))
            for row in rows:
                res[lib].setdefault(row["pass"], []).append(row["mbs"])
            print(f"round {r} {lib:<10} " + " ".join(f"p{row['pass']}={row['mbs']:.0f}" for row in rows), flush=True)
    size = os.path.getsize(path) / 1e6
    print(f"\n{name}, {os.path.basename(path)} ({size:.0f} MB), {'1 thread' if single else 'all threads'}, MB/s over {rounds} rounds")
    print("| library | cold pass (median) | cold (best) | warm passes (median) | warm (best) |")
    print("|---|---|---|---|---|")
    for lib, by in res.items():
        cold = by[0]
        warm = [v for p, vs in by.items() if p > 0 for v in vs] or [float("nan")]
        print(f"| {lib} | {statistics.median(cold):.0f} | {max(cold):.0f} | {statistics.median(warm):.0f} | {max(warm):.0f} |")


if __name__ == "__main__":
    main()
