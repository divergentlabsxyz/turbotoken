"""Convert a Hugging Face byte-level BPE `tokenizer.json` into turbotoken's
`.bpe` vocabulary format (used for assets/deepseek_v3.bpe).

    python -I scripts/make_bpe_asset.py tokenizer.json assets/deepseek_v3.bpe \
        --source "deepseek-ai/DeepSeek-V3"

Format: UTF-8 text, one entry per line, sorted by id. Lines starting with `#`
are comments.

    <base64 bytes> <id> <split>   a mergeable token; <split> is the byte length
                                  of the left part of the merge that creates it
                                  (0 for the 256 single-byte tokens)
    <base64 bytes> <id> s         an added token, `special` in tokenizer.json
    <base64 bytes> <id> a         an added token that is not `special`

Hugging Face BPE only merges the pairs listed in `merges` (a token may have
other splits into two tokens that are not merges), so the merge of every token
is recorded. turbotoken uses token ids as merge priorities, which requires the
id of a merge's result to increase with its position in `merges`; this script
checks that, and every other assumption the loader makes.
"""

import argparse
import base64
import hashlib
import json
import sys


def byte_level_alphabet():
    """GPT-2's bytes <-> unicode mapping used by ByteLevel pre-tokenizers."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tokenizer_json")
    ap.add_argument("out")
    ap.add_argument("--source", required=True, help="where the tokenizer.json came from (recorded in the header)")
    args = ap.parse_args()

    raw = open(args.tokenizer_json, "rb").read()
    t = json.loads(raw)
    m = t["model"]
    assert m["type"] == "BPE", m["type"]
    assert not m.get("ignore_merges", False), "ignore_merges tokenizers are not supported"
    assert m.get("continuing_subword_prefix") is None and m.get("end_of_word_suffix") is None
    assert not m.get("byte_fallback", False) and m.get("dropout") is None

    u2b = byte_level_alphabet()
    vocab = m["vocab"]
    merges = [tuple(x.split(" ")) if isinstance(x, str) else tuple(x) for x in m["merges"]]
    added = {x["id"]: x for x in t["added_tokens"]}

    def to_bytes(s):
        return bytes(u2b[c] for c in s)

    entries = {}  # id -> (bytes, kind)
    split = {}
    for a, b in merges:
        mid = vocab[a + b]
        assert mid not in split, f"two merges make token {mid}"
        split[mid] = len(to_bytes(a))
    prev = -1
    for a, b in merges:
        mid = vocab[a + b]
        assert mid > prev, "merge results must have increasing ids"
        prev = mid
    for s, i in vocab.items():
        if i in added:
            assert added[i]["content"] == s
            continue
        bs = to_bytes(s)
        if len(bs) == 1:
            kind = "0"
        else:
            assert i in split, f"token {i} {s!r} is neither a byte nor made by a merge"
            kind = str(split[i])
        entries[i] = (bs, kind)
    assert sorted(len(b) for b, k in entries.values() if k == "0") == [1] * 256, "need exactly 256 byte tokens"
    for i, x in added.items():
        assert i not in entries, f"added token {i} collides with a vocab token"
        assert not x["lstrip"] and not x["rstrip"] and not x["single_word"], f"unsupported added token flags: {x}"
        entries[i] = (x["content"].encode(), "s" if x["special"] else "a")

    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("# turbotoken byte-level BPE vocabulary\n")
        f.write(f"# source: {args.source} tokenizer.json, sha256 {hashlib.sha256(raw).hexdigest()}\n")
        f.write("# <base64 bytes> <id> <split | s | a>: see scripts/make_bpe_asset.py\n")
        for i in sorted(entries):
            bs, kind = entries[i]
            f.write(f"{base64.b64encode(bs).decode()} {i} {kind}\n")
    n_merge = sum(1 for _, k in entries.values() if k not in ("0", "s", "a"))
    print(f"wrote {len(entries)} entries ({n_merge} merges, {len(added)} added tokens) to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
