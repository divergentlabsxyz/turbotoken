"""turbotoken's Python API, checked against tiktoken built from the same vocab file."""

import mmap
import os
import pickle
import random
import threading

import numpy as np
import pytest
import tiktoken
from tiktoken.load import load_tiktoken_bpe
from tiktoken_ext.openai_public import r50k_pat_str

import turbotoken

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
EOT = "<|endoftext|>"


@pytest.fixture(scope="module")
def ref():
    # Built from the vendored vocab so the tests never hit the network.
    return tiktoken.Encoding(
        name="gpt2",
        pat_str=r50k_pat_str,
        mergeable_ranks=load_tiktoken_bpe(os.path.join(ROOT, "assets", "r50k_base.tiktoken")),
        special_tokens={EOT: 50256},
        explicit_n_vocab=50257,
    )


@pytest.fixture(scope="module")
def enc():
    return turbotoken.get_encoding("gpt2")


def corpus(name, limit=None):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        pytest.skip(f"{path} not present")
    with open(path, "rb") as f:
        raw = f.read(limit) if limit else f.read()
    return raw.decode("utf-8", errors="ignore")


CORPORA = [
    ("shakespeare.txt", None),
    ("multilingual.txt", None),
    ("wiki_ar.txt", None),
    ("wiki_de.txt", None),
    ("wiki_hi.txt", None),
    ("wiki_ja.txt", None),
    ("wiki_ko.txt", None),
    ("wiki_ru.txt", None),
    ("wiki_zh.txt", None),
    ("code.txt", 4 << 20),
    ("enwik8", 8 << 20),
    ("owt_valid_100m.txt", 8 << 20),
]

# Hits every branch of the split pattern and every UTF-8 width (same idea as
# the Rust test suite's alphabet).
ALPHABET = [
    "a", "b", "e", "l", "r", "s", "t", "v", "d", "m", "x", "Z", "Q", " ", " ", " ", "  ", "\n", "\n\n",
    "\t", "\r\n", "\x0b", "\x0c", "'", "'s", "'t", "'re", "'ve", "'ll", "'d", "'m", "'S", "0", "7", "42",
    ".", ",", "!", "?", "-", '"', "(", ")", "<", ">", "|", "#", "_", "/", "\\", "\0", "\x01", "é", "ñ",
    "ß", "ж", "中", "文", "日本", "한", "ع", "α", "٣", "５", "½", "Ⅻ", " ", "　", " ",
    "\u0085", " ", " ", "́", "​", "﻿", "😀", "👍🏽", "𝔸", "—", "“", "€",
    "�", "ﬁ", "ǅ", "々", EOT, "endoftext",
]


def random_strings(n, seed=1234, max_len=60):
    rng = random.Random(seed)
    for _ in range(n):
        mode = rng.randrange(4)
        alpha = ALPHABET[:13] if mode == 0 else ALPHABET[13:22] if mode == 1 else ALPHABET
        yield "".join(rng.choice(alpha) for _ in range(rng.randrange(max_len + 1)))


# -- encoding ---------------------------------------------------------------


@pytest.mark.parametrize("name,limit", CORPORA)
def test_corpus_matches_tiktoken(enc, ref, name, limit):
    text = corpus(name, limit)
    expected = ref.encode_ordinary(text)
    assert enc.encode_ordinary(text) == expected
    assert enc.count(text) == len(expected)
    # Small slices go through the single-threaded path, the whole text (when
    # >= 256 KiB) through the parallel one.
    for start in range(0, min(len(text), 200_000), 20_000):
        piece = text[start : start + 5_000]
        assert enc.encode_ordinary(piece) == ref.encode_ordinary(piece)


def test_random_strings(enc, ref):
    for s in random_strings(3000):
        assert enc.encode_ordinary(s) == ref.encode_ordinary(s), repr(s)
        assert enc.encode(s, allowed_special="all") == ref.encode(s, allowed_special="all"), repr(s)
        assert enc.encode(s, disallowed_special=()) == ref.encode(s, disallowed_special=()), repr(s)


def test_basic(enc):
    assert enc.encode("Hello world") == [15496, 995]
    assert enc.encode("") == []
    assert enc.encode_ordinary("") == []
    assert enc.decode([]) == ""
    assert (enc.name, enc.n_vocab, enc.max_token_value, enc.eot_token) == ("gpt2", 50257, 50256, 50256)
    assert enc.special_tokens_set == {EOT}
    assert repr(enc) == "<Encoding 'gpt2'>"


# None = argument omitted. tiktoken itself requires a set for allowed_special.
ALLOWED_ARGS = [None, "all", {EOT}, set()]
DISALLOWED_ARGS = [None, "all", {EOT}, set(), ()]


@pytest.mark.parametrize("allowed", ALLOWED_ARGS)
@pytest.mark.parametrize("disallowed", DISALLOWED_ARGS)
@pytest.mark.parametrize("text", ["plain text", f"a{EOT}b", f"{EOT}{EOT} x {EOT}", "<|endoftext|", "endoftext|>"])
def test_special_token_rules(enc, ref, allowed, disallowed, text):
    if disallowed == set():
        disallowed = frozenset()
    kw = {}
    if allowed is not None:
        kw["allowed_special"] = allowed
    if disallowed is not None:
        kw["disallowed_special"] = disallowed

    def outcome(e):
        try:
            return e.encode(text, **kw)
        except ValueError:
            return "ValueError"

    assert outcome(enc) == outcome(ref)


def test_lone_surrogates_like_tiktoken(enc, ref):
    for s in ["a\ud800b", "\udfff", "x \ud83d end", "ok"]:
        assert enc.encode_ordinary(s) == ref.encode_ordinary(s)
        assert enc.encode(s) == ref.encode(s)
        assert enc.count(s) == len(ref.encode_ordinary(s))
        assert enc.encode_ordinary_batch([s, s]) == [ref.encode_ordinary(s)] * 2
    tokens, _ = enc.encode_docs(f"a\ud800{EOT}b")
    assert tokens.tolist() == ref.encode_ordinary("a�") + ref.encode_ordinary("b")


def test_disallowed_special_message(enc):
    with pytest.raises(ValueError, match="disallowed special token '<\\|endoftext\\|>'"):
        enc.encode(f"x{EOT}")
    with pytest.raises(TypeError):
        enc.encode("x", allowed_special="some")


def test_large_text_with_special_tokens(enc, ref):
    # Large inputs with allowed specials use the parallel document path.
    text = corpus("owt_valid_100m.txt", 6 << 20)
    assert EOT in text
    assert enc.encode(text, allowed_special="all") == ref.encode(text, allowed_special="all")
    assert enc.encode(text, allowed_special={EOT}) == ref.encode(text, allowed_special={EOT})


def test_encode_to_numpy(enc, ref):
    text = corpus("shakespeare.txt")
    arr = enc.encode_to_numpy(text)
    assert arr.dtype == np.uint32
    assert arr.tolist() == ref.encode_ordinary(text)


def test_batches(enc, ref):
    texts = list(random_strings(500, seed=7))
    assert enc.encode_ordinary_batch(texts) == [ref.encode_ordinary(t) for t in texts]
    assert enc.encode_ordinary_batch(texts, num_threads=2) == [ref.encode_ordinary(t) for t in texts]
    expected = [ref.encode(t, allowed_special="all") for t in texts]
    assert enc.encode_batch(texts, allowed_special="all") == expected
    with pytest.raises(ValueError):
        enc.encode_batch(["fine", f"not {EOT} fine"])
    assert enc.encode_ordinary_batch([]) == []
    with pytest.raises(TypeError):
        enc.encode_ordinary_batch("not a list of strings")


def test_threads_release_gil(enc, ref):
    texts = [corpus(n) for n in ("shakespeare.txt", "multilingual.txt", "wiki_ru.txt", "wiki_zh.txt")]
    expected = [ref.encode_ordinary(t) for t in texts]
    errors = []

    def work(i):
        for _ in range(5):
            if enc.encode_ordinary(texts[i % len(texts)]) != expected[i % len(texts)]:
                errors.append(i)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


# -- encode_docs --------------------------------------------------------------


def expected_docs(ref, text, sep=EOT):
    docs = [ref.encode_ordinary(d) for d in text.split(sep)]
    offsets = np.cumsum([0] + [len(d) for d in docs])
    return [t for d in docs for t in d], offsets.tolist()


@pytest.fixture(scope="module")
def docs_text():
    return corpus("owt_valid_100m.txt", 3 << 20)


def check_docs(result, expected):
    tokens, offsets = result
    assert tokens.dtype == np.uint32 and offsets.dtype == np.uint64
    assert tokens.tolist() == expected[0]
    assert offsets.tolist() == expected[1]


def test_encode_docs_inputs(enc, ref, docs_text, tmp_path):
    expected = expected_docs(ref, docs_text)
    raw = docs_text.encode()
    check_docs(enc.encode_docs(docs_text), expected)
    check_docs(enc.encode_docs(raw), expected)
    check_docs(enc.encode_docs(bytearray(raw)), expected)
    check_docs(enc.encode_docs(memoryview(raw)), expected)
    check_docs(enc.encode_docs(np.frombuffer(raw, dtype=np.uint8)), expected)
    check_docs(enc.encode_docs(raw, parallel=False), expected)
    check_docs(enc.encode_docs(docs_text, parallel=False), expected)
    path = tmp_path / "corpus.txt"
    path.write_bytes(raw)
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        check_docs(enc.encode_docs(mm), expected)


def test_encode_docs_separator_and_edges(enc, ref, docs_text):
    check_docs(enc.encode_docs(docs_text, "\n\n"), expected_docs(ref, docs_text, "\n\n"))
    for text in ["", EOT, f"{EOT}{EOT}", f"a{EOT}", f"{EOT}b", "no separator at all"]:
        check_docs(enc.encode_docs(text), expected_docs(ref, text))
        check_docs(enc.encode_docs(text.encode()), expected_docs(ref, text))


def test_encode_docs_errors(enc):
    with pytest.raises(ValueError, match="UTF-8"):
        enc.encode_docs(b"fine" + EOT.encode() + b"\xff\xfe broken")
    with pytest.raises(ValueError, match="UTF-8"):
        enc.encode_docs(b"x" * 1_000_000 + b"\xc3")
    with pytest.raises(ValueError, match="separator"):
        enc.encode_docs("x", "")
    with pytest.raises(TypeError):
        enc.encode_docs(12345)
    with pytest.raises(ValueError, match="contiguous"):
        enc.encode_docs(np.zeros(100, dtype=np.uint8)[::2])


# -- decoding -----------------------------------------------------------------


def test_decode(enc, ref):
    text = corpus("multilingual.txt")
    toks = ref.encode_ordinary(text)
    assert enc.decode(toks) == text
    assert enc.decode(np.array(toks, dtype=np.uint32)) == text
    for dtype in (np.int64, np.int32, np.uint16, np.uint64):
        assert enc.decode(np.array(toks, dtype=dtype)) == text
    assert enc.decode(np.array(toks, dtype=np.uint32)[::2]) == ref.decode(toks[::2])
    with pytest.raises(OverflowError):
        enc.decode(np.array([1, -1], dtype=np.int64))
    assert enc.decode_bytes(toks) == ref.decode_bytes(toks)
    assert enc.decode_tokens_bytes(toks[:500]) == ref.decode_tokens_bytes(toks[:500])
    assert enc.decode([50256]) == EOT


def test_decode_invalid_utf8(enc, ref):
    # Single-byte tokens for bytes that are never valid on their own.
    bad = [ref.encode_single_token(bytes([b])) for b in (0xFF, 0xC3, 0x80)]
    toks = enc.encode("ok ") + bad + enc.encode(" done")
    assert enc.decode(toks) == ref.decode(toks)
    assert enc.decode(toks, errors="ignore") == ref.decode(toks, errors="ignore")
    with pytest.raises(UnicodeDecodeError):
        enc.decode(toks, errors="strict")


def test_decode_invalid_token(enc):
    with pytest.raises(KeyError):
        enc.decode([50257])
    with pytest.raises(KeyError):
        enc.decode_single_token_bytes(10**6)
    with pytest.raises(OverflowError):
        enc.decode([-1])


def test_single_tokens(enc, ref):
    for i in range(enc.n_vocab):
        b = ref.decode_single_token_bytes(i)
        assert enc.decode_single_token_bytes(i) == b
        assert enc.encode_single_token(b) == i
    assert enc.encode_single_token(" the") == 262
    with pytest.raises(KeyError):
        enc.encode_single_token("definitely not one token")


# -- module -------------------------------------------------------------------


def test_module(enc):
    assert turbotoken.get_encoding("r50k_base").encode("hi") == enc.encode("hi")
    assert turbotoken.list_encoding_names() == ["gpt2", "r50k_base", "deepseek_v3"]
    with pytest.raises(ValueError):
        turbotoken.get_encoding("cl100k_base")
    assert pickle.loads(pickle.dumps(enc)).encode("pickled") == enc.encode("pickled")
    assert isinstance(turbotoken.__version__, str)
