"""The DeepSeek-V3 encoding, checked against Hugging Face `tokenizers`.

The reference tokenizer is rebuilt from the vendored vocabulary
(assets/deepseek_v3.bpe) with DeepSeek-V3's pre-tokenizer and decoder, so the
tests never hit the network. Set TURBOTOKEN_DEEPSEEK_TOKENIZER_JSON to the
checkpoint's own tokenizer.json to test against that instead.
"""

import base64
import json
import os
import pickle
import random

import numpy as np
import pytest

import turbotoken

tokenizers = pytest.importorskip("tokenizers")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
BOS = "<｜begin▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"

PRE_TOKENIZER = {
    "type": "Sequence",
    "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": "\\p{N}{1,3}"}, "behavior": "Isolated", "invert": False},
        {"type": "Split", "pattern": {"Regex": "[一-龥぀-ゟ゠-ヿ]+"}, "behavior": "Isolated", "invert": False},
        {
            "type": "Split",
            "pattern": {
                "Regex": "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?"
                "[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
            },
            "behavior": "Isolated",
            "invert": False,
        },
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
    ],
}


def byte_level_alphabet():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def tokenizer_from_asset():
    b2u = byte_level_alphabet()
    vocab, merges, added = {}, [], []
    with open(os.path.join(ROOT, "assets", "deepseek_v3.bpe"), encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            b64, id_, kind = line.split()
            raw = base64.b64decode(b64)
            if kind in ("s", "a"):
                content = raw.decode("utf-8")
                added.append(
                    {"id": int(id_), "content": content, "single_word": False, "lstrip": False, "rstrip": False,
                     "normalized": kind == "a", "special": kind == "s"}
                )
                if int(id_) < 3:
                    vocab[content] = int(id_)
            else:
                vocab["".join(b2u[b] for b in raw)] = int(id_)
                k = int(kind)
                if k:
                    merges.append("".join(b2u[b] for b in raw[:k]) + " " + "".join(b2u[b] for b in raw[k:]))
    t = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": {"type": "Sequence", "normalizers": []},
        "pre_tokenizer": PRE_TOKENIZER,
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                  "vocab": vocab, "merges": merges},
    }
    return tokenizers.Tokenizer.from_str(json.dumps(t))


@pytest.fixture(scope="module")
def hf():
    path = os.environ.get("TURBOTOKEN_DEEPSEEK_TOKENIZER_JSON")
    return tokenizers.Tokenizer.from_file(path) if path else tokenizer_from_asset()


@pytest.fixture(scope="module")
def enc():
    return turbotoken.get_encoding("deepseek_v3")


def hf_ids(hf, text):
    return hf.encode(text, add_special_tokens=False).ids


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
    ("wiki_ar.txt", 2 << 20),
    ("wiki_de.txt", 2 << 20),
    ("wiki_hi.txt", 2 << 20),
    ("wiki_ja.txt", 2 << 20),
    ("wiki_ko.txt", 2 << 20),
    ("wiki_ru.txt", 2 << 20),
    ("wiki_zh.txt", 2 << 20),
    ("code.txt", 2 << 20),
    ("enwik8", 4 << 20),
    ("owt_valid_100m.txt", 4 << 20),
]

# Every class and boundary of the pattern (see tests/deepseek.rs).
ALPHABET = [
    "a", "b", "e", "s", "t", "x", "Z", "Q", "'", "'s", "'t", "'re", "'ll",
    " ", " ", " ", "  ", "\n", "\n", "\n\n", "\r", "\r\n", "\t", "\x0b", "\x0c", " ", "　", " ",
    "\u0085", " ", " ", "0", "7", "42", "123", "9999", "٣", "５", "½", "Ⅻ", "²", ".", ",", "!", "?", "-",
    '"', "(", ")", "<", ">", "#", "_", "/", "\\", "`", "~", "$", "+", "=", "|", "\0", "\x01", "\x1f", "\x7f", "é",
    "ñ", "ß", "ж", "Ж", "α", "Ω", "ع", "한", "中", "文", "日本", "語", "一", "龥", "龦", "㐀", "々", "〇", "あ", "が",
    "ア", "ー", "ゟ", "゠", "ヿ", "ㇰ", "ｱ", "゙", "́", "̀́", "​", "‍",
    "﻿", "", "͸", "\U0010ffff", "😀", "👍🏽", "𝔸", "𐍈", "𠀀", "—", "“", "”", "€", "©", "™",
    "�", "ﬁ", "ǅ", "ʰ", "、", "。", "「", "」", "！", "，", EOS, BOS, "<｜User｜>", "<think>", "<｜",
]


def random_strings(n, seed=1234, max_len=60):
    rng = random.Random(seed)
    runs = [" ", "\n", "\r\n", "　", "a", "é", "中", "ア", "1", ".", "'", "\x01"]
    for _ in range(n):
        mode = rng.randrange(5)
        if mode == 0:
            yield "".join(rng.choice(runs) * rng.randrange(1, 80) for _ in range(rng.randrange(8)))
            continue
        alpha = ALPHABET[:13] if mode == 1 else ALPHABET[13:28] if mode == 2 else ALPHABET
        yield "".join(rng.choice(alpha) for _ in range(rng.randrange(max_len + 1)))


@pytest.mark.parametrize("name,limit", CORPORA)
def test_corpus_matches_hf(enc, hf, name, limit):
    text = corpus(name, limit)
    expected = hf_ids(hf, text)
    assert enc.encode(text, allowed_special="all") == expected
    assert enc.count(text) == len(enc.encode_ordinary(text))
    for start in range(0, min(len(text), 200_000), 20_000):
        piece = text[start : start + 5_000]
        assert enc.encode(piece, allowed_special="all") == hf_ids(hf, piece)
    assert enc.decode(expected) == hf.decode(expected, skip_special_tokens=False)


def test_random_strings(enc, hf):
    for s in random_strings(20000):
        want = hf_ids(hf, s)
        assert enc.encode(s, allowed_special="all") == want, repr(s)
        assert enc.decode(want) == s
    # Batched (the special tokens split out by HF, in a batch).
    texts = list(random_strings(500, seed=7))
    want = [e.ids for e in hf.encode_batch(texts, add_special_tokens=False)]
    assert enc.encode_batch(texts, allowed_special="all") == want


def test_large_input_with_special_tokens(enc, hf):
    # >= 256 KiB goes through the parallel paths.
    parts = list(random_strings(3000, seed=99, max_len=200))
    text = f"{EOS}".join(parts) + "<｜User｜>hi<｜Assistant｜>" + BOS
    assert len(text.encode()) > 256 * 1024
    assert enc.encode(text, allowed_special="all") == hf_ids(hf, text)
    ordinary = enc.encode_ordinary(text)
    assert enc.decode(ordinary) == text
    assert not any(t < 3 or t >= 128000 for t in ordinary)


def test_basic(enc, hf):
    assert (enc.name, enc.n_vocab, enc.max_token_value, enc.eot_token) == ("deepseek_v3", 128815, 128814, 1)
    assert len(enc.special_tokens_set) == 818 and EOS in enc.special_tokens_set
    assert repr(enc) == "<Encoding 'deepseek_v3'>"
    assert enc.encode("") == []
    assert enc.encode_single_token(EOS) == 1
    assert enc.encode_single_token("<｜tool▁sep｜>") == 128814
    assert enc.decode_single_token_bytes(127999) == hf.decode([127999]).encode()
    assert enc.encode_single_token(enc.decode_single_token_bytes(100000)) == 100000
    with pytest.raises(KeyError):
        enc.decode([128815])
    assert pickle.loads(pickle.dumps(enc)).encode("pickled") == enc.encode("pickled")


def test_special_token_rules(enc, hf):
    text = f"{BOS}Hello{EOS}<｜User｜>x"
    with pytest.raises(ValueError, match="disallowed special token"):
        enc.encode(text)
    assert enc.encode(text, allowed_special="all") == hf_ids(hf, text)
    assert enc.encode(text, disallowed_special=()) == enc.encode_ordinary(text)
    only_eos = enc.encode(text, allowed_special={EOS}, disallowed_special=())
    assert 1 in only_eos and 0 not in only_eos
    with pytest.raises(ValueError):
        enc.encode(text, allowed_special={EOS})  # BOS is still disallowed
    with pytest.raises(ValueError):
        enc.encode("plain but forbidden", disallowed_special={"forbidden"})
    assert enc.encode_batch([text], allowed_special="all") == [hf_ids(hf, text)]


def test_encode_docs(enc, hf):
    docs = list(random_strings(4000, seed=5, max_len=80))
    docs = [d.replace(EOS, "") for d in docs]
    data = EOS.join(docs)
    for parallel in (True, False):
        for payload in (data, data.encode()):
            tokens, offsets = enc.encode_docs(payload, parallel=parallel)
            assert tokens.dtype == np.uint32 and len(offsets) == len(docs) + 1
            for i in (0, 1, len(docs) // 2, len(docs) - 1):
                assert tokens[offsets[i] : offsets[i + 1]].tolist() == enc.encode_ordinary(docs[i])
    # == HF on each document (special tokens inside documents are text, so
    # compare those that have none).
    tokens, offsets = enc.encode_docs(data)
    checked = 0
    for i in range(len(docs)):
        if "<｜" not in docs[i] and "<think>" not in docs[i]:
            assert tokens[offsets[i] : offsets[i + 1]].tolist() == hf_ids(hf, docs[i])
            checked += 1
    assert checked > 1000
    with pytest.raises(ValueError):
        enc.encode_docs(b"bad \xff utf8")


def test_every_code_point(enc, hf):
    # End to end over every scalar value: checks turbotoken's Unicode class
    # tables (from regex-syntax) against HF's regex engine (Oniguruma), and
    # the lead-byte fast paths.
    chars = [chr(c) for c in range(0x80, 0x110000) if not 0xD800 <= c < 0xE000]
    rng = random.Random(3)
    shuffled = chars[:]
    rng.shuffle(shuffled)
    mixers = [" ", "a", "1", ".", "\n", "'", "中", "　"]
    for seq in (chars, shuffled):
        for i in range(0, len(seq), 50_000):
            chunk = seq[i : i + 50_000]
            for text in ("".join(chunk), "".join(c + rng.choice(mixers) if rng.random() < 0.3 else c for c in chunk)):
                assert enc.encode_ordinary(text) == hf_ids(hf, text)
