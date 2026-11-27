"""turbotoken: a very fast byte-level BPE tokenizer.

    >>> import turbotoken
    >>> enc = turbotoken.get_encoding("gpt2")
    >>> enc.encode("Hello world")
    [15496, 995]

Encodings: ``"gpt2"`` (= ``"r50k_base"``, identical to tiktoken) and
``"deepseek_v3"`` (identical to Hugging Face ``tokenizers`` with
DeepSeek-V3's tokenizer.json). ``Encoding`` mirrors ``tiktoken.Encoding``.
For datasets, ``encode_docs`` encodes a whole corpus of separator-joined
documents (``str``, ``bytes`` or an ``mmap``) on all cores and returns numpy
arrays.
"""

from ._turbotoken import Encoding, __version__, get_encoding, list_encoding_names

__all__ = ["Encoding", "__version__", "get_encoding", "list_encoding_names"]
