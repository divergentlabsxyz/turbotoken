"""turbotoken: a very fast byte-level BPE tokenizer, output-identical to tiktoken.

    >>> import turbotoken
    >>> enc = turbotoken.get_encoding("gpt2")
    >>> enc.encode("Hello world")
    [15496, 995]

``Encoding`` mirrors ``tiktoken.Encoding``. For datasets, ``encode_docs``
encodes a whole ``<|endoftext|>``-separated corpus (``str``, ``bytes`` or an
``mmap``) on all cores and returns numpy arrays.
"""

from ._turbotoken import Encoding, __version__, get_encoding, list_encoding_names

__all__ = ["Encoding", "__version__", "get_encoding", "list_encoding_names"]
