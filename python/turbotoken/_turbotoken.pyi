from collections.abc import Collection, Sequence
from typing import Literal, Union

import numpy as np
import numpy.typing as npt

from typing_extensions import Buffer

__version__: str

Special = Union[Literal["all"], Collection[str]]
Tokens = Union[Sequence[int], npt.NDArray[np.integer]]

class Encoding:
    """A byte-level BPE encoding (GPT-2 or DeepSeek-V3). Drop-in for ``tiktoken.Encoding``."""

    @property
    def name(self) -> str: ...
    @property
    def n_vocab(self) -> int:
        """Tokens including special ones: 50257 (GPT-2), 128815 (DeepSeek-V3)."""
    @property
    def max_token_value(self) -> int: ...
    @property
    def eot_token(self) -> int:
        """``<|endoftext|>`` (50256), or DeepSeek's ``<｜end▁of▁sentence｜>`` (1)."""
    @property
    def special_tokens_set(self) -> frozenset[str]: ...
    def encode_ordinary(self, text: str) -> list[int]:
        """Encode ignoring special tokens (``<|endoftext|>`` is ordinary text)."""
    def encode(
        self,
        text: str,
        *,
        allowed_special: Special = ...,
        disallowed_special: Special = "all",
    ) -> list[int]:
        """Encode with tiktoken's special-token rules.

        By default the text may not contain special tokens such as
        ``<|endoftext|>`` (raises ``ValueError``). Pass ``allowed_special="all"``
        to encode them as special tokens (for DeepSeek this equals Hugging
        Face's ``encode(text, add_special_tokens=False)``), or
        ``disallowed_special=()`` to encode them as ordinary text.
        """
    def encode_to_numpy(
        self,
        text: str,
        *,
        allowed_special: Special = ...,
        disallowed_special: Special = "all",
    ) -> npt.NDArray[np.uint32]: ...
    def encode_ordinary_batch(self, text: Sequence[str], *, num_threads: int | None = None) -> list[list[int]]:
        """Encode many texts in parallel. ``num_threads`` is ignored (set ``RAYON_NUM_THREADS``)."""
    def encode_batch(
        self,
        text: Sequence[str],
        *,
        num_threads: int | None = None,
        allowed_special: Special = ...,
        disallowed_special: Special = "all",
    ) -> list[list[int]]: ...
    def encode_docs(
        self,
        data: Union[str, bytes, Buffer],
        separator: str | None = None,
        *,
        parallel: bool = True,
    ) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.uint64]]:
        """Encode a corpus of documents joined by ``separator``, on all cores.

        ``data`` may be ``str``, ``bytes`` or any byte buffer (``mmap.mmap``,
        ``bytearray``, ``memoryview``, numpy ``uint8``), read in place. Documents
        are exactly ``data.split(separator)``; the separator is not encoded.
        It defaults to the end-of-text token (``<|endoftext|>``, or
        ``<｜end▁of▁sentence｜>`` for DeepSeek); other special tokens inside
        documents are ordinary text. Returns ``(tokens, offsets)``: document
        ``i`` is ``tokens[offsets[i]:offsets[i + 1]]``. Raises ``ValueError`` on
        invalid UTF-8.
        """
    def count(self, text: str) -> int:
        """``len(encode_ordinary(text))``, without building the tokens."""
    def decode(self, tokens: Tokens, errors: str = "replace") -> str: ...
    def decode_bytes(self, tokens: Tokens) -> bytes: ...
    def decode_single_token_bytes(self, token: int) -> bytes: ...
    def decode_tokens_bytes(self, tokens: Tokens) -> list[bytes]: ...
    def encode_single_token(self, text_or_bytes: Union[str, bytes]) -> int: ...

def get_encoding(encoding_name: str) -> Encoding:
    """``"gpt2"`` or ``"r50k_base"`` (the same vocabulary), or ``"deepseek_v3"``."""

def list_encoding_names() -> list[str]: ...
