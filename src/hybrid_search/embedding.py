"""Text embedders: the plug-in protocol and a deterministic, offline hashing implementation."""

import hashlib
import math
from typing import Protocol

from hybrid_search.tokenize import tokenize


class Embedder(Protocol):
    """Anything that turns texts into fixed-size float vectors.

    A real sentence-embedding model plugs in here: implement ``embed`` and pass the object to
    :class:`hybrid_search.HybridSearcher`. Vectors need not be normalised (the vector index
    normalises on insert) but every vector from one embedder must have the same length.
    """

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per input text, in the same order."""
        ...


def stable_hash(text: str) -> int:
    """64-bit hash of ``text`` that is identical across processes and machines.

    Python's built-in ``hash()`` for strings is randomised per process (``PYTHONHASHSEED``), so
    vectors built with it could not be saved and reloaded. BLAKE2b from :mod:`hashlib` is
    specified, fast enough, and needs no key.
    """
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def char_ngrams(word: str, min_n: int, max_n: int) -> list[str]:
    """Character n-grams of ``word`` padded with ``<`` and ``>`` boundary markers.

    ``char_ngrams("cat", 3, 3)`` gives ``["<ca", "cat", "at>"]``. The markers let a prefix or
    suffix (``<ret``, ``ion>``) count as different from the same letters mid-word.
    """
    padded = f"<{word}>"
    grams: list[str] = []
    for n in range(min_n, max_n + 1):
        grams.extend(padded[i : i + n] for i in range(len(padded) - n + 1))
    return grams


class HashingEmbedder:
    """Feature-hashing embedder over character n-grams.

    **What it is.** Every word is cut into overlapping character 3- to 5-grams. Each n-gram is
    hashed to one of ``dim`` slots and adds ``+1`` or ``-1`` there (the sign also comes from the
    hash, so unrelated n-grams that collide tend to cancel instead of piling up). The vector is
    then scaled to unit length (L2 normalisation), so a dot product between two embeddings is
    their cosine similarity.

    **What it is not.** It captures *spelling* similarity: typos, inflections and shared word
    stems (``"rotation"`` and ``"rotating"`` share ``<ro``, ``rot``, ``ota`` ...). It has no idea
    what words *mean*, so ``"car"`` and ``"automobile"`` are unrelated to it. It is a stand-in
    that lets the library, the tests and the benchmark run offline, deterministically and
    without a model; a real embedding model plugs in through the :class:`Embedder` protocol.
    """

    def __init__(self, dim: int = 256, min_n: int = 3, max_n: int = 5) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        if not 1 <= min_n <= max_n:
            raise ValueError("need 1 <= min_n <= max_n")
        self.dim = dim
        self.min_n = min_n
        self.max_n = max_n

    def config(self) -> dict[str, int]:
        """Constructor arguments, so an index file can rebuild an identical embedder."""
        return {"dim": self.dim, "min_n": self.min_n, "max_n": self.max_n}

    def embed_one(self, text: str) -> list[float]:
        """Embed a single text. Text without any word yields the zero vector."""
        vector = [0.0] * self.dim
        for word in tokenize(text, stop_words=True):
            for gram in char_ngrams(word, self.min_n, self.max_n):
                h = stable_hash(gram)
                slot = h % self.dim
                sign = 1.0 if (h >> 63) & 1 else -1.0  # top bit: independent of the slot
                vector[slot] += sign
        norm = math.sqrt(sum(x * x for x in vector))
        if norm == 0.0:
            return vector
        return [x / norm for x in vector]

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed each text; see :meth:`embed_one`."""
        return [self.embed_one(text) for text in texts]
