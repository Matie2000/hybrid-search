"""Okapi BM25 keyword ranking, written out from the formula.

The score of document ``d`` for a query ``q`` is the sum over the *distinct* query terms ``t``::

    score(d, q) = sum_t  IDF(t) * tf(t, d) * (k1 + 1)
                                 / ( tf(t, d) + k1 * (1 - b + b * |d| / avgdl) )

Symbols:

* ``tf(t, d)``  how many times term ``t`` occurs in document ``d``.
* ``|d|``       length of ``d`` in tokens; ``avgdl`` is the mean length over the corpus.
* ``k1``        term-frequency saturation. The fraction ``tf*(k1+1)/(tf+k1*...)`` rises with ``tf``
                but is bounded by ``k1 + 1``, so the tenth occurrence adds far less than the
                second. ``k1 = 0`` ignores frequency completely.
* ``b``         length normalisation in ``[0, 1]``. ``b = 1`` fully penalises documents longer
                than average (they match more terms by chance); ``b = 0`` ignores length.
* ``IDF(t)``    rarity of the term: ``ln((N - n + 0.5) / (n + 0.5))`` with ``N`` documents and
                ``n`` of them containing ``t``. The ``0.5`` terms smooth the extremes (``n = 0``
                or ``n = N``). The raw value goes negative when a term is in more than half of
                the documents, which would make *matching* a common word *hurt* a document, so
                it is floored at ``idf_floor`` (a small positive number).
"""

import heapq
import math
from collections import Counter
from collections.abc import Callable
from functools import partial

from hybrid_search.tokenize import tokenize

Tokenizer = Callable[[str], list[str]]


def default_tokenizer() -> Tokenizer:
    """Tokenizer used when none is given: stop words removed, no plural stripping."""
    return partial(tokenize, stop_words=True)


class BM25Index:
    """An inverted index with Okapi BM25 scoring.

    Data structures:

    * ``_postings``: term -> {doc_id: term frequency}. Only documents that contain a term are
      listed, so a query touches only the postings of its own terms.
    * ``_doc_terms``: doc_id -> term counts, kept so ``remove`` knows which postings to edit.
    * ``_doc_len``: doc_id -> number of tokens, plus a running total for ``avgdl``.
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        idf_floor: float = 0.01,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        if k1 < 0:
            raise ValueError("k1 must be non-negative")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0 and 1")
        if idf_floor < 0:
            raise ValueError("idf_floor must be non-negative")
        self.k1 = k1
        self.b = b
        self.idf_floor = idf_floor
        self._tokenizer: Tokenizer = tokenizer if tokenizer is not None else default_tokenizer()
        self._postings: dict[str, dict[str, int]] = {}
        self._doc_terms: dict[str, Counter[str]] = {}
        self._doc_len: dict[str, int] = {}
        self._total_len = 0

    def __len__(self) -> int:
        return len(self._doc_len)

    def __contains__(self, doc_id: object) -> bool:
        return doc_id in self._doc_len

    @property
    def avg_doc_length(self) -> float:
        """Mean document length in tokens (0.0 for an empty index)."""
        if not self._doc_len:
            return 0.0
        return self._total_len / len(self._doc_len)

    def document_frequency(self, term: str) -> int:
        """Number of documents containing ``term``."""
        return len(self._postings.get(term, {}))

    def add(self, doc_id: str, text: str) -> None:
        """Index ``text`` under ``doc_id``. Raises ``ValueError`` if the id already exists."""
        if doc_id in self._doc_len:
            raise ValueError(f"document {doc_id!r} is already indexed")
        counts = Counter(self._tokenizer(text))
        for term, tf in counts.items():
            self._postings.setdefault(term, {})[doc_id] = tf
        self._doc_terms[doc_id] = counts
        length = sum(counts.values())
        self._doc_len[doc_id] = length
        self._total_len += length

    def remove(self, doc_id: str) -> None:
        """Delete a document and its postings. Raises ``KeyError`` if it is unknown."""
        if doc_id not in self._doc_len:
            raise KeyError(doc_id)
        for term in self._doc_terms.pop(doc_id):
            postings = self._postings[term]
            del postings[doc_id]
            if not postings:
                del self._postings[term]
        self._total_len -= self._doc_len.pop(doc_id)

    def idf(self, term: str) -> float:
        """Floored, smoothed inverse document frequency of ``term``."""
        n_docs = len(self._doc_len)
        n_with_term = self.document_frequency(term)
        raw = math.log((n_docs - n_with_term + 0.5) / (n_with_term + 0.5))
        return max(raw, self.idf_floor)

    def _term_score(self, idf: float, tf: int, doc_len: int, avg_len: float) -> float:
        """One term's contribution to one document's score."""
        norm = 1.0 - self.b + self.b * doc_len / avg_len
        return idf * tf * (self.k1 + 1.0) / (tf + self.k1 * norm)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Return the ``k`` best ``(doc_id, score)`` pairs, best first.

        Only documents containing at least one query term are scored. Repeating a word in the
        query does not increase its weight. Ties are broken by ``doc_id`` so results are
        deterministic.
        """
        if k <= 0 or not self._doc_len:
            return []
        avg_len = self.avg_doc_length
        scores: dict[str, float] = {}
        for term in dict.fromkeys(self._tokenizer(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for doc_id, tf in postings.items():
                contribution = self._term_score(idf, tf, self._doc_len[doc_id], avg_len)
                scores[doc_id] = scores.get(doc_id, 0.0) + contribution
        return heapq.nsmallest(k, scores.items(), key=lambda item: (-item[1], item[0]))
