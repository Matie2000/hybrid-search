"""Brute-force cosine-similarity index."""

import heapq
import math


def normalise(vector: list[float]) -> list[float]:
    """Scale ``vector`` to unit L2 length. The zero vector is returned unchanged."""
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        return list(vector)
    return [x / norm for x in vector]


class VectorIndex:
    """Exact nearest-neighbour search by cosine similarity.

    Vectors are normalised once on insert, so cosine similarity reduces to a plain dot product
    at query time. A search compares the query with every stored vector: **O(n * d)** time for
    ``n`` vectors of dimension ``d``, and O(n * d) memory. That is exact and has no tuning
    knobs; it is comfortable up to tens of thousands of documents. Beyond roughly a million
    vectors, or when latency matters more than perfect recall, switch to an approximate index
    (HNSW, IVF, product quantisation), which trades a little recall for sub-linear search.
    """

    def __init__(self) -> None:
        self._vectors: dict[str, list[float]] = {}
        self._dim: int | None = None

    def __len__(self) -> int:
        return len(self._vectors)

    def __contains__(self, doc_id: object) -> bool:
        return doc_id in self._vectors

    def add(self, doc_id: str, vector: list[float]) -> None:
        """Store ``vector`` under ``doc_id``.

        Raises ``ValueError`` for a duplicate id, an empty vector, or a dimension that differs
        from the vectors already stored.
        """
        if doc_id in self._vectors:
            raise ValueError(f"vector for {doc_id!r} already exists")
        if not vector:
            raise ValueError("vector must not be empty")
        if self._dim is not None and len(vector) != self._dim:
            raise ValueError(f"expected dimension {self._dim}, got {len(vector)}")
        self._dim = len(vector)
        self._vectors[doc_id] = normalise(vector)

    def remove(self, doc_id: str) -> None:
        """Delete a vector. Raises ``KeyError`` if it is unknown."""
        del self._vectors[doc_id]
        if not self._vectors:
            self._dim = None

    def search(
        self, query: list[float], k: int = 10, min_score: float = 0.0
    ) -> list[tuple[str, float]]:
        """Return up to ``k`` ``(doc_id, cosine)`` pairs, best first.

        Documents whose similarity is not greater than ``min_score`` are dropped: a score of
        zero (or below) means "no resemblance", and ranking such documents would only inject
        noise into the fusion step. Ties are broken by ``doc_id``.
        """
        if k <= 0 or not self._vectors:
            return []
        if self._dim is not None and len(query) != self._dim:
            raise ValueError(f"expected dimension {self._dim}, got {len(query)}")
        unit = normalise(query)
        scored = (
            (doc_id, sum(q * v for q, v in zip(unit, vector, strict=True)))
            for doc_id, vector in self._vectors.items()
        )
        candidates = [(doc_id, score) for doc_id, score in scored if score > min_score]
        return heapq.nsmallest(k, candidates, key=lambda item: (-item[1], item[0]))
