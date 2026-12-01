"""The hybrid searcher: BM25 + vector similarity merged with Reciprocal Rank Fusion."""

import json
import os
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal, get_args

from hybrid_search.bm25 import BM25Index
from hybrid_search.embedding import Embedder, HashingEmbedder
from hybrid_search.fusion import reciprocal_rank_fusion
from hybrid_search.tokenize import tokenize
from hybrid_search.vector import VectorIndex

FORMAT_VERSION = 1

Mode = Literal["hybrid", "bm25", "vector"]
MODES: tuple[Mode, ...] = get_args(Mode)


@dataclass(frozen=True)
class SearchResult:
    """One search hit with enough detail to explain why it ranked where it did.

    ``score`` is the number the results are sorted by: the fused RRF score in hybrid mode, the
    BM25 score in ``bm25`` mode and the cosine similarity in ``vector`` mode. The per-method
    fields are ``None`` when that method did not rank the document (or was not used).
    Ranks are 1-based.
    """

    doc_id: str
    score: float
    text: str
    bm25_rank: int | None = None
    bm25_score: float | None = None
    vector_rank: int | None = None
    vector_score: float | None = None


class HybridSearcher:
    """Owns a :class:`BM25Index` and a :class:`VectorIndex` and keeps them in sync.

    Args:
        embedder: Any :class:`Embedder`. Defaults to :class:`HashingEmbedder`.
        k1, b: BM25 parameters.
        rrf_k: RRF damping constant.
        bm25_weight, vector_weight: RRF weights of the two rankings.
        candidate_depth: How many results each method contributes to the fusion. Fusing only
            the top ``k`` of each list would throw away documents that one method ranks 7th and
            the other 8th; a deeper pool (default 100) avoids that at little cost.
        stop_words, plurals: Tokenizer options for the keyword index.
    """

    def __init__(
        self,
        embedder: Embedder | None = None,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
        candidate_depth: int = 100,
        stop_words: bool = True,
        plurals: bool = False,
    ) -> None:
        self._embedder: Embedder = embedder if embedder is not None else HashingEmbedder()
        self._settings: dict[str, Any] = {
            "k1": k1,
            "b": b,
            "rrf_k": rrf_k,
            "bm25_weight": bm25_weight,
            "vector_weight": vector_weight,
            "candidate_depth": candidate_depth,
            "stop_words": stop_words,
            "plurals": plurals,
        }
        tokenizer = partial(tokenize, stop_words=stop_words, plurals=plurals)
        self._bm25 = BM25Index(k1=k1, b=b, tokenizer=tokenizer)
        self._vectors = VectorIndex()
        self._texts: dict[str, str] = {}

    def __len__(self) -> int:
        return len(self._texts)

    def __contains__(self, doc_id: object) -> bool:
        return doc_id in self._texts

    def add(self, doc_id: str, text: str) -> None:
        """Index a document in both indexes. Raises ``ValueError`` on a duplicate id."""
        if doc_id in self._texts:
            raise ValueError(f"document {doc_id!r} is already indexed")
        vector = self._embedder.embed([text])[0]  # embed first: if it fails nothing changed
        self._bm25.add(doc_id, text)
        self._vectors.add(doc_id, vector)
        self._texts[doc_id] = text

    def remove(self, doc_id: str) -> None:
        """Remove a document from both indexes. Raises ``KeyError`` if it is unknown."""
        if doc_id not in self._texts:
            raise KeyError(doc_id)
        self._bm25.remove(doc_id)
        self._vectors.remove(doc_id)
        del self._texts[doc_id]

    def search(self, query: str, k: int = 10, mode: Mode = "hybrid") -> list[SearchResult]:
        """Return up to ``k`` results, best first.

        ``mode="bm25"`` and ``mode="vector"`` use one method alone; ``mode="hybrid"`` ranks
        both and fuses the rankings with RRF.
        """
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        if k <= 0:
            return []
        if mode == "bm25":
            hits = self._bm25.search(query, k)
            return [self._single(d, s, bm25_rank=r) for r, (d, s) in enumerate(hits, 1)]
        if mode == "vector":
            hits = self._vector_search(query, k)
            return [self._single(d, s, vector_rank=r) for r, (d, s) in enumerate(hits, 1)]
        return self._hybrid(query, k)

    def _vector_search(self, query: str, k: int) -> list[tuple[str, float]]:
        query_vector = self._embedder.embed([query])[0]
        return self._vectors.search(query_vector, k)

    def _single(
        self, doc_id: str, score: float, *, bm25_rank: int | None = None,
        vector_rank: int | None = None,
    ) -> SearchResult:  # fmt: skip
        """Build a result for a single-method search."""
        return SearchResult(
            doc_id=doc_id,
            score=score,
            text=self._texts[doc_id],
            bm25_rank=bm25_rank,
            bm25_score=score if bm25_rank is not None else None,
            vector_rank=vector_rank,
            vector_score=score if vector_rank is not None else None,
        )

    def _hybrid(self, query: str, k: int) -> list[SearchResult]:
        depth = max(k, self._settings["candidate_depth"])
        bm25_hits = self._bm25.search(query, depth)
        vector_hits = self._vector_search(query, depth)
        fused = reciprocal_rank_fusion(
            [[d for d, _ in bm25_hits], [d for d, _ in vector_hits]],
            k=self._settings["rrf_k"],
            weights=[self._settings["bm25_weight"], self._settings["vector_weight"]],
        )
        bm25_info = {d: (rank, s) for rank, (d, s) in enumerate(bm25_hits, 1)}
        vector_info = {d: (rank, s) for rank, (d, s) in enumerate(vector_hits, 1)}
        results: list[SearchResult] = []
        for doc_id, score in fused[:k]:
            bm25_rank, bm25_score = bm25_info.get(doc_id, (None, None))
            vector_rank, vector_score = vector_info.get(doc_id, (None, None))
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    score=score,
                    text=self._texts[doc_id],
                    bm25_rank=bm25_rank,
                    bm25_score=bm25_score,
                    vector_rank=vector_rank,
                    vector_score=vector_score,
                )
            )
        return results

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the corpus and settings to one JSON file (see ``FORMAT_VERSION``).

        Only the documents and settings are stored; both indexes are rebuilt on load. That keeps
        the file small and human-readable but costs a re-index (and re-embedding) at startup.
        The embedder is stored only if it is a :class:`HashingEmbedder`; otherwise pass it to
        :meth:`load`.
        """
        embedder = self._embedder
        payload = {
            "format_version": FORMAT_VERSION,
            "settings": self._settings,
            "embedder": (
                {"type": "hashing", **embedder.config()}
                if isinstance(embedder, HashingEmbedder)
                else None
            ),
            "documents": [{"id": d, "text": t} for d, t in self._texts.items()],
        }
        target = Path(path)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)  # atomic: a crash never leaves a half-written index

    @classmethod
    def load(
        cls, path: str | os.PathLike[str], embedder: Embedder | None = None
    ) -> "HybridSearcher":
        """Rebuild a searcher saved with :meth:`save`.

        Raises ``ValueError`` if the file's format version is not ``FORMAT_VERSION``, if the
        file is not valid, or if it needs an embedder that was not supplied.
        """
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"{path} is not a valid index file: {error}") from error
        version = payload.get("format_version") if isinstance(payload, dict) else None
        if version != FORMAT_VERSION:
            raise ValueError(
                f"unsupported index format version {version!r}; expected {FORMAT_VERSION}"
            )
        if embedder is None:
            stored = payload.get("embedder")
            if stored is None or stored.get("type") != "hashing":
                raise ValueError("this index was built with a custom embedder; pass it to load()")
            embedder = HashingEmbedder(stored["dim"], stored["min_n"], stored["max_n"])
        searcher = cls(embedder, **payload["settings"])
        for document in payload["documents"]:
            searcher.add(document["id"], document["text"])
        return searcher
