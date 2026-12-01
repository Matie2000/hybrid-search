"""Reciprocal Rank Fusion."""

from collections.abc import Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Merge several ranked lists of document ids into one.

    For each ranking ``i`` that contains document ``d`` at 1-based position ``rank_i(d)``::

        RRF(d) = sum_i  weight_i / (k + rank_i(d))

    A document missing from a ranking simply gets no contribution from it. ``k`` (default 60,
    the value from the original paper) damps the head of each list: with ``k = 60`` rank 1 is
    worth 1/61 and rank 2 is worth 1/62, so a single first place cannot dominate a document
    that is consistently near the top of both lists.

    **Why ranks and not scores.** BM25 scores are unbounded and depend on corpus statistics and
    query length (a 3-term query scores higher than a 1-term one); cosine similarities live in
    [-1, 1] and cluster in a narrow band. The two scales are not comparable, and any fixed
    weighted sum (``a * bm25 + (1 - a) * cosine``) needs per-corpus, per-query normalisation to
    mean anything. Ranks are comparable by construction: "third best" means the same thing in
    every list.

    Args:
        rankings: Lists of doc ids, best first. Within one list a repeated id counts once, at
            its best position.
        k: Damping constant, must be non-negative.
        weights: Optional per-ranking multipliers (default all 1.0). Must match ``rankings``.

    Returns:
        ``(doc_id, fused_score)`` sorted by score descending, ties broken by ``doc_id``.
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must have one entry per ranking")
    fused: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, doc_id in enumerate(dict.fromkeys(ranking), start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + weight / (k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))
