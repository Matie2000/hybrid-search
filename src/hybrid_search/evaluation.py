"""Retrieval metrics and a small harness that compares the search modes."""

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from hybrid_search.hybrid import MODES, HybridSearcher

ALL_GROUP = "all"


def recall_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    """Fraction of the relevant documents found in the top ``k`` results.

    ``recall@k = |relevant ∩ top_k| / |relevant|``. Raises ``ValueError`` if nothing is relevant
    (the metric is undefined, and silently returning 0 would hide a broken judgement file).
    """
    if not relevant:
        raise ValueError("relevant set must not be empty")
    found = sum(1 for doc_id in ranked[:k] if doc_id in relevant)
    return found / len(relevant)


def reciprocal_rank(ranked: Sequence[str], relevant: Collection[str]) -> float:
    """``1 / position`` of the first relevant result (1-based), or 0.0 if there is none."""
    for position, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return 1.0 / position
    return 0.0


def mrr(rankings: Sequence[Sequence[str]], relevants: Sequence[Collection[str]]) -> float:
    """Mean reciprocal rank over queries: the average of :func:`reciprocal_rank`."""
    if len(rankings) != len(relevants):
        raise ValueError("need one relevant set per ranking")
    if not rankings:
        return 0.0
    total = sum(reciprocal_rank(r, rel) for r, rel in zip(rankings, relevants, strict=True))
    return total / len(rankings)


def _dcg(gains: Sequence[int]) -> float:
    """Discounted cumulative gain: ``sum (2^gain - 1) / log2(position + 1)``."""
    return sum(
        ((1 << gain) - 1) / math.log2(position + 1) for position, gain in enumerate(gains, 1)
    )


def ndcg_at_k(ranked: Sequence[str], gains: Mapping[str, int], k: int) -> float:
    """Normalised discounted cumulative gain at ``k`` with graded relevance.

    ``gains`` maps doc id to a non-negative integer (0 or absent = irrelevant). The score is
    ``DCG`` of the actual top ``k`` divided by the ``DCG`` of the best possible ordering, so 1.0
    is a perfect ranking and 0.0 means nothing relevant was returned.
    """
    ideal = _dcg(sorted(gains.values(), reverse=True)[:k])
    if ideal == 0.0:
        raise ValueError("at least one document needs a positive gain")
    return _dcg([gains.get(doc_id, 0) for doc_id in ranked[:k]]) / ideal


@dataclass(frozen=True)
class Query:
    """A benchmark query: an id, the group it belongs to and its text."""

    id: str
    group: str
    text: str


@dataclass(frozen=True)
class Metrics:
    """Averages over a set of queries."""

    recall: float
    mrr: float
    ndcg: float


def evaluate(
    searcher: HybridSearcher,
    queries: Sequence[Query],
    relevance: Mapping[str, Mapping[str, int]],
    k: int = 10,
    recall_k: int = 5,
) -> dict[str, dict[str, Metrics]]:
    """Run every query in every mode and average the metrics per group.

    Args:
        searcher: A populated searcher.
        queries: The queries; their ``group`` field defines the groups.
        relevance: ``query id -> {doc id: gain}``. Any positive gain counts as relevant for
            recall and MRR; the gain itself is used by nDCG.
        k: Retrieval depth for MRR and nDCG.
        recall_k: Cut-off for recall.

    Returns:
        ``{mode: {group: Metrics}}``, with an extra group ``"all"`` over every query.
    """
    depth = max(k, recall_k)
    result: dict[str, dict[str, Metrics]] = {}
    for mode in MODES:
        per_query: dict[str, list[tuple[float, float, float]]] = {ALL_GROUP: []}
        for query in queries:
            gains = relevance[query.id]
            relevant = {doc_id for doc_id, gain in gains.items() if gain > 0}
            ranked = [r.doc_id for r in searcher.search(query.text, depth, mode=mode)]
            scores = (
                recall_at_k(ranked, relevant, recall_k),
                reciprocal_rank(ranked[:k], relevant),
                ndcg_at_k(ranked, gains, k),
            )
            per_query.setdefault(query.group, []).append(scores)
            per_query[ALL_GROUP].append(scores)
        result[mode] = {group: _average(rows) for group, rows in per_query.items()}
    return result


def _average(rows: Sequence[tuple[float, float, float]]) -> Metrics:
    n = len(rows)
    return Metrics(
        recall=sum(r[0] for r in rows) / n,
        mrr=sum(r[1] for r in rows) / n,
        ndcg=sum(r[2] for r in rows) / n,
    )


def format_table(
    results: Mapping[str, Mapping[str, Metrics]], k: int = 10, recall_k: int = 5
) -> str:
    """Render ``evaluate`` output as a Markdown table (one row per group and mode)."""
    header = f"| Query group | Mode | Recall@{recall_k} | MRR | nDCG@{k} |"
    lines = [header, "|---|---|---:|---:|---:|"]
    groups = list(next(iter(results.values())))
    groups.sort(key=lambda g: g == ALL_GROUP)  # stable: keeps first-seen order, "all" last
    for group in groups:
        for mode in results:
            m = results[mode][group]
            lines.append(f"| {group} | {mode} | {m.recall:.3f} | {m.mrr:.3f} | {m.ndcg:.3f} |")
    return "\n".join(lines)
