import math

import pytest

from hybrid_search import HybridSearcher
from hybrid_search.evaluation import (
    Metrics,
    Query,
    evaluate,
    format_table,
    mrr,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k_by_hand() -> None:
    ranked = ["a", "b", "c", "d"]
    relevant = {"b", "d", "x"}
    assert recall_at_k(ranked, relevant, 2) == pytest.approx(1 / 3)  # only b in top 2
    assert recall_at_k(ranked, relevant, 4) == pytest.approx(2 / 3)  # b and d; x never returned
    assert recall_at_k(ranked, relevant, 1) == 0.0


def test_recall_at_k_larger_than_list() -> None:
    assert recall_at_k(["a"], {"a"}, 10) == 1.0


def test_recall_requires_relevant_documents() -> None:
    with pytest.raises(ValueError, match="empty"):
        recall_at_k(["a"], set(), 5)


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(["a", "b", "c"], {"c"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["a", "b", "c"], {"a", "c"}) == 1.0
    assert reciprocal_rank(["a", "b"], {"z"}) == 0.0
    assert reciprocal_rank([], {"z"}) == 0.0


def test_mrr_is_the_mean_of_reciprocal_ranks() -> None:
    # query 1: first relevant at rank 2 -> 0.5; query 2: none -> 0.  Mean = 0.25.
    assert mrr([["a", "b"], ["c", "d"]], [{"b"}, {"z"}]) == pytest.approx(0.25)


def test_mrr_edge_cases() -> None:
    assert mrr([], []) == 0.0
    with pytest.raises(ValueError, match="one relevant set"):
        mrr([["a"]], [])


def test_ndcg_perfect_ranking_is_one() -> None:
    assert ndcg_at_k(["a", "b", "c"], {"a": 2, "b": 1}, 3) == pytest.approx(1.0)


def test_ndcg_by_hand_for_a_swapped_ranking() -> None:
    # gains a = 2, b = 1; ranking [b, a].
    #   DCG   = (2^1 - 1) / log2(2) + (2^2 - 1) / log2(3) = 1 + 3 / 1.58496 = 2.89279
    #   IDCG  = (2^2 - 1) / log2(2) + (2^1 - 1) / log2(3) = 3 + 1 / 1.58496 = 3.63093
    #   nDCG  = 2.89279 / 3.63093 = 0.79670
    expected = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    assert ndcg_at_k(["b", "a"], {"a": 2, "b": 1}, 10) == pytest.approx(expected)
    assert expected == pytest.approx(0.7967, abs=1e-4)


def test_ndcg_discounts_by_position() -> None:
    # One relevant doc (gain 1) at rank 3: DCG = 1 / log2(4) = 0.5, IDCG = 1.
    assert ndcg_at_k(["x", "y", "a"], {"a": 1}, 10) == pytest.approx(0.5)


def test_ndcg_cuts_off_at_k() -> None:
    assert ndcg_at_k(["x", "a"], {"a": 1}, 1) == 0.0


def test_ndcg_ignores_extra_irrelevant_results() -> None:
    assert ndcg_at_k(["a", "x", "y"], {"a": 1}, 10) == pytest.approx(1.0)


def test_ndcg_requires_a_positive_gain() -> None:
    with pytest.raises(ValueError, match="positive gain"):
        ndcg_at_k(["a"], {"a": 0}, 5)


def _tiny_searcher() -> HybridSearcher:
    searcher = HybridSearcher()
    searcher.add("d1", "apple banana")
    searcher.add("d2", "cherry date")
    searcher.add("d3", "elderberry fig")
    return searcher


QUERIES = [
    Query("q1", "g1", "apple"),
    Query("q2", "g2", "date"),
    Query("q3", "g3", "zzzz"),
]
RELEVANCE = {"q1": {"d1": 1}, "q2": {"d2": 2}, "q3": {"d3": 1}}


def test_evaluate_reports_every_mode_and_group() -> None:
    results = evaluate(_tiny_searcher(), QUERIES, RELEVANCE)
    assert set(results) == {"hybrid", "bm25", "vector"}
    for per_group in results.values():
        assert set(per_group) == {"g1", "g2", "g3", "all"}


def test_evaluate_bm25_values_by_hand() -> None:
    results = evaluate(_tiny_searcher(), QUERIES, RELEVANCE)["bm25"]
    assert results["g1"] == Metrics(recall=1.0, mrr=1.0, ndcg=1.0)
    assert results["g2"] == Metrics(recall=1.0, mrr=1.0, ndcg=1.0)
    assert results["g3"] == Metrics(recall=0.0, mrr=0.0, ndcg=0.0)  # "zzzz" matches nothing
    assert results["all"].recall == pytest.approx(2 / 3)
    assert results["all"].mrr == pytest.approx(2 / 3)


def test_evaluate_respects_recall_cutoff() -> None:
    searcher = HybridSearcher()
    for i in range(5):
        searcher.add(f"d{i}", "shared token")
    searcher.add("target", "shared token extra extra extra extra")
    queries = [Query("q", "g", "shared")]
    relevance = {"q": {"target": 1}}
    shallow = evaluate(searcher, queries, relevance, k=10, recall_k=2)["bm25"]["g"]
    deep = evaluate(searcher, queries, relevance, k=10, recall_k=6)["bm25"]["g"]
    assert shallow.recall == 0.0
    assert deep.recall == 1.0


def test_format_table_layout() -> None:
    results = {
        "hybrid": {"g": Metrics(0.5, 0.25, 0.125), "all": Metrics(1.0, 1.0, 1.0)},
        "bm25": {"g": Metrics(0.0, 0.0, 0.0), "all": Metrics(0.1, 0.2, 0.3)},
    }
    lines = format_table(results).splitlines()
    assert lines[0] == "| Query group | Mode | Recall@5 | MRR | nDCG@10 |"
    assert lines[1] == "|---|---|---:|---:|---:|"
    assert lines[2] == "| g | hybrid | 0.500 | 0.250 | 0.125 |"
    assert lines[3] == "| g | bm25 | 0.000 | 0.000 | 0.000 |"
    assert lines[-1] == "| all | bm25 | 0.100 | 0.200 | 0.300 |"
    assert len(lines) == 6
