import math
from typing import Any

import pytest

from hybrid_search.bm25 import BM25Index

# Tiny corpus used for the hand-computed values (no stop words involved):
#   d1 = "apple banana apple"           length 3
#   d2 = "banana cherry"                length 2
#   d3 = "cherry date elderberry fig"   length 4
# N = 3 documents, avgdl = (3 + 2 + 4) / 3 = 3.0, k1 = 1.5, b = 0.75.


@pytest.fixture
def index() -> BM25Index:
    idx = BM25Index()
    idx.add("d1", "apple banana apple")
    idx.add("d2", "banana cherry")
    idx.add("d3", "cherry date elderberry fig")
    return idx


def test_corpus_statistics(index: BM25Index) -> None:
    assert len(index) == 3
    assert index.avg_doc_length == pytest.approx(3.0)
    assert index.document_frequency("banana") == 2
    assert index.document_frequency("missing") == 0
    assert "d2" in index
    assert "d9" not in index


def test_idf_of_a_rare_term_matches_the_formula(index: BM25Index) -> None:
    # "apple": n = 1 of N = 3  ->  idf = ln((3 - 1 + 0.5) / (1 + 0.5)) = ln(2.5 / 1.5) = ln(5/3)
    assert index.idf("apple") == pytest.approx(math.log(5 / 3))
    assert index.idf("apple") == pytest.approx(0.510826, abs=1e-6)


def test_idf_is_floored_for_common_terms(index: BM25Index) -> None:
    # "banana": n = 2 of N = 3 -> raw idf = ln(1.5 / 2.5) = ln(0.6) < 0, floored to 0.01.
    assert math.log(0.6) < 0
    assert index.idf("banana") == 0.01


def test_idf_of_an_unseen_term_is_finite_and_positive(index: BM25Index) -> None:
    # n = 0: ln((3 + 0.5) / 0.5) = ln(7)
    assert index.idf("zebra") == pytest.approx(math.log(7))


def test_single_term_score_by_hand(index: BM25Index) -> None:
    # Query "apple" matches d1 only: tf = 2, |d1| = 3, avgdl = 3.
    #   length norm = 1 - 0.75 + 0.75 * 3 / 3 = 1.0
    #   tf part     = 2 * (1.5 + 1) / (2 + 1.5 * 1.0) = 5 / 3.5 = 1.428571
    #   score       = 0.510826 * 1.428571 = 0.729751
    results = index.search("apple")
    assert [doc for doc, _ in results] == ["d1"]
    assert results[0][1] == pytest.approx(math.log(5 / 3) * 5 / 3.5)
    assert results[0][1] == pytest.approx(0.729751, abs=1e-6)


def test_floored_term_scores_by_hand_and_shorter_document_wins(index: BM25Index) -> None:
    # Query "banana": idf floored to 0.01. Both d1 and d2 have tf = 1.
    #   d1 (|d|=3): norm = 1.0               -> 0.01 * 2.5 / (1 + 1.5)          = 0.010000
    #   d2 (|d|=2): norm = 0.25 + 0.75*2/3 = 0.75 -> 0.01 * 2.5 / (1 + 1.125)   = 0.011765
    results = dict(index.search("banana"))
    assert results["d1"] == pytest.approx(0.01)
    assert results["d2"] == pytest.approx(0.025 / 2.125)
    assert results["d2"] > results["d1"]


def test_multi_term_score_is_the_sum_of_term_scores(index: BM25Index) -> None:
    # Query "cherry date" on d3 (|d3| = 4, norm = 0.25 + 0.75 * 4 / 3 = 1.25):
    #   cherry: idf 0.01 (floored)     -> 0.01 * 2.5 / (1 + 1.5 * 1.25) = 0.025 / 2.875
    #   date:   idf ln(5/3) = 0.510826 -> 0.510826 * 2.5 / 2.875
    expected = (0.01 * 2.5 + math.log(5 / 3) * 2.5) / 2.875
    results = dict(index.search("cherry date"))
    assert results["d3"] == pytest.approx(expected)
    assert results["d3"] == pytest.approx(0.452892, abs=1e-6)
    assert list(results) == ["d3", "d2"]


def test_only_documents_with_a_query_term_are_returned(index: BM25Index) -> None:
    assert [doc for doc, _ in index.search("apple")] == ["d1"]
    assert index.search("zebra") == []


def test_scoring_only_touches_documents_in_the_postings() -> None:
    class CountingIndex(BM25Index):
        calls = 0

        def _term_score(self, idf: float, tf: int, doc_len: int, avg_len: float) -> float:
            CountingIndex.calls += 1
            return super()._term_score(idf, tf, doc_len, avg_len)

    idx = CountingIndex()
    for i in range(50):
        idx.add(f"filler{i}", f"filler{i} words here")
    idx.add("target", "needle in a haystack")
    idx.search("needle")
    assert CountingIndex.calls == 1


def test_repeated_query_terms_do_not_change_the_score(index: BM25Index) -> None:
    assert index.search("apple") == index.search("apple apple apple")


def test_empty_query_and_empty_index_return_nothing(index: BM25Index) -> None:
    assert index.search("") == []
    assert BM25Index().search("anything") == []


def test_k_limits_results_and_nonpositive_k_returns_nothing(index: BM25Index) -> None:
    assert len(index.search("banana cherry", k=1)) == 1
    assert index.search("banana", k=0) == []
    assert index.search("banana", k=-3) == []


def test_ties_are_broken_by_document_id() -> None:
    idx = BM25Index()
    idx.add("b", "alpha")
    idx.add("a", "alpha")
    idx.add("c", "other words")
    assert [doc for doc, _ in idx.search("alpha")] == ["a", "b"]


def _rank_corpus() -> BM25Index:
    idx = BM25Index()
    for i in range(6):
        idx.add(f"pad{i}", "padding text only")
    return idx


def test_rarer_term_weighs_more_than_a_common_term() -> None:
    idx = _rank_corpus()
    idx.add("has_rare", "rare")
    for i in range(4):
        idx.add(f"has_common{i}", "common")
    idx.add("has_common_too", "common")
    ranked = [doc for doc, _ in idx.search("rare common")]
    assert ranked[0] == "has_rare"


def test_longer_documents_are_penalised() -> None:
    idx = _rank_corpus()
    idx.add("short", "target")
    idx.add("long", "target " + " ".join(f"filler{i}" for i in range(20)))
    results = dict(idx.search("target"))
    assert results["short"] > results["long"]


def test_b_zero_ignores_document_length() -> None:
    idx = BM25Index(b=0.0)
    for i in range(6):
        idx.add(f"pad{i}", "padding text only")
    idx.add("short", "target")
    idx.add("long", "target " + " ".join(f"filler{i}" for i in range(20)))
    results = dict(idx.search("target"))
    assert results["short"] == pytest.approx(results["long"])


def test_term_frequency_saturates() -> None:
    # With b = 0 the score is idf * tf * 2.5 / (tf + 1.5): 1.0, 1.43, 2.17 x idf for tf 1, 2, 10,
    # and it can never exceed idf * (k1 + 1) = 2.5 x idf.
    idx = BM25Index(b=0.0)
    idx.add("tf1", "alpha")
    idx.add("tf2", "alpha alpha")
    idx.add("tf10", " ".join(["alpha"] * 10))
    for i in range(5):
        idx.add(f"pad{i}", "padding words")
    scores = dict(idx.search("alpha"))
    idf = idx.idf("alpha")
    assert scores["tf1"] == pytest.approx(idf * 2.5 / 2.5)
    assert scores["tf2"] == pytest.approx(idf * 5 / 3.5)
    assert scores["tf10"] == pytest.approx(idf * 25 / 11.5)
    assert scores["tf1"] < scores["tf2"] < scores["tf10"] < idf * 2.5
    assert scores["tf2"] - scores["tf1"] > (scores["tf10"] - scores["tf2"]) / 8


def test_k1_zero_ignores_term_frequency() -> None:
    idx = BM25Index(k1=0.0, b=0.0)
    idx.add("once", "alpha")
    idx.add("often", "alpha alpha alpha")
    for i in range(4):
        idx.add(f"pad{i}", "padding words")
    scores = dict(idx.search("alpha"))
    assert scores["once"] == pytest.approx(scores["often"])


def test_stop_words_in_queries_are_ignored(index: BM25Index) -> None:
    assert index.search("the apple") == index.search("apple")


def test_duplicate_add_is_rejected(index: BM25Index) -> None:
    with pytest.raises(ValueError, match="already indexed"):
        index.add("d1", "something else")


def test_remove_unknown_document_raises(index: BM25Index) -> None:
    with pytest.raises(KeyError):
        index.remove("nope")


def test_remove_updates_statistics_and_postings(index: BM25Index) -> None:
    index.remove("d1")
    assert len(index) == 2
    assert "d1" not in index
    assert index.avg_doc_length == pytest.approx(3.0)  # (2 + 4) / 2
    assert index.document_frequency("apple") == 0
    assert index.document_frequency("banana") == 1
    assert index.search("apple") == []


def test_index_after_remove_scores_like_a_fresh_index(index: BM25Index) -> None:
    index.remove("d1")
    fresh = BM25Index()
    fresh.add("d2", "banana cherry")
    fresh.add("d3", "cherry date elderberry fig")
    assert index.search("banana cherry date") == fresh.search("banana cherry date")


def test_remove_then_readd_restores_the_original_scores(index: BM25Index) -> None:
    before = index.search("apple banana cherry")
    index.remove("d2")
    index.add("d2", "banana cherry")
    assert index.search("apple banana cherry") == before


def test_removing_everything_leaves_an_empty_working_index(index: BM25Index) -> None:
    for doc_id in ("d1", "d2", "d3"):
        index.remove(doc_id)
    assert len(index) == 0
    assert index.avg_doc_length == 0.0
    assert index.search("apple") == []
    index.add("x", "apple")
    assert [doc for doc, _ in index.search("apple")] == ["x"]


def test_document_without_indexable_tokens_is_allowed() -> None:
    idx = BM25Index()
    idx.add("empty", "the of and")  # all stop words
    idx.add("full", "content words")
    assert len(idx) == 2
    assert [doc for doc, _ in idx.search("content")] == ["full"]


@pytest.mark.parametrize(
    "kwargs",
    [{"k1": -1.0}, {"b": -0.1}, {"b": 1.1}, {"idf_floor": -1.0}],
)
def test_invalid_parameters_are_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="must be"):
        BM25Index(**kwargs)


def test_custom_tokenizer_is_used() -> None:
    idx = BM25Index(tokenizer=str.split)
    idx.add("a", "Hello world")
    assert idx.search("Hello") != []
    assert idx.search("hello") == []  # no lower-casing in this tokenizer
