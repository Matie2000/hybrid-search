import math

import pytest

from hybrid_search.vector import VectorIndex, normalise


@pytest.fixture
def index() -> VectorIndex:
    idx = VectorIndex()
    idx.add("x", [1.0, 0.0])
    idx.add("y", [0.0, 1.0])
    idx.add("diag", [1.0, 1.0])
    return idx


def test_normalise_gives_unit_length() -> None:
    assert normalise([3.0, 4.0]) == [pytest.approx(0.6), pytest.approx(0.8)]


def test_normalise_leaves_the_zero_vector_alone() -> None:
    assert normalise([0.0, 0.0]) == [0.0, 0.0]


def test_cosine_scores_by_hand(index: VectorIndex) -> None:
    # Query (1, 0): cos with x = 1, with diag = 1/sqrt(2) = 0.7071, with y = 0 (dropped).
    results = index.search([1.0, 0.0])
    assert [doc for doc, _ in results] == ["x", "diag"]
    assert results[0][1] == pytest.approx(1.0)
    assert results[1][1] == pytest.approx(1 / math.sqrt(2))


def test_query_scale_does_not_matter(index: VectorIndex) -> None:
    small = index.search([1.0, 0.2])
    large = index.search([50.0, 10.0])
    assert [d for d, _ in small] == [d for d, _ in large]
    assert [s for _, s in small] == pytest.approx([s for _, s in large])


def test_stored_vectors_are_normalised_on_insert() -> None:
    idx = VectorIndex()
    idx.add("short", [1.0, 0.0])
    idx.add("long", [100.0, 0.0])
    scores = dict(idx.search([1.0, 0.0]))
    assert scores["short"] == pytest.approx(1.0)
    assert scores["long"] == pytest.approx(1.0)


def test_non_positive_similarity_is_dropped_by_default() -> None:
    idx = VectorIndex()
    idx.add("opposite", [-1.0, 0.0])
    idx.add("orthogonal", [0.0, 1.0])
    assert idx.search([1.0, 0.0]) == []


def test_min_score_filters_results(index: VectorIndex) -> None:
    results = index.search([1.0, 0.0], min_score=0.9)
    assert [doc for doc, _ in results] == ["x"]


def test_k_limits_results(index: VectorIndex) -> None:
    assert len(index.search([1.0, 1.0], k=1)) == 1
    assert index.search([1.0, 1.0], k=0) == []


def test_ties_are_broken_by_document_id() -> None:
    idx = VectorIndex()
    idx.add("b", [1.0, 0.0])
    idx.add("a", [1.0, 0.0])
    assert [doc for doc, _ in idx.search([1.0, 0.0])] == ["a", "b"]


def test_zero_query_vector_matches_nothing(index: VectorIndex) -> None:
    assert index.search([0.0, 0.0]) == []


def test_empty_index_returns_nothing() -> None:
    assert VectorIndex().search([1.0, 0.0]) == []


def test_duplicate_id_is_rejected(index: VectorIndex) -> None:
    with pytest.raises(ValueError, match="already exists"):
        index.add("x", [1.0, 0.0])


def test_empty_vector_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        VectorIndex().add("a", [])


def test_dimension_mismatch_is_rejected_on_add_and_search(index: VectorIndex) -> None:
    with pytest.raises(ValueError, match="dimension"):
        index.add("z", [1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="dimension"):
        index.search([1.0, 0.0, 0.0])


def test_remove(index: VectorIndex) -> None:
    index.remove("x")
    assert "x" not in index
    assert len(index) == 2
    assert [doc for doc, _ in index.search([1.0, 0.0])] == ["diag"]


def test_remove_unknown_raises(index: VectorIndex) -> None:
    with pytest.raises(KeyError):
        index.remove("nope")


def test_dimension_resets_when_index_becomes_empty() -> None:
    idx = VectorIndex()
    idx.add("a", [1.0, 0.0])
    idx.remove("a")
    idx.add("b", [1.0, 0.0, 0.0])
    assert len(idx) == 1
