import pytest

from hybrid_search.fusion import reciprocal_rank_fusion


def test_hand_computed_scores() -> None:
    # k = 60. Rankings: R1 = [a, b, c], R2 = [b, c, d]
    #   a: 1/61                    = 0.016393
    #   b: 1/62 (R1 rank 2) + 1/61 (R2 rank 1) = 0.032522
    #   c: 1/63 (R1 rank 3) + 1/62 (R2 rank 2) = 0.032002
    #   d: 1/63 (R2 rank 3)        = 0.015873
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]]))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 62)
    assert fused["d"] == pytest.approx(1 / 63)


def test_order_follows_fused_score() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]])
    assert [doc for doc, _ in fused] == ["b", "c", "a", "d"]


def test_document_missing_from_one_ranking_still_scores() -> None:
    fused = dict(reciprocal_rank_fusion([["a"], ["b"]]))
    assert fused == {"a": pytest.approx(1 / 61), "b": pytest.approx(1 / 61)}


def test_agreement_beats_a_single_first_place() -> None:
    # y is second in both lists; x and z are each first in only one.
    fused = reciprocal_rank_fusion([["x", "y"], ["z", "y"]])
    assert fused[0][0] == "y"
    assert fused[0][1] == pytest.approx(2 / 62)


def test_ties_are_broken_by_document_id() -> None:
    fused = reciprocal_rank_fusion([["b"], ["a"]])
    assert [doc for doc, _ in fused] == ["a", "b"]


def test_weights_scale_each_ranking() -> None:
    fused = dict(reciprocal_rank_fusion([["a"], ["b"]], weights=[2.0, 1.0]))
    assert fused["a"] == pytest.approx(2 / 61)
    assert fused["b"] == pytest.approx(1 / 61)


def test_zero_weight_silences_a_ranking() -> None:
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], weights=[1.0, 0.0])
    assert [doc for doc, _ in fused] == ["a", "b"]
    assert dict(fused)["b"] == pytest.approx(1 / 62)


def test_k_changes_the_damping() -> None:
    # k = 0: rank 1 -> 1, rank 2 -> 1/2.  k = 60: rank 1 -> 1/61, rank 2 -> 1/62.
    sharp = dict(reciprocal_rank_fusion([["a", "b"]], k=0))
    assert sharp["a"] == pytest.approx(1.0)
    assert sharp["b"] == pytest.approx(0.5)
    flat = dict(reciprocal_rank_fusion([["a", "b"]], k=60))
    assert flat["a"] / flat["b"] < sharp["a"] / sharp["b"]


def test_repeated_id_in_one_ranking_counts_once() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "a", "b"]]))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62)


def test_single_ranking_preserves_its_order() -> None:
    fused = reciprocal_rank_fusion([["c", "a", "b"]])
    assert [doc for doc, _ in fused] == ["c", "a", "b"]


def test_empty_inputs() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_mismatched_weights_are_rejected() -> None:
    with pytest.raises(ValueError, match="weights"):
        reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0])


def test_negative_k_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        reciprocal_rank_fusion([["a"]], k=-1)
