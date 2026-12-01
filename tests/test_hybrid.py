import json
from pathlib import Path

import pytest

from hybrid_search import HashingEmbedder, HybridSearcher

DOCS = {
    "retention": "Customer data retention policy: records are deleted ninety days after exit.",
    "certs": "Certificate renewal happens thirty days before expiry using the renewal inventory.",
    "leave": "Parental leave lasts sixteen weeks and may be split into two periods.",
    "canary": "Canary deployment shifts traffic to the new version in three steps.",
    "code": "Error HAL-4031 means the token lacks the required scope.",
}


class ZeroEmbedder:
    """Embeds everything to the zero vector, so the vector side never returns a hit."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0, 0.0] for _ in texts]


class ExplodingEmbedder:
    """Fails on demand, to check that a failed add leaves no half-indexed document."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("model unavailable")


class TwoDimEmbedder:
    """A custom embedder that is not a HashingEmbedder: a 2-d vector from simple word counts."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(t.lower().count("leave")), float(t.lower().count("data"))] for t in texts]


def make_searcher(**kwargs: float) -> HybridSearcher:
    searcher = HybridSearcher(**kwargs)  # type: ignore[arg-type]
    for doc_id, text in DOCS.items():
        searcher.add(doc_id, text)
    return searcher


def test_exact_term_is_found_by_every_mode() -> None:
    searcher = make_searcher()
    for mode in ("hybrid", "bm25", "vector"):
        assert searcher.search("HAL-4031", k=1, mode=mode)[0].doc_id == "code"


def test_default_mode_is_hybrid() -> None:
    searcher = make_searcher()
    assert searcher.search("certificate renewal") == searcher.search(
        "certificate renewal", mode="hybrid"
    )


def test_bm25_mode_returns_no_vector_fields() -> None:
    result = make_searcher().search("certificate", mode="bm25")[0]
    assert result.bm25_rank == 1
    assert result.bm25_score == result.score
    assert result.vector_rank is None
    assert result.vector_score is None


def test_vector_mode_returns_no_bm25_fields() -> None:
    result = make_searcher().search("certificate", mode="vector")[0]
    assert result.vector_rank == 1
    assert result.vector_score == result.score
    assert result.bm25_rank is None
    assert result.bm25_score is None


def test_vector_mode_survives_a_typo_that_bm25_misses() -> None:
    searcher = make_searcher()
    assert searcher.search("cetificate renewel", mode="bm25") == []
    assert searcher.search("cetificate renewel", mode="vector")[0].doc_id == "certs"


def test_hybrid_results_explain_both_methods() -> None:
    result = make_searcher().search("certificate renewal inventory", k=3)[0]
    assert result.doc_id == "certs"
    assert result.bm25_rank == 1
    assert result.vector_rank == 1
    assert result.bm25_score is not None
    assert result.vector_score is not None
    assert result.score == pytest.approx(2 / 61)  # first in both lists: 1/(60+1) + 1/(60+1)
    assert "renewal" in result.text


def test_hybrid_finds_a_document_only_one_method_ranks() -> None:
    results = make_searcher().search("cetificate renewel", k=3)
    assert results[0].doc_id == "certs"
    assert results[0].bm25_rank is None
    assert results[0].vector_rank == 1
    assert results[0].score == pytest.approx(1 / 61)


def test_hybrid_scores_are_sorted_descending() -> None:
    scores = [r.score for r in make_searcher().search("customer data days", k=5)]
    assert scores == sorted(scores, reverse=True)


def test_hybrid_equals_bm25_order_when_vectors_find_nothing() -> None:
    searcher = HybridSearcher(ZeroEmbedder())
    for doc_id, text in DOCS.items():
        searcher.add(doc_id, text)
    bm25 = [r.doc_id for r in searcher.search("days renewal data", k=5, mode="bm25")]
    hybrid = searcher.search("days renewal data", k=5)
    assert [r.doc_id for r in hybrid] == bm25
    assert all(r.vector_rank is None for r in hybrid)


def test_weights_can_silence_a_method() -> None:
    searcher = make_searcher(vector_weight=0.0)
    results = searcher.search("certificate renewal inventory", k=5)
    bm25_order = [r.doc_id for r in searcher.search("certificate renewal inventory", mode="bm25")]
    assert [r.doc_id for r in results][: len(bm25_order)] == bm25_order


def test_k_limits_results_and_nonpositive_k_is_empty() -> None:
    searcher = make_searcher()
    assert len(searcher.search("days", k=2)) <= 2
    assert searcher.search("days", k=0) == []
    assert searcher.search("days", k=-1, mode="bm25") == []


def test_fusion_uses_a_deeper_pool_than_k() -> None:
    searcher = HybridSearcher(candidate_depth=50)
    for i in range(30):
        searcher.add(f"doc{i:02d}", f"shared term number{i}")
    results = searcher.search("shared", k=3)
    assert len(results) == 3
    assert all(r.bm25_rank is not None and r.bm25_rank <= 30 for r in results)


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown mode"):
        make_searcher().search("x", mode="fuzzy")  # type: ignore[arg-type]


def test_empty_searcher_returns_nothing() -> None:
    for mode in ("hybrid", "bm25", "vector"):
        assert HybridSearcher().search("anything", mode=mode) == []


def test_duplicate_add_is_rejected() -> None:
    searcher = make_searcher()
    with pytest.raises(ValueError, match="already indexed"):
        searcher.add("certs", "new text")
    assert len(searcher) == len(DOCS)


def test_remove_deletes_from_both_indexes() -> None:
    searcher = make_searcher()
    searcher.remove("certs")
    assert "certs" not in searcher
    assert len(searcher) == len(DOCS) - 1
    for mode in ("hybrid", "bm25", "vector"):
        ids = [r.doc_id for r in searcher.search("certificate renewal", k=10, mode=mode)]
        assert "certs" not in ids


def test_remove_unknown_raises() -> None:
    with pytest.raises(KeyError):
        make_searcher().remove("nope")


def test_remove_then_readd_restores_results() -> None:
    searcher = make_searcher()
    before = searcher.search("certificate renewal")
    searcher.remove("certs")
    searcher.add("certs", DOCS["certs"])
    assert searcher.search("certificate renewal") == before


def test_failed_embedding_leaves_nothing_behind() -> None:
    searcher = HybridSearcher(ExplodingEmbedder())
    with pytest.raises(RuntimeError):
        searcher.add("a", "some text")
    assert len(searcher) == 0
    assert searcher.search("text", mode="bm25") == []


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    searcher = make_searcher(k1=1.2, rrf_k=30)
    path = tmp_path / "index.json"
    searcher.save(path)
    loaded = HybridSearcher.load(path)
    assert len(loaded) == len(searcher)
    for query in ("certificate renewal", "HAL-4031", "cetificate renewel", "parental"):
        for mode in ("hybrid", "bm25", "vector"):
            assert loaded.search(query, mode=mode) == searcher.search(query, mode=mode)


def test_save_writes_a_versioned_json_file(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    make_searcher().save(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["format_version"] == 1
    assert payload["embedder"]["type"] == "hashing"
    assert {d["id"] for d in payload["documents"]} == set(DOCS)
    assert not list(tmp_path.glob("*.tmp"))


def test_save_preserves_embedder_configuration(tmp_path: Path) -> None:
    searcher = HybridSearcher(HashingEmbedder(dim=64, min_n=2, max_n=4))
    searcher.add("a", "alpha beta")
    searcher.save(tmp_path / "i.json")
    loaded = HybridSearcher.load(tmp_path / "i.json")
    assert loaded.search("alpha", mode="vector") == searcher.search("alpha", mode="vector")


def test_unicode_text_survives_a_round_trip(tmp_path: Path) -> None:
    searcher = HybridSearcher()
    searcher.add("u", "Zürich café Привіт")
    searcher.save(tmp_path / "i.json")
    assert HybridSearcher.load(tmp_path / "i.json").search("zürich")[0].text == "Zürich café Привіт"


def test_load_rejects_a_different_format_version(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    make_searcher().save(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["format_version"] = 99
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="format version"):
        HybridSearcher.load(path)


def test_load_rejects_files_without_a_version(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    path.write_text(json.dumps({"documents": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="format version"):
        HybridSearcher.load(path)


def test_load_rejects_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    path.write_text("not json {", encoding="utf-8")
    with pytest.raises(ValueError, match="not a valid index file"):
        HybridSearcher.load(path)


def test_custom_embedder_needs_to_be_supplied_on_load(tmp_path: Path) -> None:
    searcher = HybridSearcher(TwoDimEmbedder())
    searcher.add("a", "parental leave policy")
    searcher.add("b", "customer data policy")
    path = tmp_path / "custom.json"
    searcher.save(path)
    with pytest.raises(ValueError, match="custom embedder"):
        HybridSearcher.load(path)
    loaded = HybridSearcher.load(path, embedder=TwoDimEmbedder())
    assert loaded.search("leave", mode="vector")[0].doc_id == "a"
