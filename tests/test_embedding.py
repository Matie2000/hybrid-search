import json
import math
import os
import subprocess
import sys

import pytest

from hybrid_search.embedding import Embedder, HashingEmbedder, char_ngrams, stable_hash


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_char_ngrams_are_padded_with_boundary_markers() -> None:
    assert char_ngrams("cat", 3, 3) == ["<ca", "cat", "at>"]


def test_char_ngrams_cover_every_requested_length() -> None:
    assert char_ngrams("ab", 3, 4) == ["<ab", "ab>", "<ab>"]


def test_char_ngrams_of_a_long_word_count() -> None:
    # padded length 9 ("<retention>" is 11) -> n-grams for n = 3, 4, 5: (11-2) + (11-3) + (11-4)
    assert len(char_ngrams("retention", 3, 5)) == 9 + 8 + 7


def test_stable_hash_has_a_pinned_value() -> None:
    # blake2b(digest_size=8) of b"abc"; if this changes, saved vectors would silently change.
    assert stable_hash("abc") == 15617099051652453721


def test_stable_hash_is_deterministic_and_discriminating() -> None:
    assert stable_hash("abc") == stable_hash("abc")
    assert stable_hash("abc") != stable_hash("abd")
    assert 0 <= stable_hash("anything") < 2**64


def test_embedding_has_the_requested_dimension() -> None:
    assert len(HashingEmbedder(dim=64).embed_one("hello world")) == 64
    assert len(HashingEmbedder().embed_one("hello world")) == 256


def test_embedding_is_l2_normalised() -> None:
    vector = HashingEmbedder().embed_one("retention policy for customer data")
    assert math.sqrt(sum(x * x for x in vector)) == pytest.approx(1.0)


def test_text_without_words_gives_the_zero_vector() -> None:
    embedder = HashingEmbedder(dim=32)
    assert embedder.embed_one("") == [0.0] * 32
    assert embedder.embed_one("the and of") == [0.0] * 32  # stop words only
    assert embedder.embed_one("!!! ???") == [0.0] * 32


def test_embedding_is_deterministic_within_a_process() -> None:
    embedder = HashingEmbedder()
    assert embedder.embed_one("canary rollout") == embedder.embed_one("canary rollout")


def test_embedding_is_identical_across_processes_with_different_hash_seeds() -> None:
    text = "certificate renewal inventory ISO-27001"
    script = (
        "import json; from hybrid_search import HashingEmbedder; "
        f"print(json.dumps(HashingEmbedder().embed_one({text!r})))"
    )
    local = HashingEmbedder().embed_one(text)
    for seed in ("1", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        out = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True
        )
        assert json.loads(out.stdout) == local


def test_word_order_does_not_matter() -> None:
    embedder = HashingEmbedder()
    assert embedder.embed_one("alpha beta gamma") == embedder.embed_one("gamma alpha beta")


def test_near_identical_strings_are_closer_than_unrelated_ones() -> None:
    embedder = HashingEmbedder()
    base = embedder.embed_one("certificate renewal")
    typo = embedder.embed_one("cetificate renewel")
    unrelated = embedder.embed_one("parental leave entitlement")
    assert dot(base, typo) > 0.5
    assert dot(base, typo) > dot(base, unrelated) + 0.4


def test_inflections_share_stems() -> None:
    embedder = HashingEmbedder()
    rotating = embedder.embed_one("rotating")
    rotation = embedder.embed_one("rotation")
    kestrel = embedder.embed_one("kestrel")
    assert dot(rotating, rotation) > dot(rotating, kestrel) + 0.2


def test_identical_text_has_cosine_one() -> None:
    embedder = HashingEmbedder()
    vector = embedder.embed_one("shift swap")
    assert dot(vector, vector) == pytest.approx(1.0)


def test_signed_hashing_produces_negative_components() -> None:
    vector = HashingEmbedder().embed_one("a reasonably long sentence about retention policies")
    assert any(x < 0 for x in vector)
    assert any(x > 0 for x in vector)


def test_it_does_not_capture_meaning() -> None:
    # Documented limitation: synonyms with different spelling look unrelated.
    embedder = HashingEmbedder()
    similarity = dot(embedder.embed_one("automobile"), embedder.embed_one("car"))
    assert similarity < 0.2


def test_embed_returns_one_vector_per_text() -> None:
    vectors = HashingEmbedder(dim=16).embed(["one", "two", "three"])
    assert len(vectors) == 3
    assert all(len(v) == 16 for v in vectors)
    assert HashingEmbedder().embed([]) == []


def test_config_round_trip() -> None:
    original = HashingEmbedder(dim=128, min_n=2, max_n=4)
    clone = HashingEmbedder(**original.config())
    assert clone.embed_one("some text") == original.embed_one("some text")


@pytest.mark.parametrize(
    "kwargs",
    [{"dim": 0}, {"dim": -5}, {"min_n": 0}, {"min_n": 4, "max_n": 3}],
)
def test_invalid_parameters_are_rejected(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError, match=r"dim|min_n"):
        HashingEmbedder(**kwargs)


def test_hashing_embedder_satisfies_the_protocol() -> None:
    embedder: Embedder = HashingEmbedder()
    assert len(embedder.embed(["x"])[0]) == 256
