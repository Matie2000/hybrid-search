import unicodedata

import pytest

from hybrid_search.tokenize import STOP_WORDS, strip_plural, tokenize


def test_lowercases_and_splits_on_whitespace() -> None:
    assert tokenize("Hello Big WORLD") == ["hello", "big", "world"]


def test_punctuation_is_dropped() -> None:
    assert tokenize("Hello, world! (really?)") == ["hello", "world", "really"]


def test_empty_and_punctuation_only_input() -> None:
    assert tokenize("") == []
    assert tokenize("... --- !!!") == []


def test_hyphenated_code_is_kept_whole_and_split_into_parts() -> None:
    assert tokenize("ISO-27001") == ["iso-27001", "iso", "27001"]


def test_version_number_is_kept_whole() -> None:
    assert tokenize("Tessera v2.3") == ["tessera", "v2.3", "v2", "3"]


def test_underscore_joins_like_a_hyphen() -> None:
    assert tokenize("HAL_4031") == ["hal_4031", "hal", "4031"]


def test_trailing_full_stop_is_not_absorbed_into_a_code() -> None:
    assert tokenize("We shipped v2.3.") == ["we", "shipped", "v2.3", "v2", "3"]


def test_leading_and_trailing_connectors_are_ignored() -> None:
    assert tokenize("-foo- ._bar_.") == ["foo", "bar"]


def test_double_connector_splits_the_token() -> None:
    assert tokenize("a--b") == ["a", "b"]


def test_apostrophe_splits_words() -> None:
    assert tokenize("don't") == ["don", "t"]


def test_unicode_letters_are_words() -> None:
    assert tokenize("Café Zürich naïve") == ["café", "zürich", "naïve"]


def test_non_latin_scripts_are_words() -> None:
    assert tokenize("Привіт світе") == ["привіт", "світе"]


def test_composed_and_decomposed_forms_give_the_same_tokens() -> None:
    composed = unicodedata.normalize("NFC", "café")
    decomposed = unicodedata.normalize("NFD", "café")
    assert composed != decomposed
    assert tokenize(composed) == tokenize(decomposed)


def test_duplicates_and_order_are_preserved() -> None:
    assert tokenize("to be or not to be") == ["to", "be", "or", "not", "to", "be"]


def test_stop_words_kept_by_default() -> None:
    assert "the" in tokenize("the cat")


def test_stop_words_removed_on_request() -> None:
    assert tokenize("the cat and the hat", stop_words=True) == ["cat", "hat"]


def test_stop_word_parts_of_a_compound_are_dropped_but_compound_stays() -> None:
    tokens = tokenize("state-of-the-art", stop_words=True)
    assert tokens == ["state-of-the-art", "state", "art"]


def test_stop_word_list_is_small_and_lowercase() -> None:
    assert 30 <= len(STOP_WORDS) <= 100
    assert all(word == word.lower() for word in STOP_WORDS)


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("policies", "policy"),
        ("boxes", "box"),
        ("classes", "class"),
        ("matches", "match"),
        ("cats", "cat"),
        ("status", "status"),
        ("analysis", "analysis"),
        ("glass", "glass"),
        ("bus", "bus"),
        ("v2s", "v2s"),
        ("iso-27001s", "iso-27001s"),
        ("run", "run"),
    ],
)
def test_strip_plural_rules(word: str, expected: str) -> None:
    assert strip_plural(word) == expected


def test_plurals_option_applies_to_every_token() -> None:
    assert tokenize("Retention policies", plurals=True) == ["retention", "policy"]


def test_plurals_are_not_stripped_by_default() -> None:
    assert tokenize("Retention policies") == ["retention", "policies"]
