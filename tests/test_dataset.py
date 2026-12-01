import re
from collections import Counter

from hybrid_search import load_benchmark

BENCHMARK = load_benchmark()


def test_sizes() -> None:
    assert len(BENCHMARK.documents) == 80
    assert len(BENCHMARK.queries) == 40


def test_query_groups() -> None:
    counts = Counter(q.group for q in BENCHMARK.queries)
    assert counts == {"exact-term": 14, "misspelled-inflected": 13, "keyword": 13}


def test_ids_are_unique() -> None:
    ids = [q.id for q in BENCHMARK.queries]
    assert len(ids) == len(set(ids))


def test_documents_are_two_to_four_sentences() -> None:
    for doc_id, text in BENCHMARK.documents.items():
        sentences = len(re.findall(r"[.!?](?:\s|$)", text))
        assert 2 <= sentences <= 4, doc_id


def test_every_query_has_judgements_pointing_at_real_documents() -> None:
    for query in BENCHMARK.queries:
        gains = BENCHMARK.relevance[query.id]
        assert gains, query.id
        assert max(gains.values()) > 0, query.id
        assert set(gains) <= set(BENCHMARK.documents), query.id


def test_exact_term_queries_occur_verbatim_in_every_relevant_document() -> None:
    for query in BENCHMARK.queries:
        if query.group != "exact-term":
            continue
        for doc_id in BENCHMARK.relevance[query.id]:
            assert query.text.lower() in BENCHMARK.documents[doc_id].lower(), (query.id, doc_id)


def test_dataset_mentions_no_real_world_company_names() -> None:
    text = " ".join(BENCHMARK.documents.values()).lower()
    for name in ("google", "microsoft", "amazon", "slack", "salesforce", "oracle"):
        assert name not in text
