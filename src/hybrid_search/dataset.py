"""The bundled synthetic benchmark: fictional knowledge-base documents plus judged queries.

Everything in ``data/`` is invented. The company, products, codes and people-free policies do not
refer to any real organisation. Queries fall into three labelled groups:

* ``exact-term``: codes, identifiers and rare names that occur verbatim in the relevant documents.
* ``misspelled-inflected``: the same topics typed with typos or in a different word form.
* ``keyword``: ordinary short keyword queries.

Relevance judgements are graded: 2 means the document directly answers the query, 1 means it is
clearly related or mentions the topic. Every judged document was checked by hand against the text.
"""

import json
from dataclasses import dataclass
from importlib import resources
from typing import Any

from hybrid_search.evaluation import Query
from hybrid_search.hybrid import HybridSearcher


@dataclass(frozen=True)
class Benchmark:
    """Documents, queries and relevance judgements ready for :func:`evaluate`."""

    documents: dict[str, str]
    queries: list[Query]
    relevance: dict[str, dict[str, int]]


def _read_json(name: str) -> Any:
    resource = resources.files("hybrid_search").joinpath("data", name)
    return json.loads(resource.read_text(encoding="utf-8"))


def load_benchmark() -> Benchmark:
    """Load the bundled benchmark from the package data files."""
    documents = {item["id"]: item["text"] for item in _read_json("documents.json")}
    raw_queries = _read_json("queries.json")
    queries = [Query(q["id"], q["group"], q["text"]) for q in raw_queries]
    relevance = {
        q["id"]: {doc: int(gain) for doc, gain in q["relevant"].items()} for q in raw_queries
    }
    return Benchmark(documents, queries, relevance)


def build_searcher(documents: dict[str, str]) -> HybridSearcher:
    """A default-configured searcher containing ``documents``."""
    searcher = HybridSearcher()
    for doc_id, text in documents.items():
        searcher.add(doc_id, text)
    return searcher
