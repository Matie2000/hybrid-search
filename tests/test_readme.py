from pathlib import Path

import pytest

from hybrid_search import build_searcher, evaluate, format_table, load_benchmark

README = Path(__file__).resolve().parents[1] / "README.md"


def test_readme_benchmark_table_matches_current_results() -> None:
    if not README.exists():
        pytest.skip("README.md not available (running from an installed package)")
    benchmark = load_benchmark()
    searcher = build_searcher(benchmark.documents)
    table = format_table(evaluate(searcher, benchmark.queries, benchmark.relevance))
    assert table in README.read_text(encoding="utf-8"), (
        "README benchmark table is stale; regenerate it with `hybrid-search evaluate`:\n" + table
    )
