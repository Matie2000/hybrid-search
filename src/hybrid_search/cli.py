"""Command line interface: ``hybrid-search index | search | evaluate``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from hybrid_search.dataset import build_searcher, load_benchmark
from hybrid_search.evaluation import evaluate, format_table
from hybrid_search.hybrid import MODES, HybridSearcher, Mode, SearchResult

SUFFIXES = {".txt", ".md"}
SNIPPET_LENGTH = 90


def snippet(text: str, length: int = SNIPPET_LENGTH) -> str:
    """First ``length`` characters of ``text`` on one line, with ``...`` if cut."""
    flat = " ".join(text.split())
    return flat if len(flat) <= length else flat[: length - 3].rstrip() + "..."


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hybrid-search", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="index a folder of .txt/.md files")
    index.add_argument("folder", type=Path, help="folder to scan recursively")
    index.add_argument("-o", "--output", type=Path, required=True, help="index file to write")

    search = commands.add_parser("search", help="query an index file")
    search.add_argument("index_file", type=Path)
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5, help="number of results (default 5)")
    search.add_argument("--mode", choices=MODES, default="hybrid")

    commands.add_parser("evaluate", help="run the bundled benchmark and print a table")
    return parser


def _run_index(folder: Path, output: Path) -> int:
    if not folder.is_dir():
        print(f"error: {folder} is not a directory", file=sys.stderr)
        return 2
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES)
    if not files:
        print(f"error: no .txt or .md files found in {folder}", file=sys.stderr)
        return 1
    searcher = HybridSearcher()
    for path in files:
        searcher.add(path.relative_to(folder).as_posix(), path.read_text(encoding="utf-8"))
    searcher.save(output)
    print(f"indexed {len(searcher)} documents -> {output}")
    return 0


def _format_result(rank: int, result: SearchResult) -> str:
    parts = []
    if result.bm25_rank is not None:
        parts.append(f"bm25 #{result.bm25_rank}")
    if result.vector_rank is not None:
        parts.append(f"vec #{result.vector_rank}")
    detail = ", ".join(parts) if parts else "-"
    return f"{rank:>2}  {result.doc_id:<14} {result.score:.4f}  [{detail}]  {snippet(result.text)}"


def _run_search(index_file: Path, query: str, k: int, mode: Mode) -> int:
    try:
        searcher = HybridSearcher.load(index_file)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    results = searcher.search(query, k, mode=mode)
    if not results:
        print("no results")
        return 0
    for rank, result in enumerate(results, start=1):
        print(_format_result(rank, result))
    return 0


def _run_evaluate() -> int:
    benchmark = load_benchmark()
    searcher = build_searcher(benchmark.documents)
    results = evaluate(searcher, benchmark.queries, benchmark.relevance)
    print(format_table(results))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    args = _build_parser().parse_args(argv)
    if args.command == "index":
        return _run_index(args.folder, args.output)
    if args.command == "search":
        return _run_search(args.index_file, args.query, args.k, args.mode)
    return _run_evaluate()


if __name__ == "__main__":
    sys.exit(main())
