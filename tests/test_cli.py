from pathlib import Path

import pytest

from hybrid_search.cli import main, snippet


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    docs = tmp_path / "docs"
    (docs / "sub").mkdir(parents=True)
    (docs / "retention.txt").write_text(
        "Customer data retention policy.\nDeleted after ninety days."
    )
    (docs / "sub" / "certs.md").write_text(
        "# Certificates\nRenewal happens thirty days before expiry."
    )
    (docs / "ignored.py").write_text("print('not a document')")
    return docs


def test_index_writes_a_file_and_reports_the_count(
    folder: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "index.json"
    assert main(["index", str(folder), "-o", str(out)]) == 0
    assert out.exists()
    assert "indexed 2 documents" in capsys.readouterr().out


def test_index_uses_relative_posix_paths_as_ids_and_skips_other_files(
    folder: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "index.json"
    main(["index", str(folder), "-o", str(out)])
    capsys.readouterr()
    main(["search", str(out), "renewal", "-k", "5"])
    printed = capsys.readouterr().out
    assert "sub/certs.md" in printed
    assert "ignored.py" not in printed


def test_search_prints_rank_id_score_and_snippet(
    folder: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "index.json"
    main(["index", str(folder), "-o", str(out)])
    capsys.readouterr()
    assert main(["search", str(out), "customer retention"]) == 0
    first_line = capsys.readouterr().out.splitlines()[0]
    assert first_line.split()[0] == "1"
    assert "retention.txt" in first_line
    assert "bm25 #1" in first_line
    assert "vec #1" in first_line
    assert "Customer data retention policy." in first_line


def test_search_mode_option(
    folder: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "index.json"
    main(["index", str(folder), "-o", str(out)])
    capsys.readouterr()
    main(["search", str(out), "retention", "--mode", "bm25"])
    line = capsys.readouterr().out.splitlines()[0]
    assert "bm25 #1" in line
    assert "vec" not in line


def test_search_without_results(
    folder: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "index.json"
    main(["index", str(folder), "-o", str(out)])
    capsys.readouterr()
    assert main(["search", str(out), "zzzzqqqq", "--mode", "bm25"]) == 0
    assert capsys.readouterr().out.strip() == "no results"


def test_search_missing_index_fails_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["search", str(tmp_path / "missing.json"), "x"]) == 1
    assert "error:" in capsys.readouterr().err


def test_index_of_a_missing_folder_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["index", str(tmp_path / "nope"), "-o", str(tmp_path / "i.json")]) == 2
    assert "not a directory" in capsys.readouterr().err


def test_index_of_a_folder_without_documents_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["index", str(empty), "-o", str(tmp_path / "i.json")]) == 1
    assert "no .txt or .md files" in capsys.readouterr().err


def test_invalid_mode_is_rejected_by_argparse(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["search", str(tmp_path / "i.json"), "x", "--mode", "fuzzy"])
    assert exit_info.value.code == 2


def test_command_is_required() -> None:
    with pytest.raises(SystemExit) as exit_info:
        main([])
    assert exit_info.value.code == 2


def test_evaluate_prints_the_benchmark_table(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["evaluate"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0] == "| Query group | Mode | Recall@5 | MRR | nDCG@10 |"
    assert len(lines) == 2 + 4 * 3  # header + separator + (3 groups + "all") x 3 modes
    assert {line.split("|")[2].strip() for line in lines[2:]} == {"hybrid", "bm25", "vector"}


def test_snippet_collapses_whitespace_and_truncates() -> None:
    assert snippet("a  b\n c") == "a b c"
    long = snippet("word " * 100, length=20)
    assert len(long) <= 20
    assert long.endswith("...")
