# hybrid-search

A small document search library written from scratch with nothing but the Python standard library. It ranks documents with Okapi BM25 (keyword matching), ranks them again by vector similarity, and merges the two rankings with Reciprocal Rank Fusion (RRF). It ships with a bundled synthetic benchmark and an evaluation harness (recall@k, MRR, nDCG) so you can see for yourself when each method wins. Every algorithm is implemented by hand and kept short enough to read in one sitting.

## Quick start

Install from a clone (Python 3.11 or newer):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Use it as a library:

```python
from hybrid_search import HybridSearcher

searcher = HybridSearcher()
searcher.add("certs", "TLS certificates are renewed thirty days before expiry.")
searcher.add("leave", "Parental leave lasts sixteen weeks.")
searcher.add("canary", "Deployments are canary by default, shifting traffic in three steps.")

for hit in searcher.search("cetificate renewel", k=2):  # note the typos
    print(hit.doc_id, round(hit.score, 4), hit.bm25_rank, hit.vector_rank)
```

Output:

```text
certs 0.0164 None 1
```

The last two numbers are the BM25 rank and the vector rank. BM25 finds nothing here (neither misspelled word exists in any document), the hashing vectors find the right document by spelling similarity, and the fused result says exactly which method contributed.

From the command line, index a folder of `.txt`/`.md` files, then search it (the output below comes from indexing the 80 bundled documents exported as text files):

```text
$ hybrid-search index notes -o index.json
indexed 80 documents -> index.json

$ hybrid-search search index.json "HAL-4031" -k 3
 1  prod-08.txt    0.0328  [bm25 #1, vec #1]  Halyard returns error code HAL-4031 when a token lacks the required scope and HAL-5002...
 2  faq-06.txt     0.0161  [vec #2]  Open the shift in the app, choose swap and pick a colleague who is qualified for it. Th...
 3  pol-07.txt     0.0159  [vec #3]  Full-time employees receive twenty-eight days of annual leave plus public holidays. Unu...

$ hybrid-search search index.json "annual leave days" -k 3 --mode bm25
 1  pol-07.txt     8.6537  [bm25 #1]  Full-time employees receive twenty-eight days of annual leave plus public holidays. Unu...
 2  pol-06.txt     4.6293  [bm25 #2]  Employees are entitled to sixteen weeks of paid parental leave regardless of gender. Le...
 3  prod-03.txt    3.5630  [bm25 #3]  Tessera is billed per active employee per month, with a minimum of ten seats. The Busin...
```

Columns: rank, document id, score, which methods ranked it (and where), snippet. In the second example the code is the top hit for both methods (fused score 1/61 + 1/61); hits 2 and 3 come from the vector side only and are weak matches, which the low scores show. The scores of the three modes are on different scales and must not be compared with each other.

`hybrid-search evaluate` runs the bundled benchmark (see below).

## How it works

### Tokenizer

Lower-case, Unicode-normalise (NFKC), then split into runs of letters and digits. Runs joined by an internal `-`, `.` or `_` stay together, so `ISO-27001`, `v2.3` and `HAL_4031` are single tokens; the whole token is indexed *and* its parts (`iso-27001`, `iso`, `27001`), so both the exact code and a fragment find it. A built-in stop-word list is applied for the keyword index. Plural stripping exists (`strip_plural`) but is off by default.

### BM25

```text
score(d, q) = sum over distinct query terms t of
              IDF(t) * tf(t,d) * (k1 + 1) / ( tf(t,d) + k1 * (1 - b + b * |d| / avgdl) )

IDF(t) = max( ln( (N - n_t + 0.5) / (n_t + 0.5) ), floor )
```

- `tf(t,d)`: occurrences of term `t` in document `d`; `|d|`: document length in tokens; `avgdl`: average length.
- `k1` (1.5): saturation. The tf part is bounded by `k1 + 1`, so repeating a word gives diminishing returns.
- `b` (0.75): length normalisation. Longer-than-average documents are penalised because they match more terms by chance.
- `N`: number of documents; `n_t`: how many contain `t`. The `0.5` smoothing keeps the logarithm finite. The raw value is negative for terms in more than half the documents, so it is floored at 0.01 (a matching common word never lowers a score).

An inverted index (term -> documents with term frequency) means a query only touches documents that contain at least one of its terms.

### Hashing embedder and vector index

`HashingEmbedder` cuts every word into character 3- to 5-grams (with boundary markers), hashes each n-gram to one of 256 slots using a stable hash (BLAKE2b), adds +1 or -1 to that slot (the sign also comes from the hash, so collisions tend to cancel), and L2-normalises the result. The dot product of two such vectors is their cosine similarity.

**What it is not:** it captures *spelling* similarity (typos, inflections, shared stems), not meaning. `car` and `automobile` look unrelated to it. It is a deterministic, offline stand-in so that the library, the tests and the benchmark run without a model or network. A real sentence-embedding model plugs in through the `Embedder` protocol (next section).

`VectorIndex` compares the query against every stored vector: O(n * d), exact.

### Reciprocal Rank Fusion

```text
RRF(d) = sum over rankings i of  weight_i / (k + rank_i(d))
```

`rank_i(d)` is the 1-based position of `d` in ranking `i` (documents absent from a ranking contribute nothing from it), `k` is a damping constant (60, from the original RRF paper), and `weight_i` defaults to 1. A document that is near the top of both lists beats one that is first in only one list.

## Benchmark

`hybrid-search evaluate` indexes the 80 bundled fictional documents and runs 40 judged queries in three groups: 14 exact-term queries (codes and rare names), 13 misspelled or inflected queries, and 13 ordinary keyword queries. Relevance is graded (2 = answers the query, 1 = clearly related). Recall is measured at 5, MRR and nDCG at 10. Measured with this repository's code:

| Query group | Mode | Recall@5 | MRR | nDCG@10 |
|---|---|---:|---:|---:|
| exact-term | hybrid | 1.000 | 0.964 | 0.959 |
| exact-term | bm25 | 1.000 | 1.000 | 0.985 |
| exact-term | vector | 0.857 | 0.773 | 0.811 |
| misspelled-inflected | hybrid | 0.808 | 0.817 | 0.788 |
| misspelled-inflected | bm25 | 0.385 | 0.346 | 0.330 |
| misspelled-inflected | vector | 0.769 | 0.856 | 0.799 |
| keyword | hybrid | 0.923 | 0.962 | 0.912 |
| keyword | bm25 | 0.962 | 0.910 | 0.917 |
| keyword | vector | 0.885 | 0.962 | 0.898 |
| all | hybrid | 0.912 | 0.916 | 0.888 |
| all | bm25 | 0.787 | 0.758 | 0.750 |
| all | vector | 0.838 | 0.861 | 0.835 |

What the numbers show: BM25 is best on exact terms (it finds every code at rank 1), and the hybrid is slightly behind it there (MRR 0.964 vs 1.000), because the fused list also carries the vector side's weaker opinion. On misspelled and inflected queries BM25 collapses (nDCG 0.330) while the hashing vectors hold up (0.799); the hybrid recovers most of that (0.788) and has the best recall@5 in the group (0.808), but it is marginally behind the pure vector ranking on MRR and nDCG. On ordinary keyword queries all three are close (nDCG 0.898 to 0.917) and BM25 is nominally best. So the hybrid is never the single best method on nDCG in any group, but it stays within about 0.03 of the best one in every group, and it is the best across all 40 queries combined, which matches the "most consistent" expectation rather than "always wins".

**Limits.** The dataset is tiny (80 documents, 40 queries), synthetic and written specifically for this project, with judgements made by the same hands; one query moving a few ranks changes a group average by several hundredths, so small gaps (for example hybrid vs vector on typo queries) are not meaningful. The embedder is not semantic, so the "vector" column measures spelling robustness, not what a real embedding model would do on paraphrases or synonyms. These numbers illustrate behaviour; they are not a benchmark result. A test (`tests/test_readme.py`) fails if this table differs from what `evaluate` produces, so it cannot go stale silently.

## Plugging in a real embedding model

Any object with `embed(texts: list[str]) -> list[list[float]]` works. **This example is untested** (it needs a third-party package that is not a dependency of this project, and the model call is a placeholder):

```python
from hybrid_search import HybridSearcher


class SentenceTransformerEmbedder:
    """UNTESTED EXAMPLE: wraps a hypothetical sentence-embedding model."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # placeholder dependency

        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts)  # placeholder for the real model call
        return [[float(x) for x in vector] for vector in vectors]


searcher = HybridSearcher(SentenceTransformerEmbedder("your-model-name"))
```

When saving an index built with a custom embedder, pass the embedder again to `HybridSearcher.load(path, embedder=...)`; only `HashingEmbedder` configurations are stored in the file.

## Project structure

```text
src/hybrid_search/
  tokenize.py     tokenizer, stop words, plural stripping
  bm25.py         BM25Index (inverted index + Okapi BM25)
  embedding.py    Embedder protocol, HashingEmbedder, stable hash
  vector.py       VectorIndex (brute-force cosine)
  fusion.py       reciprocal_rank_fusion
  hybrid.py       HybridSearcher, SearchResult, save/load
  evaluation.py   recall@k, MRR, nDCG@k, evaluate, table formatting
  dataset.py      loader for the bundled benchmark
  cli.py          hybrid-search command
  data/           documents.json, queries.json (synthetic, fictional)
tests/            pytest suite
.github/workflows/ci.yml
```

## Development

```bash
pip install -e ".[dev]"
pytest -q
ruff check .
ruff format --check .
mypy
```

CI runs the same commands on Python 3.11, 3.12, 3.13 and 3.14.

## Design decisions

- **Rank fusion instead of score mixing.** BM25 scores are unbounded and depend on the corpus and the query length; cosine similarities sit in a narrow band. A weighted sum would need per-query normalisation and tuning that breaks when either side changes. Ranks are comparable by construction, and RRF has one near-universal constant.
- **An inverted index.** Scanning every document for every query is O(corpus size); with postings, a query costs only the size of its terms' postings lists, and the statistics BM25 needs (document frequency, lengths) fall out of the same structure.
- **Brute-force vectors.** Exact, simple, no tuning, and fast enough for thousands of documents. The docstring spells out when an approximate index (HNSW, IVF) becomes necessary.
- **A stable hash.** Python's `hash()` for strings changes per process, which would make saved vectors and tests irreproducible. BLAKE2b is deterministic everywhere, and a test compares embeddings across processes with different `PYTHONHASHSEED` values.
- **JSON persistence.** One human-readable, diff-able file with a format version. It stores documents and settings, not the indexes: loading re-indexes (and re-embeds), which is fine for thousands of documents but slow for large corpora with an expensive model, and the whole file is read into memory. There is no incremental update, no concurrent-writer safety (writes are atomic via a temporary file, but there is no locking), and no migration path between format versions yet.

## Limitations and possible next steps

- The hashing embedder is not semantic; evaluate with a real model before drawing conclusions about vector search.
- Tokenisation is English-oriented (stop words, plural rule); no stemmer or lemmatiser, no CJK segmentation.
- No field weighting (title vs body), phrase queries, or filters.
- The benchmark is small and synthetic; a public retrieval dataset would give meaningful numbers.
- Next steps: store vectors in the index file, an approximate nearest-neighbour index, query-time weight tuning, learned fusion, incremental persistence.

## About

Built by Yaroslav Yefymovych as a learning project. The idea comes from the retrieval layer of an assistant I run in production; this repository shares no code or data with it.
