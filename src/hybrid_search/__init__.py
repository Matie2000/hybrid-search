"""hybrid-search: BM25 plus vector similarity fused with RRF, standard library only."""

from hybrid_search.bm25 import BM25Index
from hybrid_search.dataset import Benchmark, build_searcher, load_benchmark
from hybrid_search.embedding import Embedder, HashingEmbedder
from hybrid_search.evaluation import (
    Metrics,
    Query,
    evaluate,
    format_table,
    mrr,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from hybrid_search.fusion import reciprocal_rank_fusion
from hybrid_search.hybrid import HybridSearcher, Mode, SearchResult
from hybrid_search.tokenize import tokenize
from hybrid_search.vector import VectorIndex

__version__ = "0.1.0"

__all__ = [
    "BM25Index",
    "Benchmark",
    "Embedder",
    "HashingEmbedder",
    "HybridSearcher",
    "Metrics",
    "Mode",
    "Query",
    "SearchResult",
    "VectorIndex",
    "build_searcher",
    "evaluate",
    "format_table",
    "load_benchmark",
    "mrr",
    "ndcg_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "reciprocal_rank_fusion",
    "tokenize",
]
