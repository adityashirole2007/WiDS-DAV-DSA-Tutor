"""Task 3: meaning search with embeddings.

Level 1: cosine_similarity            -> how close are two lists of numbers?
Level 2: DenseRetriever.build/search  -> embed every chunk once, then find the closest to the question
Level 3: caching, other models, and combining with BM25 (reciprocal_rank_fusion)
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------------------
# Level 1
# ----------------------------------------------------------------------------
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """cos(angle between a and b) = (a . b) / (|a| * |b|).  1 = same direction, 0 = unrelated.
    Return 0.0 if either vector is all zeros."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("vectors must have the same shape")

    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Divide every row by its length so each row has length 1 (rows of zeros stay zero).
    After this, cosine similarity is just a dot product."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_lengths = np.where(lengths == 0.0, 1.0, lengths)
    return matrix / safe_lengths


# ----------------------------------------------------------------------------
# The embedding model (given)
# ----------------------------------------------------------------------------
class SentenceTransformerEncoder:
    """Turns a list of texts into a (len(texts), dim) numpy array."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str], batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
        return np.asarray(self.model.encode(texts, batch_size=batch_size,
                                            show_progress_bar=show_progress, convert_to_numpy=True))


# ----------------------------------------------------------------------------
# Level 2
# ----------------------------------------------------------------------------
class DenseRetriever:
    name = "dense"

    def __init__(self, chunks, encoder, cache_dir: Path | None = None, query_prefix: str = ""):
        self.chunks = chunks
        self.encoder = encoder
        self.cache_dir = cache_dir
        self.query_prefix = query_prefix  # some models (e.g. bge, e5) want a prefix on queries
        self.matrix = self.build()

    def build(self) -> np.ndarray:
        """Embed the index_text() of every chunk and return the row-normalized matrix.
        (Level 3: load from / save to a cache file so we don't recompute every run.)"""
        cache_path = self._cache_path()
        if cache_path is not None and cache_path.exists():
            matrix = np.load(cache_path, allow_pickle=False)
            if matrix.shape[0] == len(self.chunks):
                return normalize_rows(matrix)

        texts = [chunk.index_text() for chunk in self.chunks]
        if not texts:
            return np.empty((0, 0), dtype=np.float64)

        embedded = np.asarray(
            self.encoder.encode(texts, show_progress=True),
            dtype=np.float64,
        )
        if embedded.ndim != 2 or embedded.shape[0] != len(texts):
            raise ValueError("encoder must return one embedding row per text")

        matrix = normalize_rows(embedded)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, matrix)
        return matrix

    def _cache_path(self) -> Path | None:
        """A cache file name that changes whenever the model or the chunks change."""
        if self.cache_dir is None:
            return None
        h = hashlib.md5()
        h.update(getattr(self.encoder, "model_name", type(self.encoder).__name__).encode())
        for c in self.chunks:
            h.update(c.id.encode())
            h.update(c.index_text().encode())
        return Path(self.cache_dir) / f"{h.hexdigest()[:16]}.npy"

    def search(self, query: str, k: int = 5):
        """Return [(chunk, similarity), ...] for the k most similar chunks, best first."""
        if k <= 0 or not self.chunks:
            return []

        query_embedding = np.asarray(
            self.encoder.encode([self.query_prefix + query]),
            dtype=np.float64,
        )
        if query_embedding.ndim != 2 or query_embedding.shape[0] != 1:
            raise ValueError("encoder must return one embedding row for the query")

        query_vector = normalize_rows(query_embedding)[0]
        if self.matrix.shape[1] != query_vector.shape[0]:
            raise ValueError("query and corpus embedding dimensions do not match")

        similarities = self.matrix @ query_vector
        indices = np.argsort(-similarities, kind="stable")[:min(k, len(self.chunks))]
        return [
            (self.chunks[int(index)], float(similarities[index]))
            for index in indices
        ]


# ----------------------------------------------------------------------------
# Level 3: a first taste of hybrid search (Week 3 goes much further)
# ----------------------------------------------------------------------------
def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Combine several ranked lists of chunk ids into one.

    Each list gives every id it contains a score of 1 / (k + rank), with rank starting at 1.
    An id's final score is the sum over all lists. Return (id, score) sorted best first
    (ties: the id that appeared first in the earliest list wins).
    """
    scores: dict[str, float] = {}
    first_seen: dict[str, tuple[int, int]] = {}

    for ranking_index, ranking in enumerate(rankings):
        seen_in_ranking = set()
        for rank, chunk_id in enumerate(ranking, start=1):
            if chunk_id not in seen_in_ranking:
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
                seen_in_ranking.add(chunk_id)
            if chunk_id not in first_seen:
                first_seen[chunk_id] = (ranking_index, rank)

    return sorted(
        scores.items(),
        key=lambda item: (-item[1], first_seen[item[0]]),
    )


class HybridRetriever:
    """BM25 + dense, merged with reciprocal rank fusion (given; uses your function)."""
    name = "hybrid"

    def __init__(self, bm25_retriever, dense_retriever, depth: int = 30):
        self.a, self.b, self.depth = bm25_retriever, dense_retriever, depth
        self.by_id = {c.id: c for c in bm25_retriever.chunks}

    def search(self, query: str, k: int = 5):
        ra = [c.id for c, _ in self.a.search(query, self.depth)]
        rb = [c.id for c, _ in self.b.search(query, self.depth)]
        return [(self.by_id[cid], s) for cid, s in reciprocal_rank_fusion([ra, rb])[:k]]
