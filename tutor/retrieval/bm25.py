"""Task 2: keyword search, built from scratch.

Level 1: tokenize + overlap_score  -> "how many question words appear in this chunk?"
Level 2: BM25                      -> the three common-sense rules, as a formula
Level 3: BM25 with a fast matrix version + tuning k1 and b (see task2 Level 3)
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "of", "to", "in", "on", "for",
    "and", "or", "it", "this", "that", "with", "as", "by", "at", "from", "we", "you", "i",
    "how", "what", "why", "when", "which", "do", "does", "can", "if", "then", "so", "its",
    "there", "their", "these", "those", "will", "would", "should", "into", "than", "not", "but",
    "me", "my", "our", "us", "use", "using",
}


# ----------------------------------------------------------------------------
# Level 1
# ----------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    """Turn text into a list of lowercase word tokens.

    - lowercase everything
    - a token is a run of letters/digits (regex [a-z0-9]+); everything else separates tokens
    - drop tokens that are in STOPWORDS
    tokenize("What is the Fenwick tree? O(log n)!") -> ["fenwick", "tree", "o", "log", "n"]
    """
    return [
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if token not in STOPWORDS
    ]


def overlap_score(query_tokens: list[str], doc_tokens: list[str]) -> int:
    """The simplest possible search score: how many DISTINCT query words appear in the doc."""
    return len(set(query_tokens).intersection(doc_tokens))


# ----------------------------------------------------------------------------
# Level 2
# ----------------------------------------------------------------------------
class BM25:
    """BM25 scoring over a list of tokenized documents.

    For a query q and a document d:
        score(q, d) = sum over each query token t of   idf(t) * tf_part(t, d)

        idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))       # rule 1: rare words matter more
        tf_part     = tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avgdl))
                      # rule 2: repeats help, but less and less  (controlled by k1)
                      # rule 3: long documents don't win just by being long (controlled by b)
    where
        N      = number of documents
        df(t)  = number of documents containing t at least once
        tf     = how many times t occurs in d
        avgdl  = average document length (in tokens)
    A query token that appears twice in the query counts twice.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b

    def fit(self, docs_tokens: list[list[str]]) -> "BM25":
        """Precompute everything that does not depend on the query."""
        self.N = len(docs_tokens)
        self.doc_lens = np.array([len(tokens) for tokens in docs_tokens], dtype=np.float64)
        self.avgdl = float(np.mean(self.doc_lens)) if self.N else 0.0
        self.tfs = [Counter(tokens) for tokens in docs_tokens]

        self.df = {}
        for counts in self.tfs:
            for token in counts:
                self.df[token] = self.df.get(token, 0) + 1
        self.idf = {token: self._idf(df) for token, df in self.df.items()}

        inverted: dict[str, list[tuple[int, int]]] = {}
        for index, counts in enumerate(self.tfs):
            for token, tf in counts.items():
                inverted.setdefault(token, []).append((index, tf))
        self.inverted_index = {
            token: (
                np.array([item[0] for item in postings], dtype=np.int64),
                np.array([item[1] for item in postings], dtype=np.float64),
            )
            for token, postings in inverted.items()
        }
        return self

    def _idf(self, df: int) -> float:
        if not hasattr(self, "N"):
            raise RuntimeError("BM25 must be fitted before calculating IDF")
        return math.log(1 + (self.N - df + 0.5) / (df + 0.5))

    def score(self, query_tokens: list[str]) -> np.ndarray:
        """Return an array of length N with the BM25 score of every document."""
        scores = np.zeros(self.N, dtype=np.float64)
        if self.N == 0:
            return scores

        for token in query_tokens:
            postings = self.inverted_index.get(token)
            if postings is None:
                continue

            indices, tfs = postings
            lengths = self.doc_lens[indices]
            length_factor = (
                1.0 - self.b + self.b * lengths / self.avgdl
                if self.avgdl > 0
                else 1.0 - self.b
            )
            tf_parts = (
                tfs * (self.k1 + 1.0)
                / (tfs + self.k1 * length_factor)
            )
            scores[indices] += self.idf[token] * tf_parts
        return scores

    def top_k(self, query_tokens: list[str], k: int = 5) -> list[tuple[int, float]]:
        """Indices and scores of the k best documents, best first (ties: lower index first)."""
        if k <= 0:
            return []
        scores = self.score(query_tokens)
        indices = sorted(range(self.N), key=lambda index: (-float(scores[index]), index))
        return [(index, float(scores[index])) for index in indices[:k]]


# ----------------------------------------------------------------------------
# Wrapper used by the rest of the project (given)
# ----------------------------------------------------------------------------
class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.bm25 = BM25(k1, b).fit([tokenize(c.index_text()) for c in chunks])

    def search(self, query: str, k: int = 5):
        """Return [(chunk, score), ...] best first."""
        return [(self.chunks[i], s) for i, s in self.bm25.top_k(tokenize(query), k)]
