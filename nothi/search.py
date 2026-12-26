"""Find passages: keywords and meaning first, then a slower model that reads closely."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .bm25 import BM25
from .store import Passage

CANDIDATES = 50  # taken from each of the two searches
RERANKED = 10  # read by the reranker, which costs about 0.1 s each on a laptop
# Tuned on 100 MIRACL questions and checked on 100 others; see eval/retrieval.py. With the
# usual k = 60 and equal weights, adding keywords made embeddings slightly worse.
RRF_K = 10
KEYWORD_WEIGHT = 0.5


def top(scores: np.ndarray, count: int) -> np.ndarray:
    """Rows of the highest scores, best first."""
    count = min(count, len(scores))
    if count == 0:
        return np.empty(0, dtype=np.int64)
    rows = np.argpartition(-scores, count - 1)[:count]
    return rows[np.argsort(-scores[rows], kind="stable")]


def fuse(keywords: Sequence[int], meaning: Sequence[int]) -> list[int]:
    """Weighted reciprocal rank fusion: add weight / (k + rank) over the two rankings.

    BM25 scores have no upper limit and cosine similarity sits between 0.7 and 0.9 here, so
    adding the scores themselves would let one of them decide everything. Ranks compare.
    """
    points: dict[int, float] = {}
    for ranking, weight in ((meaning, 1.0), (keywords, KEYWORD_WEIGHT)):
        for position, row in enumerate(ranking):
            points[int(row)] = points.get(int(row), 0.0) + weight / (RRF_K + position + 1)
    return sorted(points, key=lambda row: -points[row])


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


class Index:
    def __init__(self, passages: Sequence[Passage], vectors: np.ndarray, embedder, reranker):
        self.passages = passages
        self.vectors = vectors
        self.keywords = BM25(p.text for p in passages)
        self.embedder = embedder
        self.reranker = reranker

    def candidates(self, question: str, documents: set[int] | None = None) -> list[int]:
        if not self.passages:
            return []
        words = self.keywords.scores(question)
        meaning = self.vectors @ self.embedder.query(question)
        if documents is not None:
            outside = np.array([p.document_id not in documents for p in self.passages])
            words[outside] = 0
            meaning[outside] = -np.inf
        by_word = [r for r in top(words, CANDIDATES) if words[r] > 0]
        by_meaning = [r for r in top(meaning, CANDIDATES) if np.isfinite(meaning[r])]
        return fuse(by_word, by_meaning)

    def search(self, question: str, count: int = 5, documents: set[int] | None = None) -> list[Hit]:
        rows = self.candidates(question, documents)[:RERANKED]
        if not rows:
            return []
        scores = self.reranker.score(question, [self.passages[r].text for r in rows])
        order = np.argsort(-scores)[:count]
        return [Hit(self.passages[rows[i]], float(scores[i])) for i in order]
