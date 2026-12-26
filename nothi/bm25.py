"""BM25 over an in-memory inverted index."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable

import numpy as np

from .text import tokenize


class BM25:
    def __init__(
        self,
        texts: Iterable[str],
        k1: float = 1.2,
        b: float = 0.75,
        tokenizer: Callable[[str], list[str]] = tokenize,
    ):
        self.tokenizer = tokenizer
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for row, text in enumerate(texts):
            counts = Counter(tokenizer(text))
            lengths.append(sum(counts.values()))
            for term, count in counts.items():
                postings[term].append((row, count))

        self.size = len(lengths)
        length = np.asarray(lengths, dtype=np.float32)
        norm = k1 * (1 - b + b * length / max(float(length.mean()) if self.size else 1.0, 1.0))
        # Each term's contribution is fixed once the corpus is known, so it is computed
        # here and a query only has to add up a few arrays.
        self._weights: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for term, rows in postings.items():
            ids = np.fromiter((r for r, _ in rows), dtype=np.int64)
            tf = np.fromiter((c for _, c in rows), dtype=np.float32)
            idf = np.log(1 + (self.size - len(ids) + 0.5) / (len(ids) + 0.5))
            self._weights[term] = ids, idf * tf * (k1 + 1) / (tf + norm[ids])

    def scores(self, query: str) -> np.ndarray:
        total = np.zeros(self.size, dtype=np.float32)
        for term in set(self.tokenizer(query)):
            if term in self._weights:
                ids, weights = self._weights[term]
                total[ids] += weights
        return total
