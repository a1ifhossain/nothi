"""Compare search methods on MIRACL Bangla: python -m eval.retrieval

Run eval.embed_miracl first. Reranker scores are slow, so eval.rerank_miracl saves them.
"""

import json

import numpy as np

from nothi.bm25 import BM25
from nothi.search import CANDIDATES, fuse, top

from .keyword import metrics
from .miracl import CACHE, load, query_vectors, vectors


def rankings(passages, questions):
    index, matrix = BM25(passages), vectors()
    words = [top(index.scores(q), CANDIDATES) for q, _ in questions]
    meaning = [top(matrix @ v, CANDIDATES) for v in query_vectors(questions)]
    both = [np.array(fuse(w, m)) for w, m in zip(words, meaning, strict=True)]
    return {"BM25": words, "Embeddings": meaning, "Both, fused": both}


def interval(a: list[np.ndarray], b: list[np.ndarray], relevant, name: str) -> tuple[float, float]:
    """95% bootstrap interval of how much b improves on a, resampling questions."""
    one = [metrics([x], [r])[name] for x, r in zip(a, relevant, strict=True)]
    two = [metrics([x], [r])[name] for x, r in zip(b, relevant, strict=True)]
    gain = np.array(two) - np.array(one)
    rows = np.random.default_rng(0).integers(0, len(gain), (5000, len(gain)))
    low, high = np.percentile(gain[rows].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


if __name__ == "__main__":
    passages, questions = load()
    relevant = [r for _, r in questions]
    methods = rankings(passages, questions)
    parts = sorted(CACHE.glob("rerank-*.json"))
    if parts:
        saved = {int(k): v for p in parts for k, v in json.loads(p.read_text()).items()}
        for depth in (10, 20):
            methods[f"Fused + reranker (top {depth})"] = [
                np.array([r for r, _ in sorted(saved[i][:depth], key=lambda x: -x[1])])
                for i in range(len(questions))
            ]
    # The fusion weight was tuned on the even questions, so only the odd ones count.
    held_out = range(1, len(questions), 2)
    relevant = [relevant[i] for i in held_out]
    methods = {name: [ranked[i] for i in held_out] for name, ranked in methods.items()}
    print(f"{len(relevant)} held-out questions, {len(passages)} passages\n")
    print("| Method | Recall@10 | MRR@10 |\n| --- | --- | --- |")
    for name, ranked in methods.items():
        m = metrics(ranked, relevant)
        print(f"| {name} | {m['recall@10']:.3f} | {m['mrr@10']:.3f} |")
    names = list(methods)
    for a, b in (("BM25", "Both, fused"), ("Embeddings", "Both, fused"), (names[2], names[-1])):
        if a != b:
            for metric in ("recall@10", "mrr@10"):
                low, high = interval(methods[a], methods[b], relevant, metric)
                print(f"{b} vs {a}, {metric}: {low:+.3f} to {high:+.3f}")
