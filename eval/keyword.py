"""Does Bangla text handling help keyword search? python -m eval.keyword"""

import re
import time

import numpy as np

from nothi.bm25 import BM25
from nothi.text import tokenize

from .miracl import load


def metrics(rankings: list[np.ndarray], relevant: list[set[int]]) -> dict[str, float]:
    """Recall@10 and MRR@10, averaged over questions."""
    recall, mrr = [], []
    for ranking, wanted in zip(rankings, relevant, strict=True):
        top = [int(r) for r in ranking[:10]]
        recall.append(len(wanted.intersection(top)) / len(wanted))
        mrr.append(next((1 / (i + 1) for i, r in enumerate(top) if r in wanted), 0.0))
    return {"recall@10": float(np.mean(recall)), "mrr@10": float(np.mean(mrr))}


VARIANTS = {
    "split on spaces": lambda t: re.split(r"\s+", t.strip()),
    "normalized words": lambda t: tokenize(t, stem=False),
    "normalized + stemmed": tokenize,
}

if __name__ == "__main__":
    passages, questions = load()
    print(f"{len(questions)} questions, {len(passages)} passages")
    for name, tokenizer in VARIANTS.items():
        start = time.perf_counter()
        index = BM25(passages, tokenizer=tokenizer)
        built = time.perf_counter()
        ranked = [np.argsort(-index.scores(q))[:10] for q, _ in questions]
        ms = (time.perf_counter() - built) * 1000 / len(questions)
        result = metrics(ranked, [r for _, r in questions])
        print(
            f"{name:22}",
            {k: round(v, 3) for k, v in result.items()},
            f"build {built - start:.1f}s, {ms:.1f} ms per question",
        )
