"""Shared loading of the MIRACL Bangla benchmark (human-labelled questions)."""

import os
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from nothi.models import MODEL_DIR, Embedder

DATA = Path(os.environ.get("NOTHI_MIRACL", MODEL_DIR / "miracl-bn"))
CACHE = Path(__file__).parents[1] / ".cache"
QUERIES = 200
SEED = 7


def load(queries: int = QUERIES) -> tuple[list[str], list[tuple[str, set[int]]]]:
    """Return (passages, [(question, rows of the relevant passages)]).

    The dataset lists 100 candidates per question. They are pooled into one corpus, so
    every question is searched against all candidates and not only its own 100.
    """
    texts = {r["_id"]: r["text"] for r in _rows("corpus")}
    questions = {r["_id"]: r["text"] for r in _rows("queries")}
    relevant: dict[str, list[str]] = {}
    for r in _rows("qrels"):
        if r["score"] > 0:
            relevant.setdefault(r["query-id"], []).append(r["corpus-id"])

    chosen = sorted(random.Random(SEED).sample(sorted(relevant), min(queries, len(relevant))))
    wanted = set(chosen)
    row_of: dict[str, int] = {}
    for r in _rows("top_ranked"):
        if r["query-id"] in wanted:
            for cid in r["corpus-ids"]:
                row_of.setdefault(texts[cid], len(row_of))
    return list(row_of), [(questions[q], {row_of[texts[c]] for c in relevant[q]}) for q in chosen]


def _rows(name: str) -> list[dict]:
    return pq.read_table(DATA / f"{name}.parquet").to_pylist()


def vectors(shards: int = 2) -> np.ndarray:
    parts = [np.load(CACHE / f"miracl-{i}of{shards}.npy") for i in range(shards)]
    result = np.zeros((sum(map(len, parts)), parts[0].shape[1]), dtype=np.float32)
    for i, part in enumerate(parts):
        result[i::shards] = part
    return result


def query_vectors(questions: list[tuple[str, set[int]]]) -> np.ndarray:
    path = CACHE / "miracl-queries.npy"
    if not path.exists():
        embedder = Embedder()
        np.save(path, np.stack([embedder.query(q) for q, _ in questions]))
    return np.load(path)
