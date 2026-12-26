"""Save reranker scores for the fused top 20: python -m eval.rerank_miracl <shard> <shards>"""

import json
import sys

from nothi.models import Reranker

from .miracl import CACHE, load
from .retrieval import rankings

shard, shards = int(sys.argv[1]), int(sys.argv[2])
passages, questions = load()
fused = rankings(passages, questions)["Both, fused"]
model, result = Reranker(threads=4), {}
for i in range(shard, len(questions), shards):
    rows = [int(r) for r in fused[i][:20]]
    scores = model.score(questions[i][0], [passages[r] for r in rows])
    result[i] = list(zip(rows, map(float, scores), strict=True))
(CACHE / f"rerank-{shard}of{shards}.json").write_text(json.dumps(result))
print(f"shard {shard}: {len(result)} questions")
