"""Embed the benchmark passages once: python -m eval.embed_miracl <shard> <shards>"""

import sys

import numpy as np
import pyarrow as pa

from nothi.models import Embedder

from .miracl import CACHE, load

shard, shards = int(sys.argv[1]), int(sys.argv[2])
passages, _ = load()
total, mine = len(passages), passages[shard::shards]
del passages
pa.default_memory_pool().release_unused()
CACHE.mkdir(exist_ok=True)
np.save(CACHE / f"miracl-{shard}of{shards}.npy", Embedder(threads=4).passages(mine))
print(f"shard {shard}: {len(mine)} of {total} passages")
