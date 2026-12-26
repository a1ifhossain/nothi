"""Fetch the two models (about 490 MB): python -m nothi.download [--benchmark]"""

import sys
from pathlib import Path

import httpx

from .models import MODEL_DIR

HUB = "https://huggingface.co"
E5 = f"{HUB}/Xenova/multilingual-e5-small/resolve/main"
GTE = f"{HUB}/onnx-community/gte-multilingual-reranker-base/resolve/main"
MIRACL = f"{HUB}/datasets/mteb/MIRACLReranking/resolve/main"

MODELS = {
    "e5-small/model_int8.onnx": f"{E5}/onnx/model_int8.onnx",
    "e5-small/tokenizer.json": f"{E5}/tokenizer.json",
    "gte-reranker/model_int8.onnx": f"{GTE}/onnx/model_int8.onnx",
    "gte-reranker/tokenizer.json": f"{GTE}/tokenizer.json",
}
BENCHMARK = {
    f"miracl-bn/{name}.parquet": f"{MIRACL}/bn-{name}/dev-00000-of-00001.parquet"
    for name in ("corpus", "queries", "qrels", "top_ranked")
}


def fetch(url: str, target: Path) -> None:
    """Download to a side file first, so an interrupted run never leaves half a model."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
        response.raise_for_status()
        with partial.open("wb") as file:
            for block in response.iter_bytes(1 << 20):
                file.write(block)
    partial.replace(target)


if __name__ == "__main__":
    wanted = MODELS | (BENCHMARK if "--benchmark" in sys.argv else {})
    for name, url in wanted.items():
        target = MODEL_DIR / name
        if target.exists():
            print(f"have {name}")
            continue
        print(f"get  {name}", flush=True)
        fetch(url, target)
    print(f"Models are in {MODEL_DIR}")
