"""The two neural models, run with ONNX Runtime on the CPU."""

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

# Physical cores: these models gain nothing from the second thread of a core.
THREADS = max(1, (os.cpu_count() or 2) // 2)
MODEL_DIR = Path(os.environ.get("NOTHI_MODELS", Path(__file__).parents[1] / ".models"))


class _OnnxModel:
    def __init__(self, folder: str, max_tokens: int, threads: int):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        # The arena keeps the largest batch's memory forever; a laptop needs it back.
        options.enable_cpu_mem_arena = False
        path = MODEL_DIR / folder
        self._session = ort.InferenceSession(
            path / "model_int8.onnx", options, providers=["CPUExecutionProvider"]
        )
        self._inputs = {i.name for i in self._session.get_inputs()}
        self._tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_tokens)
        self._tokenizer.enable_padding(pad_id=1, pad_token="<pad>")

    def _run(self, batch: Sequence) -> tuple[np.ndarray, np.ndarray]:
        encoded = self._tokenizer.encode_batch(list(batch))
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        output = self._session.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0]
        return output, mask


def _by_length(texts: Sequence, size: int):
    """Batch texts of similar length together, because padding costs as much as text."""
    order = sorted(range(len(texts)), key=lambda i: len(str(texts[i])))
    for start in range(0, len(order), size):
        yield order[start : start + size]


class Embedder(_OnnxModel):
    """multilingual-e5-small. It was trained with these prefixes and is worse without."""

    dimensions = 384

    def __init__(self, threads: int = THREADS):
        super().__init__("e5-small", max_tokens=256, threads=threads)

    def query(self, text: str) -> np.ndarray:
        return self._embed([f"query: {text}"])[0]

    def passages(self, texts: Sequence[str], batch: int = 16) -> np.ndarray:
        result = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for rows in _by_length(texts, batch):
            result[rows] = self._embed([f"passage: {texts[i]}" for i in rows])
        return result

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        hidden, mask = self._run(texts)
        weights = mask[..., None]
        mean = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
        return (mean / np.linalg.norm(mean, axis=1, keepdims=True)).astype(np.float32)


class Reranker(_OnnxModel):
    """gte-multilingual-reranker: reads the question and passage together."""

    def __init__(self, threads: int = THREADS):
        super().__init__("gte-reranker", max_tokens=256, threads=threads)

    def score(self, query: str, texts: Sequence[str], batch: int = 2) -> np.ndarray:
        # Small batches are faster on a CPU, because less time goes into padding: ten
        # passages took 1.27 s in batches of five and 1.17 s in batches of two.
        result = np.zeros(len(texts), dtype=np.float32)
        for rows in _by_length(texts, batch):
            logits, _ = self._run([(query, texts[i]) for i in rows])
            result[rows] = logits.reshape(len(rows))
        return result
