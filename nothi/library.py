"""The application: documents go in, answers with page numbers come out."""

import threading
import time
from pathlib import Path

from .answer import Answer, ChatModel, answer
from .chunk import split_page
from .pdf import read_pages, render_page
from .search import Hit, Index
from .store import Document, Store


class NoText(ValueError):
    pass


class Library:
    def __init__(self, path: str | Path, embedder, reranker, model: ChatModel | None = None):
        self._store = Store(path)
        self._embedder = embedder
        self._reranker = reranker
        self._model = model
        self._lock = threading.Lock()  # one SQLite connection is shared by all requests
        self._index = self._build()

    def add(self, name: str, data: bytes) -> tuple[Document, bool]:
        """Return the document and whether it is new. The same file is stored only once."""
        with self._lock:
            if existing := self._store.find(data):
                return existing, False
        with self._lock:  # MuPDF must not be used from two threads at once
            pages = read_pages(data)
        passages = [(p.number, text) for p in pages for text in split_page(p.text)]
        if not passages:
            raise NoText("No text was found. This looks like a scan, which needs OCR first.")
        vectors = self._embedder.passages([text for _, text in passages])
        with self._lock:
            if existing := self._store.find(data):
                return existing, False
            document = self._store.add(
                name,
                data,
                pages=len(pages),
                unread_pages=sum(not p.text for p in pages),
                converted=any(p.converted for p in pages),
                passages=passages,
                vectors=vectors,
            )
            self._index = self._build()
        return document, True

    def delete(self, document_id: int) -> bool:
        with self._lock:
            deleted = self._store.delete(document_id)
            self._index = self._build()
        return deleted

    def documents(self) -> list[Document]:
        with self._lock:
            return self._store.documents()

    def page_image(self, document_id: int, page: int) -> bytes | None:
        with self._lock:
            data = self._store.file(document_id)
            if data is None:
                return None
            try:
                return render_page(data, page)
            except IndexError:
                return None

    def ask(
        self, question: str, documents: set[int] | None = None
    ) -> tuple[Answer, list[Hit], dict[str, int]]:
        index = self._index  # a rebuild replaces the object, so this one stays consistent
        start = time.perf_counter()
        hits = index.search(question, documents=documents)
        searched = time.perf_counter()
        result = answer(question, hits, self._reranker, self._model)
        done = time.perf_counter()
        return (
            result,
            hits,
            {
                "search_ms": round((searched - start) * 1000),
                "answer_ms": round((done - searched) * 1000),
            },
        )

    def _build(self) -> Index:
        passages, vectors = self._store.passages(self._embedder.dimensions)
        return Index(passages, vectors, self._embedder, self._reranker)
