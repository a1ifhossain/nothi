"""Documents and passages in one SQLite file."""

import hashlib
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    pages INTEGER NOT NULL,
    unread_pages INTEGER NOT NULL,
    converted INTEGER NOT NULL,
    data BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS passages (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER NOT NULL,
    text TEXT NOT NULL,
    vector BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS passages_document ON passages(document_id);
"""


@dataclass(frozen=True)
class Document:
    id: int
    name: str
    pages: int
    unread_pages: int  # pages with no text, usually scans
    converted: bool


@dataclass(frozen=True)
class Passage:
    id: int
    document_id: int
    document: str
    page: int
    text: str


class Store:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)

    def find(self, data: bytes) -> Document | None:
        return self._document("sha256 = ?", hashlib.sha256(data).hexdigest())

    def add(
        self,
        name: str,
        data: bytes,
        pages: int,
        unread_pages: int,
        converted: bool,
        passages: Sequence[tuple[int, str]],
        vectors: np.ndarray,
    ) -> Document:
        """Save a document with all its passages, or nothing at all."""
        with self._db:
            row = self._db.execute(
                "INSERT INTO documents (name, sha256, pages, unread_pages, converted, data)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (name, hashlib.sha256(data).hexdigest(), pages, unread_pages, converted, data),
            )
            self._db.executemany(
                "INSERT INTO passages (document_id, page, text, vector) VALUES (?, ?, ?, ?)",
                [
                    (row.lastrowid, page, text, vector.astype(np.float32).tobytes())
                    for (page, text), vector in zip(passages, vectors, strict=True)
                ],
            )
        return self._document("id = ?", row.lastrowid)

    def delete(self, document_id: int) -> bool:
        with self._db:
            return (
                self._db.execute("DELETE FROM documents WHERE id = ?", (document_id,)).rowcount > 0
            )

    def documents(self) -> list[Document]:
        rows = self._db.execute(
            "SELECT id, name, pages, unread_pages, converted FROM documents ORDER BY name"
        )
        return [Document(*r[:4], bool(r[4])) for r in rows]

    def file(self, document_id: int) -> bytes | None:
        row = self._db.execute("SELECT data FROM documents WHERE id = ?", (document_id,)).fetchone()
        return row and row[0]

    def passages(self, dimensions: int) -> tuple[list[Passage], np.ndarray]:
        rows = self._db.execute(
            "SELECT p.id, d.id, d.name, p.page, p.text, p.vector FROM passages p"
            " JOIN documents d ON d.id = p.document_id ORDER BY p.id"
        ).fetchall()
        vectors = np.frombuffer(b"".join(r[5] for r in rows), dtype=np.float32)
        return [Passage(*r[:5]) for r in rows], vectors.reshape(len(rows), dimensions)

    def _document(self, where: str, value) -> Document | None:
        row = self._db.execute(
            f"SELECT id, name, pages, unread_pages, converted FROM documents WHERE {where}",
            (value,),
        ).fetchone()
        return Document(*row[:4], bool(row[4])) if row else None
