from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from nothi.api import create_app
from nothi.library import Library
from nothi.text import tokenize

SAMPLES = Path(__file__).parents[1] / "samples"
GUIDE = SAMPLES / "service-guide.pdf"


class WordVectors:
    """Hashes words into a vector: no downloads, and shared words mean similar vectors."""

    dimensions = 64

    def query(self, text):
        return self.passages([text])[0]

    def passages(self, texts):
        rows = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for row, text in zip(rows, texts, strict=True):
            for word in tokenize(text):
                row[sum(map(ord, word)) % self.dimensions] += 1
        return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1)


class SharedWords:
    def score(self, query, texts):
        words = set(tokenize(query))
        return np.array([len(words & set(tokenize(t))) - 1.5 for t in texts], dtype=np.float32)


@pytest.fixture
def client(tmp_path):
    library = Library(tmp_path / "n.db", WordVectors(), SharedWords())
    with TestClient(create_app(library)) as client:
        yield client


def upload(client, path=GUIDE):
    return client.post("/api/documents", files={"file": (path.name, path.read_bytes())})


def test_upload_ask_and_open_the_cited_page(client):
    document = upload(client).json()
    assert document["pages"] == 4
    body = client.post("/api/ask", json={"question": "replacement card costs"}).json()
    assert body["found"]
    assert "BDT 350" in body["text"]
    source = body["sources"][0]
    assert (source["document"], source["page"]) == ("service-guide.pdf", 2)
    image = client.get(f"/api/documents/{document['id']}/pages/{source['page']}.png")
    assert image.headers["content-type"] == "image/png"


def test_same_file_twice_is_stored_once(client):
    assert upload(client).status_code == 201
    assert upload(client).status_code == 200
    assert len(client.get("/api/documents").json()) == 1


def test_only_the_chosen_documents_are_searched(client):
    guide = upload(client).json()["id"]
    upload(client, SAMPLES / "rin-nitimala.pdf")
    question = {"question": "গৃহঋণ পরিশোধের সর্বোচ্চ মেয়াদ"}
    assert "২৫" in client.post("/api/ask", json=question).json()["text"]
    chosen = client.post("/api/ask", json={**question, "documents": [guide]}).json()
    assert {s["document"] for s in chosen["sources"]} <= {"service-guide.pdf"}


def test_deleted_documents_are_not_searched(client):
    document = upload(client).json()["id"]
    assert client.delete(f"/api/documents/{document}").status_code == 204
    assert not client.post("/api/ask", json={"question": "replacement card"}).json()["found"]
    assert client.delete(f"/api/documents/{document}").status_code == 404
    assert client.get(f"/api/documents/{document}/pages/1.png").status_code == 404


def test_no_documents_means_no_answer(client):
    body = client.post("/api/ask", json={"question": "anything at all"}).json()
    assert body["found"] is False
    assert body["sources"] == []


def test_bad_uploads_are_explained(client):
    response = client.post("/api/documents", files={"file": ("a.pdf", b"hello")})
    assert (response.status_code, "readable PDF" in response.json()["detail"]) == (422, True)


def test_upload_name_cannot_carry_a_path(client):
    files = {"file": ("..\\..\\evil.pdf", GUIDE.read_bytes())}
    assert client.post("/api/documents", files=files).json()["name"] == "evil.pdf"


def test_page_outside_the_document(client):
    document = upload(client).json()["id"]
    assert client.get(f"/api/documents/{document}/pages/99.png").status_code == 404
