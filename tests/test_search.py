import numpy as np

from nothi.chunk import sentences, split_page
from nothi.search import Index, fuse, top
from nothi.store import Passage, Store


class FakeEmbedder:
    """Puts each text on the axis of the first topic word it contains."""

    topics = ("loan", "card", "ঋণ")

    def query(self, text):
        return self.passages([text])[0]

    def passages(self, texts):
        rows = [[float(t in x) for t in self.topics] + [0.1] for x in texts]
        return np.array(rows, dtype=np.float32)


class FakeReranker:
    def score(self, query, texts):
        return np.array([sum(w in t for w in query.split()) for t in texts], dtype=np.float32)


def index_of(*texts):
    passages = [Passage(i, 1 + i % 2, "d", 1, t) for i, t in enumerate(texts)]
    embedder = FakeEmbedder()
    return Index(passages, embedder.passages(texts), embedder, FakeReranker())


def test_top_orders_and_handles_short_input():
    assert top(np.array([1.0, 3.0, 2.0]), 2).tolist() == [1, 2]
    assert top(np.array([1.0]), 5).tolist() == [0]
    assert top(np.array([]), 5).tolist() == []


def test_fusion_rewards_agreement():
    assert fuse([1, 2, 3], [4, 2, 5])[0] == 2


def test_fusion_trusts_meaning_more_than_keywords():
    assert fuse([1], [2]) == [2, 1]


def test_search_finds_the_right_passage():
    hits = index_of("card fee is 500", "loan fee is 1000", "weather").search("loan fee")
    assert hits[0].passage.text == "loan fee is 1000"


def test_search_stays_inside_the_chosen_documents():
    index = index_of("loan one", "loan two", "loan three")
    assert {h.passage.document_id for h in index.search("loan", documents={2})} == {2}
    assert index.search("loan", documents={99}) == []


def test_empty_index():
    assert index_of().search("loan") == []


def test_passages_overlap_and_lose_nothing():
    text = " ".join(f"Sentence number {i} is here." for i in range(40))
    parts = split_page(text, target=200)
    assert len(parts) > 3
    assert all(f"number {i} is" in "\n".join(parts) for i in range(40))
    assert parts[1].split("\n")[0] == parts[0].split("\n")[-1]


def test_bangla_sentences_split_on_dari():
    assert split_page("প্রথম বাক্য। দ্বিতীয় বাক্য।", target=12) == ["প্রথম বাক্য।", "দ্বিতীয় বাক্য।"]


def test_store_round_trip_and_delete(tmp_path):
    store = Store(tmp_path / "n.db")
    vectors = np.eye(2, 4, dtype=np.float32)
    document = store.add("a.pdf", b"x", 2, 0, False, [(1, "one"), (2, "two")], vectors)
    passages, saved = store.passages(4)
    assert [(p.page, p.text) for p in passages] == [(1, "one"), (2, "two")]
    assert (saved == vectors).all()
    assert store.find(b"x") == document
    assert store.delete(document.id)
    assert store.passages(4)[0] == []


def test_heading_numbers_stay_with_their_heading():
    assert sentences("5. Foreign remittance\nThe rate is 2.5 percent. It is paid at once.") == [
        "5. Foreign remittance",
        "The rate is 2.5 percent.",
        "It is paid at once.",
    ]
    assert sentences("২. গৃহঋণ") == ["২. গৃহঋণ"]
