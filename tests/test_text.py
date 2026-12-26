from nothi.bm25 import BM25
from nothi.text import is_bangla, normalize, tokenize


def test_look_alike_spellings_become_one():
    assert normalize("সময়") == normalize("সময়")
    assert normalize("র‍্যাব ১২৩") == "র্যাব 123"


def test_endings_are_removed_but_short_words_survive():
    assert tokenize("ব্যাংকগুলোর ব্যাংকের ব্যাংক") == [tokenize("ব্যাংক")[0]] * 3
    assert tokenize("কে") == ["কে"]


def test_mixed_language_and_digits():
    assert tokenize("SMS চার্জ ১৫০ টাকা")[0] == "sms"
    assert "150" in tokenize("SMS চার্জ ১৫০ টাকা")


def test_language_is_decided_by_letters():
    assert is_bangla("ATM কার্ড হারিয়ে গেলে কী করব?")
    assert not is_bangla("What is the fee?")


def test_bm25_prefers_the_rare_word():
    index = BM25(["loan fee for home", "loan fee for car", "loan fee for land"])
    assert index.scores("car loan fee").argmax() == 1
    assert index.scores("unseen words").max() == 0
