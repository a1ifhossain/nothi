import json

import httpx
import numpy as np
import pytest

from nothi.answer import ChatModel, answer, check
from nothi.search import Hit
from nothi.store import Passage

PASSAGES = [
    "The rate is 3.25 percent. The fee is BDT 1,50,000.",
    "ঋণের মেয়াদ ৫ বছর।",
]
HITS = [Hit(Passage(i, 1, "d.pdf", i, text), 2.0) for i, text in enumerate(PASSAGES, 1)]


class WordOverlap:
    def score(self, query, texts):
        words = set(query.lower().split())
        return np.array([len(words & set(t.lower().split())) for t in texts], dtype=float)


def model_saying(text, status=200):
    def respond(request):
        model_saying.sent = json.loads(request.content)
        return httpx.Response(status, json={"choices": [{"message": {"content": text}}]})

    return ChatModel(
        "http://llm/v1", "m", client=httpx.Client(transport=httpx.MockTransport(respond))
    )


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("The rate is 3.25 percent [1].", ""),
        ("The fee is BDT 150,000 [1].", ""),
        ("মেয়াদ ৫ বছর [2]।", ""),
        ("The term is 5 years [2].", ""),
        ("The rate is 3.52 percent [1].", "3.52"),
        ("The rate is 3.25 percent [2].", "3.25"),
        ("The rate is 3.25 percent.", "no source"),
        ("The rate is 3.25 percent [7].", "does not exist"),
    ],
)
def test_check(text, problem):
    result = check(text, PASSAGES)
    assert problem in result if problem else result == ""


def test_without_a_model_the_best_sentence_is_quoted():
    result = answer("what is the fee", HITS, WordOverlap())
    assert result.written_by == "quote"
    assert result.text.startswith("The fee is BDT 1,50,000")


def test_a_wrong_number_is_replaced_by_a_quote():
    result = answer("what is the rate", HITS, WordOverlap(), model_saying("It is 9 percent [1]."))
    assert result.written_by == "quote"
    assert "9 is not in the cited pages" in result.note


def test_a_good_answer_is_kept_with_its_citation():
    result = answer("rate", HITS, WordOverlap(), model_saying("It is 3.25 percent [1]."))
    assert (result.written_by, result.citations) == ("model", [1])


def test_model_is_told_the_language_of_the_question():
    answer("মেয়াদ কত বছর?", HITS, WordOverlap(), model_saying("৫ বছর [2]"))
    assert "Reply in Bangla" in model_saying.sent["messages"][0]["content"]


def test_server_error_falls_back_to_a_quote():
    result = answer("rate", HITS, WordOverlap(), model_saying("", status=500))
    assert result.written_by == "quote"
    assert "did not respond" in result.note


def test_nothing_relevant_means_no_answer():
    weak = [Hit(HITS[0].passage, -5.0)]
    assert not answer("weather?", weak, WordOverlap()).found
    assert not answer("anything", [], WordOverlap()).found
    assert not answer("rate", HITS, WordOverlap(), model_saying("NOT FOUND")).found
