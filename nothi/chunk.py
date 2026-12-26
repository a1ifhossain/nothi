"""Split page text into passages that are searched and cited."""

import re

_SENTENCE_END = re.compile(r"(?<=[।?!])\s+|(?<=[.])\s+(?=[A-Z\u0980-\u09ff])|\n(?=\S)")


_ONLY_NUMBER = re.compile(r"[\d\u09e6-\u09ef]{1,3}[.)]")


def sentences(text: str) -> list[str]:
    result: list[str] = []
    for part in (s.strip() for s in _SENTENCE_END.split(text)):
        if result and _ONLY_NUMBER.fullmatch(result[-1]):
            result[-1] += " " + part  # "5." belongs to the heading "5. Foreign remittance"
        elif part:
            result.append(part)
    return result


def split_page(text: str, target: int = 500) -> list[str]:
    """Group sentences into passages of about `target` characters.

    A passage never crosses a page, so its citation is always exactly one page. The last
    sentence is repeated at the start of the next passage, because an answer is often
    split from the sentence that says what it is about.
    """
    passages: list[str] = []
    current: list[str] = []
    for sentence in sentences(text):
        if current and sum(map(len, current)) + len(sentence) > target:
            passages.append("\n".join(current))
            current = current[-1:] if len(current[-1]) < target // 2 else []
        current.append(sentence)
    if current:
        passages.append("\n".join(current))
    return passages
