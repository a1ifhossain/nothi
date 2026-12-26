"""Read page text from a PDF, repairing Bangla on the way.

PyMuPDF was chosen by measurement: of the 174 different Bangla words and numbers in the sample
loan policy, pypdf, pdfminer and PDFium each read 64 correctly and PyMuPDF read 158. The
rest had doubled vowel signs, which are repaired below.
"""

import re
from dataclasses import dataclass

import pymupdf

from .bijoy import is_bijoy_font, looks_like_bijoy, to_spoken_order, to_unicode

# "াা" or "াংাং" is never valid Bangla. It appears when one drawn shape maps to two letters.
_DOUBLED_SIGN = re.compile("([া-ৌৗ][ংঃঁ]?)\\1+")
_ENDS_SENTENCE = ("।", ".", "?", "!", ":")


@dataclass(frozen=True)
class Page:
    number: int  # starts at 1, as shown by a PDF viewer
    text: str
    converted: bool  # some of it was Bijoy


@dataclass(frozen=True)
class _Line:
    text: str
    right: float
    bottom: float
    size: float


class UnreadablePdf(ValueError):
    pass


def _open(data: bytes) -> pymupdf.Document:
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, pymupdf.EmptyFileError) as error:
        raise UnreadablePdf("This file is not a readable PDF.") from error
    if document.needs_pass:
        document.close()
        raise UnreadablePdf("This PDF needs a password.")
    return document


def read_pages(data: bytes) -> list[Page]:
    with _open(data) as document:
        return [_read(page) for page in document]


def render_page(data: bytes, number: int, width: int = 900) -> bytes:
    """Draw one page as a PNG."""
    with _open(data) as document:
        if not 1 <= number <= len(document):
            raise IndexError(number)
        page = document[number - 1]
        zoom = width / page.rect.width
        return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")


def _read(page: pymupdf.Page) -> Page:
    converted = False
    lines = []
    for block in page.get_text("dict", sort=True)["blocks"]:
        for line in block.get("lines", ()):
            # One circular often mixes SutonnyMJ with an English font, so each stretch of
            # one font is decided separately. Deciding per page would ruin the English.
            parts = []
            for span in line["spans"]:
                text = span["text"]
                if is_bijoy_font(span["font"]) or looks_like_bijoy(text):
                    text, converted = to_unicode(text), True
                parts.append(text)
            text = " ".join("".join(parts).split())
            if text:
                size = max(span["size"] for span in line["spans"])
                lines.append(_Line(text, line["bbox"][2], line["bbox"][3], size))
    text = to_spoken_order(_DOUBLED_SIGN.sub(r"\1", "\n".join(_join_lines(lines))))
    return Page(page.number + 1, text, converted)


def _join_lines(lines: list[_Line]) -> list[str]:
    """Undo line wrapping, so a sentence is not cut where the paper ended.

    A line was wrapped if it runs to the right edge, does not end a sentence, and the next
    line follows closely in the same size. Anything else was ended by the writer.
    """
    edge = max((line.right for line in lines), default=0)
    result: list[str] = []
    previous = None
    for line in lines:
        wrapped = (
            previous is not None
            and previous.right > edge * 0.85
            and not previous.text.endswith(_ENDS_SENTENCE)
            and abs(line.size - previous.size) < 0.5
            and 0 < line.bottom - previous.bottom < 2.2 * line.size
        )
        if wrapped:
            result[-1] += " " + line.text
        else:
            result.append(line.text)
        previous = line
    return result
