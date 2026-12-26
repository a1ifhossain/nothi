from pathlib import Path

import pymupdf
import pytest

from nothi.pdf import UnreadablePdf, read_pages, render_page
from nothi.text import normalize

SAMPLES = Path(__file__).parents[1] / "samples"


def make_pdf(*pages: list[tuple[str, str]], rename: bytes = b"") -> bytes:
    """A PDF whose lines are (font, text). `rename` replaces the name Courier-Bold."""
    document = pymupdf.open()
    for lines in pages:
        page = document.new_page()
        for i, (font, text) in enumerate(lines):
            page.insert_text((60, 80 + 24 * i), text, fontname=font, fontsize=12)
    data = document.tobytes()
    return data.replace(b"/Courier-Bold", rename) if rename else data


def test_bangla_words_survive():
    text = normalize(read_pages((SAMPLES / "rin-nitimala.pdf").read_bytes())[0].text)
    for word in ("নীতিমালা", "ব্যাংক", "ব্যক্তিগত", "সর্বোচ্চ", "কিস্তি", "জাতীয় পরিচয়পত্র"):
        assert normalize(word) in text


def test_wrapped_lines_are_joined_and_headings_kept():
    lines = read_pages((SAMPLES / "service-guide.pdf").read_bytes())[0].text.split("\n")
    assert "1. Savings accounts" in lines
    assert any("The customer must bring a national ID card" in line for line in lines)


def test_bijoy_font_is_converted_and_english_beside_it_is_not():
    data = make_pdf([("cobo", "MÖvnK wnmve"), ("helv", "Form KYC-2")], rename=b"/SutonnyMJ")
    page = read_pages(data)[0]
    assert "গ্রাহক হিসাব" in page.text
    assert "Form KYC-2" in page.text
    assert page.converted


def test_pages_are_numbered_and_empty_pages_are_kept():
    pages = read_pages(make_pdf([("helv", "One")], [], [("helv", "Three")]))
    assert [(p.number, p.text) for p in pages] == [(1, "One"), (2, ""), (3, "Three")]


@pytest.mark.parametrize("data", [b"", b"not a pdf at all"])
def test_rubbish_is_refused(data):
    with pytest.raises(UnreadablePdf):
        read_pages(data)


def test_password_is_reported():
    document = pymupdf.open()
    document.new_page()
    data = document.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
    with pytest.raises(UnreadablePdf, match="password"):
        read_pages(data)


def test_render():
    data = make_pdf([("helv", "One")])
    assert render_page(data, 1).startswith(b"\x89PNG")
    with pytest.raises(IndexError):
        render_page(data, 2)
