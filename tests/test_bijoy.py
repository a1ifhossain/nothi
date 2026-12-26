import pytest

from nothi.bijoy import is_bijoy_font, looks_like_bijoy, to_unicode
from nothi.text import normalize


@pytest.mark.parametrize(
    ("bijoy", "expected"),
    [
        ("evsjv‡`k", "বাংলাদেশ"),
        ("Avgvi †mvbvi evsjv", "আমার সোনার বাংলা"),
        ("e¨vsK", "ব্যাংক"),
        ("wbe©vPb", "নির্বাচন"),
        ("Kg©Pvix", "কর্মচারী"),
        ("†gŠwjK", "মৌলিক"),
        ("wk¶v", "শিক্ষা"),
        ("cÖwZôvb", "প্রতিষ্ঠান"),
        ("MÖvnK", "গ্রাহক"),
        ("FY", "ঋণ"),
        ("Z_¨", "তথ্য"),
        ("¯^v¶i", "স্বাক্ষর"),
        ("e¨e¯’v", "ব্যবস্থা"),
        ("m¤ú`", "সম্পদ"),
        ("Avw_©K", "আর্থিক"),
        ("gš¿Yvjq", "মন্ত্রণালয়"),
        ("AvšÍR©vwZK", "আন্তর্জাতিক"),
        ("we`y¨r", "বিদ্যুৎ"),
        ("wmwKDwiwU", "সিকিউরিটি"),
        ("1971 mv‡j|", "১৯৭১ সালে।"),
    ],
)
def test_words(bijoy, expected):
    assert normalize(to_unicode(bijoy)) == normalize(expected)


def test_detects_bijoy_but_not_english():
    assert looks_like_bijoy("e¨vs‡Ki MÖvnK †mev wefvM †_‡K cÖ`Ë wb‡`©kbv")
    assert not looks_like_bijoy("The bank’s “savings” rate is 4% — see page 3 | section 2.")
    assert not looks_like_bijoy("ব্যাংকের গ্রাহক সেবা")


def test_font_names():
    assert is_bijoy_font("ABCDEF+SutonnyMJ-Bold")
    assert is_bijoy_font("Kalpurush ANSI")
    assert not is_bijoy_font("Calibri")
