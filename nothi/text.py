"""Turn Bangla and English text into search terms.

The same Bangla word can be typed as different code points, and one noun can carry a
dozen endings. Keyword search only works if both are folded to one form.
"""

import re
import unicodedata

_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff\u00ad"))
_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_TOKEN = re.compile(r"[\u0980-\u09ff]+|[a-z0-9]+")

# Longest first, so that "গুলোর" is removed whole instead of only its last letter.
_BANGLA_ENDINGS = sorted(
    "গুলোকে গুলোর গুলো গুলিকে গুলির গুলি দেরকে দের টিকে টির টি টাকে টার টা "
    "কে রা ের েরা তে ে র য়ের য়ে য় ই ও".split(),
    key=len,
    reverse=True,
)
_BANGLA_ENDINGS = [unicodedata.normalize("NFC", ending) for ending in _BANGLA_ENDINGS]
_MIN_STEM = 3


def normalize(text: str) -> str:
    """Fold spelling variants that look identical on screen.

    NFC matters for more than accents here: "য়" exists both as one code point and as
    "য" plus a dot, and keyboards disagree about which one to type.
    """
    return unicodedata.normalize("NFC", text).translate(_INVISIBLE).translate(_DIGITS)


def stem_bangla(word: str) -> str:
    for ending in _BANGLA_ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= _MIN_STEM:
            return word[: -len(ending)]
    return word


def tokenize(text: str, stem: bool = True) -> list[str]:
    words = _TOKEN.findall(normalize(text).lower())
    return [stem_bangla(w) if stem and w[0] >= "\u0980" else w for w in words]


def is_bangla(text: str) -> bool:
    """True when most of the letters are Bangla."""
    letters = [c for c in text if c.isalpha()]
    return sum("\u0980" <= c <= "\u09ff" for c in letters) * 2 > len(letters)
