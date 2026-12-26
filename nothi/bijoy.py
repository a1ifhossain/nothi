"""Convert Bijoy (SutonnyMJ) text to Unicode Bangla.

Many Bangladeshi offices still write in Bijoy fonts, which draw Bangla shapes over Latin
character codes. On screen it reads "বাংলাদেশ"; the file actually contains "evsjv‡`k", so
search finds nothing. The font also stores letters in the order they are drawn, while
Unicode stores them in the order they are spoken, so mapping characters is not enough.
"""

import re
import unicodedata

_REPH = "\ue000"  # placeholder until we know which letters the reph sits on

_MAP = {
    # vowels
    "Av": "আ", "A": "অ", "B": "ই", "C": "ঈ", "D": "উ", "E": "ঊ", "F": "ঋ", "G": "এ",
    "H": "ঐ", "I": "ও", "J": "ঔ",
    # consonants
    "K": "ক", "L": "খ", "M": "গ", "N": "ঘ", "O": "ঙ", "P": "চ", "Q": "ছ", "R": "জ",
    "S": "ঝ", "T": "ঞ", "U": "ট", "V": "ঠ", "W": "ড", "X": "ঢ", "Y": "ণ", "Z": "ত",
    "_": "থ", "`": "দ", "a": "ধ", "b": "ন", "c": "প", "d": "ফ", "e": "ব", "f": "ভ",
    "g": "ম", "h": "য", "i": "র", "j": "ল", "k": "শ", "l": "ষ", "m": "স", "n": "হ",
    "o": "ড়", "p": "ঢ়", "q": "য়", "r": "ৎ", "s": "ং", "t": "ঃ", "u": "ঁ",
    # vowel signs
    "v": "া", "w": "ি", "x": "ী", "y": "ু", "z": "ু", "“": "ু", "~": "ূ", "ƒ": "ূ",
    "‚": "ূ", "„": "ৃ", "…": "ৃ", "†": "ে", "‡": "ে", "ˆ": "ৈ", "‰": "ৈ", "Š": "ৗ",
    # joined letters drawn as one shape
    "°": "ক্ক", "±": "ক্ট", "³": "ক্ত", "µ": "ক্র", "¶": "ক্ষ", "ÿ": "ক্ষ", "·": "ক্স",
    "¸": "গু", "»": "গ্ধ", "¼": "ঙ্ক", "½": "ঙ্গ", "¾": "জ্জ", "À": "জ্ঝ", "Á": "জ্ঞ",
    "Â": "ঞ্চ", "Ã": "ঞ্ছ", "Ä": "ঞ্জ", "Å": "ঞ্ঝ", "Æ": "ট্ট", "Ç": "ড্ড", "È": "ণ্ট",
    "É": "ণ্ঠ", "Ê": "ণ্ড", "Ë": "ত্ত", "Ì": "ত্থ", "Í": "ত্ম", "Î": "ত্র", "Ï": "দ্দ",
    "×": "দ্ধ", "Ø": "দ্ব", "Ù": "দ্ম", "Ú": "ন্ঠ", "Û": "ন্ড", "Ü": "ন্ধ", "Ý": "ন্স",
    "Þ": "প্ট", "ß": "প্ত", "à": "প্প", "á": "প্স", "â": "ব্জ", "ã": "ব্দ", "ä": "ব্ধ",
    "å": "ভ্র", "ç": "ম্ফ", "é": "ল্ক", "ê": "ল্গ", "ë": "ল্ট", "ì": "ল্ড", "í": "ল্প",
    "î": "ল্ফ", "ï": "শু", "ð": "শ্চ", "ñ": "শ্ছ", "ò": "ষ্ণ", "ó": "ষ্ট", "ô": "ষ্ঠ",
    "õ": "ষ্ফ", "ö": "স্খ", "÷": "স্ট", "ù": "স্ফ", "û": "হু", "ü": "হৃ", "ý": "হ্ন",
    "þ": "হ্ম", "²": "ক্ষ্ম", "´": "ক্ম", "¹": "গ্ন", "º": "গ্দ", "æ": "ম্ন", "ø": "স্ন",
    "kø": "শ্ল", "cø": "প্ল", "šÍ": "ন্ত",
    # first halves
    "¤": "ম্", "®": "ষ্", "¯": "স্", "š": "ন্", "›": "ন্", "™": "দ্", "˜": "দ্", "•": "ঙ্",
    "”": "চ্",
    # second halves
    "&": "্", "¨": "্য", "ª": "্র", "«": "্র", "Ö": "্র", "^": "্ব", "¡": "্ব", "¦": "্ব",
    "Ÿ": "্ব", "¢": "্ভ", "£": "্ভ্র", "¥": "্ম", "§": "্ম", "¬": "্ল", "\u00ad": "্ল",
    "œ": "্ন", "è": "্ণ", "ú": "্প", "‹": "্ক", "Œ": "্ক্র", "—": "্ত",
    "‘": "্তু", "’": "্থ", "¿": "্ত্র",
    "©": _REPH,
    # punctuation and digits
    "|": "।", "Ñ": "–", "Ð": "–", "Ò": "“", "Ó": "”", "Ô": "‘", "Õ": "’",
    **{str(i): chr(0x09E6 + i) for i in range(10)},
}  # fmt: skip
_PIECES = re.compile("|".join(map(re.escape, sorted(_MAP, key=len, reverse=True))))

_LETTER = "[ক-হ]\u09bc?"
_CLUSTER = f"{_LETTER}(?:\u09cd{_LETTER})*"
_REPH_AFTER = re.compile(f"({_CLUSTER})([া-ৌৗ]?){_REPH}")
_SIGN_BEFORE = re.compile(f"(?<![ক-হ\u09bc])([িেৈ])({_CLUSTER})")

# Marks that sit inside Bijoy words but never inside English ones.
_TELLTALE = re.compile(r"[A-Za-z_`~][†‡ˆ‰¨©ª¯š›¶³Î×¤®Š|]|[†‡ˆ‰¯š›¤®][A-Za-z_`]")


def to_spoken_order(text: str) -> str:
    """Move signs drawn to the left of a letter to after it, where Unicode wants them.

    PDFs with real Unicode fonts can have the same fault, so this is used for both.
    """
    text = _SIGN_BEFORE.sub(r"\2\1", text)
    text = text.replace("ো", "ো").replace("ৌ", "ৌ")
    return unicodedata.normalize("NFC", text)


def to_unicode(text: str) -> str:
    mapped = _PIECES.sub(lambda m: _MAP[m.group()], text)
    mapped = unicodedata.normalize("NFC", mapped)
    # A first half next to a second half gives two joiners; typists also put "ু" before "্য".
    mapped = re.sub("\u09cd+", "\u09cd", mapped)
    mapped = re.sub("([ুূৃ])(\u09cd[যরব])", r"\2\1", mapped)
    mapped = _REPH_AFTER.sub("র্\\1\\2", mapped).replace(_REPH, "র্")
    # Every left-hand sign is out of place in Bijoy, even right after another letter.
    mapped = re.sub(f"([িেৈ])({_CLUSTER})", r"\2\1", mapped)
    return to_spoken_order(mapped)


def looks_like_bijoy(text: str) -> bool:
    """Guess from the text alone, for when the font name is unknown."""
    words = text.split()
    if not words or re.search("[\u0980-\u09ff]", text):
        return False
    return sum(bool(_TELLTALE.search(w)) for w in words) / len(words) > 0.15


def is_bijoy_font(name: str) -> bool:
    """Bijoy families end in MJ (SutonnyMJ, SushreeMJ); free copies say ANSI."""
    name = name.split("+")[-1].split("-")[0].split(",")[0].replace(" ", "")
    return name.endswith("MJ") or "ansi" in name.lower() or "sutonny" in name.lower()
