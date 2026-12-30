"""Rule-based parsing of Indian delivery addresses.

Handles English, Hindi (Devanagari), Gujarati and common Romanized Hindi and
Gujarati keywords. Rules and aliases are explicit so every extraction can be
explained. The parser never guesses: text it cannot place is kept in
``unparsed`` and repeated fields with different values are listed in
``conflicts``.

House, flat and tower identifiers stay strings. Leading zeros, letters and
slashes survive, and nothing assumes that neighbouring numbers are neighbours.

Limits: other scripts pass through as unparsed text; names are not
transliterated except through aliases supplied to :func:`name_key` or a
gazetteer; ``B-402`` is kept as the flat, with ``B`` only as a tower *hint*.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, fields
from difflib import SequenceMatcher

from .contracts import Code

MAX_ADDRESS_CHARS = 1000


class LandmarkRelation(Code):
    NEAR = "near"
    OPPOSITE = "opposite"
    BEHIND = "behind"
    BESIDE = "beside"


@dataclass(frozen=True, slots=True, repr=False)
class LandmarkReference:
    relation: LandmarkRelation
    text: str

    def __repr__(self) -> str:
        return f"LandmarkReference(relation={self.relation}, text=redacted)"


@dataclass(frozen=True, slots=True, repr=False)
class AddressParts:
    """Structured address. ``original`` and unit fields are private."""

    original: str
    house: str | None = None
    flat: str | None = None
    floor: str | None = None
    wing: str | None = None
    tower: str | None = None
    tower_hint: str | None = None
    gate: str | None = None
    society: str | None = None
    street: str | None = None
    sector: str | None = None
    locality: str | None = None
    city: str | None = None
    state: str | None = None
    pin_code: str | None = None
    landmarks: tuple[LandmarkReference, ...] = ()
    unparsed: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    invalid_pin_code: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.original, str):
            raise TypeError("original must be a string")
        if self.pin_code is not None and not is_valid_pin_code(self.pin_code):
            raise ValueError("pin_code must be six digits and cannot start with zero")

    def __repr__(self) -> str:
        found = [f.name for f in fields(self) if f.name != "original" and getattr(self, f.name)]
        return f"AddressParts(fields={found}, text=redacted)"


def is_valid_pin_code(value: str) -> bool:
    """Format check only: six ASCII digits, first digit 1-9."""
    return isinstance(value, str) and re.fullmatch(r"[1-9][0-9]{5}", value) is not None


def normalize_text(text: str) -> str:
    """NFKC, ASCII digits for every script, no zero-width characters, single spaces."""
    if not isinstance(text, str):
        raise TypeError("Address text must be a string")
    if len(text) > MAX_ADDRESS_CHARS:
        raise ValueError(f"Address text is limited to {MAX_ADDRESS_CHARS} characters")
    characters = []
    for char in unicodedata.normalize("NFKC", text):
        category = unicodedata.category(char)
        if category == "Nd":
            characters.append(str(unicodedata.digit(char)))
        elif category in ("Cf", "Cc") and char not in "\n\t":
            continue
        else:
            characters.append(char)
    return re.sub(r"[ \t]+", " ", "".join(characters)).strip()


# One canonical spelling per variant, applied word by word after casefolding.
NAME_ALIASES: dict[str, str] = {
    "soc": "society", "socy": "society", "soct": "society",
    "सोसायटी": "society", "सोसाइटी": "society", "સોસાયટી": "society",
    "apt": "apartment", "appt": "apartment", "apartments": "apartment", "apts": "apartment",
    "अपार्टमेंट": "apartment", "એપાર્ટમેન્ટ": "apartment",
    "res": "residency", "residancy": "residency", "रेजीडेंसी": "residency",
    "રેસિડેન્સી": "residency",
    "rd": "road", "रोड": "road", "રોડ": "road", "marg": "road", "मार्ग": "road", "માર્ગ": "road",
    "st": "street", "gali": "galli", "gully": "galli", "गली": "galli", "ગલી": "galli",
    "twr": "tower", "टावर": "tower", "टॉवर": "tower", "ટાવર": "tower",
    "ngr": "nagar", "नगर": "nagar", "નગર": "nagar",
    "shree": "shri", "sri": "shri", "shree.": "shri", "श्री": "shri", "શ્રી": "shri",
    "mandir": "temple", "मंदिर": "temple", "મંદિર": "temple",
    "baroda": "vadodara", "वडोदरा": "vadodara", "વડોદરા": "vadodara", "બરોડા": "vadodara",
    "गुजरात": "gujarat", "ગુજરાત": "gujarat", "guj": "gujarat",
    "गेट": "gate", "ગેટ": "gate", "દરવાજો": "gate", "darwaja": "gate",
    "purv": "east", "पूर्व": "east", "પૂર્વ": "east",
    "paschim": "west", "pashchim": "west", "पश्चिम": "west", "પશ્ચિમ": "west",
    "uttar": "north", "उत्तर": "north", "ઉત્તર": "north",
    "dakshin": "south", "दक्षिण": "south", "દક્ષિણ": "south",
}


def name_key(text: str, aliases: Mapping[str, str] | None = None) -> str:
    """Comparison key: casefolded words with known spelling variants merged."""
    table = {**NAME_ALIASES, **(aliases or {})}
    # str.isalnum() excludes Indic vowel signs, so select by Unicode category.
    cleaned = "".join(
        char if unicodedata.category(char)[0] in "LNM" else " "
        for char in normalize_text(text).casefold()
    )
    return " ".join(table.get(word, word) for word in cleaned.split())


#: Words that tell apart otherwise equal names, in canonical spelling.
_POSITION_WORDS = frozenset(
    {"east", "west", "north", "south", "front", "back", "rear", "side", "main", "upper", "lower",
     "left", "right", "old", "new", "entry", "exit"}
)


def _telling_words(key: str) -> list[str]:
    return [w for w in key.split() if len(w) <= 2 or w.isdigit() or w in _POSITION_WORDS]


def name_similarity(left: str, right: str, aliases: Mapping[str, str] | None = None) -> float:
    """1.0 for equal keys, otherwise a character similarity in [0, 1)."""
    a, b = name_key(left, aliases), name_key(right, aliases)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    # "Tower 1"/"Tower 2" and "East Gate"/"West Gate" look alike but are different.
    if _telling_words(a) != _telling_words(b):
        return 0.0
    return min(0.99, SequenceMatcher(None, a, b, autojunk=False).ratio())


# An identifier contains a digit or is at most three characters, so "Clock Tower
# Road" is not read as tower "Road".
_ID = r"(?!(?:rd|st|of|no|the)\b)(?=[^\s,]*[0-9]|[^\s,]{1,3}(?:$|[\s,)]))"
_ID += r"([0-9A-Za-z\u0900-\u097f\u0a80-\u0aff]+"
_ID += r"(?:\s*[-/]\s*[0-9A-Za-z\u0900-\u097f\u0a80-\u0aff]+)*)"
_NO = r"(?:\s*(?:number|num|no|नंबर|नं|નંબર|નં)\.?(?=[\s:#\-0-9]))?\s*[:#.\-]?\s*"
_START = r"(?:^|(?<=[\s(]))"


def _labelled(words: str) -> re.Pattern[str]:
    return re.compile(_START + rf"(?:{words})\.?{_NO}{_ID}(?=$|[\s,)])", re.IGNORECASE)


_UNIT_PATTERNS = [
    ("flat", _labelled(r"flat|apartment\s+no|apt\s+no|unit|फ्लैट|फ़्लैट|ફ્લેટ")),
    (
        "house",
        _labelled(
            r"house|plot|h\.?\s?no|makan|ghar|bungalow|shop|survey|"
            r"मकान|घर|प्लॉट|दुकान|ઘર|મકાન|પ્લોટ|દુકાન"
        ),
    ),
    ("wing", _labelled(r"wing|विंग|વિંગ")),
    ("tower", _labelled(r"tower|twr|block|टावर|टॉवर|ब्लॉक|ટાવર|બ્લોક")),
    ("sector", _labelled(r"sector|sec|सेक्टर|સેક્ટર")),
    ("floor", _labelled(r"floor|manzil|मंजिल|माला|માળ")),
]
_SUFFIX_PATTERNS = [
    ("wing", re.compile(_START + r"([0-9A-Za-z]{1,3})[\s-]+wing(?=$|[\s,])", re.IGNORECASE)),
    (
        "tower",
        re.compile(
            _START + r"([0-9A-Za-z]{1,3})[\s-]+(?:tower|twr|block|टावर|ટાવર)(?=$|[\s,])",
            re.IGNORECASE,
        ),
    ),
    (
        "floor",
        re.compile(
            _START + r"([0-9]{1,3}|ground)(?:st|nd|rd|th)?[\s-]*"
            r"(?:floor|flr|manzil|मंजिल|माला|માળ)(?=$|[\s,])",
            re.IGNORECASE,
        ),
    ),
]
# Relation words. Prefix forms precede the landmark, postpositions follow it.
_PREFIX_RELATIONS = [
    (LandmarkRelation.OPPOSITE, r"opposite(?:\s+to)?|opp\.?|across\s+from|in\s+front\s+of"),
    (LandmarkRelation.BEHIND, r"behind|b/h\.?|back\s+of"),
    (LandmarkRelation.BESIDE, r"beside|next\s+to|adjacent\s+to"),
    (LandmarkRelation.NEAR, r"near(?:\s+to|\s+by)?|nr\.?|close\s+to"),
]
# Hindi and Gujarati join the landmark with a genitive, sometimes without a space.
# "same" and "pass" are also English words, so they count only after a genitive.
_GENITIVE = r"(?:\s+(?:ke|ka|ki|ni|na|के|का|की|ની|ના)|ની|ના)"
_POSTFIX_RELATIONS = [
    (LandmarkRelation.OPPOSITE, "same", "samne|saamne|saame|सामने|સામે"),
    (LandmarkRelation.BEHIND, None, "piche|peeche|pichhe|pachhal|pachal|पीछे|પાછળ"),
    (LandmarkRelation.BESIDE, None, r"bagal\s+mein|bajuma|baju\s+ma|बगल\s+में|બાજુમાં"),
    (LandmarkRelation.NEAR, "pass", "paas|najik|nazdik|पास|नजदीक|પાસે|નજીક"),
]
_PREFIX = [
    (relation, re.compile(rf"^(?:{words})\s+(.+)$", re.IGNORECASE))
    for relation, words in _PREFIX_RELATIONS
]
_POSTFIX = [
    (
        relation,
        re.compile(
            rf"^(.+?)(?:{_GENITIVE}?\s+(?:{words})"
            + (rf"|{_GENITIVE}\s+{strict}" if strict else "")
            + ")$",
            re.IGNORECASE,
        ),
    )
    for relation, strict, words in _POSTFIX_RELATIONS
]
_INLINE_RELATION = re.compile(
    r"\s+(?=(?:" + "|".join(words for _, words in _PREFIX_RELATIONS) + r")\s)", re.IGNORECASE
)
_SOCIETY_WORDS = {"society", "residency", "apartment", "heights", "enclave", "complex", "park",
                  "villa", "bungalows", "flats", "chs"}
_STREET_WORDS = {"road", "street", "galli", "lane", "highway", "chowk", "pol", "khadki"}
_LOCALITY_WORDS = {"nagar", "vistar", "colony", "area", "pura", "ganj"}
_STATES = {
    "gujarat", "maharashtra", "rajasthan", "madhya pradesh", "karnataka", "delhi",
    "tamil nadu", "telangana", "west bengal", "uttar pradesh", "kerala", "punjab", "haryana",
}
_CITIES = {"vadodara", "ahmedabad", "surat", "rajkot", "mumbai", "pune", "bengaluru", "hyderabad",
           "chennai", "kolkata", "jaipur", "indore", "delhi", "new delhi"}


def parse_address(
    text: str, *, localities: Mapping[str, str] | None = None
) -> AddressParts:
    """Extract structured parts from a comma- or line-separated address.

    ``localities`` maps :func:`name_key` forms to canonical locality names; a
    gazetteer can supply it. Without it, only names with a locality word such as
    ``nagar`` are recognised.
    """
    cleaned = normalize_text(text)
    found: dict[str, str] = {}
    conflicts: list[str] = []
    landmarks: list[LandmarkReference] = []
    unparsed: list[str] = []

    def put(name: str, value: str) -> None:
        value = re.sub(r"\s*([-/])\s*", r"\1", value).strip(" .,-")
        if not value:
            return
        if name in found and name_key(found[name]) != name_key(value):
            conflicts.append(name)
        found.setdefault(name, value)

    invalid_pin = False
    codes = re.findall(r"(?<![0-9])([0-9]{3}\s?[0-9]{3})(?![0-9])", cleaned)
    for code in codes:
        digits = code.replace(" ", "")
        if is_valid_pin_code(digits):
            put("pin_code", digits)
            cleaned = cleaned.replace(code, " , ")
        else:
            invalid_pin = True
            cleaned = cleaned.replace(code, " , ")
    cleaned = re.sub(r"(?i)\b(?:pin\s*code|pincode|pin)\b\s*[:\-]?|पिन\s*कोड|પિન\s*કોડ", " ", cleaned)

    segments: list[str] = []
    for segment in re.split(r"[,;\n।|]+", cleaned):
        segments.extend(_INLINE_RELATION.split(segment.strip(" .-")))
    known = {name_key(key): value for key, value in (localities or {}).items()}
    for segment in segments:
        segment = segment.strip(" .-")
        if not segment:
            continue
        landmark = _landmark(segment)
        if landmark is not None:
            landmarks.append(landmark)
            continue
        # Names ending in a tower or wing letter ("Tower B") are units, not names.
        for name, pattern in (*_SUFFIX_PATTERNS, *_UNIT_PATTERNS):
            match = pattern.search(segment)
            if match and not (name == "floor" and match.group(1).casefold() in ("no",)):
                put(name, match.group(1))
                segment = (segment[: match.start()] + " " + segment[match.end():]).strip(" .-")
        if not segment:
            continue
        unit = re.fullmatch(r"([A-Za-z]{1,2})\s*[-/]\s*([0-9]{1,5}[A-Za-z]?)", segment)
        if unit:
            put("flat", segment)
            found.setdefault("tower_hint", unit.group(1).upper())
            continue
        if re.fullmatch(r"[0-9]{1,5}[A-Za-z]?(?:\s*[-/]\s*[0-9A-Za-z]{1,5})*", segment):
            put("house", segment)
            continue
        leading = re.match(
            r"^([A-Za-z]{0,2}[-/]?[0-9]{1,5}[A-Za-z]?(?:[-/][0-9A-Za-z]{1,5})*)\s+(?=\D)", segment
        )
        if leading and not re.match(r"^[0-9]+(?:st|nd|rd|th)\b", segment, re.IGNORECASE):
            put("house", leading.group(1))
            segment = segment[leading.end():].strip()
        head, _, tail = segment.rpartition(" ")
        if head and name_key(tail) in _CITIES:
            put("city", tail)
            segment = head
        key = name_key(segment)
        words = set(key.split())
        if key in _STATES and key != "delhi":
            put("state", segment)
        elif key in _CITIES:
            put("city", segment)
        elif key == "india":
            continue
        elif key in known:
            put("locality", known[key])
        elif "gate" in words and len(words) <= 3:
            put("gate", segment)
        elif words & _SOCIETY_WORDS:
            put("society", segment)
        elif words & _STREET_WORDS:
            put("street", segment)
        elif words & _LOCALITY_WORDS:
            put("locality", segment)
        else:
            unparsed.append(segment)
    return AddressParts(
        original=text,
        landmarks=tuple(landmarks),
        unparsed=tuple(unparsed),
        conflicts=tuple(sorted(set(conflicts))),
        invalid_pin_code=invalid_pin,
        **found,
    )


def _landmark(segment: str) -> LandmarkReference | None:
    for relation, pattern in _PREFIX:
        match = pattern.match(segment)
        if match:
            return LandmarkReference(relation, match.group(1).strip())
    for relation, pattern in _POSTFIX:
        match = pattern.match(segment)
        if match:
            return LandmarkReference(relation, match.group(1).strip())
    return None
