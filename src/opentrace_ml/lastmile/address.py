"""Rule-based parsing of delivery addresses, one country at a time.

The country decides the postal-code format and which words carry meaning. It is the
caller's ``country``, or the country named at the end of the address; without either,
no postal code is read, because "110001" is a code in one country and not in another.

Indian addresses get the detailed rules: English, Hindi, Gujarati and common romanised
keywords for flats, towers, societies and landmarks. Every other country gets general
rules: postal code, the town beside it, house number and common street words. Rules are
explicit so every extraction can be explained. The parser never guesses: text it
cannot place is kept in ``unparsed`` and repeated fields with different values are
listed in ``conflicts``.

House, flat and tower identifiers stay strings. Leading zeros, letters and
slashes survive, and nothing assumes that neighbouring numbers are neighbours.

Limits: outside India, scripts without spaces pass through as unparsed text, and no
accuracy has been measured on real addresses of any country. Names are not
transliterated except through aliases supplied to :func:`name_key` or a
gazetteer; ``B-402`` is kept as the flat, with ``B`` only as a tower *hint*.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, fields
from difflib import SequenceMatcher

from ..world import country as country_facts
from ..world import country_named_in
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
    postal_code: str | None = None
    landmarks: tuple[LandmarkReference, ...] = ()
    unparsed: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    invalid_postal_code: bool = False
    #: ISO 3166-1 code whose rules were used; ``None`` means the country is unknown.
    country: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.original, str):
            raise TypeError("original must be a string")
        if self.postal_code is not None and (
            self.country is None or not is_valid_postal_code(self.postal_code, self.country)
        ):
            raise ValueError("postal_code needs a country and must have that country's format")

    def __repr__(self) -> str:
        found = [f.name for f in fields(self) if f.name != "original" and getattr(self, f.name)]
        return f"AddressParts(fields={found}, text=redacted)"


def is_valid_postal_code(value: str, country: str) -> bool:
    """Format check only, for a two-letter country code. The code may not exist."""
    return country_facts(country).is_postal_code(value)


def postal_key(value: str) -> str:
    """Comparison key: ``sw1a2aa`` and ``SW1A 2AA`` are the same code."""
    return re.sub(r"[^0-9A-Z]", "", value.upper())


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
    "ave": "avenue", "av": "avenue", "blvd": "boulevard", "hwy": "highway", "ln": "lane",
    "bldg": "building", "sq": "square",
    "purv": "east", "पूर्व": "east", "પૂર્વ": "east",
    "paschim": "west", "pashchim": "west", "पश्चिम": "west", "પશ્ચિમ": "west",
    "uttar": "north", "उत्तर": "north", "ઉત્તર": "north",
    "dakshin": "south", "दक्षिण": "south", "દક્ષિણ": "south",
}


_LETTERS = str.maketrans({"ø": "o", "ł": "l", "đ": "d", "æ": "ae", "œ": "oe", "ı": "i"})


def _without_accents(text: str) -> str:
    """Drop Latin, Greek and Cyrillic accents; marks of other scripts carry meaning."""
    plain = "".join(
        c for c in unicodedata.normalize("NFD", text) if not "\u0300" <= c <= "\u036f"
    )
    return unicodedata.normalize("NFC", plain).translate(_LETTERS)


def name_key(text: str, aliases: Mapping[str, str] | None = None) -> str:
    """Comparison key: casefolded words, without accents, known variants merged.

    Both sides of a comparison pass through it, so a variant from one language can only
    bring two names closer; it never changes what is stored or shown.
    """
    table = {**NAME_ALIASES, **(aliases or {})}
    # str.isalnum() excludes Indic vowel signs, so select by Unicode category.
    cleaned = "".join(
        char if unicodedata.category(char)[0] in "LNM" else " "
        for char in _without_accents(normalize_text(text).casefold())
    )
    words = cleaned.split()
    if len(words) > 1 and words[0] == "st":
        words[0] = "saint"  # "St George" is not a street.
    return " ".join(table.get(word, word) for word in words)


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
    text: str, *, country: str | None = None, localities: Mapping[str, str] | None = None
) -> AddressParts:
    """Extract structured parts from a comma- or line-separated address.

    ``country`` is a two-letter code. When omitted, a country written at the end of the
    address is used; otherwise the result has ``country=None`` and no postal code.

    ``localities`` maps :func:`name_key` forms to canonical locality names; a
    gazetteer can supply it. Without it, only names with a locality word such as
    ``nagar`` are recognised.
    """
    cleaned = normalize_text(text)
    code = country_named_in(cleaned) if country is None else country_facts(country).code
    if code != "IN":
        return _parse_elsewhere(text, cleaned, code, localities or {})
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
    for written in codes:
        digits = written.replace(" ", "")
        if is_valid_postal_code(digits, "IN"):
            put("postal_code", digits)
            cleaned = cleaned.replace(written, " , ")
        else:
            invalid_pin = True
            cleaned = cleaned.replace(written, " , ")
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
        elif country_named_in(segment) == "IN":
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
        invalid_postal_code=invalid_pin,
        country="IN",
        **found,
    )


_AVENUES = frozenset(
    ["road", "street", "avenue", "boulevard", "lane", "drive", "way", "close", "crescent", "terrace", "highway", "parkway", "quay", "alley", "mews", "rue", "allee", "quai", "calle", "carrera", "avenida", "paseo", "rua", "travessa", "alameda", "via", "viale", "corso", "piazza", "plaza", "jalan", "jl", "soi", "thanon", "ulitsa", "prospekt", "ulica", "straat"]
)
#: Street words that are written as part of the name: Friedrichstrasse, Storgatan.
_JOINED_STREET = re.compile(r"(?:strasse|str|gasse|weg|platz|allee|gatan|gata|vagen|gade|vej|"
                            r"straat|laan|plein|gracht|utca)$")
_BUILDINGS = frozenset(
    ["building", "tower", "towers", "house", "apartment", "residence", "residences", "mansions", "court", "heights", "mall", "centre", "center", "complex", "edificio", "torre", "estate", "hotel", "hospital", "school", "museum", "station"]
)
_ROOM = re.compile(
    r"(?:^|\s)(?:(?:apartment|apt|suite|ste|unit|flat|room|rm|apto)\.?\s*(?:no\.?\s*)?#?|#)\s*"
    r"([0-9]{1,5}[A-Za-z]?|[A-Za-z]{1,2}-?[0-9]{1,5})(?=$|\s)", re.IGNORECASE,
)
_STOREY = re.compile(
    r"(?:^|\s)(?:([0-9]{1,3})(?:st|nd|rd|th)?\s+(?:floor|fl)|(?:floor|level)\s+([0-9]{1,3}))\b\.?",
    re.IGNORECASE,
)
_HOUSE = r"[0-9]{1,5}[A-Za-z]?(?:\s?[-/]\s?[0-9]{1,5}[A-Za-z]?)?"


def _is_street(words: list[str]) -> bool:
    return any(w in _AVENUES or _JOINED_STREET.search(w) and len(w) > 5 for w in words)


def _postal_code(text: str, code: str) -> re.Match[str] | None:
    """The last text with the country's format that is not a leading house number."""
    pattern = country_facts(code).postal_pattern
    if pattern is None:
        return None
    hits = list(re.finditer(rf"(?<![\w-])(?:{pattern})(?![\w-])", text, re.IGNORECASE | re.ASCII))
    if not hits or re.match(r"\s*[^\W\d]", text[hits[-1].end():]) and hits[-1].start() == 0:
        return None
    return hits[-1]


def _parse_elsewhere(
    original: str, text: str, code: str | None, localities: Mapping[str, str]
) -> AddressParts:
    """General rules for every country without a rule set of its own."""
    found: dict[str, str] = {}
    landmarks: list[LandmarkReference] = []
    unparsed: list[str] = []
    text = text.replace("〒", " ")
    match = None if code is None else _postal_code(text, code)
    town = None
    if match is not None:
        found["postal_code"] = " ".join(match.group(0).upper().split())
        # A marker keeps the place of the code: the town stands in front of or behind it.
        text = f"{text[:match.start()]} \0 {text[match.end():]}"
    segments = [s.strip(" .-") for s in re.split(r"[,;\n،、|]+", text)]
    segments = [s for s in segments if s and (code is None or country_named_in(s) != code)]
    for i, segment in enumerate(segments):
        if "\0" not in segment:
            continue
        rest = " ".join(segment.replace("\0", " ").split()).strip(" -")
        region = re.search(r"(?:^|[\s-])([A-Z]{2,3})$", rest)
        if region:
            found["state"] = region.group(1)
            rest = rest[: region.start()].strip(" -")
        # Only a neighbour without digits or street words can be the town.
        before = segments[i - 1] if i > 0 else ""
        if not rest and before and not any(c.isdigit() for c in before):
            tail = re.fullmatch(r"(.+?)[\s-]+([A-Z]{2,3})", before)
            if tail and "state" not in found:
                found["state"], before = tail.group(2), tail.group(1).strip(" -")
            if before and not _is_street(name_key(before).split()):
                rest, segments[i - 1] = before, ""
        town, segments[i] = rest or None, ""
        if town and (any(c.isdigit() for c in town) or _is_street(name_key(town).split())):
            town, segments[i] = None, town
        break
    if town:
        found["city"] = town
    known = {name_key(key): value for key, value in localities.items()}
    for segment in segments:
        landmark = next(
            (LandmarkReference(r, m.group(1).strip()) for r, p in _PREFIX
             if (m := p.match(segment))), None,
        )
        if landmark is not None:
            landmarks.append(landmark)
            continue
        for name, pattern in (("flat", _ROOM), ("floor", _STOREY)):
            unit = pattern.search(segment)
            if unit and name not in found:
                found[name] = next(g for g in unit.groups() if g)
                segment = f"{segment[:unit.start()]} {segment[unit.end():]}".strip(" .-")
        number = re.fullmatch(_HOUSE, segment)
        words = name_key(segment).split()
        if number is None and _is_street(words):
            number = re.match(rf"({_HOUSE})\s+(?=\D|[0-9]+(?:st|nd|rd|th)\b)", segment) or re.search(
                rf"(?<=\D)\s({_HOUSE})$", segment
            )
            # "Highway 66" and "5th Avenue" are names, not house numbers.
            if number and {"highway", "route"} & set(words) and number.start() > 0:
                number = None
        if number is not None and "house" not in found:
            found["house"] = re.sub(r"\s+", "", number.group(0))
            segment = (segment[: number.start()] + segment[number.end():]).strip(" .-")
            words = name_key(segment).split()
        if not segment:
            continue
        if " ".join(words) in known and "locality" not in found:
            found["locality"] = known[" ".join(words)]
        elif _is_street(words) and "street" not in found:
            found["street"] = segment
        elif _BUILDINGS & set(words) and "society" not in found:
            found["society"] = segment
        else:
            unparsed.append(segment)
    return AddressParts(
        original, landmarks=tuple(landmarks), unparsed=tuple(unparsed), country=code,
        **found,  # type: ignore[arg-type]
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
