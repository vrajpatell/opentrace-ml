"""Match address text to known place names, with the rules of the dataset's country.

Everything runs on a CPU without a language model. Character n-grams compare names
after case, accents and common abbreviations are evened out. For India, Devanagari and
Gujarati are also romanised and spelling variants folded into one sound key; those rules
would confuse names elsewhere, so they apply only there. A match proposes a place; it
never proves one.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from ..lastmile._geometry import distance_m
from ..lastmile.address import AddressParts, name_key, normalize_text, parse_address
from .dataset import Dataset
from .regions import region
from .street_addresses import StreetIndex

#: Vadodara localities: spellings seen in listings, and both local scripts.
#: Written by hand from common usage; extend it through ``aliases``.
LOCALITY_ALIASES: dict[str, tuple[str, ...]] = {
    "Alkapuri": ("alkapuri", "alakapuri", "अलकापुरी", "અલકાપુરી"),
    "Akota": ("akota", "अकोटा", "અકોટા"),
    "Ajwa Road": ("ajwa road", "ajawa rd", "आजवा रोड", "આજવા રોડ"),
    "Atladra": ("atladra", "atladara", "अटलादरा", "અટલાદરા"),
    "Bhayli": ("bhayli", "bhayali", "bhaili", "भायली", "ભાયલી"),
    "Chhani": ("chhani", "chani", "छाणी", "છાણી"),
    "Fatehgunj": ("fatehgunj", "fatehganj", "fategunj", "फतेहगंज", "ફતેહગંજ"),
    "Gorwa": ("gorwa", "gorva", "गोरवा", "ગોરવા"),
    "Gotri": ("gotri", "गोत्री", "ગોત્રી"),
    "Harni": ("harni", "harani", "हरणी", "હરણી"),
    "Karelibaug": ("karelibaug", "karelibag", "karelibagh", "कारेलीबाग", "કારેલીબાગ"),
    "Makarpura": ("makarpura", "मकरपुरा", "મકરપુરા"),
    "Mandvi": ("mandvi", "मांडवी", "માંડવી"),
    "Manjalpur": ("manjalpur", "manjalpura", "मांजलपुर", "માંજલપુર"),
    "Nizampura": ("nizampura", "nijampura", "निजामपुरा", "નિઝામપુરા"),
    "Raopura": ("raopura", "ravpura", "रावपुरा", "રાવપુરા"),
    "Sama": ("sama", "समा", "સમા"),
    "Sayajigunj": ("sayajigunj", "sayajiganj", "सयाजीगंज", "સયાજીગંજ"),
    "Subhanpura": ("subhanpura", "shubhanpura", "सुभानपुरा", "સુભાનપુરા"),
    "Tandalja": ("tandalja", "tandalaja", "तांदलजा", "તાંદલજા"),
    "Tarsali": ("tarsali", "तरसाली", "તરસાલી"),
    "Vasna": ("vasna", "vasana", "वासणा", "વાસણા"),
    "Waghodia Road": ("waghodia road", "vaghodia rd", "वाघोडिया रोड", "વાઘોડિયા રોડ"),
}

_CONSONANTS = dict(zip(
    "कखगघङचछजझञटठडढणतथदधनपफबभमयरलळवशषसह",
    ["k", "kh", "g", "gh", "n", "ch", "chh", "j", "jh", "n", "t", "th", "d", "dh", "n", "t", "th", "d", "dh", "n", "p", "ph", "b", "bh", "m", "y", "r", "l", "l", "v", "sh", "sh", "s", "h"],
))
_VOWELS = dict(zip("अआइईउऊऋएऐओऔऑऍ", ["a", "a", "i", "i", "u", "u", "ri", "e", "ai", "o", "au", "o", "e"]))
_SIGNS = dict(zip("ािीुूृेैोौॉॅ", ["a", "i", "i", "u", "u", "ri", "e", "ai", "o", "au", "o", "e"]))
_VIRAMA, _NUKTA = "्", "़"


def romanise(text: str) -> str:
    """Latin letters for Devanagari and Gujarati; other characters are kept.

    The silent final vowel is dropped, as in speech: अलकापुरी → alakapuri,
    નગર → nagar.
    """
    # The two Unicode blocks are laid out alike, 0x180 apart.
    text = "".join(chr(ord(c) - 0x180) if "\u0a80" <= c <= "\u0aff" else c for c in text)
    out: list[str] = []
    for i, char in enumerate(text):
        following = text[i + 1] if i + 1 < len(text) else ""
        if following == _NUKTA and i + 2 < len(text):
            following = text[i + 2]
        if char in _CONSONANTS:
            out.append(_CONSONANTS[char])
            if following in _CONSONANTS or following in ("ं", "ः"):
                out.append("a")
        elif char in _VOWELS:
            out.append(_VOWELS[char])
        elif char in _SIGNS:
            out.append(_SIGNS[char])
        elif char in ("ं", "ँ"):
            out.append("n")
        elif char not in (_VIRAMA, _NUKTA, "ः"):
            out.append(char)
    return "".join(out)


_SOUNDS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), value)
    for pattern, value in (
        (r"chh", "ch"), (r"sh", "s"), (r"ph", "f"), (r"w", "v"), (r"z", "j"), (r"q|ck", "k"),
        (r"x", "ks"), (r"ee|ii|ea|y(?![aeiou])", "i"), (r"oo|uu", "u"), (r"au|ow", "o"),
        (r"ao", "av"), (r"(?<=[kgcjtdpb])h", ""), (r"(.)\1+", r"\1"),
        (r"(?<=[bcdfghjklmnpqrstvxyz])a(?=[bcdfghjklmnpqrstvxyz])", ""), (r"(?<=.)a$", ""),
    )
)


def sound_key(text: str) -> str:
    """Key that joins common Indian spellings: Fategunj, Fatehganj and ફતેહગંજ meet."""
    words = []
    for word in name_key(romanise(name_key(text))).split():
        if not any(c.isdigit() for c in word):
            for pattern, value in _SOUNDS:
                word = pattern.sub(value, word) or word
        words.append(word)
    return " ".join(words)


_NUMBER = re.compile(
    r"(?:(?<![a-z0-9])(?!no\b)[a-z]{1,2}\s*[-/]?\s*)?(?<![0-9])[0-9]{1,5}"
    r"(?:\s*[-/]\s*[a-z0-9]{1,4})?(?![0-9])",
    re.IGNORECASE,
)


def house_number_key(text: str) -> str | None:
    """Canonical house or plot number: ``B 12/a`` and ``b-12-A`` both give ``B12A``."""
    match = _NUMBER.search(normalize_text(text))
    return re.sub(r"[^0-9A-Z]", "", match.group(0).upper()) if match else None


def find_locality(
    text: str, aliases: Mapping[str, Sequence[str]], *, key: Callable[[str], str] = sound_key
) -> str | None:
    """The longest locality of ``aliases`` whose name appears in ``text``."""
    fold = key
    padded, found = f" {fold(text)} ", []
    for name, variants in aliases.items():
        for variant in {name, *variants}:
            key_text = fold(variant)
            if f" {key_text} " in padded:
                found.append((len(key_text), name))
    return max(found)[1] if found else None


@dataclass(frozen=True, slots=True)
class NameMatch:
    item_id: str
    score: float


def _plain_key(text: str) -> str:
    """:func:`name_key` without a leading article: "The Dubai Mall" is "Dubai Mall"."""
    return name_key(text).removeprefix("the ")


class NameIndex:
    """TF-IDF over character n-grams of each name's ``key``, with cosine scores."""

    def __init__(
        self, items: Iterable[tuple[str, str]], *, sizes: tuple[int, ...] = (2, 3, 4),
        key: Callable[[str], str] = sound_key,
    ) -> None:
        self._sizes, self._key = sizes, key
        grams = [(item_id, self._grams(text)) for item_id, text in items]
        counts = Counter(g for _, row in grams for g in row)
        total = len(grams)
        self._idf = {g: math.log((1 + total) / (1 + n)) + 1 for g, n in counts.items()}
        self._postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        self._ids = [item_id for item_id, _ in grams]
        for row, (_, found) in enumerate(grams):
            weights = self._weigh(found)
            for gram, weight in weights.items():
                self._postings[gram].append((row, weight))

    def _grams(self, text: str) -> Counter[str]:
        found: Counter[str] = Counter()
        for word in self._key(text).split():
            padded = f" {word} "
            for size in self._sizes:
                found.update(padded[i : i + size] for i in range(len(padded) - size + 1))
        return found

    def _weigh(self, grams: Mapping[str, int]) -> dict[str, float]:
        raw = {
            g: (1 + math.log(n)) * self._idf[g] for g, n in grams.items() if g in self._idf
        }
        norm = math.sqrt(sum(v * v for v in raw.values()))
        return {g: v / norm for g, v in raw.items()} if norm else {}

    def search(self, text: str, limit: int = 5) -> list[NameMatch]:
        scores: dict[int, float] = defaultdict(float)
        for gram, weight in self._weigh(self._grams(text)).items():
            postings = self._postings[gram]
            if len(postings) > 0.5 * len(self._ids) and len(self._ids) > 50:
                continue  # "road" and "society" say nothing about which one.
            for row, value in postings:
                scores[row] += weight * value
        best = sorted(scores.items(), key=lambda kv: (-kv[1], self._ids[kv[0]]))[:limit]
        return [NameMatch(self._ids[row], min(1.0, score)) for row, score in best]


@dataclass(frozen=True, slots=True)
class AddressMatch:
    """Places the text may mean. ``destination_id`` is set only for a clear winner."""

    destination_id: str | None
    candidates: tuple[NameMatch, ...]
    parts: AddressParts
    landmark_id: str | None = None
    locality: str | None = None
    #: Map sources put this place more than 150 m apart.
    positions_disagree: bool = False


class AddressBook:
    """Named societies, areas and places of one dataset."""

    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset
        named = {c.compound_id: c.name for c in dataset.compounds if c.name}
        taken = set(named.values())
        named.update({a.area_id: a.name for a in dataset.areas if a.name and a.name not in taken})
        named.update({k: v for k, v in dataset.building_names.items() if v not in taken})
        named.update({p.place_id: p.name for p in dataset.places})
        self.names: dict[str, str] = {k: v for k, v in named.items() if v}
        indian = dataset.country == "IN"
        self._key = sound_key if indian else _plain_key
        self._indian = indian
        self._names = {
            k: (v, *dataset.other_names.get(k, ())) for k, v in self.names.items()
        }
        self._index = NameIndex(
            ((k, name) for k, every in self._names.items() for name in every), key=self._key
        )
        local = indian and dataset.box.intersects(region("vadodara").box)
        self._localities = LOCALITY_ALIASES if local else {}
        self._streets = StreetIndex(dataset.addresses, dataset.country)
        self._numbers: dict[str, list[str]] = {}
        for building_id, number in dataset.house_numbers.items():
            key = house_number_key(number)
            if key:
                self._numbers.setdefault(key, []).append(building_id)

    def match(
        self, text: str, *, min_score: float | None = None, min_lead: float = 0.08
    ) -> AddressMatch:
        """Resolve ``text``; ties and weak matches stay unresolved.

        ``min_score`` defaults to 0.62 in India, where it was tuned, and to 0.9
        elsewhere: a shop inside a department store shares most of its name.

        A mapped outline outranks business listings of the same name, whose positions are
        often hundreds of metres off. ``positions_disagree`` then says that one differs.

        When no name decides, a house number and street on which listings agree does.
        """
        if min_score is None:
            min_score = 0.62 if self.dataset.country == "IN" else 0.9
        parts = parse_address(text, country=self.dataset.country)
        # Beside a house number, a street is not the name of a place.
        street_name = parts.street if self._indian or parts.house is None else None
        pieces = [
            p for p in (parts.society, street_name, *parts.unparsed)
            if p and (len(self._key(p)) > 2 or not p.isascii())
        ]
        best: dict[str, float] = {}
        for piece in pieces:
            for match in self._index.search(piece, 20):
                score = match.score
                if score > 0.99 and not self._indian and not self._is_named(match.item_id, piece):
                    score = 0.85  # The same words in another order.
                best[match.item_id] = max(best.get(match.item_id, 0.0), score)
        listed = self.dataset.place
        ranked = sorted(best.items(), key=lambda kv: (-round(kv[1], 4), kv[0] in listed, kv[0]))
        every = [NameMatch(k, round(v, 4)) for k, v in ranked]
        rivals = [m for m in every[1:] if every[0].score - m.score < min_lead]
        clear = bool(every) and every[0].score >= min_score and (
            not rivals or self._only_listings(every[0], rivals)
        )
        landmark = None
        for reference in parts.landmarks:
            hits = self._index.search(reference.text, 2)
            if hits and hits[0].score >= min_score and (
                len(hits) == 1 or hits[0].score - hits[1].score >= min_lead
            ):
                landmark = hits[0].item_id
                break
        street = self._streets.find(text, parts.postal_code)
        resolved = every[0].item_id if clear else None
        others = [m.item_id for m in rivals] if clear else []
        if street is not None:
            if resolved is None:
                resolved = street.address_id
            else:
                others.append(street.address_id)
        return AddressMatch(
            resolved, tuple(every[:5]), parts, landmark,
            find_locality(text, self._localities, key=self._key),
            resolved is not None and any(self._far_apart(resolved, other) for other in others),
        )

    def _only_listings(self, top: NameMatch, rivals: Sequence[NameMatch]) -> bool:
        """Whether ``top`` is an outline and every rival a listing of the same name."""
        listed = self.dataset.place
        return top.item_id not in listed and all(
            m.item_id in listed and self._is_named(top.item_id, self.names[m.item_id])
            for m in rivals
        )

    def _is_named(self, item_id: str, text: str) -> bool:
        return self._key(text) in {self._key(name) for name in self._names[item_id]}

    def _far_apart(self, one: str, other: str) -> bool:
        from .doors import find_destination

        a, b = (find_destination(self.dataset, i) for i in (one, other))
        return a is not None and b is not None and distance_m(a.centre, b.centre) > 150
