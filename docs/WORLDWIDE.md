# Any place in the world

OpenTrace ML assumes no country. You name a place, prepare its open map once, and then
ask questions offline on a CPU. India was the first test area and keeps the most detailed
address rules. Accuracy outside India has not been measured with real deliveries, and
neither has accuracy inside it.

## Check a pin

```python
from opentrace_ml import OpenTrace

engine = OpenTrace(region="auto", language="auto", device="cpu")
result = engine.validate_pin(
    address="350 Fifth Avenue, New York, NY 10118",
    latitude=40.7484,
    longitude=-73.9857,
)
print(result.verdict, result.confidence, result.needs_confirmation)
print(result.alternative_entrances)
print(result.limitations)
```

This needs a map of Midtown Manhattan on your computer; see the next section. Without one
the status is `unavailable` and the reason `no_map_here`. It never guesses.

- `confidence` is the modelled probability that the pin is at the named place. It is
  `None` when it is not known. The model was tuned on simulated pins in Vadodara, India.
- `needs_confirmation` is true unless the evidence agrees.
- `alternative_entrances` are places to offer. A `street_side` is a street beside the
  building, not a door.
- `limitations` lists what the map lacks around the answer.

`language` accepts only `"auto"` and `device` only `"cpu"`, because nothing else exists
yet. `engine.coverage(latitude, longitude)` describes the map without asking a question.
Routes, entrances, traces and audits are available through
[`run_case`](FIELDKIT.md) for the same datasets.

## Prepare a place

```bash
pip install -e '.[fieldkit]'
```

```bash
python scripts/fieldkit/prepare.py download --box=-74.000,40.738,-73.972,40.760 --country US --timezone America/New_York --raw raw/midtown
```

```bash
python scripts/fieldkit/prepare.py build --raw raw/midtown --dataset-id midtown
```

A country with one clock needs no `--timezone`. Names for 23 cities replace the box and
the country, for example `--region tokyo` or `--region sao_paulo`. They are shortcuts with
hand-drawn extents, not tested claims about those cities. A box may not cross 180°.

## What depends on the country

| Topic | Rule |
| --- | --- |
| Postal codes | The country's own format. A well-formed code may still not exist. |
| Names | English, local-language and short names of a building all work: Burj Khalifa is mapped as برج خليفة. |
| Addresses | House number, street, unit, city and postal code. India also has societies, towers, landmarks, and Hindi and Gujarati spelling. Japanese block numbers are read. Other scripts are compared as written, not translated. |
| Money | Any ISO 4217 currency in whole minor units: cents, paise, yen, or a thousandth of a dinar. Rate cards state their currency and time zone; there is no default. Distance rates are per kilometre or per mile. |
| Kerb side | Traffic keeps left or right. Without a country, stops on divided roads are left out. |
| Roads without signs | Only what holds everywhere is assumed. Motorcycles on motorways and walking on cycle tracks stay *unknown* unless a country is listed. |
| Opening hours | Read in the local time zone, with daylight saving. Without a zone they stay unknown. |

Country facts come from Unicode CLDR and the IANA time-zone database, built by
`scripts/world/build_countries.py` into one 46 KB file. The driving side is our own list,
compared with the one in Overture Maps. They differ only for Laos, where traffic keeps
right.

## What we tried

Seven real map extracts of about 2 to 3 km each, release 2026-12-16.0. None is a field
test.

| Area | Roads | Road length with an access tag | Buildings, of them named | Gates |
| --- | --- | --- | --- | --- |
| New York, Midtown | 387 km | 8% | 5,072, 776 | 138 |
| London, West End | 362 km | 15% | 5,856, 1,731 | 912 |
| Tokyo, Ginza | 437 km | 15% | 7,682, 1,128 | 54 |
| Dubai, Downtown | 283 km | 30% | 1,779, 248 | 73 |
| Nairobi, centre | 196 km | 3% | 4,294, 437 | 60 |
| São Paulo, Paulista | 232 km | 10% | 10,381, 1,112 | 143 |
| Sydney, centre | 365 km | 18% | 2,954, 631 | 639 |

No extract has a mapped building entrance, because Overture does not carry them. Raw
OpenStreetMap files do; `prepare.py build-osm` reads them. The rest of the road length
relies on what its road class normally allows, so routes ask for confirmation.

### Street addresses

Overture's address theme did not help in the first three areas: its New York records are
marked proprietary, and the London area has none. So addresses are learned from public
business listings. Two or more must give the same number and street and stand within
100 m. Addresses with one listing are dropped, because they may be homes.

One fifth of the listings was held out and looked up in the rest
(`scripts/world/measure_listing_addresses.py`). The number formats of São Paulo and Sydney
were added after a first look at these listings.

| Area | Addresses kept | Held-out listings found | Median gap | 90% within | Over 100 m |
| --- | --- | --- | --- | --- | --- |
| New York | 4,732 | 78% | 4 m | 33 m | 3% |
| Sydney | 1,850 | 72% | 14 m | 62 m | 7% |
| London | 4,858 | 55% | 6 m | 35 m | 4% |
| São Paulo | 2,061 | 54% | 12 m | 46 m | 4% |
| Tokyo | 2,710 | 53% | 9 m | 62 m | 7% |
| Dubai | 86 | 3% | 20 m | 723 m | 24% |
| Nairobi | 30 | 0.2% | too few | too few | too few |

This measures whether listings agree, **not whether they are right**. They may share one
geocoder. Homes are mostly missing. In Dubai and Nairobi few buildings are known by number:
there, only named places can be found.

### Places with the same name

In Manhattan, a listing called "Empire State Building" lies about 1 km from the building. Of 369
names listed more than once there, 343 are spread over more than 150 m; many are chains. A
mapped outline therefore outranks a listing. When the only evidence is a listing, or
sources disagree, a distant pin is `ambiguous` and never `likely_mismatch`.

## Not done yet

- No accuracy figure for any country: that needs deliveries with confirmed doors, from
  people who agreed to share them.
- No language model, geocoder or vision model is included. Five were reviewed and none was
  added; see [Model review](MODEL_REVIEW.md).
- Most of the world has thinner maps than these areas. Read `coverage` first.
