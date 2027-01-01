"""In-memory parsers and observation-only playback view of library outputs."""

import csv
import io
import json
import random
import secrets
from dataclasses import replace
from datetime import datetime

from defusedxml import ElementTree

from opentrace_ml import lastmile as lm
from opentrace_ml.hmm_matching import HMMMapMatcher
from opentrace_ml.lastmile import synthetic as s
from opentrace_ml.lastmile.contracts import jsonable
from opentrace_ml.models import GeoPoint
from opentrace_ml.trace import TraceCleaningConfig, prepare_trace

MAX_POINTS = 1500


def parse_upload(raw, fmt):
    text = raw.decode("utf-8-sig")
    if fmt == "csv":
        rows = csv.DictReader(io.StringIO(text))
        records = (
            (r["longitude"], r["latitude"], r["timestamp"], r.get("accuracy_m", 10)) for r in rows
        )
    elif fmt == "gpx":
        root = ElementTree.fromstring(text, forbid_dtd=True)
        segments = root.findall(".//{*}trkseg")
        if len(segments) != 1:
            raise ValueError("One track segment required")
        records = (
            (p.attrib["lon"], p.attrib["lat"], p.findtext("{*}time"), 10)
            for p in segments[0].findall("{*}trkpt")
        )
    elif fmt == "geojson":
        doc = json.loads(text)
        if doc["type"] != "FeatureCollection":
            raise ValueError

        def points():
            for f in doc["features"]:
                g, props = f["geometry"], f["properties"]
                if f["type"] != "Feature":
                    raise ValueError
                if g["type"] == "Point":
                    yield *g["coordinates"][:2], props["timestamp"], props.get("accuracy_m", 10)
                elif g["type"] == "LineString" and len(doc["features"]) == 1:
                    for p, t in zip(g["coordinates"], props["times"], strict=True):
                        yield *p[:2], t, props.get("accuracy_m", 10)
                else:
                    raise ValueError

        records = points()
    else:
        raise ValueError
    fixes = []
    for lon, lat, stamp, accuracy in records:
        if len(fixes) >= MAX_POINTS or "T" not in stamp:
            raise ValueError
        at = datetime.fromisoformat(stamp)
        fix = lm.LocationObservation(
            float(lat), float(lon), float(accuracy), at, lm.ObservationSource.DEVICE_GPS
        )
        if fixes and (at - fixes[-1].observed_at).total_seconds() < 0.1:
            raise ValueError
        fixes.append(fix)
    if len(fixes) < 2 or (fixes[-1].observed_at - fixes[0].observed_at).total_seconds() > 86400:
        raise ValueError
    return fixes


def playback(fixes, network, profile, offline):
    start = fixes[0].observed_at
    tracker = lm.LiveTracker()
    frames = []
    points = []
    for f in fixes:
        t = round((f.observed_at - start).total_seconds(), 3)
        state = tracker.update(f, received_at=f.observed_at)
        frames.append(
            {
                "t": t,
                "at": f.observed_at.isoformat(),
                "raw": [f.longitude, f.latitude],
                "accuracy": f.accuracy_m,
                "kalman": state.position[::-1] if state.position and not state.projected else None,
                "uncertainty": state.uncertainty_m,
                "clean": None,
                "matched": None,
                "offline": offline and 30 <= t < 70,
            }
        )
        points.append(GeoPoint(f.latitude, f.longitude, t))
    tracker.clear()
    observed = lm.measure_observed_distance(points, duration_s=frames[-1]["t"], max_gap_s=20)
    indexed = {f["t"]: f for f in frames}
    try:
        segments = prepare_trace(
            [p for p, f in zip(points, fixes) if f.accuracy_m <= 40],
            trip_id="playback",
            secret_key=secrets.token_bytes(32),
            consent_granted=True,
            config=TraceCleaningConfig(max_speed_m_s=30, max_gap_seconds=20),
        )
    except ValueError:
        return frames, observed
    first = next(p.timestamp_seconds for p, f in zip(points, fixes) if f.accuracy_m <= 40)
    matcher = (
        HMMMapMatcher(network.matching_network(profile), sigma_m=4, beta_m=5) if network else None
    )
    for segment, offset in zip(segments.segments, segments.start_offsets_seconds):
        for p in segment.points:
            frame = indexed[round(first + offset + p.timestamp_seconds, 3)]
            frame["clean"] = [p.longitude, p.latitude]
        if matcher and len(segment.points) > 1:
            for obs in matcher.match(segment).observations:
                p = obs.matched_point
                if p:
                    indexed[round(first + offset + p.timestamp_seconds, 3)]["matched"] = [
                        p.longitude,
                        p.latitude,
                    ]
    return frames, observed


def simulated_fixes(line_points, start, speed_m_s, signal):
    """Invented GPS along a planned ride, with the fault the visitor chose."""
    fixes = s.synthetic_fixes(
        line_points,
        start=start,
        speed_m_s=speed_m_s,
        accuracy_m=4,
        noise_m=2,
        rng=random.Random(7),
    )
    for i, f in enumerate(fixes):
        if signal == "jump" and i == len(fixes) // 2:
            fixes[i] = replace(f, longitude=f.longitude + 0.002)
        elif signal == "drift":
            fixes[i] = replace(f, longitude=f.longitude + 0.00035 * i / len(fixes))
    if signal == "gps_gap":
        fixes = [f for i, f in enumerate(fixes) if not 15 < i < 35]
    return fixes


def analyze(fixes, card, *, network=None, profile=lm.SCOOTER, planned=None, offline=False):
    start, end = fixes[0].observed_at, fixes[-1].observed_at
    audit = lm.audit_distance(
        fixes,
        trip_start=start,
        trip_end=end,
        planned_m=planned,
        legs=[lm.TripLeg(lm.LegKind.DELIVERY, start, end)],
        network=network,
        profile=profile,
        consent=lm.ProcessingConsent(frozenset({"distance_audit"}), True),
    )
    if network is None:
        card = replace_basis(card)
    policy = payout_policy(card, start.date())
    payout = lm.reconcile_payout(
        policy, completed_at=end, reported_minor=card.reported, audit=audit, waiting_s=card.wait_s
    )
    frames, raw = playback(fixes, network, profile, offline)
    return {
        "frames": frames,
        "coverage": audit.coverage,
        "observed_m": raw.observed_m,
        "audit": jsonable(audit),
        "payout": jsonable(payout),
        "basis": card.basis,
    }


def payout_policy(card, effective_from, currency="INR", timezone="Asia/Kolkata"):
    """The fictional rate card as a library policy. Both demo maps are in India."""
    return lm.PayoutPolicy(
        "illustrative",
        "1",
        effective_from,
        card.base,
        0,
        (lm.DistanceSlab(card.threshold_m, card.first), lm.DistanceSlab(None, card.next)),
        frozenset({lm.LegKind.DELIVERY}),
        lm.DistanceBasis(card.basis),
        currency,
        timezone,
        waiting=lm.WaitingCharge(0, card.wait_rate),
        incentives=(lm.Incentive("bonus", card.incentive),),
    )


def replace_basis(card):
    return card.model_copy(update={"basis": "cleaned_gps"})
