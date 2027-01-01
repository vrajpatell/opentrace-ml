"""An offline walk through one fictional delivery: plan, track, replay, audit.

Run ``opentrace-ml lastmile-demo``. The neighbourhood, trip and rate card are all
invented; see :mod:`opentrace_ml.lastmile.synthetic`.
"""

from __future__ import annotations

import random
from datetime import date, timedelta

from ._geometry import distance_m
from .contracts import RADIUS_68_OVER_SIGMA, LocationObservation, ProcessingConsent, jsonable
from .distance import LegKind, TripLeg, audit_distance
from .events import IdempotentReceiver, OfflineEventQueue, QueuedEvent
from .payout import (
    DistanceBasis,
    DistanceSlab,
    PayoutPolicy,
    PayoutReconciliation,
    reconcile_payout,
)
from .planner import LastMilePlan, plan_last_mile
from .router import RoutePath
from .synthetic import DEMO_NOW, build_network, build_scenario, synthetic_fixes
from .tracking import LiveTracker, TrackEstimate

#: An invented rate card: ₹30 covers 2 km, then ₹8/km prorated to the metre.
FICTIONAL_POLICY = PayoutPolicy(
    policy_id="fictional-demo-card",
    version="1",
    effective_from=date(2026, 1, 1),
    currency="INR",
    timezone="Asia/Kolkata",
    base_fee_minor=3000,
    included_distance_m=2000,
    slabs=(DistanceSlab(None, 800),),
    eligible_legs=frozenset({LegKind.DELIVERY}),
    distance_basis=DistanceBasis.MATCHED_NETWORK,
)

_SPEED_M_S = 5.0
_INTERVAL_S = 2.0
_WAIT_S = 300
_NOISE_M = 2.0
#: Seconds after leaving the pickup: no GPS fixes, then no network.
_GPS_GAP = (30, 70)
_NETWORK_GAP = (85, 125)


def _state(second: float, estimate: TrackEstimate) -> dict[str, object]:
    return {
        "at_s": second,
        "gps": estimate.state.value,
        "motion": estimate.motion.value,
        "position_shown": (
            "none" if estimate.position is None
            else "projected" if estimate.projected
            else "observed"
        ),
        "gps_age_s": estimate.gps_age_s,
        "network_age_s": estimate.network_age_s,
        "reasons": [r.value for r in estimate.reasons],
    }


def _changes(states: list[dict[str, object]]) -> list[dict[str, object]]:
    """Keep the first state and every later change in what a screen would show."""
    def shown(state: dict[str, object]) -> tuple[object, ...]:
        age = state["network_age_s"]
        stale = isinstance(age, float) and "network_stale" in state["reasons"]  # type: ignore
        return state["gps"], state["position_shown"] == "none", state["motion"], stale

    kept: list[dict[str, object]] = []
    previous: tuple[object, ...] | None = None
    for state in states:
        if shown(state) != previous:
            kept.append(state)
            previous = shown(state)
    return kept


def _record_trip(plan: LastMilePlan) -> tuple[list[LocationObservation], tuple[TripLeg, ...]]:
    """Synthetic noisy fixes: ride to the pickup, wait, ride to the gate."""
    rng = random.Random(7)
    noise = {"noise_m": _NOISE_M, "accuracy_m": _NOISE_M * RADIUS_68_OVER_SIGMA}

    def ride(name: str, start_s: float) -> list[LocationObservation]:
        return synthetic_fixes(
            plan.geometry[name], start=DEMO_NOW + timedelta(seconds=start_s),
            speed_m_s=_SPEED_M_S, interval_s=_INTERVAL_S, rng=rng, **noise,
        )

    first = ride("to_pickup", 0)
    arrived = (first[-1].observed_at - DEMO_NOW).total_seconds()
    door = plan.geometry["to_pickup"][-1]
    waiting = [
        synthetic_fixes(
            [door, door], start=DEMO_NOW + timedelta(seconds=arrived + s), speed_m_s=1.0,
            rng=rng, **noise,
        )[0]
        for s in range(int(_INTERVAL_S), _WAIT_S, int(_INTERVAL_S))
    ]
    second = ride("delivery", arrived + _WAIT_S)
    left, finished = second[0].observed_at, second[-1].observed_at
    legs = (
        TripLeg(LegKind.TO_PICKUP, DEMO_NOW, first[-1].observed_at),
        TripLeg(LegKind.WAITING, first[-1].observed_at, left),
        TripLeg(LegKind.DELIVERY, left, finished),
    )
    return [*first, *waiting, *second], legs


def _follow(
    fixes: list[LocationObservation], legs: tuple[TripLeg, ...]
) -> tuple[dict[str, object], list[LocationObservation]]:
    """Track the trip on the phone and on a dispatcher's screen across two outages."""
    left = legs[-1].start
    gps_off = [left + timedelta(seconds=s) for s in _GPS_GAP]
    net_off = [left + timedelta(seconds=s) for s in _NETWORK_GAP]
    received = {
        round((f.observed_at - DEMO_NOW).total_seconds()): f
        for f in fixes
        if not gps_off[0] < f.observed_at < gps_off[1]
    }
    phone, dispatcher = LiveTracker(), LiveTracker()
    queue, receiver = OfflineEventQueue("demo-trip"), IdempotentReceiver()
    phone_states, dispatcher_states = [], []
    seen: dict[str, int] = {"replayed": 0, "duplicates_ignored": 0}
    end = round((legs[-1].end - DEMO_NOW).total_seconds())
    for second in range(0, end + 1, int(_INTERVAL_S)):
        now = DEMO_NOW + timedelta(seconds=second)
        fix = received.get(second)
        online = not net_off[0] <= now < net_off[1]
        if fix is None:
            quiet = phone.heartbeat(now) if online else phone.tick(now)
            phone_states.append(_state(second, quiet))
        else:
            phone_states.append(_state(second, phone.update(fix, received_at=now)))
            queue.enqueue(
                "location", fix.to_dict(), recorded_at=now, event_id=f"fix-{second}"
            )

        def deliver(event: QueuedEvent, now=now) -> bool:
            if receiver.accept(event):
                item = LocationObservation.from_dict(event.payload)
                dispatcher.update(item, received_at=now)
            else:
                seen["duplicates_ignored"] += 1
            return True

        if online:
            waiting = queue.pending()
            if len(waiting) > 1:
                # The first upload succeeds but its acknowledgement is lost.
                deliver(waiting[0])
                seen["replayed"] = len(waiting)
            queue.replay(deliver)
            if not waiting:
                dispatcher.heartbeat(now)
        dispatcher_states.append(_state(second, dispatcher.tick(now)))
    ours, theirs = phone.tick(legs[-1].end), dispatcher.tick(legs[-1].end)
    assert ours.position is not None and theirs.position is not None
    return {
        "pickup_left_at_s": round((left - DEMO_NOW).total_seconds()),
        "gps_gap_s": list(_GPS_GAP),
        "network_gap_s": list(_NETWORK_GAP),
        "phone_changes": _changes(phone_states),
        "dispatcher_changes": _changes(dispatcher_states),
        "replay": {
            **seen,
            "lost": len(receiver.missing("demo-trip")),
            "final_disagreement_m": round(distance_m(ours.position, theirs.position), 3),
        },
    }, list(received.values())


def run_demo(scenario: str = "base") -> dict[str, object]:
    """Return the plan and, when a delivery route exists, tracking and audits."""
    plan = plan_last_mile(**build_scenario(scenario).arguments)  # type: ignore[arg-type]
    agreed = reconcile_payout(
        FICTIONAL_POLICY, completed_at=DEMO_NOW, eligible_distance_m=3250, reported_minor=3600
    )
    report: dict[str, object] = {
        "notice": "Fictional neighbourhood, trip and rate card. Not any company's data.",
        "scenario": scenario,
        "plan": plan.as_dict(),
        "tracking": None,
        "distance_audits": None,
        "payout_example_with_agreed_distance": jsonable(agreed),
    }
    if plan.delivery_path is None or plan.pickup_path is None:
        return report
    fixes, legs = _record_trip(plan)
    report["tracking"], observed = _follow(fixes, legs)
    network = build_network()
    audits = {}
    for name, items in (("complete_recording", fixes), ("with_gps_gap", observed)):
        audit = audit_distance(
            items, trip_start=DEMO_NOW, trip_end=legs[-1].end, legs=legs, network=network,
            planned_m=plan.pickup_path.distance_m + plan.delivery_path.distance_m,
            consent=ProcessingConsent(frozenset({"distance_audit"}), True),
        )
        payout = reconcile_payout(
            FICTIONAL_POLICY, completed_at=legs[-1].end, reported_minor=3000, audit=audit
        )
        audits[name] = {
            "coverage": audit.coverage,
            "distance": jsonable(audit),
            "payout": jsonable(payout),
        }
    report["distance_audits"] = audits
    return report


def _path_line(label: str, path: RoutePath | dict[str, object] | None) -> list[str]:
    if not isinstance(path, dict):
        return [f"  {label}: none"]
    portions = path["portions"]
    assert isinstance(portions, list)
    return [
        f"  {label}: {path['distance_m']:.0f} m",
        "    " + " > ".join(str(p["edge_id"]) for p in portions),
    ]


def _payout_text(result: dict[str, object] | PayoutReconciliation) -> str:
    assert isinstance(result, dict)
    if result["status"] == "indeterminate":
        return f"indeterminate ({', '.join(result['reasons'])})"  # type: ignore[arg-type]
    expected, reported = result["expected_minor"], result["reported_minor"]
    difference = result["difference_minor"]
    assert isinstance(expected, int) and isinstance(reported, int) and isinstance(difference, int)
    return (
        f"expected ₹{expected / 100:.2f}, reported ₹{reported / 100:.2f}, "
        f"expected minus reported {difference / 100:+.2f} ({result['status']})"
    )


def format_demo(report: dict) -> str:
    """Render :func:`run_demo` output as short plain text."""
    plan = report["plan"]
    lines = [report["notice"], f"Scenario: {report['scenario']}", "", f"Plan: {plan['status']}"]
    for label, decision in (("Pickup", plan["pickup"]), ("Drop-off", plan["dropoff"])):
        if decision is None:
            lines.append(f"  {label}: not chosen")
            continue
        chosen = "no choice" if decision["selected"] is None else decision["selected"]["entrance_id"]
        lines.append(f"  {label}: {chosen} ({', '.join(decision['reasons'])})")
        for item in decision["eliminated"]:
            lines.append(f"    ruled out {item['entrance_id']}: {', '.join(item['reasons'])}")
    if plan["questions"]:
        lines.append(f"  Ask a person: {', '.join(plan['questions'])}")
    lines += _path_line("Ride to pickup", plan["pickup_path"])
    lines += _path_line("Ride to gate", plan["delivery_path"])
    lines += _path_line("Walk", plan["walking_path"])
    tracking = report["tracking"]
    if tracking is not None:
        lines += ["", "Tracking (seconds from start, phone's view):"]
        lines += [
            f"  {s['at_s']:>4}  {s['gps']:<10} {s['motion']:<10} position {s['position_shown']}"
            for s in tracking["phone_changes"]
        ]
        replay = tracking["replay"]
        lines.append(
            f"  After the network returned: {replay['replayed']} queued fixes sent, "
            f"{replay['duplicates_ignored']} duplicate ignored, {replay['lost']} lost"
        )
    for name, item in (report["distance_audits"] or {}).items():
        distance = item["distance"]
        lines += ["", f"Distance audit, {name.replace('_', ' ')}:"]
        lines.append(
            f"  planned {distance['planned_m']:.0f} m, raw GPS {distance['raw_gps_m']:.0f} m, "
            f"cleaned {distance['cleaned_m']:.0f} m, on roads {distance['matched_m']:.0f} m"
        )
        lines.append(
            f"  {item['coverage']:.0%} of the trip observed, "
            f"{len(distance['missing'])} missing interval(s)"
        )
        lines.append(f"  Fictional payout: {_payout_text(item['payout'])}")
    lines += [
        "",
        "Fictional payout for an agreed 3,250 m:",
        f"  {_payout_text(report['payout_example_with_agreed_distance'])}",
    ]
    return "\n".join(lines)
