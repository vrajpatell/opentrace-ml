"""Live tracking, offline queueing and replay."""

import random
import tracemalloc
from datetime import timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from opentrace_ml.lastmile import (
    IdempotentReceiver,
    InertialReading,
    LiveTracker,
    LocationObservation,
    Motion,
    ObservationSource,
    OfflineEventQueue,
    OverflowPolicy,
    ReasonCode,
    TrackerConfig,
    TrackState,
)
from opentrace_ml.lastmile._geometry import distance_m
from opentrace_ml.lastmile.events import EnqueueStatus, InMemoryStorage
from opentrace_ml.lastmile.synthetic import DEMO_NOW, at


def when(seconds):
    return DEMO_NOW + timedelta(seconds=seconds)


def fix(seconds, x, y=0.0, accuracy=5.0, **options):
    return LocationObservation(*at(x, y), accuracy, when(seconds), ObservationSource.DEVICE_GPS,
                               **options)


def ride(tracker, start, stop, step=1, speed=6.0):
    """Feed a straight eastward ride and return the last estimate."""
    estimate = None
    for second in range(start, stop, step):
        estimate = tracker.update(fix(second, speed * second), received_at=when(second))
    return estimate


def test_straight_ride_then_silence():
    tracker = LiveTracker()
    assert tracker.tick(when(-1)).state is TrackState.WAITING
    estimate = ride(tracker, 0, 30)
    assert (estimate.state, estimate.motion) == (TrackState.FRESH, Motion.MOVING)
    assert estimate.speed_m_s == pytest.approx(6, abs=0.3)
    previous = estimate.uncertainty_m
    # The last fix came at 29 s: fresh to 6 s, projected to 15 s, lost after 60 s.
    for age, state in ((5, "fresh"), (7, "degraded"), (15, "degraded"), (16, "stale"),
                       (60, "stale"), (61, "lost")):
        estimate = tracker.tick(when(29 + age))
        assert estimate.state == state, age
        assert estimate.gps_age_s == age
        if age <= 15:
            assert estimate.projected and ReasonCode.PROJECTED in estimate.reasons
            assert estimate.uncertainty_m > previous
            assert distance_m(estimate.position, at(6 * (29 + age), 0)) < estimate.uncertainty_m
            previous = estimate.uncertainty_m
        else:
            assert estimate.position is None and estimate.uncertainty_m is None
            assert estimate.last_known is not None
            assert estimate.motion is Motion.UNKNOWN


def test_recovery_after_a_gap_starts_a_new_segment():
    tracker = LiveTracker()
    ride(tracker, 0, 20)
    first = tracker.update(fix(60, 360), received_at=when(60))
    assert (first.state, first.segment) == (TrackState.RECOVERING, 1)
    states = [tracker.update(fix(s, 6 * s), received_at=when(s)) for s in (61, 62)]
    assert [s.state for s in states] == [TrackState.RECOVERING, TrackState.FRESH]
    assert ReasonCode.REACQUIRED in states[1].reasons


def test_bad_fixes_are_named_and_never_move_the_estimate():
    tracker = LiveTracker()
    ride(tracker, 0, 10)
    before = tracker.tick(when(9)).position
    cases = [
        (fix(9, 54), ReasonCode.FIX_DUPLICATE),
        (fix(9, 90), ReasonCode.FIX_OUT_OF_ORDER),  # same time, other place
        (fix(5, 30.5), ReasonCode.FIX_OUT_OF_ORDER),
        (fix(100, 60), ReasonCode.FIX_FROM_FUTURE),
        (fix(9.5, 57, accuracy=200.0), ReasonCode.FIX_INACCURATE),
        (fix(9.8, 900), ReasonCode.FIX_IMPLAUSIBLE),
    ]
    for item, reason in cases:
        estimate = tracker.update(item, received_at=when(10))
        assert reason in estimate.reasons, reason
    assert distance_m(before, tracker.tick(when(10)).last_known) < 1


def test_a_right_angle_turn_is_not_an_outlier():
    tracker = LiveTracker()
    ride(tracker, 0, 21, step=2)
    for second in range(22, 40, 2):
        estimate = tracker.update(fix(second, 120, 6 * (second - 20)), received_at=when(second))
        assert ReasonCode.FIX_ACCEPTED in estimate.reasons, second
    assert distance_m(estimate.position, at(120, 6 * 18)) < 5


def test_consistent_jump_is_accepted_only_after_several_fixes():
    tracker = LiveTracker()
    ride(tracker, 0, 10)
    states = [tracker.update(fix(s, 2000 + 6 * s), received_at=when(s)) for s in (10, 11, 12)]
    assert [ReasonCode.FIX_IMPLAUSIBLE in s.reasons for s in states] == [True, True, False]
    assert states[2].segment == 1


def test_stationary_noise_is_not_movement():
    rng = random.Random(3)
    tracker, moving = LiveTracker(), 0
    for second in range(0, 600, 2):
        item = fix(second, rng.gauss(0, 5), rng.gauss(0, 5), accuracy=7.5)
        moving += tracker.update(item, received_at=when(second)).motion is Motion.MOVING
    assert moving <= 6


def test_repeated_coordinates_are_ambiguous_until_motion_is_reported():
    still = LiveTracker()
    for second in range(8):
        estimate = still.update(fix(second, 0), received_at=when(second))
    assert estimate.motion is Motion.UNKNOWN
    frozen = LiveTracker()
    for second in range(8):
        frozen.add_inertial(InertialReading(when(second), 3.0, 0.9))
        estimate = frozen.update(fix(second, 0), received_at=when(second))
    assert ReasonCode.FIX_FROZEN in estimate.reasons


def test_network_and_gps_health_are_separate():
    tracker = LiveTracker()
    ride(tracker, 0, 10)
    indoors = tracker.heartbeat(when(60))
    assert (indoors.state, indoors.network_age_s) == (TrackState.STALE, 0)
    assert ReasonCode.NETWORK_STALE not in indoors.reasons
    offline = tracker.tick(when(95))
    assert ReasonCode.NETWORK_STALE in offline.reasons
    # A late batch refreshes the network, not the age of the position.
    late = tracker.update(fix(20, 120), received_at=when(100))
    assert (late.network_age_s, late.gps_age_s) == (0, 80)
    assert late.state is TrackState.LOST and late.position is None


def test_time_cannot_run_backwards_and_repr_is_private():
    tracker = LiveTracker()
    ride(tracker, 0, 5)
    with pytest.raises(ValueError, match="backwards"):
        tracker.tick(when(0))
    assert "22." not in repr(tracker) + repr(tracker.tick(when(5)))
    tracker.clear()
    assert tracker.tick(when(0)).state is TrackState.WAITING
    with pytest.raises(ValueError):
        TrackerConfig(fresh_s=30, max_prediction_s=10)


@settings(max_examples=60, deadline=None)
@given(st.lists(
    st.tuples(st.integers(0, 40), st.floats(-400, 400), st.floats(-400, 400), st.floats(1, 150)),
    max_size=30,
), st.integers(1, 90))
def test_replay_is_deterministic_and_estimates_are_causal(rows, tail):
    def run(items):
        tracker, clock, out = LiveTracker(), 0, []
        for lag, x, y, accuracy in items:
            clock += lag
            out.append(tracker.update(fix(clock, x, y, accuracy), received_at=when(clock)))
        return out, tracker, clock

    full, tracker, clock = run(rows)
    half, _, _ = run(rows[: len(rows) // 2])
    assert full[: len(half)] == half  # later data never changes earlier answers
    end = tracker.tick(when(clock + tail))
    assert (end.position is None) == (end.state in ("waiting", "stale", "lost"))
    if end.position is not None:
        assert end.uncertainty_m > 0


def test_tracker_memory_does_not_grow_with_the_trip():
    tracker = LiveTracker()
    ride(tracker, 0, 500)
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    ride(tracker, 500, 4000)
    growth = tracemalloc.get_traced_memory()[0] - before
    tracemalloc.stop()
    assert growth < 50_000


# --- Offline queue -------------------------------------------------------------------


def queue_with(count, **options):
    queue = OfflineEventQueue("trip", **options)
    results = [
        queue.enqueue("location", {"n": n}, recorded_at=when(n), event_id=f"e{n}")
        for n in range(count)
    ]
    return queue, results


def test_replay_resumes_after_a_lost_connection_without_duplicates():
    queue, _ = queue_with(6)
    receiver, applied = IdempotentReceiver(), []
    answers = iter([True, True, False] + [True] * 9)

    def send(event):
        if receiver.accept(event):
            applied.append(event.payload["n"])
        return next(answers)  # the third event arrives but its acknowledgement is lost

    first = queue.replay(send)
    assert (first.delivered, first.remaining, first.completed) == (2, 4, False)
    assert queue.replay(send).completed
    assert applied == [0, 1, 2, 3, 4, 5]
    assert receiver.missing("trip") == () and len(queue) == 0


def test_a_failing_sender_keeps_earlier_acknowledgements():
    queue, _ = queue_with(3)

    def send(event):
        if event.sequence == 2:
            raise ConnectionError
        return True

    with pytest.raises(ConnectionError):
        queue.replay(send)
    assert [e.sequence for e in queue.pending()] == [2, 3]


def test_overflow_is_reported_and_shows_up_as_a_gap():
    rejecting, results = queue_with(4, capacity=3)
    assert results[-1].status is EnqueueStatus.REJECTED_FULL
    assert rejecting.dropped == 1
    dropping, results = queue_with(5, capacity=3, overflow=OverflowPolicy.DROP_OLDEST)
    assert [r.dropped_sequence for r in results] == [None, None, None, 1, 2]
    receiver = IdempotentReceiver()
    dropping.replay(lambda event: receiver.accept(event) or True)
    assert receiver.missing("trip") == (1, 2)


def test_event_ids_retention_and_consent():
    queue, _ = queue_with(3, retention_s=100)
    again = queue.enqueue("location", {}, recorded_at=when(3), event_id="e1")
    assert again.status is EnqueueStatus.DUPLICATE
    queue.acknowledge([1])
    assert queue.enqueue("x", {}, recorded_at=when(3), event_id="e0").status == "duplicate"
    assert queue.purge_expired(when(102)) == 1
    with pytest.raises(ValueError, match="JSON"):
        queue.enqueue("location", {"x": float("nan")}, recorded_at=when(1), event_id="bad")
    queue.withdraw_consent()
    assert len(queue) == 0
    with pytest.raises(PermissionError):
        queue.enqueue("location", {}, recorded_at=when(9), event_id="e9")


def test_queue_survives_a_restart_through_its_storage():
    storage = InMemoryStorage()
    queue_with(3, storage=storage)[0].acknowledge([1])
    revived = OfflineEventQueue("trip", storage=storage)
    assert [e.sequence for e in revived.pending()] == [2, 3]
    assert revived.enqueue("x", {}, recorded_at=when(9), event_id="new").sequence == 4
    assert "payload=redacted" in repr(revived.pending()[0])


@settings(max_examples=100, deadline=None)
@given(st.lists(st.integers(1, 40), max_size=120), st.integers(1, 12))
def test_receiver_applies_each_sequence_once_with_bounded_memory(order, window):
    queue, _ = queue_with(40)
    events = {e.sequence: e for e in queue.pending()}
    receiver = IdempotentReceiver(window=window)
    applied = [n for n in order if receiver.accept(events[n])]
    assert len(applied) == len(set(applied))
    assert len(receiver._ahead.get("trip", ())) <= window
    if not receiver.lost:
        assert set(applied) == set(order)
