"""Learned ranking, leakage guards, metrics and bounded work."""

import random
import subprocess
import sys
from datetime import datetime, timedelta

import pytest

from opentrace_ml.lastmile import (
    SCOOTER,
    DecisionStatus,
    LastMileRouter,
    LearnedEntranceRanker,
    NodePoint,
    PinStatus,
    RankingExample,
    baseline_score,
    split_examples,
)
from opentrace_ml.lastmile.entrances import FEATURES
from opentrace_ml.lastmile.evaluation import (
    error_summary,
    expected_calibration_error,
    paired_top1_difference,
    pin_metrics,
    ranking_metrics,
    selection_metrics,
)
from opentrace_ml.lastmile.simulation import simulate_decisions, simulate_grid
from opentrace_ml.lastmile.synthetic import DEMO_NOW, IST

START = datetime(2026, 1, 1, 9, 0, tzinfo=IST)
CALIBRATION, TEST = START + timedelta(days=90), START + timedelta(days=130)


@pytest.fixture(scope="module")
def examples():
    decisions = simulate_decisions(sites=150, deliveries=12, seed=11)
    return [e for d in decisions if (e := d.example()) is not None]


@pytest.fixture(scope="module")
def split(examples):
    return split_examples(examples, calibration_from=CALIBRATION, test_from=TEST)


def test_splits_share_no_site_and_never_look_back(split, examples):
    parts = [split.train, split.calibration, split.test]
    sites = [{e.site_id for e in part} for part in parts]
    assert not (sites[0] & sites[1] or sites[0] & sites[2] or sites[1] & sites[2])
    assert max(e.decided_at for e in split.train) < CALIBRATION
    assert min(e.decided_at for e in split.test) >= TEST
    assert sum(map(len, parts)) + split.dropped == len(examples)


def test_history_counts_only_earlier_deliveries():
    """Truncating the future must not change any past feature."""
    def rows(sites):
        return [(d.site_id, d.decided_at, [a.features for a in d.decision.ranked]) for d in sites]

    everything = list(simulate_decisions(sites=5, deliveries=10, seed=4))
    first = {}
    for item in everything:
        first.setdefault(item.site_id, item)
    # At a site's first delivery nobody has arrived yet.
    assert all(a.features["trip_support"] == 0 for d in first.values() for a in d.decision.ranked)
    assert rows(simulate_decisions(sites=3, deliveries=10, seed=4)) == rows(everything[:30])


def test_training_is_deterministic_and_refuses_leaky_or_unconfirmed_data(split):
    ranker = LearnedEntranceRanker.fit(split.train)
    assert LearnedEntranceRanker.fit(split.train[::-1]).weights == ranker.weights
    with pytest.raises(ValueError, match="sites must not appear"):
        ranker.calibrate(split.train)
    earlier = [
        RankingExample(e.group_id, e.site_id, START, e.features, e.chosen_index, True)
        for e in split.calibration
    ]
    with pytest.raises(ValueError, match="later than the training"):
        ranker.calibrate(earlier)
    first = split.train[0]
    guess = RankingExample(first.group_id, first.site_id, first.decided_at, first.features,
                           first.chosen_index, False)
    with pytest.raises(ValueError, match="confirmed"):
        LearnedEntranceRanker.fit([guess, *split.train])


def test_calibrated_ranker_round_trips_without_training_data(split):
    ranker = LearnedEntranceRanker.fit(split.train).calibrate(split.calibration, max_wrong_rate=0.3)
    assert ranker.auto_threshold is not None
    document = ranker.to_dict()
    assert "site" not in str(document)
    copy = LearnedEntranceRanker.from_dict(document)
    rows = split.test[0].features
    assert copy.probabilities(rows) == ranker.probabilities(rows)
    assert sum(copy.probabilities(rows)) == pytest.approx(1)
    with pytest.raises(ValueError, match="Unsupported"):
        LearnedEntranceRanker.from_dict({**document, "feature_version": "other"})
    # Too little evidence for a strict target: always ask instead.
    strict = LearnedEntranceRanker.fit(split.train).calibrate(
        split.calibration, max_wrong_rate=0.0001
    )
    assert strict.auto_threshold is None


def test_ranker_and_baseline_beat_chance_on_held_out_sites(split):
    ranker = LearnedEntranceRanker.fit(split.train)

    def top1(score):
        hits = [max(range(len(e.features)), key=score(e.features).__getitem__) == e.chosen_index
                for e in split.test]
        return sum(hits) / len(hits)

    chance = sum(1 / len(e.features) for e in split.test) / len(split.test)
    assert top1(ranker.scores) > chance + 0.2
    assert top1(lambda rows: [baseline_score(r) for r in rows]) > chance + 0.2


def test_scikit_learn_is_loaded_only_for_training():
    # The core package already imports parts of scikit-learn, so compare with it.
    code = (
        "import sys, opentrace_ml\n"
        "assert 'opentrace_ml.lastmile' not in sys.modules\n"
        "before = set(sys.modules)\n"
        "import opentrace_ml.lastmile as m\n"
        "m.LearnedEntranceRanker({n: 1.0 for n in m.FEATURES}).scores([])\n"
        "added = {name.split('.')[0] for name in set(sys.modules) - before}\n"
        "assert not {'sklearn', 'scipy', 'osmnx', 'torch', 'requests'} & added, added\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_metrics_on_hand_worked_cases():
    L, C, A = PinStatus.LIKELY_MISMATCH, PinStatus.CONSISTENT, PinStatus.AMBIGUOUS
    pins = pin_metrics([True, True, True, False, False], [L, L, C, L, A])
    assert pins.precision == pytest.approx(2 / 3)
    assert pins.recall == pytest.approx(2 / 3)
    assert pins.undecided_rate == pytest.approx(1 / 5)

    yes, ask = DecisionStatus.CONFIRMED, DecisionStatus.NEEDS_CONFIRMATION
    chosen = selection_metrics([yes, yes, yes, ask], [True, False, True, False])
    assert (chosen.coverage, chosen.confirmation_rate) == (0.75, 0.25)
    assert chosen.wrong_rate == pytest.approx(1 / 3)
    assert selection_metrics([ask], [True]).wrong_rate is None

    orders = [[0, 1, 2, 3], [1, 0, 2, 3], [3, 2, 1, 0]]
    ranking = ranking_metrics(orders, [0, 0, 0], ["a", "a", "b"])
    assert ranking.top1 == pytest.approx(1 / 3) and ranking.top3 == pytest.approx(2 / 3)
    assert ranking.top1_interval[0] <= ranking.top1 <= ranking.top1_interval[1]
    same = paired_top1_difference(orders, orders, [0, 0, 0], ["a", "a", "b"])
    assert same == {"difference": 0, "low": 0, "high": 0}

    assert error_summary([-1, 3])["mean"] == 2
    assert expected_calibration_error([0.8] * 5, [True] * 4 + [False]) == pytest.approx(0)
    assert expected_calibration_error([0.9, 0.9], [False, False]) == pytest.approx(0.9)
    assert set(FEATURES) == set(LearnedEntranceRanker(dict.fromkeys(FEATURES, 0.0)).weights)


def test_router_work_stays_linear_in_the_network():
    """Bounds the search by states instead of by wall-clock time, which CI cannot trust."""
    for size in (10, 20, 30):
        network = simulate_grid(size, random.Random(size))
        router = LastMileRouter(network, now=DEMO_NOW)
        search = router.route([NodePoint("n0_0")], [NodePoint(f"n{size - 1}_{size - 1}")], SCOOTER,
                              depart_at=DEMO_NOW)
        assert search.path is not None
        # At most one state per edge plus one per proper restriction prefix.
        prefixes = {r.path[:n] for r in network.restrictions for n in range(2, len(r.path))}
        assert search.expanded_states <= len(network.edges) + len(prefixes)
