"""A small CPU-trained entrance ranker with calibration and data-only export.

The model is a pairwise logistic regression over the same features the baseline
uses, so ``score = weights · features``. Candidate probabilities are a softmax of
those scores with one temperature, fitted on sites and times the weights never
saw. scikit-learn is imported only when training.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from .contracts import CONTRACT_VERSION, aware, finite, identifier, positive
from .entrances import FEATURE_VERSION, FEATURES

RANKER_KIND = "entrance-ranker/v1"


@dataclass(frozen=True, slots=True)
class RankingExample:
    """One past decision: the reachable candidates and the confirmed handover.

    ``features`` must have been computed at ``decided_at`` from evidence available
    then. ``label_confirmed`` is true only for handovers someone confirmed, never
    for a model's own earlier suggestion.
    """

    group_id: str
    site_id: str
    decided_at: datetime
    features: tuple[Mapping[str, float], ...]
    chosen_index: int
    label_confirmed: bool

    def __post_init__(self) -> None:
        identifier(self.group_id, "group_id")
        identifier(self.site_id, "site_id")
        aware(self.decided_at, "decided_at")
        object.__setattr__(self, "features", tuple(dict(row) for row in self.features))
        if len(self.features) < 2:
            raise ValueError("A ranking example needs at least two candidates")
        if self.chosen_index not in range(len(self.features)):
            raise ValueError("chosen_index must refer to a candidate")
        for row in self.features:
            _vector(row)


def _vector(row: Mapping[str, float]) -> list[float]:
    if set(row) != set(FEATURES):
        raise ValueError(f"Features must match {FEATURE_VERSION}")
    return [finite(row[name], name) for name in FEATURES]


@dataclass(frozen=True, slots=True)
class ExampleSplit:
    """Disjoint sites *and* ordered time ranges."""

    train: tuple[RankingExample, ...]
    calibration: tuple[RankingExample, ...]
    test: tuple[RankingExample, ...]
    dropped: int


def split_examples(
    examples: Sequence[RankingExample],
    *,
    calibration_from: datetime,
    test_from: datetime,
    seed: int = 0,
) -> ExampleSplit:
    """Hold out whole sites and later periods at once.

    A hash of the site assigns 60/20/20 % of sites to training, calibration and
    test. Training keeps only decisions before ``calibration_from``, calibration
    those before ``test_from``, test those after. Everything else is dropped.
    """
    if aware(test_from, "test_from") <= aware(calibration_from, "calibration_from"):
        raise ValueError("test_from must be after calibration_from")
    parts: tuple[list[RankingExample], ...] = ([], [], [])
    for item in sorted(examples, key=lambda e: (e.decided_at, e.group_id)):
        digest = hashlib.sha256(f"{seed}:{item.site_id}".encode()).digest()
        bucket = int.from_bytes(digest[:8], "big") / 2**64
        if bucket < 0.6:
            if item.decided_at < calibration_from:
                parts[0].append(item)
        elif bucket < 0.8:
            if calibration_from <= item.decided_at < test_from:
                parts[1].append(item)
        elif item.decided_at >= test_from:
            parts[2].append(item)
    kept = sum(map(len, parts))
    return ExampleSplit(tuple(parts[0]), tuple(parts[1]), tuple(parts[2]), len(examples) - kept)


def _softmax(scores: Sequence[float], temperature: float) -> list[float]:
    scaled = [s / temperature for s in scores]
    peak = max(scaled)
    weights = [math.exp(s - peak) for s in scaled]
    total = sum(weights)
    return [w / total for w in weights]


def _wilson_upper(errors: int, count: int, z: float = 1.645) -> float:
    """One-sided 95 % upper confidence bound of an error rate."""
    rate = errors / count
    centre = rate + z * z / (2 * count)
    spread = z * math.sqrt(rate * (1 - rate) / count + z * z / (4 * count * count))
    return (centre + spread) / (1 + z * z / count)


class LearnedEntranceRanker:
    """Linear ranker implementing :class:`EntranceRanker`."""

    feature_version = FEATURE_VERSION

    def __init__(
        self,
        weights: Mapping[str, float],
        *,
        temperature: float | None = None,
        auto_threshold: float | None = None,
        training_groups: int = 0,
    ) -> None:
        self._weights = dict(zip(FEATURES, _vector(weights)))
        if temperature is not None and finite(temperature, "temperature") <= 0:
            raise ValueError("temperature must be positive")
        if auto_threshold is not None:
            if temperature is None:
                raise ValueError("auto_threshold needs a calibrated temperature")
            if not 0 < finite(auto_threshold, "auto_threshold") <= 1:
                raise ValueError("auto_threshold must be in (0, 1]")
        self.temperature = temperature
        self.auto_threshold = auto_threshold
        self.training_groups = training_groups
        self._training_sites: frozenset[str] = frozenset()
        self._trained_until: datetime | None = None

    def __repr__(self) -> str:
        return (
            f"LearnedEntranceRanker(calibrated={self.temperature is not None}, "
            f"training_groups={self.training_groups})"
        )

    @property
    def weights(self) -> dict[str, float]:
        return dict(self._weights)

    @classmethod
    def fit(
        cls, examples: Sequence[RankingExample], *, regularization: float = 1.0
    ) -> LearnedEntranceRanker:
        """Fit pairwise weights. Every example must carry a confirmed label."""
        from sklearn.linear_model import LogisticRegression

        if len(examples) < 20:
            raise ValueError("At least 20 confirmed examples are required")
        if any(item.label_confirmed is not True for item in examples):
            raise ValueError("Training accepts confirmed handover labels only")
        strength = positive(regularization, "regularization")
        rows, labels, weights = [], [], []
        for item in sorted(examples, key=lambda e: (e.decided_at, e.group_id)):
            vectors = [_vector(row) for row in item.features]
            chosen = vectors[item.chosen_index]
            for index, other in enumerate(vectors):
                if index == item.chosen_index:
                    continue
                difference = [a - b for a, b in zip(chosen, other)]
                # Both orientations balance the classes; each decision weighs one.
                rows += [difference, [-d for d in difference]]
                labels += [1, 0]
                weights += [0.5 / (len(vectors) - 1) / strength] * 2
        # Dividing sample weights by the L2 strength equals setting C = 1 / strength,
        # and works across the scikit-learn versions that rename that parameter.
        model = LogisticRegression(fit_intercept=False, max_iter=1000)
        model.fit(rows, labels, sample_weight=weights)
        ranker = cls(
            dict(zip(FEATURES, (float(v) for v in model.coef_[0]))),
            training_groups=len(examples),
        )
        ranker._training_sites = frozenset(item.site_id for item in examples)
        ranker._trained_until = max(item.decided_at for item in examples)
        return ranker

    def calibrate(
        self,
        examples: Sequence[RankingExample],
        *,
        max_wrong_rate: float = 0.05,
        min_selected: int = 50,
    ) -> LearnedEntranceRanker:
        """Return a copy with a temperature and an automatic-selection threshold.

        ``examples`` must come from other sites and later times than training. The
        threshold is the lowest probability at which the 95 % upper bound of the
        wrong-selection rate stays within ``max_wrong_rate`` over at least
        ``min_selected`` decisions; if none qualifies it stays ``None`` and every
        contested choice asks for confirmation.
        """
        from scipy.optimize import minimize_scalar

        if len(examples) < 20:
            raise ValueError("At least 20 calibration examples are required")
        if any(item.label_confirmed is not True for item in examples):
            raise ValueError("Calibration accepts confirmed handover labels only")
        if self._training_sites & {item.site_id for item in examples}:
            raise ValueError("Calibration sites must not appear in the training data")
        if self._trained_until is not None and any(
            item.decided_at <= self._trained_until for item in examples
        ):
            raise ValueError("Calibration decisions must be later than the training data")
        scored = [(self.scores(item.features), item.chosen_index) for item in examples]

        def loss(log_temperature: float) -> float:
            temperature = math.exp(log_temperature)
            return -sum(
                math.log(max(_softmax(scores, temperature)[chosen], 1e-12))
                for scores, chosen in scored
            )

        best = minimize_scalar(loss, bounds=(-5.0, 5.0), method="bounded")
        temperature = math.exp(float(best.x))
        outcomes = []
        for scores, chosen in scored:
            probabilities = _softmax(scores, temperature)
            top = max(range(len(probabilities)), key=probabilities.__getitem__)
            outcomes.append((probabilities[top], top != chosen))
        outcomes.sort(reverse=True)
        threshold, wrong = None, 0
        for count, (probability, error) in enumerate(outcomes, start=1):
            wrong += error
            # Decisions tied at one probability are accepted or refused together.
            if count < len(outcomes) and outcomes[count][0] == probability:
                continue
            if count >= min_selected and _wilson_upper(wrong, count) <= max_wrong_rate:
                threshold = probability
        calibrated = LearnedEntranceRanker(
            self._weights, temperature=temperature, auto_threshold=threshold,
            training_groups=self.training_groups,
        )
        calibrated._training_sites = self._training_sites
        calibrated._trained_until = self._trained_until
        return calibrated

    def scores(self, features: Sequence[Mapping[str, float]]) -> list[float]:
        return [
            sum(w * v for w, v in zip(self._weights.values(), _vector(row))) for row in features
        ]

    def probabilities(self, features: Sequence[Mapping[str, float]]) -> list[float] | None:
        if self.temperature is None or not features:
            return None
        return _softmax(self.scores(features), self.temperature)

    def to_dict(self) -> dict[str, object]:
        """Data-only snapshot without training sites or examples."""
        return {
            "contract": CONTRACT_VERSION,
            "kind": RANKER_KIND,
            "feature_version": self.feature_version,
            "weights": self.weights,
            "temperature": self.temperature,
            "auto_threshold": self.auto_threshold,
            "training_groups": self.training_groups,
        }

    @classmethod
    def from_dict(cls, document: Mapping[str, object]) -> LearnedEntranceRanker:
        if (
            not isinstance(document, Mapping)
            or document.get("contract") != CONTRACT_VERSION
            or document.get("kind") != RANKER_KIND
            or document.get("feature_version") != FEATURE_VERSION
        ):
            raise ValueError("Unsupported entrance-ranker document")
        try:
            return cls(
                document["weights"],  # type: ignore[arg-type]
                temperature=document["temperature"],  # type: ignore[arg-type]
                auto_threshold=document["auto_threshold"],  # type: ignore[arg-type]
                training_groups=document["training_groups"],  # type: ignore[arg-type]
            )
        except (KeyError, TypeError) as error:
            raise ValueError("Malformed entrance-ranker document") from error
