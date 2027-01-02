"""Deterministic NSGA-II sorting, selection and exact dominated hypervolume.

All internal axes are minimized. A missing coordinate compares worse than
every finite value, but never enters a distance span or a hypervolume box.
Integer coordinates remain integers through comparisons, including mixed
comparisons with floats. Only parent draws advance the selector's private RNG.
"""

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Real
from typing import Any

from openevolve.config import ParetoObjective, ParetoSelectionConfig
from openevolve.utils.metrics_utils import is_failed_evaluation

Number = int | float
Vector = tuple[Number | None, ...]
Candidates = Mapping[str, Mapping[str, Any]]
Objectives = Sequence[ParetoObjective]
Reference = Mapping[str, Number] | Sequence[Number]
Point = tuple[Fraction, ...]


@dataclass(frozen=True)
class ParetoFrontResult:
    """ID-sorted fronts, zero-based ranks and within-front crowding distances."""

    fronts: tuple[tuple[str, ...], ...]
    ranks: dict[str, int]
    crowding_distances: dict[str, float]


def _coordinate(value: Any, direction: str) -> Number | None:
    """Convert a scalar to minimization space, promoting integral scalars before negation."""
    if isinstance(value, bool):
        return None
    number: Number
    if isinstance(value, Integral):
        number = int(value)
    elif isinstance(value, Real):
        try:
            number = float(value)
        except OverflowError:
            return None
        if not math.isfinite(number):
            return None
    else:
        return None
    return number if direction == "min" else -number


def _vectors(candidate_metrics: Candidates, objectives: Objectives) -> dict[str, Vector]:
    """Apply failure flags before reading any objective, even for partial results."""
    error_objective = any(obj.metric == "error" for obj in objectives)
    failed_vector = (None,) * len(objectives)
    vectors = {}
    for pid in sorted(candidate_metrics):
        metrics = candidate_metrics[pid]
        # Ignore only numeric error measurements for failure detection. Delegate
        # crash strings, boolean flags and scalar-safe cascade checks to the
        # shared helper. Keep an entry even when error is the only metric.
        flags = metrics if isinstance(metrics, dict) else dict(metrics)
        error = metrics.get("error")
        if error_objective and isinstance(error, Real) and not isinstance(error, bool):
            flags = {**flags, "error": None}
        vectors[pid] = (
            failed_vector
            if is_failed_evaluation(flags)
            else tuple(_coordinate(metrics.get(obj.metric), obj.direction) for obj in objectives)
        )
    return vectors


def _sort_fronts(vectors: Mapping[str, Vector]) -> list[list[str]]:
    """Deb et al. (2002) fast non-dominated sort in O(M N²) time.

    Compare each unordered pair once. Removing a front releases exactly
    those successors whose last remaining dominator was in that front.
    """
    ids = list(vectors)  # _vectors builds this mapping in sorted ID order
    points = [tuple(math.inf if v is None else v for v in vectors[pid]) for pid in ids]
    successors: list[list[int]] = [[] for _ in ids]
    counts = [0] * len(ids)
    for i, a in enumerate(points):
        for j in range(i + 1, len(ids)):
            better = worse = False
            for x, y in zip(a, points[j]):
                better |= x < y
                worse |= x > y
                if better and worse:
                    break
            if better == worse:  # equal or incomparable
                continue
            first, second = (i, j) if better else (j, i)
            successors[first].append(second)
            counts[second] += 1

    fronts = []
    current = [i for i, count in enumerate(counts) if count == 0]
    while current:
        fronts.append([ids[i] for i in sorted(current)])
        following = []
        for i in current:
            for j in successors[i]:
                counts[j] -= 1
                if counts[j] == 0:
                    following.append(j)
        current = following
    return fronts


def fast_non_dominated_sort(
    candidate_metrics: Candidates, objectives: Objectives
) -> list[list[str]]:
    """Partition all candidates into successive Pareto fronts, best first."""
    return _sort_fronts(_vectors(candidate_metrics, objectives))


def compute_crowding_distances(
    front_ids: Sequence[str], vectors: Mapping[str, Sequence[Number | None]]
) -> dict[str, float]:
    """Sum normalized neighbor gaps over finite coordinates within one front.

    A sole valid point on an axis is an extreme. A constant axis shared by
    multiple members has no extremes and contributes nothing. Convert mixed
    values to rationals *before* subtraction to preserve small integer gaps.
    """
    distances = dict.fromkeys(front_ids, 0.0)
    if not front_ids:
        return distances
    for m in range(len(vectors[front_ids[0]])):
        ordered = sorted(
            (v, pid) for pid in front_ids if (v := _coordinate(vectors[pid][m], "min")) is not None
        )
        if not ordered:
            continue
        if len(ordered) == 1:
            distances[ordered[0][1]] = math.inf
            continue
        lo, hi = ordered[0][0], ordered[-1][0]
        if lo == hi:
            continue
        distances[ordered[0][1]] = distances[ordered[-1][1]] = math.inf
        values: Sequence[Number | Fraction] = [v for v, _ in ordered]
        if any(isinstance(v, int) for v in values):
            values = [Fraction(v) for v in values]
        elif not math.isfinite(hi - lo):
            scale = max(abs(lo), abs(hi))
            values = [v / scale for v, _ in ordered]
        span = values[-1] - values[0]
        for i in range(1, len(ordered) - 1):
            gap = values[i + 1] - values[i - 1]
            distances[ordered[i][1]] += float(gap / span)
    return distances


def _rank(vectors: Mapping[str, Vector]) -> ParetoFrontResult:
    """Compute distances separately for each rank."""
    fronts = tuple(tuple(front) for front in _sort_fronts(vectors))
    ranks = {pid: i for i, front in enumerate(fronts) for pid in front}
    distances = {}
    for front in fronts:
        distances.update(compute_crowding_distances(front, vectors))
    return ParetoFrontResult(fronts, ranks, distances)


def _front(points: Sequence[Point]) -> list[Point]:
    """Prune repeated and dominated boxes in lexicographic order (3+ dimensions)."""
    frontier: list[Point] = []
    for point in sorted(set(points)):
        if not any(all(x <= y for x, y in zip(other, point)) for other in frontier):
            frontier.append(point)
    return frontier


def _slice_volume(points: list[Point], reference: Point) -> Fraction:
    """Hypervolume by slicing objectives (HSO), with an exact 2D staircase base.

    Higher-dimensional inputs are sorted, non-dominated points. Each slab
    extends to the next first coordinate and covers the union of projections
    of all boxes active so far. The 2D sweep prunes dominated points inline.
    """
    volume = Fraction(0)
    if len(reference) == 2:
        top = reference[1]
        for x, y in sorted(points):
            if y < top:
                volume += (reference[0] - x) * (top - y)
                top = y
        return volume

    active: list[Point] = []
    for i, point in enumerate(points):
        active.append(point[1:])
        right = points[i + 1][0] if i + 1 < len(points) else reference[0]
        if right > point[0]:
            projection = _front(active) if len(reference) > 3 else active
            volume += (right - point[0]) * _slice_volume(projection, reference[1:])
    return volume


def compute_hypervolume(
    candidate_metrics: Candidates,
    objectives: Objectives,
    reference_point: Reference | None = None,
    *,
    max_exact_high_dim_points: int = 64,
) -> float | None:
    """Return the exact union volume rounded once to float, or None if unavailable.

    Override references in raw units by metric name or in objective order.
    Only complete points strictly better on every axis contribute. A missing
    reference or an unrepresentable result returns None. For four or more
    axes, exact slicing can be exponential, so fronts over the unique point
    limit return None. Increase the limit explicitly to accept that cost.
    """
    if not objectives:
        return None
    ref = []
    for i, obj in enumerate(objectives):
        raw = obj.reference
        if isinstance(reference_point, Mapping):
            raw = reference_point.get(obj.metric, raw)
        elif reference_point is not None:
            if len(reference_point) != len(objectives):
                return None
            raw = reference_point[i]
        coordinate = _coordinate(raw, obj.direction)
        if coordinate is None:
            return None
        ref.append(Fraction(coordinate))

    points = []
    for vector in _vectors(candidate_metrics, objectives).values():
        if all(v is not None and v < r for v, r in zip(vector, ref)):
            points.append(tuple(Fraction(v) for v in vector if v is not None))
    if not points:
        return 0.0
    if len(ref) >= 3:
        points = _front(points)
        if len(ref) >= 4 and len(points) > max_exact_high_dim_points:
            return None
    if len(ref) == 1:
        volume = ref[0] - min(points)[0]
    else:
        volume = _slice_volume(points, tuple(ref))
    try:
        result = float(volume)
    except OverflowError:
        return None
    if not math.isfinite(result):
        return None
    return result


def compute_pareto_summary(
    candidate_metrics: Candidates, objectives: Objectives, reference_point: Reference | None = None
) -> dict[str, Any]:
    """Report raw finite ranges and hypervolume of the first front without drawing a parent."""
    vectors = _vectors(candidate_metrics, objectives)
    fronts = _sort_fronts(vectors)
    frontier = fronts[0] if fronts else []
    ranges = {}
    for m, obj in enumerate(objectives):
        values = [
            v if obj.direction == "min" else -v
            for pid in frontier
            if (v := vectors[pid][m]) is not None
        ]
        if values:
            ranges[obj.metric] = {"min": min(values), "max": max(values)}
    return {
        "front_size": len(frontier),
        "num_fronts": len(fronts),
        "total_candidates": len(vectors),
        "frontier_ids": frontier,
        "hypervolume": compute_hypervolume(
            {pid: candidate_metrics[pid] for pid in frontier}, objectives, reference_point
        ),
        "objective_ranges": ranges,
    }


def _disperse(
    ordered: list[str], vectors: Mapping[str, Vector], parent: Vector, count: int
) -> list[str]:
    """Greedy max-min dispersion in a partial front ordered by crowding then ID.

    Prefer a seed improving on the parent. Normalize each finite axis to
    [0, 1], placing missing values at the worst end. Keep only the nearest
    squared Euclidean distance per remaining point as the selection grows.
    """

    def improves(pid: str) -> bool:
        return any(x is not None and (y is None or x < y) for x, y in zip(vectors[pid], parent))

    seed = next((pid for pid in ordered if improves(pid)), ordered[0])
    positions: dict[str, list[float]] = {pid: [] for pid in ordered}
    for m in range(len(vectors[seed])):
        finite = [v for pid in ordered if (v := vectors[pid][m]) is not None]
        if not finite:
            continue
        low = Fraction(min(finite))
        span = Fraction(max(finite)) - low
        for pid in ordered:
            v = vectors[pid][m]
            if v is None:
                positions[pid].append(1.0)
            else:
                positions[pid].append(float((Fraction(v) - low) / span) if span else 0.0)
    selected = [seed]
    nearest = {pid: math.inf for pid in ordered if pid != seed}
    while len(selected) < count:
        last = positions[selected[-1]]
        for pid, previous in nearest.items():
            distance = sum((x - y) ** 2 for x, y in zip(positions[pid], last))
            nearest[pid] = min(previous, distance)
        # max keeps insertion order on ties (highest crowding, then lowest ID).
        chosen = max(nearest, key=nearest.__getitem__)
        selected.append(chosen)
        del nearest[chosen]
    return selected


class ParetoSelector:
    """Island-local NSGA-II selection with an isolated, checkpointable random stream."""

    def __init__(self, config: ParetoSelectionConfig, fallback_seed: int | None = None) -> None:
        self.objectives = tuple(config.objectives)
        self.selection_mode = config.selection_mode
        self.tournament_size = config.tournament_size
        self.front_decay = config.front_decay
        self.rng = random.Random(config.seed if config.seed is not None else fallback_seed)

    def get_state(self) -> tuple[Any, ...]:
        """Return a JSON-round-trippable MT19937 state."""
        return self.rng.getstate()

    def set_state(self, state: Sequence[Any]) -> None:
        """Validate all MT19937 words, cursor and Gaussian cache before restoring."""
        if not isinstance(state, (tuple, list)) or len(state) != 3:
            raise ValueError("pareto RNG state must be (version, internal, gauss_next)")
        version, internal, gauss_next = state
        if type(version) is not int or version != 3:
            raise ValueError("pareto RNG state version must be 3")
        if not isinstance(internal, (list, tuple)) or len(internal) != 625:
            raise ValueError("pareto RNG state vector must have 625 entries")
        if any(type(word) is not int or not 0 <= word < 2**32 for word in internal):
            raise ValueError("pareto RNG state words must be integers in [0, 2**32)")
        if not any(internal[:624]):
            raise ValueError("pareto RNG state vector must not be all zeros")
        if internal[624] > 624:
            raise ValueError("pareto RNG state cursor must be in [0, 624]")
        if gauss_next is not None and (
            not isinstance(gauss_next, float) or not math.isfinite(gauss_next)
        ):
            raise ValueError("pareto RNG gauss_next must be a finite float or null")
        self.rng.setstate((version, tuple(internal), gauss_next))

    def rank_population(self, candidate_metrics: Candidates) -> ParetoFrontResult:
        """Rank the supplied population without mutating metrics or consuming RNG."""
        return _rank(_vectors(candidate_metrics, self.objectives))

    def select(self, candidate_metrics: Candidates) -> str | None:
        """Sample one parent by crowded tournament, front weight or crowding weight."""
        ids = sorted(candidate_metrics)
        if len(ids) < 2:
            return ids[0] if ids else None
        result = self.rank_population(candidate_metrics)
        distances = result.crowding_distances
        if self.selection_mode == "nsga2_tournament":
            contestants = self.rng.sample(ids, min(self.tournament_size, len(ids)))
            scores = {pid: (result.ranks[pid], -distances[pid]) for pid in contestants}
            best = min(scores.values())
            winners = [pid for pid in contestants if scores[pid] == best]
            return winners[0] if len(winners) == 1 else self.rng.choice(winners)

        # The first weight is always one. Later powers can safely underflow
        # to zero and no weight can exceed one before crowding adjustment.
        weights = [self.front_decay**r for r in range(len(result.fronts))]
        if self.selection_mode == "front_weighted":
            rank = self.rng.choices(range(len(weights)), weights=weights, k=1)[0]
            return self.rng.choice(result.fronts[rank])

        adjusted = {}
        for rank, front in enumerate(result.fronts):
            largest = max((distances[p] for p in front if math.isfinite(distances[p])), default=0.0)
            for pid in front:
                cd = distances[pid]
                if math.isinf(cd):
                    factor = 3.0 if largest else 2.0
                else:
                    factor = 1.0 + cd / largest if largest else 1.0
                adjusted[pid] = weights[rank] * factor
        return self.rng.choices(ids, weights=[adjusted[pid] for pid in ids], k=1)[0]

    def select_inspirations(
        self, candidate_metrics: Candidates, parent_id: str, n: int
    ) -> list[str]:
        """Fill the budget by rank, spreading picks across a partially fitting front."""
        if n <= 0:
            return []
        vectors = _vectors(candidate_metrics, self.objectives)
        parent = vectors.pop(parent_id, ())
        result = _rank(vectors)
        chosen: list[str] = []
        for front in result.fronts:
            ordered = sorted(front, key=lambda pid: (-result.crowding_distances[pid], pid))
            remaining = n - len(chosen)
            if len(front) > remaining:
                chosen.extend(_disperse(ordered, vectors, parent, remaining))
                break
            chosen.extend(ordered)
            if len(chosen) == n:
                break
        return chosen

    def select_archive(self, candidate_metrics: Candidates, archive_size: int) -> list[str]:
        """Admit whole fronts, then truncate the last front by descending crowding."""
        if archive_size <= 0:
            return []
        if len(candidate_metrics) <= archive_size:
            return sorted(candidate_metrics)
        result = self.rank_population(candidate_metrics)
        chosen: list[str] = []
        for front in result.fronts:
            remaining = archive_size - len(chosen)
            if len(front) > remaining:
                ordered = sorted(front, key=lambda pid: (-result.crowding_distances[pid], pid))
                chosen.extend(ordered[:remaining])
                break
            chosen.extend(front)
            if len(chosen) == archive_size:
                break
        return chosen

    def summarize(
        self, candidate_metrics: Candidates, reference_point: Reference | None = None
    ) -> dict[str, Any]:
        """Return frontier IDs, ranges and optional hypervolume for monitoring."""
        return compute_pareto_summary(candidate_metrics, self.objectives, reference_point)
