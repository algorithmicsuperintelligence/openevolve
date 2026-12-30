"""Decision hooks for population management.

Strategies inspect detached snapshots and return decisions. ProgramDatabase owns
all changes to programs, islands, feature maps, and the archive.
"""

import math
from dataclasses import dataclass
from numbers import Real
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class ProgramState:
    id: str
    code: str
    metrics: Mapping[str, Any]
    generation: int
    parent_id: Optional[str]
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class PopulationSnapshot:
    programs: Mapping[str, ProgramState]
    islands: Tuple[frozenset[str], ...]
    feature_maps: Tuple[Mapping[str, str], ...]
    archive: frozenset[str]
    best_program_id: Optional[str]
    population_limit: int
    archive_limit: int
    feature_dimensions: Tuple[str, ...]
    generations: Tuple[int, ...]
    last_migration_generation: int
    migration_interval: int
    migration_rate: float
    last_iteration: int


@dataclass(frozen=True)
class ArchiveDecision:
    add: bool
    evict_id: Optional[str] = None


@dataclass(frozen=True)
class MigrationMove:
    program_id: str
    target_island: int


@dataclass(frozen=True)
class PopulationStrategy:
    """Override only the decisions needed; omitted hooks use existing rules.

    ``admit`` may reject a candidate after the initial seed, but cannot bypass
    database novelty checks.
    ``evict`` must return exactly the required number of eligible program IDs.
    ``select_inspirations`` returns up to the requested number of distinct
    non-parent IDs from the requested island, in prompt order.
    ``select_parent`` returns one existing program ID from the requested
    island, replacing the default exploration/exploitation/random sampler.
    ``migrate`` returns moves; the database copies programs and checks duplicates.
    """

    admit: Optional[Callable[[PopulationSnapshot, ProgramState, int], bool]] = None
    replace_cell: Optional[
        Callable[[PopulationSnapshot, ProgramState, ProgramState, int], bool]
    ] = None
    archive: Optional[Callable[[PopulationSnapshot, ProgramState], ArchiveDecision]] = None
    evict: Optional[Callable[[PopulationSnapshot, int, frozenset[str]], Sequence[str]]] = None
    migration_due: Optional[Callable[[PopulationSnapshot], bool]] = None
    migrate: Optional[Callable[[PopulationSnapshot], Sequence[MigrationMove]]] = None
    select_inspirations: Optional[
        Callable[[PopulationSnapshot, ProgramState, int, int], Sequence[str]]
    ] = None
    select_parent: Optional[Callable[[PopulationSnapshot, int], str]] = None


def pareto_inspirations(*, maximize: str, minimize: str):
    """Select a spread of quality/cost trade-offs from the requested island."""
    from openevolve.utils.metrics_utils import is_failed_evaluation

    if not maximize or not minimize or maximize == minimize:
        raise ValueError("maximize and minimize must name two distinct metrics")

    def select(state: PopulationSnapshot, parent: ProgramState, island: int, limit: int):
        if limit <= 0:
            return []
        points = []
        for pid in state.islands[island]:
            if pid == parent.id:
                continue
            metrics = state.programs[pid].metrics
            quality, cost = metrics.get(maximize), metrics.get(minimize)
            # Integers are finite even when math.isfinite cannot convert them to float.
            if is_failed_evaluation(metrics) or not all(
                isinstance(x, Real)
                and not isinstance(x, bool)
                and (isinstance(x, int) or math.isfinite(x))
                for x in (quality, cost)
            ):
                continue
            points.append((quality, cost, pid))

        # Visit cheaper programs first on a quality tie. A point survives iff
        # it improves on the cost of every higher or equally scoring point.
        points.sort(key=lambda p: (p[1], p[2]))
        points.sort(key=lambda p: p[0], reverse=True)
        front = []
        best_cost = math.inf
        for _, cost, pid in points:
            if cost < best_cost:
                front.append(pid)
                best_cost = cost

        if len(front) <= limit or limit == 1:
            return front[:limit]
        # Keep both endpoints and space the other choices by frontier rank.
        return [front[i * (len(front) - 1) // (limit - 1)] for i in range(limit)]

    return select
