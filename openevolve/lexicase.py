"""Epsilon-lexicase parent selection (La Cava et al., arXiv:1905.13266).

Cases are shuffled with an isolated RNG and candidates are filtered case by
case: a candidate passes when its error is within epsilon of the best error
among the survivors. "fixed" uses one epsilon in raw metric units; "mad"
recomputes epsilon per case as the median absolute deviation of the surviving
candidates' finite errors (the paper's dynamic automatic-epsilon variant).
Only the explicitly configured case metrics are read.
"""

import math
import random
from statistics import median
from typing import Any, Mapping, Optional, Sequence, Tuple

from openevolve.config import LexicaseSelectionConfig


def _finite_error(value: Any, direction: str) -> float:
    """Signed error for one case; missing, bool, non-numeric or non-finite -> inf."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return math.inf
    value = float(value)
    if not math.isfinite(value):
        return math.inf
    return value if direction == "min" else -value


class EpsilonLexicaseSelector:
    """Stateful selector: owns a dedicated RNG so global random state is untouched.

    ``select`` is deterministic for a given candidate mapping and RNG state.
    Candidate IDs are sorted before filtering so set iteration order (which
    depends on PYTHONHASHSEED) cannot change the outcome.
    """

    def __init__(self, config: LexicaseSelectionConfig, fallback_seed: Optional[int] = None):
        self.cases: Tuple[Tuple[str, str], ...] = tuple(
            (case.metric, case.direction) for case in config.cases
        )
        self.epsilon_mode = config.epsilon_mode
        self.epsilon = float(config.epsilon)
        seed = config.seed if config.seed is not None else fallback_seed
        self.rng = random.Random(seed)

    def select(self, candidate_metrics: Mapping[str, Mapping[str, Any]]) -> Optional[str]:
        """Pick one parent ID, or None when there are no candidates.

        ``candidate_metrics`` maps program ID to its metrics mapping; values
        are read but never copied or mutated.
        """
        candidates = sorted(candidate_metrics)
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]

        case_order = list(self.cases)
        self.rng.shuffle(case_order)

        survivors = candidates
        for metric, direction in case_order:
            errors = {
                pid: _finite_error(candidate_metrics[pid].get(metric), direction)
                for pid in survivors
            }
            finite = [e for e in errors.values() if math.isfinite(e)]
            if not finite:
                # No survivor has a usable value: the case cannot discriminate.
                continue
            best = min(finite)
            if self.epsilon_mode == "mad":
                center = median(finite)
                epsilon = median([abs(e - center) for e in finite])
            else:
                epsilon = self.epsilon
            threshold = best + epsilon
            survivors = [
                pid for pid in survivors if math.isfinite(errors[pid]) and errors[pid] <= threshold
            ]
            if len(survivors) == 1:
                return survivors[0]

        return self.rng.choice(survivors)

    def get_state(self):
        return self.rng.getstate()

    def set_state(self, state: Sequence[Any]) -> None:
        # JSON round-trips turn the state tuples into lists; the C RNG
        # requires tuples.
        version, internal, gauss_next = state
        self.rng.setstate((version, tuple(internal), gauss_next))
