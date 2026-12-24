"""Epsilon-lexicase parent selection (La Cava et al., arXiv:1905.13266).

Cases are shuffled with an isolated RNG and candidates are filtered case by
case: a candidate passes when its error is within epsilon of the best error
among the survivors. "fixed" uses one epsilon in raw metric units; "mad"
recomputes epsilon per case as the median absolute deviation of the surviving
candidates' finite errors (the paper's dynamic automatic-epsilon variant).
Only the explicitly configured case metrics are read.

Numeric semantics: missing, boolean, non-numeric and non-finite values count
as worst. Integer metric values are kept exact (no float64 rounding), and a
case whose finite errors include any integer is compared with exact rational
arithmetic so large integers neither overflow nor lose precision. Float-only
cases use float arithmetic with an overflow-safe midpoint; a threshold that
overflows to infinity keeps all finite-error candidates. A fixed integer
epsilon is likewise kept exact: when it cannot be represented exactly in float64 the
threshold comparison uses rational arithmetic instead of a rounded float.
"""

import math
import random
from fractions import Fraction
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

from openevolve.config import LexicaseSelectionConfig


def _case_error(value: Any, direction: str) -> Optional[Union[int, float]]:
    """Signed error for one case; None for missing/bool/non-numeric/non-finite.

    Integers are returned unchanged (exact); floats are validated for
    finiteness. No float conversion of integers happens here, so values
    outside the float64 range (e.g. 10**400) remain usable and exact.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value if direction == "min" else -value


def _median(values: Sequence[Any]) -> Any:
    """Median with an overflow-safe midpoint for even-length inputs.

    ``lo / 2 + hi / 2`` cannot overflow for finite floats (each half is at
    most half the max magnitude), unlike ``(lo + hi) / 2``. For Fractions the
    same expression is exact.
    """
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    lo, hi = ordered[mid - 1], ordered[mid]
    return lo / 2 + hi / 2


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
        # Keep epsilon exact: an integer threshold must not be rounded to float64
        # (e.g. 2**53+3 would become 2**53+4 and wrongly keep a worse candidate).
        self.epsilon = config.epsilon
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
                pid: _case_error(candidate_metrics[pid].get(metric), direction) for pid in survivors
            }
            finite = [e for e in errors.values() if e is not None]
            if not finite:
                # No survivor has a usable value: the case cannot discriminate.
                continue
            use_exact = any(isinstance(e, int) for e in finite) or (
                self.epsilon_mode == "fixed"
                and isinstance(self.epsilon, int)
                and float(self.epsilon) != self.epsilon
            )
            if use_exact:
                # Exact rational arithmetic: integers (however large) compare
                # without float64 rounding or overflow. Fraction(float) is the
                # exact binary value, so mixed int/float cases stay exact too.
                # An integer epsilon that float64 cannot represent exactly also
                # forces this path so the threshold is not silently rounded.
                finite = [Fraction(e) for e in finite]
            best = min(finite)
            if self.epsilon_mode == "mad":
                center = _median(finite)
                epsilon = _median([abs(e - center) for e in finite])
            else:
                epsilon = Fraction(self.epsilon) if use_exact else self.epsilon
            threshold = best + epsilon
            survivors = [
                pid for pid in survivors if errors[pid] is not None and errors[pid] <= threshold
            ]
            if len(survivors) == 1:
                return survivors[0]

        return self.rng.choice(survivors)

    def get_state(self):
        return self.rng.getstate()

    def set_state(self, state: Sequence[Any]) -> None:
        """Restore a checkpointed RNG state; any corrupt input raises ValueError.

        Validates the MT19937 layout (version 3, 625 unsigned 32-bit words,
        finite-float-or-None gauss cache) before handing it to the C RNG, so
        negative or oversized words cannot leak OverflowError. The 624-word
        state vector and the trailing cursor are checked SEPARATELY: an
        all-zero vector is rejected even when the cursor is non-zero (such a
        state degenerates to constant zero draws), and the cursor must lie in
        [0, 624]. JSON round-trips turn tuples into lists; the C RNG requires
        tuples.
        """
        try:
            version, internal, gauss_next = state
        except (TypeError, ValueError):
            raise ValueError("lexicase RNG state must be (version, internal, gauss_next)") from None
        if version != 3:
            raise ValueError(f"lexicase RNG state version must be 3, got {version!r}")
        if not isinstance(internal, (list, tuple)) or len(internal) != 625:
            raise ValueError("lexicase RNG state vector must have 625 entries")
        for word in internal:
            if isinstance(word, bool) or not isinstance(word, int) or not 0 <= word < 2**32:
                raise ValueError("lexicase RNG state words must be integers in [0, 2**32)")
        if not any(internal[:624]):
            raise ValueError("lexicase RNG state vector must not be all zeros")
        if not 0 <= internal[624] <= 624:
            raise ValueError("lexicase RNG state cursor must be in [0, 624]")
        if gauss_next is not None and (
            isinstance(gauss_next, bool)
            or not isinstance(gauss_next, float)
            or not math.isfinite(gauss_next)
        ):
            raise ValueError("lexicase RNG gauss_next must be a finite float or null")
        try:
            self.rng.setstate((version, tuple(internal), gauss_next))
        except (TypeError, ValueError, OverflowError, IndexError) as exc:
            raise ValueError(f"invalid lexicase RNG state: {exc}") from exc
