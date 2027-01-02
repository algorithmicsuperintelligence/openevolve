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

import collections
import math
import operator
import random
from fractions import Fraction
from typing import Any, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from openevolve.config import LexicaseSelectionConfig

_isfinite = math.isfinite
_is_float = float.is_integer
_NAN = math.nan
_deque = collections.deque
_methodcaller = operator.methodcaller
_itemgetter = operator.itemgetter

# Minimum survivor count for switching a pure-float case to the C-level
# NumPy partition + vectorized threshold path.
_NUMPY_FLOAT_THRESHOLD = 128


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


def _partition_kth(vals: List[Any], k: int) -> Any:
    """Return the k-th smallest element of ``vals`` (0-indexed), mutating ``vals`` in place.

    Uses iterative 3-way Dutch National Flag partitioning with median-of-3
    pivots and an introsort depth guard. 3-way partitioning keeps populations
    with heavy score ties O(n) (often a single pass), while the depth guard
    bounds worst-case time at O(n log n) on adversarial inputs.
    """
    n = len(vals)
    if n <= 1:
        return vals[0]
    lo = 0
    hi = n - 1
    max_depth = 2 * n.bit_length()
    depth = 0
    while lo < hi:
        if depth >= max_depth:
            vals[lo : hi + 1] = sorted(vals[lo : hi + 1])
            return vals[k]
        depth += 1
        mid = (lo + hi) >> 1
        a, b, c = vals[lo], vals[mid], vals[hi]
        if a <= b:
            if b <= c:
                pivot = b
            elif a <= c:
                pivot = c
            else:
                pivot = a
        else:
            if a <= c:
                pivot = a
            elif b <= c:
                pivot = c
            else:
                pivot = b

        lt = lo
        i = lo
        gt = hi
        while i <= gt:
            v = vals[i]
            if v < pivot:
                vals[i] = vals[lt]
                vals[lt] = v
                lt += 1
                i += 1
            elif v > pivot:
                vals[i] = vals[gt]
                vals[gt] = v
                gt -= 1
            else:
                i += 1
        if k < lt:
            hi = lt - 1
        elif k > gt:
            lo = gt + 1
        else:
            return vals[k]
    return vals[lo]


def _median_exact_linear(values: List[Any]) -> Any:
    """Exact median matching ``_median`` semantics in O(n) expected time."""
    n = len(values)
    mid = n >> 1
    if n & 1:
        return _partition_kth(values, mid)
    hi = _partition_kth(values, mid)
    lo = max(values[:mid])
    return lo / 2 + hi / 2


def _is_fixed_exact_int(epsilon: Any) -> bool:
    """True when a fixed integer epsilon cannot be represented exactly in float64."""
    if not isinstance(epsilon, int) or isinstance(epsilon, bool):
        return False
    try:
        return float(epsilon) != epsilon
    except OverflowError:
        return True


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

        mode_mad = self.epsilon_mode == "mad"
        fixed_eps = self.epsilon
        fixed_exact_int = not mode_mad and _is_fixed_exact_int(fixed_eps)
        fixed_frac = Fraction(fixed_eps) if fixed_exact_int else None
        isfinite = _isfinite
        is_float = _is_float

        surv_pids = candidates
        surv_metrics = [candidate_metrics[pid] for pid in candidates]

        for metric, direction in case_order:
            n_surv = len(surv_pids)
            is_min = direction == "min"

            # C-level float64 path for large pure-float cases: extract values with
            # map() and verify every element is a float via unbound float.is_integer
            # (which raises TypeError on bool, int, None, str, and non-float subclasses
            # without boxing), then run C-level np.partition and SIMD threshold masking.
            if n_surv >= _NUMPY_FLOAT_THRESHOLD and not fixed_exact_int:
                raw: Optional[List[Any]] = None
                try:
                    raw = list(map(_itemgetter(metric), surv_metrics))
                    _deque(map(is_float, raw), maxlen=0)
                except KeyError:
                    try:
                        raw = list(map(_methodcaller("get", metric, _NAN), surv_metrics))
                        _deque(map(is_float, raw), maxlen=0)
                    except TypeError:
                        raw = None
                except TypeError:
                    raw = None

                if raw is not None:
                    arr = np.fromiter(raw, dtype=np.float64, count=n_surv)
                    del raw
                    finite_mask = np.isfinite(arr)
                    all_finite = bool(finite_mask.all())
                    finite_idx: Optional[np.ndarray] = None
                    if not all_finite:
                        finite_idx = np.flatnonzero(finite_mask)
                        if len(finite_idx) == 0:
                            # No survivor has a usable value: the case cannot discriminate.
                            continue
                        arr = arr[finite_idx]
                    count = len(arr)
                    if not is_min:
                        np.negative(arr, out=arr)

                    if mode_mad:
                        mid = count >> 1
                        part = arr.copy()
                        part.partition(mid)
                        if count & 1:
                            center = float(part[mid])
                        else:
                            center = float(part[:mid].max()) / 2.0 + float(part[mid]) / 2.0
                        with np.errstate(over="ignore"):
                            devs = np.abs(arr - center)
                            devs.partition(mid)
                            if count & 1:
                                epsilon = float(devs[mid])
                            else:
                                epsilon = float(devs[:mid].max()) / 2.0 + float(devs[mid]) / 2.0
                            best = float(np.min(arr))
                            threshold = best + epsilon
                            keep_local = np.flatnonzero(arr <= threshold)
                    else:
                        with np.errstate(over="ignore"):
                            best = float(np.min(arr))
                            threshold = best + fixed_eps
                            keep_local = np.flatnonzero(arr <= threshold)

                    nk = len(keep_local)
                    if nk == 1:
                        k0 = int(keep_local[0])
                        idx_in_surv = k0 if finite_idx is None else int(finite_idx[k0])
                        return surv_pids[idx_in_surv]
                    if finite_idx is None:
                        if nk < n_surv:
                            keep_list: List[int] = [int(k) for k in keep_local.tolist()]
                            surv_pids = [surv_pids[k] for k in keep_list]
                            surv_metrics = [surv_metrics[k] for k in keep_list]
                    else:
                        selected: List[int] = [int(k) for k in finite_idx[keep_local].tolist()]
                        surv_pids = [surv_pids[k] for k in selected]
                        surv_metrics = [surv_metrics[k] for k in selected]
                    if len(surv_pids) == 1:
                        return surv_pids[0]
                    continue

            # Fused single-pass scan for mixed, integer, or small-population cases.
            vals: List[Any] = []
            valid_pos: List[int] = []
            append_v = vals.append
            append_p = valid_pos.append
            best_val: Any = None
            has_int = False

            for idx, m in enumerate(surv_metrics):
                v = m.get(metric)
                if v is None:
                    continue
                t = type(v)
                if t is float:
                    if not isfinite(v):
                        continue
                    err: Any = v if is_min else -v
                elif t is int:
                    has_int = True
                    err = v if is_min else -v
                else:
                    err = _case_error(v, direction)
                    if err is None:
                        continue
                    if isinstance(err, int):
                        has_int = True
                append_v(err)
                append_p(idx)
                if best_val is None or err < best_val:
                    best_val = err

            if not vals:
                # No survivor has a usable value: the case cannot discriminate.
                continue

            sel: List[int]
            use_exact = has_int or fixed_exact_int
            if use_exact:
                # Exact rational arithmetic: integers (however large) compare
                # without float64 rounding or overflow. Fraction(float) is the
                # exact binary value, so mixed int/float cases stay exact too.
                # An integer epsilon that float64 cannot represent exactly also
                # forces this path so the threshold is not silently rounded.
                fvals = [Fraction(e) for e in vals]
                best_frac = Fraction(best_val)
                if mode_mad:
                    center_exact = _median_exact_linear(fvals.copy())
                    devs_exact = [abs(e - center_exact) for e in fvals]
                    epsilon_exact = _median_exact_linear(devs_exact)
                    threshold_exact = best_frac + epsilon_exact
                else:
                    eps_exact = fixed_frac if fixed_frac is not None else Fraction(fixed_eps)
                    threshold_exact = best_frac + eps_exact
                sel = [p for p, e in zip(valid_pos, fvals) if e <= threshold_exact]
            else:
                if mode_mad:
                    center_f = _median_exact_linear(vals.copy())
                    devs_f = [abs(e - center_f) for e in vals]
                    epsilon_f = _median_exact_linear(devs_f)
                    threshold_f = best_val + epsilon_f
                else:
                    threshold_f = best_val + fixed_eps
                sel = [p for p, e in zip(valid_pos, vals) if e <= threshold_f]

            if len(sel) == 1:
                return surv_pids[sel[0]]
            surv_pids = [surv_pids[p] for p in sel]
            surv_metrics = [surv_metrics[p] for p in sel]

        return str(self.rng.choice(surv_pids))

    def get_state(self) -> Tuple[Any, ...]:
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
