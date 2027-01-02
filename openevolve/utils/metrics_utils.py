"""
Safe calculation utilities for metrics containing mixed types
"""

import math
from typing import Any, Collection, Dict, List, Optional

_isfinite = math.isfinite
_isnan = math.isnan
_NEG_INF = float("-inf")
_MISSING = object()


def fits_in_float(value: Any) -> bool:
    """True for an int or float that float() accepts, so not a flag or an int too large for it"""
    t = type(value)
    if t is float:
        return True
    if t is int:
        try:
            float(value)
        except OverflowError:
            return False
        return True
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        float(value)
    except OverflowError:
        return False
    return True


def _extract_numeric_values(values: Collection[Any]) -> List[float]:
    """Extract non-NaN numeric values as floats, excluding booleans and overflowing ints."""
    # Fast path: when all entries are non-NaN built-in floats, a single inlined
    # list comprehension avoids per-element isinstance/float()/append overhead.
    vals = [v for v in values if type(v) is float and v == v]
    if len(vals) != len(values):
        append = vals.append
        for v in values:
            t = type(v)
            if t is float:
                continue
            if t is int:
                try:
                    fv = float(v)
                except OverflowError:
                    continue
                if fv == fv:
                    append(fv)
            elif not isinstance(v, bool) and isinstance(v, (int, float)):
                try:
                    fv = float(v)
                except (ValueError, TypeError, OverflowError):
                    continue
                if fv == fv:
                    append(fv)
    return vals


def safe_numeric_average(metrics: Dict[str, Any]) -> float:
    """
    Calculate the average of numeric values in a metrics dictionary,
    safely ignoring non-numeric values like strings.

    Args:
        metrics: Dictionary of metric names to values

    Returns:
        Average of numeric values, or 0.0 if no numeric values found
    """
    if not metrics:
        return 0.0

    values = metrics.values()
    numeric_values = [v for v in values if type(v) is float and v == v]
    if len(numeric_values) != len(values):
        append = numeric_values.append
        for value in values:
            t = type(value)
            if t is float:
                continue
            if t is int:
                try:
                    fv = float(value)
                except OverflowError:
                    continue
                if fv == fv:
                    append(fv)
            elif not isinstance(value, bool) and isinstance(value, (int, float)):
                try:
                    fv = float(value)
                except (ValueError, TypeError, OverflowError):
                    continue
                if fv == fv:
                    append(fv)

    if not numeric_values:
        return 0.0

    total = sum(numeric_values)
    if _isfinite(total):
        return total / len(numeric_values)
    if all(_isfinite(v) for v in numeric_values):
        # A finite average can still have an overflowing intermediate sum.
        # Rescale only that case, retaining ordinary rounding and explicit infinities.
        scale = max(abs(v) for v in numeric_values)
        return (sum(v / scale for v in numeric_values) / len(numeric_values)) * scale
    return total / len(numeric_values)


def safe_numeric_sum(metrics: Dict[str, Any]) -> float:
    """
    Calculate the sum of numeric values in a metrics dictionary,
    safely ignoring non-numeric values like strings and boolean flags.

    In Python, `bool` is a subclass of `int` (`isinstance(True, int)` is True).
    Treating boolean flags (such as `{"timeout": True}` or `{"valid": True}`) as
    numeric scores would corrupt calculations (e.g., adding 1.0 or 0.0 to sums).
    Therefore, boolean values are explicitly excluded.

    Args:
        metrics: Dictionary of metric names to values

    Returns:
        Sum of numeric values, or 0.0 if no numeric values found
    """
    if not metrics:
        return 0.0

    numeric_sum = 0.0
    for value in metrics.values():
        # In Python, bool subclasses int, but boolean flags (e.g., {"timeout": True})
        # represent status metadata rather than numeric scores. Explicitly skip booleans
        # to avoid inflating numeric sums by 1.0 or 0.0.
        t = type(value)
        if t is float:
            if value == value:
                numeric_sum += value
        elif t is int:
            try:
                float_val = float(value)
            except OverflowError:
                continue
            if float_val == float_val:
                numeric_sum += float_val
        elif not isinstance(value, bool) and isinstance(value, (int, float)):
            try:
                float_val = float(value)
            except (ValueError, TypeError, OverflowError):
                continue
            if float_val == float_val:
                numeric_sum += float_val

    return numeric_sum


def get_fitness_score(
    metrics: Dict[str, Any], feature_dimensions: Optional[List[str]] = None
) -> float:
    """
    Calculate fitness score, excluding MAP-Elites feature dimensions.

    This ensures that MAP-Elites features (like code complexity or diversity)
    do not pollute the fitness calculation when combined_score is not available.

    Special cases:
      - Boolean `combined_score` values (e.g. `False` on evaluation failure) are
        treated as non-numeric flags to prevent `float(False)` from becoming 0.0
        and falsely beating programs with valid negative scores.
      - A NaN `combined_score` yields -inf so that invalid programs rank below
        every other program.
      - If `combined_score` is absent, averages only non-feature numeric metrics.

    Args:
        metrics: All metrics from evaluation
        feature_dimensions: List of MAP-Elites dimensions to exclude from fitness

    Returns:
        Fitness score (combined_score if available, otherwise average of non-feature metrics).
        A NaN combined_score gives -inf, so that program ranks below every other.
    """
    if not metrics:
        return 0.0

    # Always prefer combined_score if available and genuinely numeric
    score_val = metrics.get("combined_score", _MISSING)
    if score_val is not _MISSING:
        # Booleans are flags, not scores. For example, evaluators may return
        # {"combined_score": False, "error": "timeout"} on failure.
        # If treated as numeric, float(False) becomes 0.0, improperly outscoring
        # programs that received negative fitness scores (e.g., loss = -5.0).
        t = type(score_val)
        if t is float:
            # Every comparison with NaN is False in IEEE 754, which breaks sorting.
            # Assign -inf so that NaN scores rank at the absolute bottom.
            return _NEG_INF if score_val != score_val else score_val
        if t is int:
            try:
                return float(score_val)
            except OverflowError:
                pass
        elif not isinstance(score_val, bool):
            try:
                combined_score = float(score_val)
                return _NEG_INF if _isnan(combined_score) else combined_score
            except (ValueError, TypeError, OverflowError):
                pass

    # Otherwise, average only non-feature metrics in a single pass without
    # allocating a temporary filtered dictionary.
    if not feature_dimensions:
        return safe_numeric_average(metrics)

    feat_lookup: Any = (
        feature_dimensions
        if isinstance(feature_dimensions, (set, frozenset))
        else (set(feature_dimensions) if len(feature_dimensions) > 6 else None)
    )
    if feat_lookup is not None:
        vals = [
            v for k, v in metrics.items() if k not in feat_lookup and type(v) is float and v == v
        ]
        non_feature_count = len(metrics) - len(feat_lookup & metrics.keys())
        if len(vals) != non_feature_count:
            append = vals.append
            for k, v in metrics.items():
                if k in feat_lookup or type(v) is float:
                    continue
                t = type(v)
                if t is int:
                    try:
                        fv = float(v)
                    except OverflowError:
                        continue
                    if fv == fv:
                        append(fv)
                elif not isinstance(v, bool) and isinstance(v, (int, float)):
                    try:
                        fv = float(v)
                    except (ValueError, TypeError, OverflowError):
                        continue
                    if fv == fv:
                        append(fv)
    else:
        vals = []
        append = vals.append
        for key, value in metrics.items():
            if key in feature_dimensions:
                continue
            t = type(value)
            if t is float:
                if value == value:
                    append(value)
            elif t is int:
                try:
                    fv = float(value)
                except OverflowError:
                    continue
                if fv == fv:
                    append(fv)
            elif not isinstance(value, bool) and isinstance(value, (int, float)):
                try:
                    fv = float(value)
                except (ValueError, TypeError, OverflowError):
                    continue
                if fv == fv:
                    append(fv)

    # If no non-feature metrics, fall back to all metrics (backward compatibility)
    if not vals:
        return safe_numeric_average(metrics)

    total = sum(vals)
    if _isfinite(total):
        return total / len(vals)
    if all(_isfinite(v) for v in vals):
        scale = max(abs(v) for v in vals)
        return (sum(v / scale for v in vals) / len(vals)) * scale
    return total / len(vals)


def is_failed_evaluation(metrics: Optional[Dict[str, Any]]) -> bool:
    """
    Return True when an evaluation metrics dictionary represents a failed or timed-out run.

    Handles OpenEvolve's error conventions consistently across cascade evaluation,
    database ranking, target-score checks, early stopping, and LLM feedback:
      - `timeout is True`
      - `stage1_passed`, `stage2_passed`, or `stage3_passed` equal to `False` or `0.0`
      - non-numeric or boolean-True `error` values (e.g. `{"error": "SyntaxError"}`)
      - non-zero or non-finite numeric `error` flags (e.g. `{"error": 1.0, "combined_score": 0.0}`)
      - OpenEvolve's `{"error": 0.0}` sentinel when no other valid numeric score is present
        (while preserving numeric `error: 0.0` alongside real scores such as `{"score": 1, "error": 0.0}`).
    """
    if not metrics:
        return True
    if metrics.get("timeout") is True:
        return True
    for stage_flag in ("stage1_passed", "stage2_passed", "stage3_passed"):
        flag_val = metrics.get(stage_flag)
        if flag_val is False:
            return True
        if flag_val is not None:
            t = type(flag_val)
            if t is float:
                if flag_val == 0.0:
                    return True
            elif t is int:
                if flag_val == 0:
                    return True
            elif (
                isinstance(flag_val, (int, float))
                and not isinstance(flag_val, bool)
                and flag_val == 0
            ):
                return True
    if "error" in metrics:
        err_val = metrics["error"]
        if err_val is not None:
            t = type(err_val)
            if t is float:
                if not _isfinite(err_val) or err_val != 0.0:
                    return True
            elif t is int:
                if err_val != 0:
                    return True
                try:
                    float_err = float(err_val)
                except OverflowError:
                    return True
                if not _isfinite(float_err) or float_err != 0.0:
                    return True
            elif isinstance(err_val, bool):
                if err_val:
                    return True
                return False
            elif not isinstance(err_val, (int, float)):
                return True
            else:
                try:
                    float_err = float(err_val)
                except (ValueError, TypeError, OverflowError):
                    return True
                if not _isfinite(float_err) or float_err != 0.0:
                    return True
            for name, val in metrics.items():
                if name == "error":
                    continue
                vt = type(val)
                if vt is float:
                    if val == val:
                        return False
                elif vt is int or (isinstance(val, (int, float)) and not isinstance(val, bool)):
                    if val == val:  # not NaN; float() would overflow on a huge int
                        return False
            return True
    return False


def format_feature_coordinates(metrics: Dict[str, Any], feature_dimensions: List[str]) -> str:
    """
    Format feature coordinates for display in prompts

    Args:
        metrics: All metrics from evaluation
        feature_dimensions: List of MAP-Elites feature dimensions

    Returns:
        Formatted string showing feature coordinates (e.g. 'valid=True, complexity=12.50')
    """
    feature_values: List[str] = []
    append = feature_values.append
    for dim in feature_dimensions:
        value = metrics.get(dim, _MISSING)
        if value is _MISSING:
            continue
        t = type(value)
        if t is float:
            if value == value:
                append(f"{dim}={value:.2f}")
            else:
                append(f"{dim}={value}")
        elif t is bool or isinstance(value, bool):
            # In Python, bool subclasses int. Formatting boolean feature flags as floats
            # (e.g., 'valid=1.00') is misleading in LLM prompts. Output boolean literals.
            append(f"{dim}={value}")
        elif t is int or isinstance(value, (int, float)):
            try:
                float_val = float(value)
                if float_val == float_val:
                    append(f"{dim}={float_val:.2f}")
                else:
                    append(f"{dim}={value}")
            except (ValueError, TypeError, OverflowError):
                append(f"{dim}={value}")
        else:
            append(f"{dim}={value}")

    if not feature_values:  # No valid feature coordinates found will return empty string
        return ""

    return ", ".join(feature_values)
