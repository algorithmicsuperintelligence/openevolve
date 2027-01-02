"""Bit-exact equivalence, fuzz, and edge-case tests for openevolve/utils/metrics_utils.py."""

import math
import random
import unittest
from enum import IntEnum
from typing import Any, Dict, List, Optional

import numpy as np

from openevolve.utils.metrics_utils import (
    fits_in_float,
    format_feature_coordinates,
    get_fitness_score,
    is_failed_evaluation,
    safe_numeric_average,
    safe_numeric_sum,
)


class _ScoreLevel(IntEnum):
    LOW = 0
    HIGH = 5


class _CustomFloat(float):
    """Float subclass to ensure exact-type fast paths still support subclasses."""


class _BadFloat(float):
    def __float__(self) -> float:
        raise ValueError("cannot convert")


def _ref_fits_in_float(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        float(value)
    except OverflowError:
        return False
    return True


def _ref_safe_numeric_average(metrics: Dict[str, Any]) -> float:
    if not metrics:
        return 0.0
    numeric_values = []
    for value in metrics.values():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                fv = float(value)
                if not (fv != fv):
                    numeric_values.append(fv)
            except (ValueError, TypeError, OverflowError):
                continue
    if not numeric_values:
        return 0.0
    total = sum(numeric_values)
    if not math.isfinite(total) and all(math.isfinite(v) for v in numeric_values):
        scale = max(abs(v) for v in numeric_values)
        return (sum(v / scale for v in numeric_values) / len(numeric_values)) * scale
    return total / len(numeric_values)


def _ref_safe_numeric_sum(metrics: Dict[str, Any]) -> float:
    if not metrics:
        return 0.0
    numeric_sum = 0.0
    for value in metrics.values():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                fv = float(value)
                if not math.isnan(fv):
                    numeric_sum += fv
            except (ValueError, TypeError, OverflowError):
                continue
    return numeric_sum


def _ref_get_fitness_score(
    metrics: Dict[str, Any], feature_dimensions: Optional[List[str]] = None
) -> float:
    if not metrics:
        return 0.0
    if "combined_score" in metrics:
        score_val = metrics["combined_score"]
        if not isinstance(score_val, bool):
            try:
                combined_score = float(score_val)
                return float("-inf") if math.isnan(combined_score) else combined_score
            except (ValueError, TypeError, OverflowError):
                pass
    feature_dimensions = feature_dimensions or []
    fitness_metrics = {}
    for key, value in metrics.items():
        if key not in feature_dimensions:
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                try:
                    fv = float(value)
                    if not math.isnan(fv):
                        fitness_metrics[key] = fv
                except (ValueError, TypeError, OverflowError):
                    continue
    if not fitness_metrics:
        return _ref_safe_numeric_average(metrics)
    return _ref_safe_numeric_average(fitness_metrics)


def _ref_is_failed_evaluation(metrics: Optional[Dict[str, Any]]) -> bool:
    if not metrics:
        return True
    if metrics.get("timeout") is True:
        return True
    for stage_flag in ("stage1_passed", "stage2_passed", "stage3_passed"):
        if stage_flag in metrics:
            flag_val = metrics[stage_flag]
            if flag_val is False or (
                isinstance(flag_val, (int, float))
                and not isinstance(flag_val, bool)
                and flag_val == 0
            ):
                return True
    if "error" in metrics and metrics["error"] is not None:
        err_val = metrics["error"]
        if isinstance(err_val, bool):
            if err_val:
                return True
        elif not isinstance(err_val, (int, float)):
            return True
        else:
            try:
                float_err = float(err_val)
            except (ValueError, TypeError, OverflowError):
                return True
            if not math.isfinite(float_err) or float_err != 0.0:
                return True
            has_other = any(
                name != "error"
                and isinstance(val, (int, float))
                and not isinstance(val, bool)
                and val == val
                for name, val in metrics.items()
            )
            if not has_other:
                return True
    return False


def _ref_format_feature_coordinates(metrics: Dict[str, Any], feature_dimensions: List[str]) -> str:
    parts = []
    for dim in feature_dimensions:
        if dim in metrics:
            value = metrics[dim]
            if isinstance(value, bool):
                parts.append(f"{dim}={value}")
            elif isinstance(value, (int, float)):
                try:
                    fv = float(value)
                    if not math.isnan(fv):
                        parts.append(f"{dim}={fv:.2f}")
                    else:
                        parts.append(f"{dim}={value}")
                except (ValueError, TypeError, OverflowError):
                    parts.append(f"{dim}={value}")
            else:
                parts.append(f"{dim}={value}")
    return ", ".join(parts) if parts else ""


class TestMetricsUtilsOptimization(unittest.TestCase):
    """Verify bit-exact equivalence across all 6 metrics_utils functions."""

    def test_edge_values_and_subclasses(self):
        tricky_metrics: Dict[str, Any] = {
            "float_ok": 1.25,
            "float_neg": -0.75,
            "int_ok": 3,
            "int_zero": 0,
            "int_huge": 10**400,
            "int_neg_huge": -(10**400),
            "nan_val": float("nan"),
            "inf_val": float("inf"),
            "neg_inf": float("-inf"),
            "flag_true": True,
            "flag_false": False,
            "enum_low": _ScoreLevel.LOW,
            "enum_high": _ScoreLevel.HIGH,
            "custom_float": _CustomFloat(2.5),
            "bad_float": _BadFloat(1.0),
            "np_f64": np.float64(3.5),
            "np_i64": np.int64(4),
            "str_val": "0.9",
            "none_val": None,
        }
        for val in list(tricky_metrics.values()) + [0.0, -0.0, 1, -(10**400)]:
            if isinstance(val, _BadFloat):
                continue
            self.assertEqual(fits_in_float(val), _ref_fits_in_float(val), f"fits_in_float({val!r})")

        # Test pure-float fast path vs mixed-type slow path
        avg_tricky = safe_numeric_average(tricky_metrics)
        ref_avg_tricky = _ref_safe_numeric_average(tricky_metrics)
        self.assertTrue(math.isnan(avg_tricky) and math.isnan(ref_avg_tricky))
        sum_tricky = safe_numeric_sum(tricky_metrics)
        ref_sum_tricky = _ref_safe_numeric_sum(tricky_metrics)
        self.assertTrue(math.isnan(sum_tricky) and math.isnan(ref_sum_tricky))

        pure_float = {f"k{i}": float(i) * 0.137 for i in range(12)}
        self.assertEqual(safe_numeric_average(pure_float), _ref_safe_numeric_average(pure_float))
        self.assertEqual(safe_numeric_sum(pure_float), _ref_safe_numeric_sum(pure_float))

        # Test non-finite explicit infinity vs overflowing finite average
        overflow_metrics = {"a": 1e308, "b": 1e308}
        self.assertEqual(safe_numeric_average(overflow_metrics), 1e308)
        self.assertEqual(get_fitness_score(overflow_metrics), 1e308)
        self.assertEqual(safe_numeric_average({"a": float("inf"), "b": 1.0}), float("inf"))
        self.assertEqual(safe_numeric_average({"a": float("nan"), "flag": True}), 0.0)

        # Test combined_score variants
        for cs_val in (
            0.875,
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            False,
            42,
            10**400,
            "0.9",
            None,
            np.float64(0.5),
        ):
            m = {"combined_score": cs_val, "other": 1.0}
            self.assertEqual(get_fitness_score(m, ["other"]), _ref_get_fitness_score(m, ["other"]))

        # Test all-feature fallback and large feature_dimensions (both list and set)
        for n_feat in (0, 1, 2, 6, 12, 30):
            keys = [f"d{i}" for i in range(max(n_feat, 10))]
            m = {k: float(i) * 0.3 for i, k in enumerate(keys)}
            m["flag"] = True
            m["huge"] = 10**400
            m["nan"] = float("nan")
            feats = keys[:n_feat]
            self.assertEqual(get_fitness_score(m, feats), _ref_get_fitness_score(m, feats))
            self.assertEqual(
                get_fitness_score(m, set(feats)), _ref_get_fitness_score(m, set(feats))
            )

        only_feat = {"c": 1.0, "d": 2.0}
        self.assertEqual(
            get_fitness_score(only_feat, ["c", "d"]),
            _ref_get_fitness_score(only_feat, ["c", "d"]),
        )

    def test_is_failed_evaluation_and_feature_coordinates(self):
        cases = [
            None,
            {},
            {"timeout": True, "combined_score": 1.0},
            {"timeout": False, "combined_score": 1.0},
            {"stage1_passed": False, "combined_score": 1.0},
            {"stage2_passed": 0.0, "combined_score": 1.0},
            {"stage3_passed": 0, "combined_score": 1.0},
            {"stage1_passed": True, "stage2_passed": 1.0, "stage3_passed": 1.0},
            {"stage1_passed": float("nan")},
            {"stage1_passed": 10**400},
            {"error": "SyntaxError"},
            {"error": True},
            {"error": False},
            {"error": None},
            {"error": 0.0},
            {"error": 0.0, "combined_score": 0.85},
            {"error": 0.0, "other": float("nan")},
            {"error": 0.0, "other": True},
            {"error": 0.0, "other": 10**400},
            {"error": 0.0, "other": _ScoreLevel.LOW},
            {"error": 1.0, "combined_score": 1.0},
            {"error": float("nan"), "combined_score": 1.0},
            {"error": float("inf"), "combined_score": 1.0},
            {"error": 10**400, "combined_score": 1.0},
            {"error": _BadFloat(0.0), "combined_score": 1.0},
            {"combined_score": 0.9, "complexity": 12.345, "valid": True, "nan_f": float("nan")},
        ]
        dims = ["complexity", "valid", "nan_f", "missing", "huge", "bad_f"]
        for m in cases:
            with self.subTest(metrics=m):
                self.assertEqual(is_failed_evaluation(m), _ref_is_failed_evaluation(m))
                if m is not None:
                    m2 = dict(m)
                    m2.setdefault("huge", 10**400)
                    m2.setdefault("bad_f", _BadFloat(1.0))
                    self.assertEqual(
                        format_feature_coordinates(m2, dims),
                        _ref_format_feature_coordinates(m2, dims),
                    )

    def test_randomized_fuzz_bit_exact_equivalence(self):
        rng = random.Random(20270102)
        val_pool = [
            0.0,
            -0.0,
            1.0,
            -2.5,
            0.1,
            0.3,
            0.7,
            1e308,
            -1e308,
            float("inf"),
            float("-inf"),
            float("nan"),
            0,
            1,
            -5,
            10**400,
            True,
            False,
            None,
            "1.5",
            np.float64(0.25),
            _CustomFloat(4.0),
            _ScoreLevel.HIGH,
        ]
        for trial in range(100):
            n_keys = rng.randint(0, 30)
            n_feat = rng.randint(0, 15)
            m: Dict[str, Any] = {}
            for k in range(n_keys):
                m[f"k{k}"] = rng.choice(val_pool)
            if rng.random() < 0.35:
                m["combined_score"] = rng.choice(val_pool)
            if rng.random() < 0.35:
                m["error"] = rng.choice([0.0, 0, 1.0, False, True, None, "err", float("nan")])
            if rng.random() < 0.25:
                m["stage1_passed"] = rng.choice([False, True, 0.0, 0, 1.0])
            if rng.random() < 0.2:
                m["timeout"] = rng.choice([True, False])

            feats = [f"k{i}" for i in range(n_feat)]
            if rng.random() < 0.2:
                feats_arg: Any = set(feats)
            else:
                feats_arg = feats

            with self.subTest(trial=trial):
                for actual, expected in (
                    (safe_numeric_average(m), _ref_safe_numeric_average(m)),
                    (safe_numeric_sum(m), _ref_safe_numeric_sum(m)),
                    (get_fitness_score(m, feats_arg), _ref_get_fitness_score(m, feats)),
                ):
                    if math.isnan(expected):
                        self.assertTrue(math.isnan(actual))
                    else:
                        self.assertEqual(actual, expected)
                self.assertEqual(is_failed_evaluation(m), _ref_is_failed_evaluation(m))
                self.assertEqual(
                    format_feature_coordinates(m, feats),
                    _ref_format_feature_coordinates(m, feats),
                )


if __name__ == "__main__":
    unittest.main()
