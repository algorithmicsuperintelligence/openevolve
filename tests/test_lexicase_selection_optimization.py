"""Equivalence, exactness, and edge-case tests for optimized EpsilonLexicaseSelector."""

import enum
import math
import random
import unittest
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Tuple

from openevolve.config import LexicaseCase, LexicaseSelectionConfig
from openevolve.lexicase import (
    EpsilonLexicaseSelector,
    _case_error,
    _is_fixed_exact_int,
    _median,
    _median_exact_linear,
    _partition_kth,
)


def _reference_select(
    selector: EpsilonLexicaseSelector,
    candidate_metrics: Mapping[str, Mapping[str, Any]],
) -> Tuple[Optional[str], Tuple[Any, ...]]:
    """Reference implementation matching the original O(C * N log N) select() semantics."""
    candidates = sorted(candidate_metrics)
    if not candidates:
        return None, selector.get_state()
    if len(candidates) == 1:
        return candidates[0], selector.get_state()

    case_order = list(selector.cases)
    selector.rng.shuffle(case_order)

    survivors = candidates
    for metric, direction in case_order:
        errors = {
            pid: _case_error(candidate_metrics[pid].get(metric), direction) for pid in survivors
        }
        finite_raw = [e for e in errors.values() if e is not None]
        if not finite_raw:
            continue
        use_exact = any(isinstance(e, int) for e in finite_raw) or (
            selector.epsilon_mode == "fixed"
            and isinstance(selector.epsilon, int)
            and not isinstance(selector.epsilon, bool)
            and float(selector.epsilon) != selector.epsilon
        )
        finite: List[Any] = [Fraction(e) for e in finite_raw] if use_exact else finite_raw
        best = min(finite)
        if selector.epsilon_mode == "mad":
            center = _median(finite)
            epsilon = _median([abs(e - center) for e in finite])
        else:
            epsilon = Fraction(selector.epsilon) if use_exact else selector.epsilon
        threshold = best + epsilon
        survivors = [
            pid for pid in survivors if errors[pid] is not None and errors[pid] <= threshold
        ]
        if len(survivors) == 1:
            return survivors[0], selector.get_state()

    return selector.rng.choice(survivors), selector.get_state()


class _CustomIntEnum(enum.IntEnum):
    ONE = 1
    TWO = 2


class TestLinearSelectionHelpers(unittest.TestCase):
    def test_partition_kth_matches_sorted_across_sizes_and_ties(self) -> None:
        rng = random.Random(101)
        for n in (1, 2, 3, 7, 16, 128, 300):
            for dist in ("random", "all_equal", "organ_pipe", "few_unique"):
                if dist == "random":
                    vals = [rng.uniform(-50.0, 50.0) for _ in range(n)]
                elif dist == "all_equal":
                    vals = [42.0] * n
                elif dist == "organ_pipe":
                    half = n // 2
                    vals = list(range(half)) + list(range(n - half - 1, -1, -1))
                else:
                    vals = [float(rng.choice([1.0, 2.0, 3.0])) for _ in range(n)]
                expected = sorted(vals)
                buf = list(vals)
                for k in (0, n // 2, n - 1):
                    self.assertEqual(_partition_kth(buf, k), expected[k])

    def test_partition_kth_handles_fractions_and_median_parity(self) -> None:
        vals = [Fraction(10**400 + i, 7) for i in (5, 1, 9, 3, 7, 2, 8, 4, 6)]
        self.assertEqual(_median_exact_linear(list(vals)), _median(vals))
        even_vals = vals[:-1]
        self.assertEqual(_median_exact_linear(list(even_vals)), _median(even_vals))
        self.assertEqual(_median_exact_linear([Fraction(3, 2)]), Fraction(3, 2))

    def test_is_fixed_exact_int(self) -> None:
        self.assertFalse(_is_fixed_exact_int(0))
        self.assertFalse(_is_fixed_exact_int(True))
        self.assertFalse(_is_fixed_exact_int(0.5))
        self.assertTrue(_is_fixed_exact_int(2**53 + 3))
        self.assertTrue(_is_fixed_exact_int(10**400))


class TestEpsilonLexicaseEquivalence(unittest.TestCase):
    def _assert_matches_reference(
        self,
        config: LexicaseSelectionConfig,
        candidates: Mapping[str, Mapping[str, Any]],
    ) -> None:
        opt = EpsilonLexicaseSelector(config)
        ref = EpsilonLexicaseSelector(config)
        actual = opt.select(candidates)
        expected, ref_state = _reference_select(ref, candidates)
        self.assertEqual(actual, expected)
        self.assertEqual(opt.get_state(), ref_state)

    def test_large_float_populations_mad_and_fixed(self) -> None:
        rng = random.Random(2027)
        cases = tuple(
            LexicaseCase(metric=f"c{i}", direction="min" if i % 2 == 0 else "max") for i in range(8)
        )
        for mode, eps in (("mad", 0.0), ("fixed", 0.5), ("fixed", 0)):
            # All-present float population exercises the NumPy itemgetter path (>= 128)
            cands_all: Dict[str, Dict[str, Any]] = {
                f"p_{i:04d}": {f"c{j}": rng.uniform(-100.0, 100.0) for j in range(8)}
                for i in range(400)
            }
            cfg = LexicaseSelectionConfig(cases=cases, epsilon_mode=mode, epsilon=eps, seed=17)
            self._assert_matches_reference(cfg, cands_all)

            # Population with missing keys, NaN, +/-inf, and ties exercises methodcaller + mask
            cands_sparse: Dict[str, Dict[str, Any]] = {}
            for i in range(400):
                row: Dict[str, Any] = {}
                for j in range(8):
                    r = rng.random()
                    if r < 0.1:
                        continue
                    if r < 0.15:
                        row[f"c{j}"] = float("nan")
                    elif r < 0.2:
                        row[f"c{j}"] = float("inf") if j % 2 else float("-inf")
                    else:
                        row[f"c{j}"] = float(rng.choice([1.0, 2.0, 3.0, rng.uniform(-5.0, 5.0)]))
                cands_sparse[f"p_{i:04d}"] = row
            self._assert_matches_reference(cfg, cands_sparse)

    def test_large_population_with_mixed_types_falls_back_to_exact(self) -> None:
        rng = random.Random(99)
        cases = (
            LexicaseCase(metric="e0", direction="min"),
            LexicaseCase(metric="e1", direction="max"),
        )
        cfg = LexicaseSelectionConfig(cases=cases, epsilon_mode="mad", epsilon=0.0, seed=5)
        cands: Dict[str, Dict[str, Any]] = {}
        for i in range(300):
            if i == 250:
                cands[f"p_{i:04d}"] = {"e0": True, "e1": False}
            elif i == 251:
                cands[f"p_{i:04d}"] = {"e0": _CustomIntEnum.ONE, "e1": _CustomIntEnum.TWO}
            elif i == 252:
                cands[f"p_{i:04d}"] = {"e0": 2**53 + 3, "e1": 2**53 + 4}
            else:
                cands[f"p_{i:04d}"] = {"e0": rng.uniform(0.0, 10.0), "e1": rng.uniform(0.0, 10.0)}
        self._assert_matches_reference(cfg, cands)

    def test_extreme_float_overflow_and_signed_zero(self) -> None:
        cases = (LexicaseCase(metric="c0", direction="min"),)
        cands = {}
        for i in range(300):
            if i % 5 == 0:
                val = 1.5e308
            elif i % 5 == 1:
                val = -1.5e308
            elif i % 5 == 2:
                val = -0.0
            else:
                val = float(i)
            cands[f"p_{i:04d}"] = {"c0": val}
        self._assert_matches_reference(
            LexicaseSelectionConfig(cases=cases, epsilon_mode="mad", epsilon=0.0, seed=11),
            cands,
        )
        self._assert_matches_reference(
            LexicaseSelectionConfig(cases=cases, epsilon_mode="fixed", epsilon=1.5e308, seed=12),
            cands,
        )

    def test_large_exact_integers_and_fixed_exact_epsilon(self) -> None:
        cases = (LexicaseCase(metric="c0", direction="min"),)
        cands = {f"p_{i:04d}": {"c0": 10**400 + (i % 7)} for i in range(200)}
        self._assert_matches_reference(
            LexicaseSelectionConfig(cases=cases, epsilon_mode="mad", epsilon=0, seed=21),
            cands,
        )
        self._assert_matches_reference(
            LexicaseSelectionConfig(cases=cases, epsilon_mode="fixed", epsilon=2**53 + 3, seed=22),
            cands,
        )

    def test_all_nonfinite_large_case_skips_cleanly(self) -> None:
        cases = (
            LexicaseCase(metric="bad", direction="min"),
            LexicaseCase(metric="good", direction="min"),
        )
        cands = {
            f"p_{i:04d}": {
                "bad": float("nan") if i % 2 == 0 else float("inf"),
                "good": float(i),
            }
            for i in range(300)
        }
        self._assert_matches_reference(
            LexicaseSelectionConfig(cases=cases, epsilon_mode="mad", epsilon=0.0, seed=31),
            cands,
        )

    def test_all_cases_unusable_falls_back_to_rng_choice(self) -> None:
        cases = (LexicaseCase(metric="bad", direction="min"),)
        cands = {f"p_{i:04d}": {"bad": None if i % 2 else math.nan} for i in range(200)}
        self._assert_matches_reference(
            LexicaseSelectionConfig(cases=cases, epsilon_mode="mad", epsilon=0.0, seed=41),
            cands,
        )

    def test_randomized_fuzz_across_scales_and_modes(self) -> None:
        for seed in range(60):
            rng = random.Random(seed + 5000)
            n = rng.choice([1, 2, 5, 130, 260])
            num_cases = rng.choice([1, 3, 6])
            cases = tuple(
                LexicaseCase(metric=f"c{j}", direction=rng.choice(["min", "max"]))
                for j in range(num_cases)
            )
            mode = rng.choice(["mad", "fixed"])
            eps = rng.choice([0, 0.0, 0.5, 2**53 + 3])
            kind = seed % 5
            cands: Dict[str, Dict[str, Any]] = {}
            for i in range(n):
                row: Dict[str, Any] = {}
                for j in range(num_cases):
                    if kind == 0:
                        if rng.random() < 0.15:
                            continue
                        val: Any = rng.choice(
                            [
                                rng.uniform(-1e4, 1e4),
                                1.5e308,
                                -1.5e308,
                                float("nan"),
                                float("inf"),
                                float("-inf"),
                                True,
                                False,
                                None,
                                "x",
                                0.0,
                                -0.0,
                            ]
                        )
                    elif kind == 1:
                        val = float(rng.choice([1.0, 2.0, 3.0]))
                    elif kind == 2:
                        val = rng.choice([2**53 + 3, 2**53 + 4, 1.5, 2.5])
                    elif kind == 3:
                        val = rng.randint(-50, 50)
                    else:
                        val = rng.uniform(-10.0, 10.0)
                    row[f"c{j}"] = val
                cands[f"p_{i:05d}"] = row
            cfg = LexicaseSelectionConfig(cases=cases, epsilon_mode=mode, epsilon=eps, seed=seed)
            self._assert_matches_reference(cfg, cands)


if __name__ == "__main__":
    unittest.main()
