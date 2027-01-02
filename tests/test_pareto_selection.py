"""CPU-only analytical, reproducibility and integration tests for Pareto selection."""

import copy
import itertools
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, fields
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import yaml

from openevolve import process_parallel as pp
from openevolve.config import (
    VALID_PARETO_SELECTION_MODES,
    Config,
    DatabaseConfig,
    LexicaseCase,
    LexicaseSelectionConfig,
    LLMModelConfig,
    ParetoObjective,
    ParetoSelectionConfig,
)
from openevolve.controller import OpenEvolve
from openevolve.database import Program, ProgramDatabase
from openevolve.pareto import (
    ParetoSelector,
    compute_crowding_distances,
    compute_hypervolume,
    compute_pareto_summary,
    fast_non_dominated_sort,
)
from openevolve.population import ArchiveDecision, PopulationStrategy


def axes(dimension=2, reference=10):
    return [ParetoObjective(name, "min", reference) for name in "xyzw"[:dimension]]


def points(*rows):
    return {chr(97 + i): dict(zip("xyzw", row)) for i, row in enumerate(rows)}


def selector(**kwargs):
    return ParetoSelector(ParetoSelectionConfig(axes(), **kwargs), fallback_seed=7)


TRADEOFFS = points((0, 8), (1, 7), (4, 4), (7, 1), (8, 0), (9, 9))


class TestFronts(unittest.TestCase):
    def test_analytical_partitions(self):
        for dimension, rows, fronts in [
            (1, [(3,), (1,), (1,), (2,)], [["b", "c"], ["d"], ["a"]]),
            (2, [(0, 3), (2, 2), (3, 0), (3, 2), (4, 4)], [["a", "b", "c"], ["d"], ["e"]]),
            (3, [(1, 1, 2), (2, 1, 1), (1, 1, 1), (1, 2, 1)], [["c"], ["a", "b", "d"]]),
            (
                4,
                [(1, 1, 1, 2), (2, 2, 2, 1), (2, 2, 2, 2), (3, 2, 3, 2)],
                [["a", "b"], ["c"], ["d"]],
            ),
        ]:
            with self.subTest(dimension=dimension):
                data = points(*rows)
                self.assertEqual(fast_non_dominated_sort(data, axes(dimension)), fronts)
                self.assertEqual(
                    fast_non_dominated_sort(dict(reversed(data.items())), axes(dimension)), fronts
                )

    def test_all_orders_and_ties(self):
        data = points((2, 2), (1, 3), (2, 2), (3, 3))
        expected = selector().rank_population(data)
        self.assertEqual(expected.fronts, (("a", "b", "c"), ("d",)))
        self.assertEqual(expected.ranks, {"a": 0, "b": 0, "c": 0, "d": 1})
        for order in itertools.permutations(data):
            shuffled = {pid: data[pid] for pid in order}
            self.assertEqual(selector().rank_population(shuffled), expected)
            self.assertEqual(selector().select(shuffled), selector().select(data))

    def test_hash_seed_independence(self):
        script = """
from openevolve.config import ParetoObjective, ParetoSelectionConfig
from openevolve.pareto import ParetoSelector
selector = ParetoSelector(ParetoSelectionConfig([ParetoObjective('x', 'max')], seed=17))
pool = {pid: {'x': int(pid) % 3} for pid in set('0123456789')}
print(selector.rank_population(pool))
print([selector.select(pool) for _ in range(20)])
"""
        outputs = [
            subprocess.check_output(
                [sys.executable, "-c", script], env={**os.environ, "PYTHONHASHSEED": seed}
            )
            for seed in ("1", "713")
        ]
        self.assertEqual(*outputs)

    def test_empty_and_singleton(self):
        self.assertEqual(fast_non_dominated_sort({}, axes()), [])
        self.assertEqual(fast_non_dominated_sort({"only": {}}, axes()), [["only"]])
        summary = selector().summarize({})
        self.assertEqual(
            summary,
            {
                "front_size": 0,
                "num_fronts": 0,
                "total_candidates": 0,
                "frontier_ids": [],
                "hypervolume": 0,
                "objective_ranges": {},
            },
        )

    def test_mixed_directions_and_ranges(self):
        objectives = [ParetoObjective("x", "max", 0), ParetoObjective("y", "min", 5)]
        data = points((8, 2), (4, 1), (4, 3), (2, 4), (8, 2))
        summary = compute_pareto_summary(data, objectives)
        self.assertEqual(
            summary,
            {
                "front_size": 3,
                "num_fronts": 3,
                "total_candidates": 5,
                "frontier_ids": ["a", "b", "e"],
                "hypervolume": 28,
                "objective_ranges": {"x": {"min": 4, "max": 8}, "y": {"min": 1, "max": 2}},
            },
        )

    def test_invalid_and_partial_metrics(self):
        data = {"bad": {}, "partial": {"x": 0}, "complete": {"x": 1, "y": 1}}
        for i, value in enumerate(
            [
                None,
                True,
                False,
                np.bool_(True),
                "0",
                object(),
                math.nan,
                math.inf,
                -math.inf,
                Fraction(10**400),
            ]
        ):
            data[str(i)] = {"x": value}
        result = selector().rank_population(data)
        self.assertEqual(result.fronts[0], ("complete", "partial"))
        self.assertEqual(set(result.fronts[1]), set(data) - {"complete", "partial"})
        self.assertTrue(all(result.crowding_distances[p] == 0 for p in result.fronts[1]))
        self.assertEqual(selector().summarize(data)["hypervolume"], 81)
        self.assertEqual(
            selector().summarize({"a": {"x": 1}})["objective_ranges"], {"x": {"min": 1, "max": 1}}
        )

    def test_failure_flags_and_explicit_error(self):
        data = {"ok": {"latency": 6, "quality": 4}, "crash": {"latency": 0, "error": "SyntaxError"}}
        for key, flag in [
            ("timeout", True),
            ("stage1_passed", False),
            ("stage2_passed", 0),
            ("stage3_passed", 0.0),
        ]:
            data[key] = {"latency": 0, "quality": 99, key: flag}
        objectives = [ParetoObjective("latency", "min", 10), ParetoObjective("quality", "max", 0)]
        summary = compute_pareto_summary(data, objectives)
        self.assertEqual(summary["frontier_ids"], ["ok"])
        self.assertEqual(summary["hypervolume"], 16)
        self.assertEqual(summary["objective_ranges"]["latency"], {"min": 6, "max": 6})
        data.pop("crash")
        for metrics in data.values():
            metrics["error"] = metrics["latency"]
        objectives[0] = ParetoObjective("error", "min", 10)
        self.assertEqual(
            compute_pareto_summary(data, objectives),
            {
                **summary,
                "objective_ranges": {
                    "error": {"min": 6, "max": 6},
                    "quality": {"min": 4, "max": 4},
                },
                "total_candidates": len(data),
            },
        )
        self.assertEqual(compute_hypervolume({"a": {"error": 0}}, objectives[:1]), 10)

    def test_explicit_error_distinguishes_crashes_from_measurements(self):
        objectives = [ParetoObjective("error", "min", 5), ParetoObjective("latency", "min", 10)]
        data = {
            "crash": {"error": "SyntaxError", "latency": 0.0},
            "flag": {"error": True, "latency": 0},
            "accurate": {"error": 0.0, "latency": 6, "stage1_passed": np.array([0, 1])},
            "fast": {"error": np.int64(2), "latency": 2},
        }
        self.assertEqual(
            fast_non_dominated_sort(data, objectives), [["accurate", "fast"], ["crash", "flag"]]
        )
        summary = compute_pareto_summary(data, objectives)
        self.assertEqual(summary["hypervolume"], 32)
        self.assertEqual(summary["objective_ranges"]["latency"], {"min": 2, "max": 6})
        self.assertEqual(data["accurate"]["error"], 0.0)

    def test_ranges_preserve_signed_huge_integers(self):
        huge = 10**400
        objectives = [ParetoObjective("x", "max", 0), ParetoObjective("y", "min", 0)]
        data = points((-huge, -huge - 1), (huge + 1, -huge), (-huge - 1, 1))
        summary = compute_pareto_summary(data, objectives)
        self.assertEqual(summary["frontier_ids"], ["a", "b"])
        self.assertEqual(
            summary["objective_ranges"],
            {"x": {"min": -huge, "max": huge + 1}, "y": {"min": -huge - 1, "max": -huge}},
        )
        self.assertIsNone(summary["hypervolume"])

    def test_precise_integers_and_unsigned_max(self):
        big = 2**53
        data = points((float(big),), (big + 1,), (10**400,), (10**400 + 1,), (np.int64(big),))
        self.assertEqual(fast_non_dominated_sort(data, axes(1)), [["a", "e"], ["b"], ["c"], ["d"]])
        data = points((np.uint64(2**64 - 1),), (0,), (2**64 - 2,))
        obj = [ParetoObjective("x", "max")]
        self.assertEqual(fast_non_dominated_sort(data, obj), [["a"], ["c"], ["b"]])
        self.assertEqual(
            compute_pareto_summary(data, obj)["objective_ranges"]["x"]["max"], 2**64 - 1
        )


class TestCrowding(unittest.TestCase):
    def distances(self, *rows):
        vectors = dict(enumerate(rows))
        return compute_crowding_distances(list(vectors), vectors)

    def test_analytical_2d_3d(self):
        for dim in (2, 3):
            rows = [(0, 7, 1), (1, 6, 4), (3, 1, 6), (5, 0, 9)]
            cd = self.distances(*(row[:dim] for row in rows))
            self.assertEqual((cd[0], cd[3]), (math.inf, math.inf))
            self.assertAlmostEqual(cd[1], 3 / 5 + 6 / 7 + (5 / 8 if dim == 3 else 0), delta=1e-12)
            self.assertAlmostEqual(cd[2], 4 / 5 + 6 / 7 + (5 / 8 if dim == 3 else 0), delta=1e-12)

    def test_degenerate_and_missing_axes(self):
        self.assertEqual(self.distances(), {})
        self.assertEqual(self.distances((1, None)), {0: math.inf})
        self.assertEqual(self.distances((None,)), {0: 0})
        self.assertEqual(self.distances((2,), (1,)), {0: math.inf, 1: math.inf})
        self.assertEqual(self.distances((1, 2), (1, 2), (1, 2)), {0: 0, 1: 0, 2: 0})
        self.assertEqual(self.distances((None, 2), (1, 2), (None, 2)), {0: 0, 1: math.inf, 2: 0})

    def test_huge_integer_and_float_gaps(self):
        huge = 10**400
        for values in [
            (-huge, -1.0, huge // 2, huge),
            (-1.6e308, -1.0, 8e307, 1.6e308),
            (huge, huge + 2, huge + 3, huge + 4),
            (float(2**53), 2**53 + 2, 2**53 + 3, 2**53 + 4),
        ]:
            cd = self.distances(*[(v,) for v in values])
            self.assertAlmostEqual(cd[1], 0.75, delta=1e-12)
            self.assertAlmostEqual(cd[2], 0.5, delta=1e-12)


def union_by_inclusion_exclusion(rows, reference):
    """Independent exact oracle for small integer boxes sharing an upper corner."""
    total = 0
    for size in range(1, len(rows) + 1):
        for subset in itertools.combinations(rows, size):
            overlap = math.prod(r - max(coords) for r, coords in zip(reference, zip(*subset)))
            total += (-1) ** (size + 1) * overlap
    return total


class TestHypervolume(unittest.TestCase):
    def test_intervals_and_overrides(self):
        data = points((4,), (6,), (12,))
        self.assertEqual(compute_hypervolume(data, axes(1)), 6)
        self.assertEqual(compute_hypervolume(data, axes(1), {"x": 8}), 4)
        self.assertEqual(compute_hypervolume(data, [ParetoObjective("x", "max")], [5]), 7)
        for ref in (None, [], [math.inf], [True], {"x": math.nan}):
            self.assertIsNone(compute_hypervolume(data, axes(1, None), ref))
        self.assertIsNone(compute_hypervolume(data, []))

    def test_staircase_and_clipping(self):
        data = points((1, 4), (2, 2), (4, 1), (3, 3), (1, 4), (-100, 5), (6, -1))
        self.assertEqual(compute_hypervolume(data, axes(reference=5)), 11)
        self.assertEqual(compute_hypervolume(points((5, 4), (3, 7)), axes(reference=5)), 0)
        self.assertEqual(compute_hypervolume(points((2, 3)), axes(), {"x": 5}), 21)

    def test_slicing_against_independent_union(self):
        for dim in (3, 4):
            rows = [(1, 4, 2, 3), (2, 3, 2, 1), (4, 1, 3, 3), (1, 2, 4, 3), (2, 2, 2, 4)]
            rows = [row[:dim] for row in rows]
            expected = union_by_inclusion_exclusion(rows, [5] * dim)
            self.assertEqual(compute_hypervolume(points(*rows), axes(dim, 5)), expected)
            self.assertEqual(compute_hypervolume(points((0,) * dim), axes(dim, 5)), 5**dim)

    def test_guard_applies_after_pruning(self):
        rows = [(i, 64 - i, 1, 1) for i in range(65)]
        data = {str(i): dict(zip("xyzw", row)) for i, row in enumerate(rows)}
        self.assertIsNone(compute_hypervolume(data, axes(4, 65)))
        self.assertEqual(
            compute_hypervolume(data, axes(4, 65), max_exact_high_dim_points=65),
            65 * 66 // 2 * 64**2,
        )
        data["duplicate"] = data["0"]
        data["best"] = dict.fromkeys("xyzw", 0)
        self.assertEqual(compute_hypervolume(data, axes(4, 65), max_exact_high_dim_points=1), 65**4)

    def test_overflow_and_intermediate_cancellation(self):
        self.assertIsNone(compute_hypervolume(points((-(10**400),)), axes(1)))
        self.assertEqual(compute_hypervolume(points((2**53,)), axes(1, 2**53 + 1)), 1)
        self.assertAlmostEqual(
            compute_hypervolume(points((-(10**400), -1e-300)), axes(2, 0)) / 1e100, 1
        )

    def test_nonfinite_conversion_is_unavailable(self):
        for value in (math.inf, math.nan):
            with patch.object(Fraction, "__float__", return_value=value):
                self.assertIsNone(compute_hypervolume(points((1,)), axes(1)))


class TestSelector(unittest.TestCase):
    def test_determinism_and_isolation(self):
        original = copy.deepcopy(TRADEOFFS)
        global_state = random.getstate()
        for mode in VALID_PARETO_SELECTION_MODES:
            first = selector(selection_mode=mode)
            second = selector(seed=7, selection_mode=mode)
            different = selector(seed=0, selection_mode=mode)
            initial = first.get_state()
            self.assertIsNone(first.select({}))
            self.assertEqual(first.select({"only": {}}), "only")
            first.summarize(TRADEOFFS)
            first.select_archive(TRADEOFFS, 3)
            first.select_inspirations(TRADEOFFS, "f", 2)
            self.assertEqual(first.get_state(), initial)
            draws = [first.select(TRADEOFFS) for _ in range(60)]
            reverse = dict(reversed(TRADEOFFS.items()))
            self.assertEqual(draws, [second.select(reverse) for _ in draws])
            self.assertNotEqual(draws, [different.select(reverse) for _ in draws])
        self.assertEqual(random.getstate(), global_state)
        self.assertEqual(TRADEOFFS, original)

    def test_tournament_priority_and_distinct_sample(self):
        sel = selector()
        sel.rng = Mock()
        sel.rng.sample.side_effect = [["f", "c"], ["b", "a"], ["a", "e"]]
        sel.rng.choice.return_value = "e"
        self.assertEqual(sel.select(TRADEOFFS), "c")  # rank beats infinite distance
        sel.rng.sample.assert_called_once_with(sorted(TRADEOFFS), 2)
        self.assertEqual(sel.select(TRADEOFFS), "a")
        sel.rng.choice.assert_not_called()
        self.assertEqual(sel.select(TRADEOFFS), "e")
        sel.rng.choice.assert_called_once_with(["a", "e"])

    def test_large_tournament_breaks_exact_ties_uniformly(self):
        sel = selector(tournament_size=50)
        counts = Counter(sel.select(TRADEOFFS) for _ in range(1000))
        self.assertEqual(set(counts), {"a", "e"})
        self.assertAlmostEqual(counts["a"] / 1000, 0.5, delta=0.06)

    def test_front_weighted_seeded_and_distribution(self):
        sel = selector(selection_mode="front_weighted", front_decay=0.25)
        rng = random.Random(7)
        fronts = sel.rank_population(TRADEOFFS).fronts
        for _ in range(30):
            rank = rng.choices([0, 1], [1, 0.25])[0]
            self.assertEqual(sel.select(TRADEOFFS), rng.choice(fronts[rank]))
        counts = Counter(sel.select(TRADEOFFS) for _ in range(2000))
        self.assertAlmostEqual(counts["f"] / 2000, 0.2, delta=0.03)
        deep = {str(i): {"x": i} for i in range(600)}
        self.assertIn(sel.select(deep), deep)

    def test_crowding_weights_and_reachability(self):
        sel = selector(selection_mode="crowding_proportional")
        with patch.object(sel.rng, "choices", return_value=["a"]) as draw:
            sel.select(TRADEOFFS)
            self.assertEqual(draw.call_args.kwargs["weights"], [3, 1 + 2 / 3, 2, 1 + 2 / 3, 3, 1])
            sel.select(points((1, 1), (1, 1), (3, 3)))
            self.assertEqual(draw.call_args.kwargs["weights"], [1, 1, 1])
        data = points((0, 9), (1, 8), (1, 8), (1, 8), (6, 3), (9, 0))
        counts = Counter(sel.select(data) for _ in range(2500))
        self.assertEqual(set(counts), set(data))
        self.assertGreater(counts["a"], counts["e"])
        self.assertGreater(counts["e"], counts["c"])

    def test_diverse_budget_and_front_order(self):
        sel = selector()
        self.assertEqual(sel.select_inspirations(TRADEOFFS, "f", 0), [])
        self.assertEqual(sel.select_inspirations({"only": {}}, "only", 2), [])
        self.assertEqual(sel.select_inspirations(TRADEOFFS, "f", 3), ["a", "e", "c"])
        self.assertEqual(sel.select_inspirations(TRADEOFFS, "a", 20), ["b", "e", "c", "d", "f"])
        self.assertEqual(sel.select_inspirations(TRADEOFFS, "absent", 5), ["a", "e", "c", "b", "d"])
        data = {**TRADEOFFS, "parent": {"x": 0, "y": 2}}
        self.assertEqual(sel.select_inspirations(data, "parent", 1), ["e"])
        self.assertEqual(
            sel.select_inspirations(points((None, 1), (1, None), (2, 2)), "absent", 2), ["a", "b"]
        )
        self.assertEqual(sel.select_inspirations({"b": {}, "a": {}}, "other", 1), ["a"])

    def test_environmental_selection(self):
        sel = selector()
        self.assertEqual(sel.select_archive(TRADEOFFS, 0), [])
        self.assertEqual(sel.select_archive(TRADEOFFS, 6), sorted(TRADEOFFS))
        self.assertEqual(sel.select_archive(TRADEOFFS, 5), list("abcde"))
        self.assertEqual(sel.select_archive(TRADEOFFS, 3), ["a", "e", "c"])
        data = {**TRADEOFFS, "best": {"x": 0, "y": 0}}
        self.assertEqual(sel.select_archive(data, 3), ["best", "a", "e"])

    def test_state_roundtrip_and_validation(self):
        sel = selector()
        sel.rng.gauss(0, 1)
        state = json.loads(json.dumps(sel.get_state()))
        saved = selector(seed=100)
        saved.set_state(state)
        self.assertEqual(saved.get_state(), sel.get_state())
        self.assertEqual(
            [saved.select(TRADEOFFS) for _ in range(20)], [sel.select(TRADEOFFS) for _ in range(20)]
        )
        original = saved.get_state()
        _, words, _ = state

        class Version(int):
            pass

        invalid = [
            None,
            [],
            {},
            [2, words, None],
            [3.0, words, None],
            [Version(3), words, None],
            [3, None, None],
            [3, words[1:], None],
            [3, words[:-1] + [625], None],
        ]
        invalid.extend([3, [0] * 624 + [cursor], None] for cursor in (0, 624))
        invalid.extend([3, [value, *words[1:]], None] for value in (-1, 2**32, True, 1.0))
        invalid.extend(
            [3, words, cache] for cache in (math.inf, -math.inf, math.nan, False, 0, "0")
        )
        for i, bad in enumerate(invalid):
            with self.subTest(i=i), self.assertRaises(ValueError):
                saved.set_state(bad)
        self.assertEqual(saved.get_state(), original)


class TestConfig(unittest.TestCase):
    def test_yaml_dict_and_positional_round_trip(self):
        raw = yaml.safe_load("""
database:
  pareto_selection:
    objectives:
      - {metric: speed, direction: max, reference: 0}
      - {metric: loss, direction: min, reference: 5}
    selection_mode: front_weighted
    front_decay: 1
    inspiration_strategy: pareto_diverse
    archive_strategy: default
    tournament_size: 3
    seed: 11
""")
        cfg = Config.from_dict(raw)
        opt = cfg.database.pareto_selection
        self.assertIsInstance(opt.front_decay, float)
        self.assertEqual(opt.objectives[1], ParetoObjective("loss", "min", 5))
        restored = Config.from_dict({"database": {"pareto_selection": asdict(opt)}})
        self.assertEqual(restored.database, cfg.database)
        self.assertEqual(
            Config.from_dict({"database": {"pareto_selection": opt}}).database, cfg.database
        )
        args = [getattr(cfg.database, f.name) for f in fields(DatabaseConfig)]
        self.assertIs(args[-1], opt)
        self.assertEqual(DatabaseConfig(*args), cfg.database)
        self.assertIsNone(DatabaseConfig(*args[:-1]).pareto_selection)

    def test_default_yaml_with_pareto_block_enabled(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "default_config.yaml"
        lines = path.read_text(encoding="utf-8").splitlines()
        start = lines.index("  # pareto_selection:")
        for i in range(start, len(lines)):
            if not lines[i].startswith("  # "):
                break
            lines[i] = lines[i].replace("  # ", "  ", 1)
        cfg = Config.from_dict(yaml.safe_load("\n".join(lines)))
        self.assertEqual(
            cfg.database.pareto_selection,
            ParetoSelectionConfig(
                [
                    ParetoObjective("accuracy", "max", 0.70),
                    ParetoObjective("latency_ms", "min", 100),
                ]
            ),
        )

    def test_integer_reference_survives_config_loading(self):
        ref = 2**53 + 1
        opt = ParetoSelectionConfig(axes(1, ref))
        cfg = Config.from_dict({"database": {"pareto_selection": asdict(opt)}})
        objectives = cfg.database.pareto_selection.objectives
        self.assertEqual(objectives[0].reference, ref)
        self.assertEqual(compute_hypervolume(points((ref - 1,)), objectives), 1)

    def test_unknown_keys_and_invalid_shapes(self):
        for value, error in [
            ({"oops": 1, "bad": 2}, "Unknown database.pareto_selection keys: bad, oops"),
            (
                {"objectives": [{"typo": 1}]},
                "Unknown database.pareto_selection.objectives keys: typo",
            ),
            ({"objectives": {}}, "objectives must be a list"),
            (False, "mapping or null"),
            ("on", "mapping or null"),
            ([], "mapping or null"),
        ]:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, error):
                Config.from_dict({"database": {"pareto_selection": value}})

    def test_invalid_objectives_and_options(self):
        for metric, direction in [("   ", "min"), (2, "min"), ("x", "low"), ("", "max")]:
            with self.assertRaises(ValueError):
                ParetoObjective(metric, direction)
        for ref in [True, "1", math.inf, -math.inf, math.nan, 10**400]:
            with self.assertRaises(ValueError):
                ParetoObjective("x", "max", ref)
        for bad in [[], None, tuple(axes()), [1], axes() * 2]:
            with self.assertRaises(ValueError):
                ParetoSelectionConfig(bad)
        for name, values in {
            "selection_mode": ["roulette", None],
            "inspiration_strategy": ["other"],
            "archive_strategy": ["other"],
            "tournament_size": [1, False, 2.1],
            "front_decay": [-1, 0, 1.1, math.nan, math.inf, 10**400, True, "1"],
            "seed": [False, 1.0],
        }.items():
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    ParetoSelectionConfig(axes(), **{name: value})

    def test_mutually_exclusive_even_after_mutation(self):
        lex = LexicaseSelectionConfig([LexicaseCase("x", "min")])
        opt = ParetoSelectionConfig(axes())
        message = "database.lexicase_selection and database.pareto_selection cannot both be set"
        with self.assertRaisesRegex(ValueError, message):
            DatabaseConfig(lexicase_selection=lex, pareto_selection=opt)
        cfg = Config()
        cfg.database.lexicase_selection = lex
        cfg.database.pareto_selection = opt
        with self.assertRaisesRegex(ValueError, message):
            ProgramDatabase(cfg.database)
        with self.assertRaisesRegex(ValueError, message):
            Config.from_dict(
                {"database": {"lexicase_selection": asdict(lex), "pareto_selection": asdict(opt)}}
            )

    def test_worker_round_trip(self):
        cfg = Config()
        cfg.database.pareto_selection = ParetoSelectionConfig(axes(), seed=4)
        serialized = pp.ProcessParallelController._serialize_config(
            Mock(config=cfg, file_suffix=".py"), cfg
        )
        with patch.dict(vars(pp), {}):
            pp._worker_init(serialized, "evaluator.py", {}, None, None)
            restored = pp._worker_config.database.pareto_selection
            self.assertIsInstance(restored, ParetoSelectionConfig)
            self.assertTrue(all(isinstance(o, ParetoObjective) for o in restored.objectives))
            self.assertEqual(restored, cfg.database.pareto_selection)


def database(*, enabled=True, archive_size=8, strategy=None, **opts):
    config = DatabaseConfig(
        num_islands=2,
        feature_dimensions=[],
        random_seed=15,
        archive_size=archive_size,
        pareto_selection=ParetoSelectionConfig(axes(), **opts) if enabled else None,
    )
    return ProgramDatabase(config, population_strategy=strategy)


def add(db, pid, metrics, island=0, score=1):
    program = Program(id=pid, code=f"# {pid}\n", metrics={**metrics, "combined_score": score})
    db.add(program, target_island=island)
    return program


class TestDatabase(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())

    def test_legacy_config_without_selection_fields(self):
        legacy = SimpleNamespace(**vars(DatabaseConfig(feature_dimensions=[])))
        del legacy.lexicase_selection, legacy.pareto_selection
        db = ProgramDatabase(legacy)
        add(db, "only", TRADEOFFS["a"])
        self.assertIsNone(db.get_pareto_summary())
        self.assertEqual(db.sample(0)[0].id, "only")

    def test_zero_archive_still_allows_local_selection(self):
        for strategy in ("nsga2_crowding", "default"):
            with self.subTest(strategy=strategy):
                db = database(archive_size=0, archive_strategy=strategy)
                for score, pid in enumerate("abc"):
                    add(db, pid, TRADEOFFS[pid], score=score)
                    self.assertEqual(db.archive, set())
                self.assertEqual(set(db.programs), {"c"})
                self.assertEqual(db.sample_from_island(0)[0].id, "c")

    def test_hypervolume_and_archive_over_generations(self):
        for strategy, expected in [("nsga2_crowding", {"a", "e"}), ("default", {"b", "c"})]:
            with self.subTest(strategy=strategy):
                db = database(archive_size=2, archive_strategy=strategy)
                volumes = []
                for generation, pid in enumerate("cbdae"):
                    program = Program(
                        id=pid,
                        code=f"# {pid}",
                        generation=generation,
                        metrics={**TRADEOFFS[pid], "combined_score": 10 - generation},
                    )
                    db.add(program, target_island=0)
                    volumes.append(db.get_pareto_summary()["hypervolume"])
                self.assertEqual(volumes, [36, 45, 54, 56, 58])
                self.assertEqual(db.archive, expected)
                self.assertEqual(db.best_program_id, "c")

    def test_population_pressure_preserves_archived_extremes_when_possible(self):
        db = database(archive_size=2)
        db.config.population_size = 4
        for score, pid in enumerate("cbdae"):
            add(db, pid, TRADEOFFS[pid], score=10 - score)
        self.assertEqual(db.archive, {"a", "e"})
        self.assertEqual(len(db.programs), 4)
        self.assertTrue(db.archive <= db.programs.keys())

    def test_isolation_and_migration(self):
        db = database(inspiration_strategy="pareto_diverse", tournament_size=20)
        for island in (0, 1):
            for pid, metrics in TRADEOFFS.items():
                add(db, str(island) + pid, metrics, island)
        for island in (0, 1):
            db.set_current_island(island)
            for parent, inspirations in (db.sample(2), db.sample_from_island(island, 2)):
                self.assertIn(parent.id, {f"{island}a", f"{island}e"})
                self.assertEqual(len(inspirations), 2)
                self.assertNotIn(parent, inspirations)
                self.assertTrue(all(p.id in db.islands[island] for p in inspirations))
        db.migrate_programs()
        self.assertTrue(db.islands[0].isdisjoint(db.islands[1]))
        for island in (0, 1):
            self.assertTrue(any(db.programs[p].metadata.get("migrant") for p in db.islands[island]))
            parent, inspirations = db.sample_from_island(island)
            self.assertTrue(all(p.id in db.islands[island] for p in [parent, *inspirations]))

    def test_empty_and_stale_fallback(self):
        db = database(inspiration_strategy="pareto_diverse")
        add(db, "a", {"x": 2})
        add(db, "b", {"x": 3})
        state = db._pareto_selector.get_state()
        with patch.object(db._pareto_selector, "select", side_effect=AssertionError):
            for members in [set(), {"missing"}]:
                db.islands[1] = members
                parent, inspirations = db.sample_from_island(1)
                self.assertIn(parent.id, db.programs)
                self.assertEqual(inspirations, [])
                db.set_current_island(1)
                parent, inspirations = db.sample()
                self.assertIn(parent.id, db.programs)
                self.assertEqual(inspirations, [])
                db.set_current_island(0)
        self.assertEqual(db._pareto_selector.get_state(), state)

    def test_archive_survives_map_cell_replacement_then_evicts_orphans(self):
        for strategy, expected in [("nsga2_crowding", {"a", "e"}), ("default", {"e"})]:
            db = database(archive_size=2, archive_strategy=strategy)
            db.archive.add("stale")
            if strategy == "default":
                db.archive.clear()
            for score, pid in enumerate("ace"):
                add(db, pid, TRADEOFFS[pid], score=score)
            self.assertEqual(db.archive, expected)
            self.assertEqual(set(db.programs), expected)
            self.assertEqual(db.islands[0], {"e"})

    def test_tight_archive_and_default_inspirations(self):
        for strategy, expected in [("nsga2_crowding", {"a", "e"}), ("default", {"a", "b"})]:
            db = database(archive_size=2, archive_strategy=strategy)
            for score, pid in enumerate("abcde"):
                add(db, pid, TRADEOFFS[pid], score=10 - score)
            self.assertEqual(db.archive, expected)
            with patch.object(
                db._pareto_selector, "select_inspirations", side_effect=AssertionError
            ):
                self.assertEqual(db._sample_inspirations(db.programs["c"], 1)[0].id, "a")
        db = database(inspiration_strategy="pareto_diverse")
        for pid, metrics in TRADEOFFS.items():
            add(db, pid, metrics)
        self.assertEqual(db._sample_inspirations(db.programs["f"], 0), [])
        self.assertEqual([p.id for p in db._sample_inspirations(db.programs["f"], 2)], ["a", "e"])

    def test_strategy_precedence(self):
        strategy = PopulationStrategy(
            select_parent=lambda snapshot, island: "f",
            select_inspirations=lambda snapshot, parent, island, n: ["c"],
            archive=lambda snapshot, candidate: ArchiveDecision(candidate.id == "f"),
        )
        db = database(strategy=strategy, inspiration_strategy="pareto_diverse", tournament_size=20)
        for pid, metrics in TRADEOFFS.items():
            add(db, pid, metrics)
        self.assertEqual(db.archive, {"f"})
        for parent, inspirations in (db.sample(), db.sample_from_island(0)):
            self.assertEqual(parent.id, "f")
            self.assertEqual([p.id for p in inspirations], ["c"])

    def test_summary_and_status(self):
        db = database()
        self.assertEqual(db.get_pareto_front(), [])
        add(db, "a", TRADEOFFS["a"])
        add(db, "b", TRADEOFFS["b"], 1)
        add(db, "f", TRADEOFFS["f"], 1)
        self.assertEqual([p.id for p in db.get_pareto_front()], ["a", "b"])
        self.assertEqual([p.id for p in db.get_pareto_front(1)], ["b"])
        self.assertEqual(db.get_pareto_summary(1)["hypervolume"], 27)
        self.assertEqual(db.get_pareto_summary()["front_size"], 2)
        with self.assertRaises(IndexError):
            db.get_pareto_summary(-1)
        with self.assertLogs("openevolve.database", level="INFO") as logs:
            db.log_island_status()
        lines = [line for line in logs.output if "Pareto Frontier:" in line]
        self.assertEqual(len(lines), 1)
        self.assertIn("front_size=2, num_fronts=2, hypervolume=29", lines[0])

    def test_checkpoint_continuity_legacy_and_corruption(self):
        db = database(inspiration_strategy="pareto_diverse")
        for pid, metrics in TRADEOFFS.items():
            add(db, pid, metrics)
        for _ in range(13):
            db.sample()
        with tempfile.TemporaryDirectory() as tmp:
            db.save(tmp, 13)
            path = Path(tmp, "metadata.json")
            metadata = json.loads(path.read_text())
            self.assertIn("pareto_rng_state", metadata)
            cfg = copy.deepcopy(db.config)
            cfg.db_path = tmp
            resumed = ProgramDatabase(cfg)
            self.assertEqual(db.get_pareto_summary(), resumed.get_pareto_summary())
            self.assertEqual(
                [db.sample()[0].id for _ in range(50)],
                [resumed.sample_from_island(0)[0].id for _ in range(50)],
            )
            metadata.pop("pareto_rng_state")
            path.write_text(json.dumps(metadata))
            legacy = ProgramDatabase(cfg)
            self.assertEqual(legacy._pareto_selector.get_state(), random.Random(15).getstate())
            metadata["pareto_rng_state"] = [3, [0] * 624 + [100], None]
            path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "Invalid checkpoint pareto_rng_state"):
                legacy.load(tmp)

    def test_disabled_matches_legacy_draws_and_state(self):
        db = database(enabled=False)
        for pid, metrics in TRADEOFFS.items():
            add(db, pid, metrics)
        self.assertIsNone(db.get_pareto_summary())
        self.assertEqual(db.get_pareto_front(), [])
        with self.assertLogs("openevolve.database", level="INFO") as logs:
            db.log_island_status()
        self.assertNotIn("Pareto Frontier", str(logs.output))
        # Replay the pre-selector sampling branches from exactly the same RNG state.
        for island in (None, 0):
            for _ in range(50):
                start = random.getstate()
                draw = random.random()
                if draw < db.config.exploration_ratio:
                    parent = (
                        db._sample_exploration_parent()
                        if island is None
                        else db._sample_from_island_random(0)
                    )
                elif draw < db.config.exploration_ratio + db.config.exploitation_ratio:
                    parent = (
                        db._sample_exploitation_parent()
                        if island is None
                        else db._sample_from_archive_for_island(0)
                    )
                else:
                    parent = (
                        db._sample_random_parent()
                        if island is None
                        else db._sample_from_island_weighted(0)
                    )
                inspirations = db._sample_inspirations(parent, 3, island)
                expected = random.getstate()
                random.setstate(start)
                actual = db.sample(3) if island is None else db.sample_from_island(0, 3)
                self.assertEqual(actual, (parent, inspirations))
                self.assertEqual(random.getstate(), expected)


class TestOfflineResume(unittest.IsolatedAsyncioTestCase):
    async def test_real_worker_checkpoint_and_resume(self):
        """Exercise worker startup, evaluation and resume using local model responses."""
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        with tempfile.TemporaryDirectory() as tmp:
            initial = Path(tmp, "initial.py")
            initial.write_text("x = 0\n")
            evaluator = Path(tmp, "evaluator.py")
            evaluator.write_text(
                "from pathlib import Path\n"
                "def evaluate(program_path):\n"
                "    x = int(Path(program_path).read_text().split('=')[1])\n"
                "    return {'x': x, 'y': 4 - x, 'combined_score': 1}\n"
            )

            def controller(start):
                async def generate(*args, **kwargs):
                    nonlocal start
                    response = f"```python\nx = {start}\n```"
                    start += 1
                    return response

                cfg = Config(
                    checkpoint_interval=2,
                    diff_based_evolution=False,
                    language="python",
                    log_level="WARNING",
                )
                cfg.llm.models = [
                    LLMModelConfig(
                        name="offline",
                        weight=1.0,
                        init_client=lambda _: SimpleNamespace(generate_with_context=generate),
                    )
                ]
                cfg.evaluator.cascade_evaluation = False
                cfg.evaluator.parallel_evaluations = 1
                cfg.database = DatabaseConfig(
                    num_islands=1,
                    archive_size=2,
                    feature_dimensions=[],
                    pareto_selection=ParetoSelectionConfig(axes(), seed=13),
                )
                return OpenEvolve(str(initial), str(evaluator), config=cfg, output_dir=tmp)

            first = controller(1)
            await first.run(iterations=2)
            checkpoint = Path(tmp, "checkpoints", "checkpoint_2")
            self.assertEqual(first.get_pareto_summary()["hypervolume"], 77)
            resumed = controller(3)
            await resumed.run(iterations=2, checkpoint_path=str(checkpoint))
            summary = resumed.get_pareto_summary()
            self.assertEqual(summary["front_size"], 5)
            self.assertEqual(summary["hypervolume"], 90)
            db = resumed.database
            self.assertEqual({db.programs[pid].metrics["x"] for pid in db.archive}, {0, 4})
            path = checkpoint.parent / "checkpoint_4" / "pareto_frontier.json"
            self.assertEqual(json.loads(path.read_text())["frontier_ids"], summary["frontier_ids"])


class TestController(unittest.IsolatedAsyncioTestCase):
    """Run the controller, submission, trace and checkpoint paths without network calls."""

    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.initial = self.root / "initial.py"
        self.initial.write_text("x = 0\n")
        evaluator = Mock()
        evaluator.evaluate_program = AsyncMock(return_value={"x": 9, "y": 9, "combined_score": 1})
        evaluator.get_pending_artifacts.return_value = None
        pool = Mock(spec=ProcessPoolExecutor)
        pool.submit.side_effect = self.submit
        self.submissions = []
        stack.enter_context(patch.object(pp, "ProcessPoolExecutor", return_value=pool))
        stack.enter_context(patch("openevolve.controller.Evaluator", return_value=evaluator))
        stack.enter_context(patch("openevolve.controller.LLMEnsemble"))
        stack.enter_context(patch("openevolve.controller.signal.signal"))
        stack.enter_context(patch.object(OpenEvolve, "_setup_logging"))

    def submit(self, worker, iteration, snapshot, parent_id, inspiration_ids):
        island = snapshot["sampling_island"]
        self.submissions.append((snapshot, island, parent_id, inspiration_ids))
        child = Program(
            id=f"p{iteration}",
            code=f"x = {iteration}\n",
            parent_id=parent_id,
            iteration_found=iteration,
            metrics={"x": iteration, "y": 9 - iteration, "combined_score": 1},
        )
        future = Future()
        future.set_result(
            pp.SerializableResult(
                child_program_dict=child.to_dict(),
                parent_id=parent_id,
                iteration=iteration,
                target_island=island,
            )
        )
        return future

    def controller(self, opt):
        cfg = Config(max_iterations=8, checkpoint_interval=4)
        cfg.database = DatabaseConfig(num_islands=2, feature_dimensions=[], pareto_selection=opt)
        cfg.evaluator.parallel_evaluations = 1
        cfg.prompt.num_inspirations = 2
        cfg.evolution_trace.enabled = True
        return OpenEvolve(
            str(self.initial), str(self.root / "eval.py"), config=cfg, output_dir=str(self.root)
        )

    async def evolve(self, opt):
        run = self.controller(opt)
        await run.run(iterations=8)
        traces = [
            json.loads(line)
            for line in (self.root / "evolution_trace.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(traces), 8)
        checkpoint = self.root / "checkpoints" / "checkpoint_8"
        self.assertTrue(checkpoint.is_dir())
        return run, traces, checkpoint

    async def test_checkpoint_resume_continues_parent_draws(self):
        opt = ParetoSelectionConfig(axes(), inspiration_strategy="pareto_diverse", seed=37)
        original, _, checkpoint = await self.evolve(opt)
        self.submissions.clear()
        resumed = self.controller(opt)
        await resumed.run(iterations=4, checkpoint_path=str(checkpoint))
        self.assertEqual(len(self.submissions), 4)
        # Replay the actual submission pools from the pre-resume RNG state.
        selector = original.database._pareto_selector
        for snapshot, island, parent, inspirations in self.submissions:
            pool = {
                pid: snapshot["programs"][pid]["metrics"] for pid in snapshot["islands"][island]
            }
            self.assertEqual(parent, selector.select(pool))
            self.assertEqual(inspirations, selector.select_inspirations(pool, parent, 2))
        self.assertEqual(resumed.database._pareto_selector.get_state(), selector.get_state())
        self.assertEqual(
            set(resumed.database.programs) - set(original.database.programs),
            {"p9", "p10", "p11", "p12"},
        )
        final = checkpoint.parent / "checkpoint_12"
        saved = json.loads((final / "pareto_frontier.json").read_text())
        saved.pop("frontier")
        self.assertEqual(saved, resumed.get_pareto_summary())
        self.assertGreater(saved["hypervolume"], original.get_pareto_summary()["hypervolume"])

    def test_frontier_json_normalizes_nonfinite_metrics(self):
        run = self.controller(ParetoSelectionConfig(axes()))
        metrics = {"x": math.nan, "y": np.int64(4), "extra": np.array([math.inf, -math.inf])}
        program = add(run.database, "partial", metrics)
        run._save_checkpoint(1)
        path = self.root / "checkpoints" / "checkpoint_1" / "pareto_frontier.json"
        saved = json.loads(path.read_text(), parse_constant=self.fail)
        self.assertEqual(
            saved["frontier"][0]["metrics"],
            {"x": None, "y": 4, "extra": [None, None], "combined_score": 1},
        )
        self.assertTrue(math.isnan(program.metrics["x"]))

    async def test_failed_frontier_replace_keeps_previous_file(self):
        run, _, checkpoint = await self.evolve(ParetoSelectionConfig(axes()))
        path = checkpoint / "pareto_frontier.json"
        previous = path.read_bytes()
        add(run.database, "new", {"x": 0, "y": 0})
        with (
            patch(
                "openevolve.controller.os.replace", side_effect=OSError("interrupted")
            ) as replace,
            self.assertRaisesRegex(OSError, "interrupted"),
        ):
            run._save_checkpoint(8)
        source, target = replace.call_args.args
        self.assertEqual(Path(source).parent, checkpoint)
        self.assertEqual(Path(target), path)
        self.assertFalse(Path(source).exists())
        self.assertEqual(path.read_bytes(), previous)

    async def test_parallel_selection_trace_and_frontier(self):
        run, traces, checkpoint = await self.evolve(
            ParetoSelectionConfig(
                axes(), tournament_size=100, inspiration_strategy="pareto_diverse"
            )
        )
        self.assertEqual(len(self.submissions), 8)
        for snapshot, island, pid, inspirations in self.submissions:
            members = snapshot["islands"][island]
            if members:
                pool = {p: snapshot["programs"][p]["metrics"] for p in members}
                self.assertIn(pid, fast_non_dominated_sort(pool, axes())[0])
                self.assertTrue(set(inspirations) <= set(members) - {pid})
        summary = run.get_pareto_summary()
        saved = json.loads((checkpoint / "pareto_frontier.json").read_text())
        frontier = saved.pop("frontier")
        self.assertEqual(saved, summary)
        self.assertEqual([p["id"] for p in frontier], summary["frontier_ids"])
        for entry in frontier:
            self.assertEqual(set(entry), {"id", "generation", "iteration", "metrics", "island"})
            self.assertEqual(entry["metrics"], run.database.get(entry["id"]).metrics)
        for island in (0, 1):
            last = [t for t in traces if t["island_id"] == island][-1]["metadata"]
            local = run.get_pareto_summary(island)
            self.assertEqual(last["pareto_front_size"], local["front_size"])
            self.assertEqual(last["pareto_hypervolume"], local["hypervolume"])
            self.assertLess(local["front_size"], summary["front_size"])

    async def test_trace_without_reference(self):
        run, traces, checkpoint = await self.evolve(ParetoSelectionConfig(axes(reference=None)))
        self.assertIsNone(run.get_pareto_summary()["hypervolume"])
        self.assertTrue((checkpoint / "pareto_frontier.json").exists())
        for trace in traces:
            self.assertIn("pareto_front_size", trace["metadata"])
            self.assertNotIn("pareto_hypervolume", trace["metadata"])

    async def test_disabled_run(self):
        run, traces, checkpoint = await self.evolve(None)
        self.assertIsNone(run.get_pareto_summary())
        self.assertFalse(list(self.root.rglob("pareto_frontier.json")))
        self.assertNotIn("pareto_rng_state", json.loads((checkpoint / "metadata.json").read_text()))
        for trace in traces:
            self.assertNotIn("pareto_front_size", trace["metadata"])
            self.assertNotIn("pareto_hypervolume", trace["metadata"])
