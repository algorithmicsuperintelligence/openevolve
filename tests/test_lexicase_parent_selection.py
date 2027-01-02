"""Epsilon-lexicase parent selection: exhaustive, reproducibility, and integration tests.

Covers the built-in config-driven selector (openevolve/lexicase.py), the
select_parent population-strategy hook, default-path regression, checkpoint
RNG continuity, and the parallel controller submission chain.
"""

import copy
import itertools
import math
import os
import random
import tempfile
import time
import unittest
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import AsyncMock, Mock, patch

import dacite.exceptions

os.environ.setdefault("OPENAI_API_KEY", "test-key-for-unit-tests")

from openevolve.config import (
    Config,
    DatabaseConfig,
    LexicaseCase,
    LexicaseSelectionConfig,
)
from openevolve.database import Program, ProgramDatabase
from openevolve.lexicase import EpsilonLexicaseSelector
from openevolve.population import PopulationStrategy, pareto_inspirations
from openevolve.process_parallel import SerializableResult


def make_config(lexicase=None, num_islands=2, seed=7):
    return DatabaseConfig(
        num_islands=num_islands,
        population_size=60,
        archive_size=10,
        random_seed=seed,
        lexicase_selection=lexicase,
    )


def make_lexicase(cases=(("e0", "min"), ("e1", "min")), mode="mad", epsilon=0.0, seed=3):
    return LexicaseSelectionConfig(
        cases=[LexicaseCase(metric=m, direction=d) for m, d in cases],
        epsilon_mode=mode,
        epsilon=epsilon,
        seed=seed,
    )


def add_program(db, pid, metrics, island=0, code=None):
    program = Program(
        id=pid,
        code=code if code is not None else f"# program {pid}\nx = {pid}\n",
        metrics=dict(metrics),
        timestamp=time.time(),
        metadata={"island": island},
    )
    db.add(program, target_island=island)
    return program


def reference_select(candidates, cases, mode, epsilon, case_order, tie_index):
    """Independent brute-force reference: filter survivors for one fixed case order.

    Deliberately written without reusing selector code: values are validated
    inline, thresholds recomputed from scratch, and the final tie is resolved
    by index instead of an RNG call.
    """
    pool = sorted(candidates)
    for metric, direction in case_order:
        errors = {}
        for pid in pool:
            raw = candidates[pid].get(metric)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                errors[pid] = None
                continue
            value = float(raw)
            if not math.isfinite(value):
                errors[pid] = None
                continue
            errors[pid] = value if direction == "min" else -value
        usable = [e for e in errors.values() if e is not None]
        if not usable:
            continue
        best = min(usable)
        if mode == "mad":
            center = median(usable)
            eps = median([abs(e - center) for e in usable])
        else:
            eps = epsilon
        pool = [pid for pid in pool if errors[pid] is not None and errors[pid] <= best + eps]
        if len(pool) == 1:
            return pool[0]
    return pool[tie_index % len(pool)]


class ScriptedRNG:
    """Forces one case permutation and one tie outcome, for exhaustive checks."""

    def __init__(self, case_order, tie_index):
        self.case_order = list(case_order)
        self.tie_index = tie_index
        self.choice_calls = 0

    def shuffle(self, items):
        items[:] = self.case_order

    def choice(self, seq):
        self.choice_calls += 1
        return seq[self.tie_index % len(seq)]


FIXTURE = {
    "a": {"e0": 0.0, "e1": 5.0, "e2": 1.0},
    "b": {"e0": 0.05, "e1": 0.0, "e2": 4.0},
    "c": {"e0": 2.0, "e1": 0.1, "e2": 0.0},
    "d": {"e0": 0.1, "e1": 2.0, "e2": 0.2},
}
CASES = (("e0", "min"), ("e1", "min"), ("e2", "min"))


class TestEpsilonLexicaseSelector(unittest.TestCase):
    def selector(self, mode="mad", epsilon=0.0, cases=CASES, seed=3):
        cfg = LexicaseSelectionConfig(
            cases=[LexicaseCase(m, d) for m, d in cases],
            epsilon_mode=mode,
            epsilon=epsilon,
            seed=seed,
        )
        return EpsilonLexicaseSelector(cfg)

    def test_exhaustive_case_orders_fixed_and_mad(self):
        """Every case permutation x tie outcome matches the independent reference."""
        for mode, epsilon in (("fixed", 0.1), ("mad", 0.0)):
            for perm in itertools.permutations(CASES):
                for tie in range(len(FIXTURE)):
                    sel = self.selector(mode=mode, epsilon=epsilon)
                    scripted = ScriptedRNG(perm, tie)
                    sel.rng = scripted
                    got = sel.select(FIXTURE)
                    want = reference_select(FIXTURE, CASES, mode, epsilon, perm, tie)
                    self.assertEqual(got, want, (mode, perm, tie))
                # With a forced permutation the outcome set over all tie indices
                # must equal the reference survivor pool for that permutation.
                outcomes = set()
                for tie in range(len(FIXTURE)):
                    sel = self.selector(mode=mode, epsilon=epsilon)
                    sel.rng = ScriptedRNG(perm, tie)
                    outcomes.add(sel.select(FIXTURE))
                ref_pool = {
                    reference_select(FIXTURE, CASES, mode, epsilon, perm, tie)
                    for tie in range(len(FIXTURE))
                }
                self.assertEqual(outcomes, ref_pool, (mode, perm))

    def test_exhaustive_with_missing_and_nonfinite_values(self):
        fixture = {
            "a": {"e0": 0.0, "e1": float("nan"), "e2": 1.0},
            "b": {"e0": 0.2, "e1": 0.0},  # e2 missing
            "c": {"e0": float("inf"), "e1": 0.1, "e2": 0.0},
            "d": {"e0": 0.1, "e1": 2.0, "e2": True},  # bool is not a score
        }
        for mode, epsilon in (("fixed", 0.15), ("mad", 0.0)):
            for perm in itertools.permutations(CASES):
                for tie in range(4):
                    sel = self.selector(mode=mode, epsilon=epsilon)
                    sel.rng = ScriptedRNG(perm, tie)
                    self.assertEqual(
                        sel.select(fixture),
                        reference_select(fixture, CASES, mode, epsilon, perm, tie),
                        (mode, perm, tie),
                    )

    def test_support_over_random_orders_matches_reference(self):
        """With a real seeded RNG, observed parents are exactly the reachable set."""
        reachable = set()
        for perm in itertools.permutations(CASES):
            for tie in range(len(FIXTURE)):
                reachable.add(reference_select(FIXTURE, CASES, "mad", 0.0, perm, tie))
        sel = self.selector(mode="mad", seed=17)
        observed = {sel.select(FIXTURE) for _ in range(3000)}
        self.assertEqual(observed, reachable)

    def test_same_seed_reproducible_different_seed_differs(self):
        a, b, c = self.selector(seed=42), self.selector(seed=42), self.selector(seed=43)
        seq_a = [a.select(FIXTURE) for _ in range(100)]
        seq_b = [b.select(FIXTURE) for _ in range(100)]
        seq_c = [c.select(FIXTURE) for _ in range(100)]
        self.assertEqual(seq_a, seq_b)
        self.assertNotEqual(seq_a, seq_c)

    def test_fixed_epsilon_boundary_inclusive(self):
        fixture = {"best": {"e": 0.0}, "edge": {"e": 0.05}, "out": {"e": 0.0500001}}
        sel = self.selector(mode="fixed", epsilon=0.05, cases=(("e", "min"),), seed=1)
        observed = {sel.select(fixture) for _ in range(500)}
        self.assertEqual(observed, {"best", "edge"})

    def test_mad_known_values(self):
        # errors [0, 0, 0, 10]: median 0, MAD 0 -> only the exact-best ties pass
        fixture = {f"p{i}": {"e": v} for i, v in enumerate([0.0, 0.0, 0.0, 10.0])}
        sel = self.selector(mode="mad", cases=(("e", "min"),), seed=1)
        observed = {sel.select(fixture) for _ in range(300)}
        self.assertEqual(observed, {"p0", "p1", "p2"})
        # errors [0, 1, 2, 100]: median 1.5, MAD 1.0 -> threshold 1.0 keeps {0, 1}
        fixture = {f"p{i}": {"e": v} for i, v in enumerate([0.0, 1.0, 2.0, 100.0])}
        sel = self.selector(mode="mad", cases=(("e", "min"),), seed=1)
        observed = {sel.select(fixture) for _ in range(300)}
        self.assertEqual(observed, {"p0", "p1"})

    def test_all_missing_case_is_skipped(self):
        fixture = {"a": {"other": 1.0}, "b": {"other": 2.0}}
        sel = self.selector(cases=(("e", "min"),), seed=5)
        observed = {sel.select(fixture) for _ in range(200)}
        self.assertEqual(observed, {"a", "b"})

    def test_missing_value_excluded_when_case_informative(self):
        fixture = {"ok": {"e": 3.0}, "missing": {}}
        sel = self.selector(cases=(("e", "min"),), seed=5)
        for _ in range(50):
            self.assertEqual(sel.select(fixture), "ok")

    def test_nonfinite_bool_string_treated_as_missing(self):
        for bad in (float("nan"), float("inf"), float("-inf"), True, "0.0", None):
            fixture = {"ok": {"e": 1.0}, "bad": {"e": bad}}
            sel = self.selector(cases=(("e", "min"),), seed=5)
            for _ in range(20):
                self.assertEqual(sel.select(fixture), "ok", repr(bad))

    def test_failed_candidate_with_empty_metrics_excluded(self):
        fixture = {f"ok{i}": {"e": float(i)} for i in range(3)}
        fixture["failed"] = {}
        sel = self.selector(cases=(("e", "min"),), mode="fixed", epsilon=0.0, seed=5)
        for _ in range(50):
            self.assertEqual(sel.select(fixture), "ok0")

    def test_empty_candidates_returns_none(self):
        self.assertIsNone(self.selector().select({}))

    def test_singleton_returned_without_consuming_rng(self):
        sel = self.selector(seed=9)
        state = sel.rng.getstate()
        self.assertEqual(sel.select({"only": {"e0": 1.0}}), "only")
        self.assertEqual(sel.rng.getstate(), state)

    def test_ties_broken_uniformly(self):
        fixture = {f"p{i}": {"e": 0.0} for i in range(4)}
        sel = self.selector(cases=(("e", "min"),), seed=2)
        observed = {sel.select(fixture) for _ in range(400)}
        self.assertEqual(observed, set(fixture))

    def test_scale_disparity_mad_selects_both_specialists(self):
        fixture = {
            "tiny_specialist": {"small": 1e-9, "big": 5e6},
            "big_specialist": {"small": 2e-9, "big": 1e6},
            "mediocre": {"small": 9e-9, "big": 9e6},
        }
        cases = (("small", "min"), ("big", "min"))
        sel = self.selector(mode="mad", cases=cases, seed=4)
        observed = {sel.select(fixture) for _ in range(1000)}
        self.assertIn("tiny_specialist", observed)
        self.assertIn("big_specialist", observed)
        self.assertNotIn("mediocre", observed)

    def test_fixed_epsilon_is_in_raw_units(self):
        # A fixed epsilon large for the small-scale case cannot discriminate the
        # big-scale case: documented limitation, behavior must match definition.
        fixture = {
            "a": {"small": 0.0, "big": 0.0},
            "b": {"small": 0.001, "big": 100.0},
        }
        cases = (("small", "min"), ("big", "min"))
        sel = self.selector(mode="fixed", epsilon=0.01, cases=cases, seed=4)
        # big case: best 0 + 0.01 keeps only a, regardless of the small case
        for _ in range(100):
            self.assertEqual(sel.select(fixture), "a")

    def test_mixed_directions(self):
        fixture = {
            "low_err": {"err": 0.0, "reward": 0.0},
            "high_reward": {"err": 1.0, "reward": 10.0},
        }
        cases = (("err", "min"), ("reward", "max"))
        sel = self.selector(mode="fixed", epsilon=0.0, cases=cases, seed=6)
        observed = {sel.select(fixture) for _ in range(300)}
        self.assertEqual(observed, {"low_err", "high_reward"})

    def test_global_random_untouched(self):
        random.seed(123)
        before = random.getstate()
        sel = self.selector(seed=8)
        for _ in range(100):
            sel.select(FIXTURE)
        self.assertEqual(random.getstate(), before)

    def test_input_metrics_not_mutated(self):
        fixture = copy.deepcopy(FIXTURE)
        sel = self.selector(seed=8)
        for _ in range(50):
            sel.select(fixture)
        self.assertEqual(fixture, FIXTURE)

    def test_insertion_order_independent(self):
        forward = dict(FIXTURE)
        backward = dict(reversed(list(FIXTURE.items())))
        a, b = self.selector(seed=21), self.selector(seed=21)
        self.assertEqual(
            [a.select(forward) for _ in range(100)],
            [b.select(backward) for _ in range(100)],
        )

    def test_fallback_seed_used_when_config_seed_null(self):
        cfg = LexicaseSelectionConfig(cases=[LexicaseCase("e0", "min")], seed=None)
        a = EpsilonLexicaseSelector(cfg, fallback_seed=55)
        b = EpsilonLexicaseSelector(cfg, fallback_seed=55)
        self.assertEqual(
            [a.select(FIXTURE) for _ in range(50)],
            [b.select(FIXTURE) for _ in range(50)],
        )


class TestLexicaseConfigValidation(unittest.TestCase):
    def test_yaml_style_dict_parses(self):
        config = Config.from_dict(
            {
                "database": {
                    "lexicase_selection": {
                        "cases": [
                            {"metric": "case_0", "direction": "min"},
                            {"metric": "case_1", "direction": "max"},
                        ],
                        "epsilon_mode": "fixed",
                        "epsilon": 0.25,
                        "seed": 11,
                    }
                }
            }
        )
        lex = config.database.lexicase_selection
        self.assertIsInstance(lex, LexicaseSelectionConfig)
        self.assertEqual(lex.cases[1], LexicaseCase("case_1", "max"))
        self.assertEqual(lex.epsilon_mode, "fixed")
        self.assertEqual(lex.epsilon, 0.25)
        self.assertEqual(lex.seed, 11)

    def test_defaults(self):
        config = Config.from_dict(
            {"database": {"lexicase_selection": {"cases": [{"metric": "e", "direction": "min"}]}}}
        )
        lex = config.database.lexicase_selection
        self.assertEqual(lex.epsilon_mode, "mad")
        self.assertEqual(lex.epsilon, 0.0)
        self.assertIsNone(lex.seed)
        self.assertIsNone(Config().database.lexicase_selection)

    def test_invalid_configs_rejected(self):
        bad_blocks = [
            {"cases": []},
            {"cases": [{"metric": "e", "direction": "min"}, {"metric": "e", "direction": "max"}]},
            {"cases": [{"metric": "e", "direction": "sideways"}]},
            {"cases": [{"metric": "", "direction": "min"}]},
            {"cases": [{"metric": "e", "direction": "min"}], "epsilon_mode": "auto"},
            {"cases": [{"metric": "e", "direction": "min"}], "epsilon": -0.1},
            {"cases": [{"metric": "e", "direction": "min"}], "epsilon": float("nan")},
            {"cases": [{"metric": "e", "direction": "min"}], "epsilon": True},
            {"cases": [{"metric": "e", "direction": "min"}], "seed": 1.5},
            {"cases": [{"metric": "e", "direction": "min"}], "seed": True},
        ]
        for block in bad_blocks:
            with self.assertRaises((ValueError, dacite.exceptions.DaciteError), msg=repr(block)):
                Config.from_dict({"database": {"lexicase_selection": block}})

    def test_missing_direction_rejected(self):
        with self.assertRaises(Exception):
            Config.from_dict({"database": {"lexicase_selection": {"cases": [{"metric": "e"}]}}})

    def test_unknown_keys_rejected(self):
        with self.assertRaisesRegex(ValueError, "epsilion"):
            Config.from_dict(
                {
                    "database": {
                        "lexicase_selection": {
                            "cases": [{"metric": "e", "direction": "min"}],
                            "epsilion": 0.1,
                        }
                    }
                }
            )
        with self.assertRaisesRegex(ValueError, "directions"):
            Config.from_dict(
                {
                    "database": {
                        "lexicase_selection": {"cases": [{"metric": "e", "directions": "min"}]}
                    }
                }
            )

    def test_roundtrip_through_to_dict(self):
        from dataclasses import asdict

        original = make_lexicase()
        restored = Config.from_dict(
            {"database": {"lexicase_selection": asdict(original)}}
        ).database.lexicase_selection
        self.assertEqual(restored, original)


class TestLexicaseDatabase(unittest.TestCase):
    def setUp(self):
        self.db = ProgramDatabase(make_config(make_lexicase()))
        for i in range(6):
            add_program(
                self.db,
                f"p{i}",
                {"e0": float(i), "e1": float(5 - i), "combined_score": 1.0},
                island=i % 2,
            )

    def test_sample_from_island_isolation(self):
        for island in (0, 1):
            for _ in range(60):
                parent, _ = self.db.sample_from_island(island, num_inspirations=2)
                self.assertIn(parent.id, self.db.islands[island])

    def test_sample_uses_current_island(self):
        self.db.current_island = 1
        for _ in range(40):
            parent = self.db._sample_parent()
            self.assertIn(parent.id, self.db.islands[1])

    def test_parent_selection_does_not_touch_global_random(self):
        random.seed(321)
        before = random.getstate()
        for _ in range(50):
            self.db._sample_parent()
            self.db._opt_in_parent(1)
        self.assertEqual(random.getstate(), before)

    def test_single_case_fixed_zero_picks_island_best(self):
        db = ProgramDatabase(
            make_config(make_lexicase(cases=(("e0", "min"),), mode="fixed", epsilon=0.0))
        )
        for i in range(5):
            add_program(db, f"q{i}", {"e0": float(4 - i)}, island=0)
        for _ in range(30):
            parent, _ = db.sample_from_island(0, num_inspirations=0)
            self.assertEqual(parent.id, "q4")

    def test_pareto_inspirations_exclude_the_selected_parent(self):
        config = make_config(make_lexicase(cases=(("case_00", "min"),), mode="fixed"))
        select = pareto_inspirations(maximize="quality", minimize="cost")
        db = ProgramDatabase(config, PopulationStrategy(select_inspirations=select))
        add_program(db, "other", {"case_00": 0, "quality": 10, "cost": 0}, island=0)
        for pid, error, quality, cost in [
            ("specialist", 0, 9, 1),
            ("accurate", 1, 8, 5),
            ("fast", 2, 6, 2),
            ("dominated", 3, 5, 3),
        ]:
            add_program(db, pid, {"case_00": error, "quality": quality, "cost": cost}, island=1)

        parent, inspirations = db.sample_from_island(1, num_inspirations=3)
        self.assertEqual(parent.id, "specialist")
        self.assertEqual([p.id for p in inspirations], ["accurate", "fast"])

        db.population_strategy = PopulationStrategy(
            select_parent=lambda state, island: "fast", select_inspirations=select
        )
        parent, inspirations = db.sample_from_island(1, num_inspirations=3)
        self.assertEqual(parent.id, "fast")
        self.assertEqual([p.id for p in inspirations], ["specialist"])

    def test_empty_island_falls_back_to_default(self):
        parent, _ = self.db.sample_from_island(1, num_inspirations=0)
        self.assertIsNotNone(parent)
        empty_db = ProgramDatabase(make_config(make_lexicase(), num_islands=2))
        add_program(empty_db, "solo", {"e0": 0.0, "e1": 0.0}, island=0)
        parent, _ = empty_db.sample_from_island(1, num_inspirations=0)
        self.assertEqual(parent.id, "solo")

    def test_stale_island_ids_skipped(self):
        self.db.islands[0].add("ghost")
        for _ in range(40):
            parent = self.db._opt_in_parent(0)
            self.assertIsNotNone(parent)
            self.assertNotEqual(parent.id, "ghost")

    def test_all_candidates_failed_falls_back_to_uniform(self):
        db = ProgramDatabase(make_config(make_lexicase()))
        for i in range(4):
            add_program(db, f"f{i}", {"error": 0.0}, island=0)
        observed = {db._opt_in_parent(0).id for _ in range(300)}
        self.assertEqual(observed, {"f0", "f1", "f2", "f3"})

    def test_checkpoint_rng_state_continues_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "db")
            uninterrupted = [self.db._opt_in_parent(0).id for _ in range(20)]
            self.db.save(path, iteration=20)

            resumed = ProgramDatabase(make_config(make_lexicase()))
            resumed.load(path)
            before = [resumed._opt_in_parent(0).id for _ in range(10)]
            self.assertEqual(before, uninterrupted[:10])
            after = [resumed._opt_in_parent(0).id for _ in range(10)]
            self.assertEqual(after, uninterrupted[10:])

    def test_old_checkpoint_without_state_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "db")
            plain = ProgramDatabase(make_config(None))
            add_program(plain, "x", {"e0": 0.0, "e1": 0.0}, island=0)
            plain.save(path, iteration=1)
            resumed = ProgramDatabase(make_config(make_lexicase()))
            resumed.load(path)
            self.assertIsNotNone(resumed._opt_in_parent(0))

    def test_corrupt_rng_state_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "db"
            self.db.save(str(path), iteration=1)
            metadata_path = path / "metadata.json"
            import json

            metadata = json.loads(metadata_path.read_text())
            metadata["lexicase_rng_state"] = [3, [1, 2, 3], None]
            metadata_path.write_text(json.dumps(metadata))
            resumed = ProgramDatabase(make_config(make_lexicase()))
            with self.assertRaisesRegex(ValueError, "lexicase_rng_state"):
                resumed.load(str(path))

    def test_lexicase_disabled_keeps_default_sequence(self):
        """With no hook and no lexicase, parent draws match the original logic
        exactly, including global RNG consumption (same process, same set order)."""
        db = ProgramDatabase(make_config(None))
        for i in range(8):
            add_program(db, f"d{i}", {"combined_score": float(i % 4)}, island=i % 2)

        def legacy_sample_parent():
            rand_val = random.random()
            if rand_val < db.config.exploration_ratio:
                return db._sample_exploration_parent()
            elif rand_val < db.config.exploration_ratio + db.config.exploitation_ratio:
                return db._sample_exploitation_parent()
            return db._sample_random_parent()

        def legacy_sample_from_island(island_id):
            rand_val = random.random()
            if rand_val < db.config.exploration_ratio:
                parent = db._sample_from_island_random(island_id)
            elif rand_val < db.config.exploration_ratio + db.config.exploitation_ratio:
                parent = db._sample_from_archive_for_island(island_id)
            else:
                parent = db._sample_from_island_weighted(island_id)
            # Mirror the inspiration draw so global RNG consumption matches.
            db._sample_inspirations(parent, n=2, island_id=island_id)
            return parent

        random.seed(2024)
        actual = [db._sample_parent().id for _ in range(60)]
        random.seed(2024)
        expected = [legacy_sample_parent().id for _ in range(60)]
        self.assertEqual(actual, expected)

        random.seed(99)
        actual = [db.sample_from_island(1, num_inspirations=2)[0].id for _ in range(40)]
        random.seed(99)
        expected = [legacy_sample_from_island(1).id for _ in range(40)]
        self.assertEqual(actual, expected)

        state = random.getstate()
        self.assertIsNone(db._opt_in_parent(0))
        self.assertEqual(random.getstate(), state)


class TestSelectParentHook(unittest.TestCase):
    def setUp(self):
        self.db = ProgramDatabase(make_config(None))
        for i in range(4):
            add_program(self.db, f"h{i}", {"combined_score": float(i)}, island=i % 2)

    def test_hook_used_in_both_sampling_paths(self):
        self.db.population_strategy = PopulationStrategy(select_parent=lambda state, island: "h2")
        self.db.current_island = 0
        self.assertEqual(self.db._sample_parent().id, "h2")
        parent, _ = self.db.sample_from_island(0, num_inspirations=0)
        self.assertEqual(parent.id, "h2")

    def test_hook_receives_requested_island_and_detached_snapshot(self):
        seen = []

        def hook(state, island):
            seen.append(island)
            self.assertIn("h0", state.programs)
            return sorted(state.islands[island])[0]

        self.db.population_strategy = PopulationStrategy(select_parent=hook)
        self.db.sample_from_island(1, num_inspirations=0)
        self.db.sample_from_island(0, num_inspirations=0)
        self.assertEqual(seen, [1, 0])

    def test_hook_overrides_builtin_lexicase(self):
        db = ProgramDatabase(make_config(make_lexicase()))
        for i in range(4):
            add_program(db, f"h{i}", {"e0": float(i), "e1": 0.0}, island=0)
        db.population_strategy = PopulationStrategy(select_parent=lambda state, island: "h3")
        for _ in range(20):
            self.assertEqual(db._opt_in_parent(0).id, "h3")

    def test_invalid_hook_returns_rejected(self):
        bad_returns = [None, 42, "missing", "h1"]  # h1 lives in island 1
        for bad in bad_returns:
            db = ProgramDatabase(make_config(None))
            for i in range(4):
                add_program(db, f"h{i}", {"combined_score": float(i)}, island=i % 2)
            db.population_strategy = PopulationStrategy(select_parent=lambda state, island: bad)
            with self.assertRaises(ValueError) as ctx:
                db._opt_in_parent(0)
            self.assertTrue(getattr(ctx.exception, "_openevolve_strategy_error", False))

    def test_stale_id_from_hook_rejected(self):
        self.db.islands[0].add("ghost")
        self.db.population_strategy = PopulationStrategy(
            select_parent=lambda state, island: "ghost"
        )
        with self.assertRaises(ValueError):
            self.db._opt_in_parent(0)

    def test_hook_exception_tagged(self):
        def boom(state, island):
            raise RuntimeError("hook failed")

        self.db.population_strategy = PopulationStrategy(select_parent=boom)
        with self.assertRaises(RuntimeError) as ctx:
            self.db._opt_in_parent(0)
        self.assertTrue(getattr(ctx.exception, "_openevolve_strategy_error", False))


class TestWorkerConfigLexicase(unittest.TestCase):
    def test_worker_init_rebuilds_nested_lexicase_config(self):
        from openevolve import process_parallel as pp

        config = Config()
        config.database.lexicase_selection = make_lexicase()
        serialized = pp.ProcessParallelController._serialize_config(
            Mock(config=config, file_suffix=".py"), config
        )
        saved = {
            name: getattr(pp, name, None) for name in ("_worker_config", "_worker_evaluation_file")
        }
        try:
            pp._worker_init(serialized, "evaluator.py", {}, None, None)
            lex = pp._worker_config.database.lexicase_selection
            self.assertIsInstance(lex, LexicaseSelectionConfig)
            self.assertTrue(all(isinstance(c, LexicaseCase) for c in lex.cases))
            self.assertEqual(lex, config.database.lexicase_selection)
        finally:
            for name, value in saved.items():
                setattr(pp, name, value)


class TestLexicaseControllerIntegration(unittest.IsolatedAsyncioTestCase):
    """Real controller + real database sampling chain; only the worker pool and
    the evaluator are replaced with deterministic local stand-ins."""

    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.workspace = Path(workspace.name)
        initial = self.workspace / "initial.py"
        initial.write_text("PARAM = 0\n")

        self.config = Config()
        self.config.max_iterations = 12
        self.config.checkpoint_interval = 100
        self.config.database.num_islands = 2
        self.config.database.population_size = 40
        self.config.database.archive_size = 8
        self.config.database.random_seed = 5
        self.config.database.lexicase_selection = make_lexicase(
            cases=(("case_err", "min"),), mode="fixed", epsilon=0.0, seed=11
        )
        self.config.evaluator.parallel_evaluations = 1
        self.config.prompt.num_inspirations = 2

        evaluator = Mock()
        evaluator.evaluate_program = AsyncMock(
            return_value={"case_err": 4.0, "combined_score": 0.2}
        )
        evaluator.get_pending_artifacts.return_value = None

        self.submissions = []
        self.executor = Mock(spec=ProcessPoolExecutor)
        self.executor.submit.side_effect = self.complete_iteration

        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(
            patch("openevolve.process_parallel.ProcessPoolExecutor", return_value=self.executor)
        )
        patches.enter_context(patch("openevolve.controller.Evaluator", return_value=evaluator))
        patches.enter_context(patch("openevolve.controller.LLMEnsemble"))
        patches.enter_context(patch("openevolve.controller.signal.signal"))
        from openevolve.controller import OpenEvolve

        patches.enter_context(patch.object(OpenEvolve, "_setup_logging"))
        self.controller = OpenEvolve(
            initial_program_path=str(initial),
            evaluation_file=str(self.workspace / "evaluator.py"),
            config=self.config,
            output_dir=str(self.workspace / "output"),
        )

    @staticmethod
    def metric_for(param):
        return float(abs((param % 9) - 4))

    def complete_iteration(self, worker, iteration, snapshot, parent_id, inspiration_ids):
        self.submissions.append((iteration, snapshot, parent_id))
        parent_param = int(snapshot["programs"][parent_id]["code"].split("=")[1].strip())
        child_param = parent_param + ((iteration * 7) % 11) - 5
        program = Program(
            id=f"child_{iteration}",
            parent_id=parent_id,
            code=f"PARAM = {child_param}\n",
            metrics={
                "case_err": self.metric_for(child_param),
                "combined_score": 1.0 / (1.0 + self.metric_for(child_param)),
            },
            iteration_found=iteration,
        )
        future = Future()
        future.set_result(
            SerializableResult(
                child_program_dict=program.to_dict(),
                parent_id=parent_id,
                iteration=iteration,
                target_island=snapshot["sampling_island"],
            )
        )
        return future

    async def test_parents_obey_lexicase_and_island_in_parallel_chain(self):
        await self.controller.run(iterations=12)
        self.assertGreaterEqual(len(self.submissions), 10)
        for iteration, snapshot, parent_id in self.submissions:
            island = snapshot["sampling_island"]
            members = [pid for pid in snapshot["islands"][island] if pid in snapshot["programs"]]
            if not members:
                # Documented fallback: an empty island samples via sample().
                self.assertIn(parent_id, snapshot["programs"])
                continue
            self.assertIn(parent_id, members, f"iteration {iteration}")
            # single case, fixed epsilon 0: parent must minimize the case error
            best = min(snapshot["programs"][pid]["metrics"]["case_err"] for pid in members)
            self.assertEqual(
                snapshot["programs"][parent_id]["metrics"]["case_err"],
                best,
                f"iteration {iteration}",
            )

    async def test_invalid_hook_aborts_run(self):
        self.controller.database.population_strategy = PopulationStrategy(
            select_parent=lambda state, island: "does-not-exist"
        )
        with self.assertRaises(ValueError) as ctx:
            await self.controller.run(iterations=3)
        self.assertTrue(getattr(ctx.exception, "_openevolve_strategy_error", False))


# Field order of DatabaseConfig at upstream fd12748 (before lexicase existed).
UPSTREAM_DATABASE_FIELD_ORDER = [
    "db_path",
    "in_memory",
    "log_prompts",
    "population_size",
    "archive_size",
    "num_islands",
    "island_initial_programs",
    "elite_selection_ratio",
    "exploration_ratio",
    "exploitation_ratio",
    "diversity_metric",
    "feature_dimensions",
    "feature_bins",
    "diversity_reference_size",
    "migration_interval",
    "migration_rate",
    "random_seed",
    "artifacts_base_path",
    "artifact_size_threshold",
    "cleanup_old_artifacts",
    "artifact_retention_days",
    "max_snapshot_artifacts",
    "novelty_llm",
    "embedding_model",
    "embedding_api_base",
    "similarity_threshold",
]


class TestDatabaseConfigPositionalCompatibility(unittest.TestCase):
    """Old positional DatabaseConfig(...) calls must keep working (review blocker 2)."""

    def test_upstream_field_order_preserved_lexicase_appended_last(self):
        from dataclasses import fields

        names = [f.name for f in fields(DatabaseConfig)]
        self.assertEqual(names[: len(UPSTREAM_DATABASE_FIELD_ORDER)], UPSTREAM_DATABASE_FIELD_ORDER)
        self.assertEqual(
            names[len(UPSTREAM_DATABASE_FIELD_ORDER) :], ["lexicase_selection", "pareto_selection"]
        )

    def test_legacy_eleven_positional_args(self):
        # Exact call shape from the independent review (pre-fix: AttributeError).
        config = DatabaseConfig(None, True, True, 1000, 100, 5, [], 0.1, 0.2, 0.7, "edit_distance")
        self.assertEqual(config.diversity_metric, "edit_distance")
        self.assertIsNone(config.lexicase_selection)
        db = ProgramDatabase(config)
        self.assertEqual(db.config.diversity_metric, "edit_distance")

    def test_all_upstream_positional_args(self):
        config = DatabaseConfig(
            None,
            True,
            True,
            1000,
            100,
            5,
            [],
            0.1,
            0.2,
            0.7,
            "edit_distance",
            ["complexity", "diversity"],
            10,
            20,
            50,
            0.1,
            42,
            None,
            32 * 1024,
            True,
            30,
            100,
            None,
            None,
            None,
            0.99,
        )
        self.assertEqual(config.diversity_metric, "edit_distance")
        self.assertEqual(config.similarity_threshold, 0.99)
        self.assertIsNone(config.lexicase_selection)
        ProgramDatabase(config)

    def test_lexicase_as_last_positional_arg(self):
        lex = make_lexicase(cases=(("x", "min"),), mode="fixed", epsilon=0.0, seed=3)
        config = DatabaseConfig(
            None,
            True,
            True,
            1000,
            100,
            5,
            [],
            0.1,
            0.2,
            0.7,
            "edit_distance",
            ["complexity", "diversity"],
            10,
            20,
            50,
            0.1,
            42,
            None,
            32 * 1024,
            True,
            30,
            100,
            None,
            None,
            None,
            0.99,
            lex,
        )
        self.assertEqual(config.lexicase_selection, lex)
        db = ProgramDatabase(config)
        self.assertIsNotNone(db._lexicase_selector)

    def test_positional_configs_worker_roundtrip_default_and_enabled(self):
        from openevolve import process_parallel as pp

        lex = make_lexicase(cases=(("x", "min"),), mode="fixed", epsilon=0.0, seed=3)
        for lex_arg in (None, lex):
            database = DatabaseConfig(
                None,
                True,
                True,
                1000,
                100,
                5,
                [],
                0.1,
                0.2,
                0.7,
                "edit_distance",
                ["complexity", "diversity"],
                10,
                20,
                50,
                0.1,
                42,
                None,
                32 * 1024,
                True,
                30,
                100,
                None,
                None,
                None,
                0.99,
                lex_arg,
            )
            config = Config(database=database)
            serialized = pp.ProcessParallelController._serialize_config(
                Mock(config=config, file_suffix=".py"), config
            )
            saved = {
                name: getattr(pp, name, None)
                for name in ("_worker_config", "_worker_evaluation_file")
            }
            try:
                pp._worker_init(serialized, "evaluator.py", {}, None, None)
                rebuilt = pp._worker_config.database
                self.assertEqual(rebuilt.diversity_metric, "edit_distance")
                if lex_arg is None:
                    self.assertIsNone(rebuilt.lexicase_selection)
                else:
                    self.assertIsInstance(rebuilt.lexicase_selection, LexicaseSelectionConfig)
                    self.assertTrue(
                        all(isinstance(c, LexicaseCase) for c in rebuilt.lexicase_selection.cases)
                    )
                    self.assertEqual(rebuilt.lexicase_selection, lex_arg)
            finally:
                for name, value in saved.items():
                    setattr(pp, name, value)

    def test_from_dict_default_and_enabled(self):
        default = Config.from_dict({"database": {"num_islands": 2}})
        self.assertIsNone(default.database.lexicase_selection)
        enabled = Config.from_dict(
            {
                "database": {
                    "lexicase_selection": {
                        "cases": [{"metric": "x", "direction": "min"}],
                        "epsilon_mode": "fixed",
                        "epsilon": 0.0,
                        "seed": 3,
                    }
                }
            }
        )
        self.assertIsInstance(enabled.database.lexicase_selection, LexicaseSelectionConfig)


class TestLexicaseNumericExtremes(unittest.TestCase):
    """Overflow-safe and exact comparisons (review: ref.log / edge.log cases)."""

    def selector(self, mode="mad", epsilon=0.0, direction="min", seed=0):
        cfg = LexicaseSelectionConfig(
            cases=[LexicaseCase("x", direction)],
            epsilon_mode=mode,
            epsilon=epsilon,
            seed=seed,
        )
        return EpsilonLexicaseSelector(cfg)

    def test_mad_ignores_inexact_integer_fixed_epsilon(self):
        # Adjacent floats make the rounded MAD boundary differ from an exact one.
        candidates = {"0": {"x": 1.0000000000000002}, "1": {"x": 1.0000000000000004}}
        baseline = self.selector(epsilon=0)
        alternate = self.selector(epsilon=2**53 + 3)
        self.assertEqual(baseline.select(candidates), "1")
        self.assertEqual(alternate.select(candidates), "1")
        self.assertEqual(baseline.get_state(), alternate.get_state())

    def test_mad_median_overflow_safe(self):
        # Pre-fix: median((1e308+1.6e308)/2) overflowed to inf and seed 0 picked b.
        candidates = {"a": {"x": 1e308}, "b": {"x": 1.6e308}}
        for seed in range(5):
            self.assertEqual(self.selector(mode="mad", seed=seed).select(candidates), "a")

    def test_mad_mixed_sign_extremes(self):
        # max direction: errors -1.6e308 (a) and 1e308 (b); exact median -0.3e308,
        # MAD 1.3e308, threshold -0.3e308 keeps only a.
        candidates = {"a": {"x": 1.6e308}, "b": {"x": -1e308}}
        for seed in range(5):
            self.assertEqual(
                self.selector(mode="mad", direction="max", seed=seed).select(candidates), "a"
            )

    def test_fixed_zero_large_int_precision(self):
        # Pre-fix: float(2**53+1) == float(2**53) made the worse candidate tie.
        candidates = {"a": {"x": 2**53}, "b": {"x": 2**53 + 1}}
        for seed in range(5):
            self.assertEqual(
                self.selector(mode="fixed", epsilon=0.0, seed=seed).select(candidates), "a"
            )

    def test_huge_int_metrics_exact_no_overflow(self):
        # Pre-fix: float(10**400) raised OverflowError.
        candidates = {"a": {"x": 10**400}, "b": {"x": 10**400 + 1}}
        for mode in ("fixed", "mad"):
            for seed in range(3):
                self.assertEqual(
                    self.selector(mode=mode, epsilon=0.0, seed=seed).select(candidates), "a"
                )

    def test_huge_int_mixed_with_float(self):
        candidates = {"a": {"x": 10**400}, "b": {"x": 1.0}}
        self.assertEqual(self.selector(mode="fixed", epsilon=0.0).select(candidates), "b")

    def test_max_direction_huge_int(self):
        candidates = {"a": {"x": -(10**400)}, "b": {"x": -(10**400) - 1}}
        self.assertEqual(
            self.selector(mode="fixed", epsilon=0.0, direction="max").select(candidates), "a"
        )

    def test_float_threshold_overflow_keeps_finite_candidates(self):
        candidates = {"a": {"x": 1.7e308}, "b": {"x": 1.5e308}}
        sel = self.selector(mode="fixed", epsilon=1.7e308)
        for _ in range(20):
            self.assertIn(sel.select(candidates), ("a", "b"))
        self.assertIn(self.selector(mode="mad").select(candidates), ("a", "b"))

    def test_integer_epsilon_not_rounded_to_float(self):
        # Round-2 non-blocking: float(2**53+3) == 2**53+4 wrongly kept b.
        # The integer threshold must stay exact so b (error 2**53+4) is filtered.
        for eps in (2**53 + 1, 2**53 + 3):
            sel = self.selector(mode="fixed", epsilon=eps, seed=0)
            self.assertEqual(sel.epsilon, eps)
            self.assertIsInstance(sel.epsilon, int)
            candidates = {"a": {"x": 0}, "b": {"x": 2**53 + 4}}
            for seed in range(5):
                self.assertEqual(
                    self.selector(mode="fixed", epsilon=eps, seed=seed).select(candidates), "a"
                )

    def test_integer_epsilon_exact_with_float_errors(self):
        # Integer epsilon that float64 cannot represent, with float-only errors:
        # the exact path must still apply so the threshold is not rounded up.
        eps = 2**53 + 3
        candidates = {"a": {"x": 0.0}, "b": {"x": float(2**53 + 4)}}
        self.assertEqual(self.selector(mode="fixed", epsilon=eps, seed=0).select(candidates), "a")

    def test_from_dict_preserves_integer_epsilon(self):
        cfg = Config.from_dict(
            {
                "database": {
                    "lexicase_selection": {
                        "cases": [{"metric": "x", "direction": "min"}],
                        "epsilon_mode": "fixed",
                        "epsilon": 2**53 + 3,
                        "seed": 0,
                    }
                }
            }
        )
        lex = cfg.database.lexicase_selection
        self.assertIsInstance(lex.epsilon, int)
        self.assertEqual(lex.epsilon, 2**53 + 3)
        sel = EpsilonLexicaseSelector(lex)
        self.assertEqual(sel.epsilon, 2**53 + 3)


class TestLexicaseStateValidation(unittest.TestCase):
    """Corrupt checkpoint RNG states must raise ValueError, never OverflowError."""

    def setUp(self):
        self.selector = EpsilonLexicaseSelector(make_lexicase(), fallback_seed=1)
        self.valid = self.selector.get_state()

    def test_valid_state_roundtrip_through_json_lists(self):
        import json

        state = json.loads(json.dumps(self.valid))
        other = EpsilonLexicaseSelector(make_lexicase(), fallback_seed=2)
        other.set_state(state)
        self.assertEqual(other.get_state(), self.valid)

    def test_invalid_states_raise_value_error(self):
        version, internal, gauss = self.valid
        bad_states = [
            None,
            [3, [1], None],
            [2, list(internal), gauss],
            [3, [-1] * 625, None],
            [3, [2**100] * 625, None],
            [3, [0] * 625, None],  # all-zero MT vector degenerates
            [3, [0] * 624, None],
            [3, [1.5] * 625, None],
            [3, [True] * 625, None],
            [3, list(internal), True],
            [3, list(internal), "x"],
        ]
        for state in bad_states:
            with self.assertRaises(ValueError, msg=repr(state)[:60]):
                self.selector.set_state(state)

    def test_corrupt_checkpoint_load_raises_value_error(self):
        import json

        config = make_config(lexicase=make_lexicase())
        db = ProgramDatabase(config)
        add_program(db, "a", {"e0": 0.0, "e1": 1.0})
        with tempfile.TemporaryDirectory() as tmp:
            db.save(tmp, iteration=1)
            meta_path = Path(tmp) / "metadata.json"
            original = meta_path.read_text()
            for bad in ([3, [-1] * 625, None], [3, [0] * 625, None], [3, [2**100] * 625, None]):
                meta = json.loads(original)
                meta["lexicase_rng_state"] = bad
                meta_path.write_text(json.dumps(meta))
                with self.assertRaises(ValueError):
                    ProgramDatabase(make_config(lexicase=make_lexicase())).load(tmp)
            meta_path.write_text(original)

    def test_all_zero_vector_with_nonzero_cursor_rejected(self):
        # Round-2 blocker: any(internal) included the cursor, so an all-zero
        # 624-word vector with cursor 624 was accepted and drew constant zeros.
        for cursor in (1, 312, 624):
            state = [3, [0] * 624 + [cursor], None]
            with self.assertRaises(ValueError, msg=f"cursor {cursor}"):
                self.selector.set_state(state)

    def test_all_zero_vector_zero_cursor_rejected(self):
        with self.assertRaises(ValueError):
            self.selector.set_state([3, [0] * 624 + [0], None])

    def test_cursor_out_of_range_rejected(self):
        version, internal, gauss = self.valid
        words = list(internal[:624])
        for cursor in (625, 1000, 2**32 - 1):
            with self.assertRaises(ValueError, msg=f"cursor {cursor}"):
                self.selector.set_state([3, words + [cursor], gauss])

    def test_zero_cursor_with_nonzero_vector_accepted(self):
        version, internal, gauss = self.valid
        words = list(internal[:624])
        self.assertTrue(any(words))
        state = (3, tuple(words + [0]), gauss)
        other = EpsilonLexicaseSelector(make_lexicase(), fallback_seed=2)
        other.set_state(state)  # must not raise
        self.assertEqual(other.get_state()[1][624], 0)

    def test_nonfinite_gauss_rejected(self):
        version, internal, _ = self.valid
        for gauss in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError, msg=repr(gauss)):
                self.selector.set_state([3, list(internal), gauss])

    def test_normal_restore_continues_selection_sequence(self):
        # Compatibility baseline: a restored selector continues the SAME draws
        # from the checkpoint, not a replay of the pre-checkpoint draws.
        candidates = {str(i): {"e0": float(i), "e1": float(i)} for i in range(10)}
        for _ in range(5):
            self.selector.select(candidates)
        state = self.selector.get_state()
        next_original = [self.selector.select(candidates) for _ in range(8)]
        other = EpsilonLexicaseSelector(make_lexicase(), fallback_seed=2)
        other.set_state(state)
        next_restored = [other.select(candidates) for _ in range(8)]
        self.assertEqual(next_original, next_restored)


class TestEmptyAndStaleIslandFallback(unittest.TestCase):
    """Empty and all-stale islands share one explicit default-rules fallback."""

    def make_db(self, lex=True, strategy=None):
        config = make_config(
            lexicase=(
                make_lexicase(cases=(("x", "min"),), mode="fixed", epsilon=0.0) if lex else None
            )
        )
        db = ProgramDatabase(config, population_strategy=strategy)
        add_program(db, "a", {"x": 0.0}, island=0)
        add_program(db, "b", {"x": 1.0}, island=0)
        return db

    def test_empty_island_lexicase_falls_back_without_error(self):
        db = self.make_db()
        db.islands[1] = set()
        parent, _ = db.sample_from_island(1, 2)
        self.assertIn(parent.id, db.programs)

    def test_all_stale_island_lexicase_falls_back_without_error(self):
        db = self.make_db()
        db.islands[1] = {"ghost"}
        parent, _ = db.sample_from_island(1, 2)
        self.assertIn(parent.id, db.programs)

    def test_hook_skipped_on_empty_island(self):
        calls = []

        def hook(snapshot, island):
            calls.append(island)
            return next(iter(snapshot.islands[island]))

        db = self.make_db(lex=False, strategy=PopulationStrategy(select_parent=hook))
        db.islands[1] = set()
        parent, _ = db.sample_from_island(1, 2)
        self.assertIn(parent.id, db.programs)
        self.assertEqual(calls, [])

    def test_hook_skipped_on_all_stale_island(self):
        calls = []

        def hook(snapshot, island):
            calls.append(island)
            return next(iter(snapshot.islands[island]))

        db = self.make_db(lex=False, strategy=PopulationStrategy(select_parent=hook))
        db.islands[1] = {"ghost"}
        parent, _ = db.sample_from_island(1, 2)
        self.assertIn(parent.id, db.programs)
        self.assertEqual(calls, [])

    def test_hook_still_used_on_valid_island(self):
        db = self.make_db(
            lex=False, strategy=PopulationStrategy(select_parent=lambda snapshot, island: "b")
        )
        parent, _ = db.sample_from_island(0, 2)
        self.assertEqual(parent.id, "b")

    def test_hook_skipped_for_empty_current_island_in_sample(self):
        calls = []

        def hook(snapshot, island):
            calls.append(island)
            return next(iter(snapshot.islands[island]))

        db = self.make_db(lex=False, strategy=PopulationStrategy(select_parent=hook))
        db.islands[1] = set()
        db.current_island = 1
        parent, _ = db.sample(2)
        self.assertIn(parent.id, db.programs)
        self.assertEqual(calls, [])

    def test_disabled_empty_island_random_sequence_unchanged(self):
        db1 = self.make_db(lex=False)
        db2 = self.make_db(lex=False)
        db1.islands[1] = set()
        db2.islands[1] = set()
        random.seed(123)
        seq1 = [
            (p.id, [i.id for i in ins])
            for p, ins in (db1.sample_from_island(1, 2) for _ in range(15))
        ]
        random.seed(123)
        seq2 = [(p.id, [i.id for i in ins]) for p, ins in (db2.sample(2) for _ in range(15))]
        self.assertEqual(seq1, seq2)


class TestLexicaseConfigValidationExtremes(unittest.TestCase):
    def test_whitespace_only_metric_rejected(self):
        for name in (" ", "\t", "  \n"):
            with self.assertRaises(ValueError):
                LexicaseCase(name, "min")

    def test_epsilon_outside_float_range_rejected(self):
        for eps in (10**400, -(10**400)):
            with self.assertRaises(ValueError):
                LexicaseSelectionConfig(
                    cases=[LexicaseCase("x", "min")], epsilon_mode="fixed", epsilon=eps
                )

    def test_epsilon_large_int_representable_accepted(self):
        cfg = LexicaseSelectionConfig(
            cases=[LexicaseCase("x", "min")], epsilon_mode="fixed", epsilon=10**300
        )
        self.assertEqual(cfg.epsilon, 10**300)


if __name__ == "__main__":
    unittest.main()
