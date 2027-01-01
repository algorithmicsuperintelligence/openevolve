"""
Regression tests for openevolve/coevolution.py beyond tests/test_coevolution.py.

The real database, evaluator and checkpointing run; only OpenEvolve.run (the LLM
generation loop) is replaced with a tiny in-process function, so no process
pool or network is used. Each phase is kept to a single fake iteration.
"""

import json
import logging
import math
import signal
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from openevolve import Population, run_coevolution
from openevolve.coevolution import (
    CoevolutionResult,
    Opponent,
    _champion_history,
    _config_identity,
    _has_finite_score,
    _write_checkpoint,
)
from openevolve.config import Config, LLMModelConfig
from openevolve.database import Program


def configuration(language="python"):
    config = Config()
    config.language = language
    config.llm.models = [LLMModelConfig(name="local-test", api_key="test")]
    config.llm.evaluator_models = []
    config.database.num_islands = 2
    config.database.population_size = 20
    config.database.archive_size = 10
    config.evaluator.cascade_evaluation = False
    config.evaluator.max_retries = 0
    return config


def evaluate_constant(path, name, opponents):
    return {"combined_score": 1.0}


async def keep_best(engine, iterations):
    return engine.database.get_best_program()


class CoevolutionCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "output"
        self.specs = {}
        for name in ("blue", "red"):
            source = self.root / f"{name}.py"
            source.write_text("0", encoding="utf-8")
            self.specs[name] = Population(source, configuration())

    def run_competition(self, evaluator=evaluate_constant, specs=None, **kwargs):
        options = dict(
            output_dir=str(self.output),
            evaluation_id="regression-v1",
            rounds=1,
            iterations_per_phase=1,
            opponent_count=2,
        )
        options.update(kwargs)
        return run_coevolution(specs or self.specs, evaluator, **options)

    def checkpoint(self):
        return json.loads((self.output / "coevolution.json").read_text())


class TestInputValidation(CoevolutionCase):
    def test_requires_exactly_two_named_populations(self):
        spec = self.specs["blue"]
        for populations in (
            {"blue": spec},
            {"a": spec, "b": spec, "c": spec},
            {"": spec, "red": self.specs["red"]},
        ):
            with self.subTest(names=list(populations)):
                with self.assertRaisesRegex(ValueError, "exactly two named populations"):
                    self.run_competition(specs=populations)
        # Validation happens before anything is written.
        self.assertFalse(self.output.exists())

    def test_resume_rejects_unknown_checkpoint_version(self):
        with patch("openevolve.coevolution.OpenEvolve.run", keep_best):
            self.run_competition()
        state = self.checkpoint()
        state["version"] = 2
        (self.output / "coevolution.json").write_text(json.dumps(state))
        with self.assertRaisesRegex(ValueError, "context differs"):
            self.run_competition(resume=True)


class TestPhaseBehaviour(CoevolutionCase):
    def test_result_and_checkpoint_shape(self):
        with patch("openevolve.coevolution.OpenEvolve.run", keep_best):
            result = self.run_competition()
        self.assertIsInstance(result, CoevolutionResult)
        self.assertEqual(result.completed_phases, 2)
        self.assertEqual(result.checkpoint_path, str(self.output / "coevolution.json"))
        self.assertEqual(set(result.champions), {"blue", "red"})
        for name, champion in result.champions.items():
            self.assertIsInstance(champion, Program)
            self.assertEqual(champion.id, f"{name}-seed")
            self.assertEqual(champion.metrics["combined_score"], 1.0)
        state = self.checkpoint()
        self.assertEqual(state["version"], 1)
        self.assertEqual(state["completed_phases"], 2)
        for entry in state["history"]:
            self.assertEqual(entry["refreshed_programs"], 1)
            self.assertTrue(Path(entry["output_dir"]).is_dir())
        # Each phase gets its own attempt directory.
        dirs = [entry["output_dir"] for entry in state["history"]]
        self.assertEqual(len(set(dirs)), 2)
        self.assertTrue(all(Path(d).name.startswith(f"phase_{i:06d}_") for i, d in enumerate(dirs)))

    def test_insertion_order_decides_who_moves_first(self):
        reversed_specs = {"red": self.specs["red"], "blue": self.specs["blue"]}
        with patch("openevolve.coevolution.OpenEvolve.run", keep_best):
            self.run_competition(specs=reversed_specs, rounds=2)
        self.assertEqual(
            [h["population"] for h in self.checkpoint()["history"]],
            ["red", "blue", "red", "blue"],
        )

    def test_first_phase_faces_opponent_seed(self):
        with patch("openevolve.coevolution.OpenEvolve.run", keep_best):
            self.run_competition()
        history = self.checkpoint()["history"]
        self.assertEqual(history[0]["opponent_ids"], ["red-seed"])
        self.assertEqual(history[1]["opponent_ids"], ["blue-seed"])
        context = json.loads((Path(history[0]["output_dir"]) / "opponents.json").read_text())
        self.assertEqual(context["population"], "blue")
        self.assertEqual(context["evaluation_id"], "regression-v1")
        self.assertEqual(
            context["opponents"], [{"id": "red-seed", "code": "0", "language": "python"}]
        )

    def test_phase_config_is_isolated_and_adjusted(self):
        for spec in self.specs.values():
            spec.config.random_seed = 100
            spec.config.evaluator.cascade_evaluation = True
        seen = []

        async def inspect(engine, iterations):
            seen.append(
                (
                    engine.config.random_seed,
                    engine.config.evaluator.cascade_evaluation,
                    engine.config.database.artifacts_base_path,
                    iterations,
                )
            )
            return engine.database.get_best_program()

        with patch("openevolve.coevolution.OpenEvolve.run", inspect):
            self.run_competition(rounds=2, iterations_per_phase=3)
        # The seed is offset by the phase number so phases explore differently.
        self.assertEqual([s[0] for s in seen], [100, 101, 102, 103])
        # Competitive scores need direct evaluation; cascade is always disabled.
        self.assertEqual({s[1] for s in seen}, {False})
        self.assertEqual({s[3] for s in seen}, {3})
        history = self.checkpoint()["history"]
        for (_, _, artifacts, _), entry in zip(seen, history):
            self.assertEqual(Path(artifacts).resolve(), Path(entry["output_dir"]) / "artifacts")
        # The caller's configuration objects are never mutated.
        for spec in self.specs.values():
            self.assertEqual(spec.config.random_seed, 100)
            self.assertTrue(spec.config.evaluator.cascade_evaluation)

    def test_language_detected_when_not_configured(self):
        for spec in self.specs.values():
            spec.config.language = None
            spec.initial_program.write_text("def act():\n    return 0\n", encoding="utf-8")
        with patch("openevolve.coevolution.OpenEvolve.run", keep_best):
            self.run_competition()
        state = self.checkpoint()
        for name in ("blue", "red"):
            self.assertEqual(state["opponents"][name][0]["language"], "python")

    def test_seed_suffix_preserved_for_engine(self):
        seen = []

        async def inspect(engine, iterations):
            seen.append(Path(engine.initial_program_path).name)
            return engine.database.get_best_program()

        with patch("openevolve.coevolution.OpenEvolve.run", inspect):
            self.run_competition()
        self.assertEqual(seen, ["initial.py", "initial.py"])


class TestPhaseFailures(CoevolutionCase):
    def assert_phase_fails_without_commit(self, run, message):
        with patch("openevolve.coevolution.OpenEvolve.run", run):
            with self.assertRaisesRegex(ValueError, message):
                self.run_competition()
        state = self.checkpoint()
        self.assertEqual(state["completed_phases"], 0)
        self.assertEqual(state["history"], [])

    def test_missing_champion_fails_phase(self):
        async def no_champion(engine, iterations):
            return None

        self.assert_phase_fails_without_commit(no_champion, "No valid champion for blue")

    def test_non_finite_champion_fails_phase(self):
        for score in (math.nan, math.inf, True, "1.0"):

            async def bad_champion(engine, iterations, score=score):
                return Program(id="bad", code="1", metrics={"combined_score": score})

            with self.subTest(score=score):
                self.setUp()
                self.assert_phase_fails_without_commit(bad_champion, "No valid champion")

    def test_non_finite_reevaluation_fails_phase(self):
        def nan_evaluator(path, name, opponents):
            return {"combined_score": float("nan")}

        with (
            patch("openevolve.coevolution.OpenEvolve.run", keep_best),
            self.assertRaisesRegex(ValueError, "Re-evaluation failed for blue/blue-seed"),
        ):
            self.run_competition(evaluator=nan_evaluator)
        self.assertEqual(self.checkpoint()["completed_phases"], 0)

    def test_phase_restores_signal_handlers_and_logging(self):
        root = logging.getLogger()
        handlers_before = list(root.handlers)
        level_before = root.level
        sigint_before = signal.getsignal(signal.SIGINT)
        sigterm_before = signal.getsignal(signal.SIGTERM)
        leaked = []

        async def noisy(engine, iterations):
            handler = logging.NullHandler()
            leaked.append(handler)
            root.addHandler(handler)
            root.setLevel(logging.DEBUG)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            raise RuntimeError("generation crashed")

        with (
            patch("openevolve.coevolution.OpenEvolve.run", noisy),
            patch.object(logging.NullHandler, "close") as close,
            self.assertRaisesRegex(RuntimeError, "generation crashed"),
        ):
            self.run_competition()
        self.assertEqual(root.handlers, handlers_before)
        self.assertEqual(root.level, level_before)
        self.assertIs(signal.getsignal(signal.SIGINT), sigint_before)
        self.assertIs(signal.getsignal(signal.SIGTERM), sigterm_before)
        self.assertEqual(len(leaked), 1)
        close.assert_called()

    def test_runs_in_a_worker_thread(self):
        with (
            patch("openevolve.coevolution.OpenEvolve.run", keep_best),
            ThreadPoolExecutor(1) as executor,
        ):
            result = executor.submit(self.run_competition).result(timeout=30)
        self.assertEqual(result.completed_phases, 2)
        self.assertEqual(self.checkpoint()["completed_phases"], 2)

    def test_evolution_tracer_closed_after_phase(self):
        for spec in self.specs.values():
            spec.config.evolution_trace.enabled = True
        with (
            patch("openevolve.coevolution.OpenEvolve.run", keep_best),
            patch("openevolve.evolution_trace.EvolutionTracer.close") as close,
        ):
            self.run_competition()
        self.assertEqual(close.call_count, 2)


class TestReevaluationArtifacts(CoevolutionCase):
    def test_pending_artifacts_from_refresh_are_stored(self):
        stored = []

        def record(database, program_id, artifacts):
            stored.append((program_id, artifacts))

        with (
            patch("openevolve.coevolution.OpenEvolve.run", keep_best),
            patch(
                "openevolve.evaluator.Evaluator.get_pending_artifacts",
                return_value={"stdout": "match log"},
            ),
            patch("openevolve.database.ProgramDatabase.store_artifacts", record),
        ):
            self.run_competition()
        self.assertEqual(
            stored,
            [("blue-seed", {"stdout": "match log"}), ("red-seed", {"stdout": "match log"})],
        )


class TestHelpers(unittest.TestCase):
    def test_has_finite_score(self):
        self.assertTrue(_has_finite_score({"combined_score": 0}))
        self.assertTrue(_has_finite_score({"combined_score": -2.5}))
        for metrics in (
            {},
            {"combined_score": None},
            {"combined_score": True},
            {"combined_score": "1"},
            {"combined_score": math.nan},
            {"combined_score": -math.inf},
        ):
            with self.subTest(metrics=metrics):
                self.assertFalse(_has_finite_score(metrics))

    def test_champion_history_refreshes_recency_and_bounds(self):
        def program(pid, code):
            return Program(id=pid, code=code, language="python")

        history = _champion_history([], program("a", "1"), 3)
        history = _champion_history(history, program("b", "2"), 3)
        history = _champion_history(history, program("c", "3"), 3)
        # Same code again moves to the end under its new id, without duplication.
        history = _champion_history(history, program("a2", "1"), 3)
        self.assertEqual([h["id"] for h in history], ["b", "c", "a2"])
        history = _champion_history(history, program("d", "4"), 3)
        self.assertEqual([h["id"] for h in history], ["c", "a2", "d"])
        self.assertEqual(history[-1], {"id": "d", "code": "4", "language": "python"})
        Opponent(**history[0])  # entries stay constructible as Opponents

    def test_config_identity_strips_every_api_key(self):
        config = configuration()
        config.llm.api_key = "top-secret"
        config.llm.models[0].api_key = "model-secret"
        config.llm.evaluator_models = [LLMModelConfig(name="judge", api_key="judge-secret")]
        identity = json.dumps(_config_identity(config))
        for secret in ("top-secret", "model-secret", "judge-secret"):
            self.assertNotIn(secret, identity)
        self.assertIn("local-test", identity)
        self.assertIn("judge", identity)

    def test_write_checkpoint_is_atomic_on_serialization_error(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "coevolution.json"
            _write_checkpoint(path, {"completed_phases": 1})
            before = path.read_bytes()
            # Non-finite metrics cannot be stored as strict JSON.
            with self.assertRaises(ValueError):
                _write_checkpoint(path, {"metrics": {"combined_score": math.nan}})
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(sorted(p.name for p in Path(root).iterdir()), ["coevolution.json"])


if __name__ == "__main__":
    unittest.main()
