"""
Regression tests for the ``openevolve-run`` command-line interface.

These pin down how each flag reaches the Config / controller and which exit
codes users get on errors. The OpenEvolve controller is replaced with a mock
(the same boundary tests/test_cli_latest_checkpoint.py uses), so no LLM is
called and no evolution actually runs.
"""

import asyncio
import contextlib
import io
import logging
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from openevolve import EvolutionFailedError, cli
from openevolve.config import Config

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class CliTestCase(unittest.TestCase):
    """Shared helpers: temp input files and a mocked controller."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = temp.name
        self.program = os.path.join(self.root, "program.py")
        self.evaluator = os.path.join(self.root, "evaluator.py")
        with open(self.program, "w") as f:
            f.write("# EVOLVE-BLOCK-START\nx = 1\n# EVOLVE-BLOCK-END\n")
        with open(self.evaluator, "w") as f:
            f.write("def evaluate(program_path):\n    return {'combined_score': 1.0}\n")
        self.output_dir = os.path.join(self.root, "out")

        # --log-level changes global logger levels; restore them after each test
        for name in ("", "openevolve"):
            lg = logging.getLogger(name)
            self.addCleanup(lg.setLevel, lg.level)

    def write_config(self, text):
        path = os.path.join(self.root, "config.yaml")
        with open(path, "w") as f:
            f.write(textwrap.dedent(text))
        return path

    def make_engine(self, metrics=None, run_side_effect=None):
        engine = MagicMock()
        engine.output_dir = self.output_dir
        engine.database.last_iteration = 7
        best = MagicMock()
        best.metrics = {"combined_score": 0.5} if metrics is None else metrics
        engine.run = AsyncMock(return_value=best, side_effect=run_side_effect)
        return engine

    def run_cli(self, *extra, engine=None, engine_side_effect=None, positional=None):
        """Run main_async with the given flags; return (exit_code, output, engine_class)."""
        if positional is None:
            positional = [self.program, self.evaluator]
        argv = ["openevolve-run", *positional, *extra]
        engine = engine or self.make_engine()
        output = io.StringIO()
        with (
            patch("sys.argv", argv),
            patch.object(
                cli, "OpenEvolve", return_value=engine, side_effect=engine_side_effect
            ) as engine_class,
        ):
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                exit_code = asyncio.run(cli.main_async())
        self.engine = engine
        return exit_code, output.getvalue(), engine_class

    def passed_config(self, engine_class) -> Config:
        engine_class.assert_called_once()
        return engine_class.call_args.kwargs["config"]


class TestArgumentForwarding(CliTestCase):
    def test_defaults_reach_controller(self):
        code, out, engine_class = self.run_cli()
        self.assertEqual(code, 0, out)
        kwargs = engine_class.call_args.kwargs
        self.assertEqual(kwargs["initial_program_path"], self.program)
        self.assertEqual(kwargs["evaluation_file"], self.evaluator)
        self.assertIsNone(kwargs["output_dir"])
        self.assertIsInstance(kwargs["config"], Config)
        self.engine.run.assert_awaited_once_with(
            iterations=None, target_score=None, checkpoint_path=None
        )
        self.engine.database.load.assert_not_called()

    def test_iterations_and_target_score_long_flags(self):
        code, out, _ = self.run_cli("--iterations", "5", "--target-score", "0.9")
        self.assertEqual(code, 0, out)
        self.engine.run.assert_awaited_once_with(
            iterations=5, target_score=0.9, checkpoint_path=None
        )

    def test_short_flags(self):
        code, out, engine_class = self.run_cli(
            "-i", "3", "-t", "1.5", "-o", self.output_dir, "-l", "WARNING"
        )
        self.assertEqual(code, 0, out)
        self.engine.run.assert_awaited_once_with(
            iterations=3, target_score=1.5, checkpoint_path=None
        )
        self.assertEqual(engine_class.call_args.kwargs["output_dir"], self.output_dir)

    def test_output_dir_forwarded(self):
        code, out, engine_class = self.run_cli("--output", self.output_dir)
        self.assertEqual(code, 0, out)
        self.assertEqual(engine_class.call_args.kwargs["output_dir"], self.output_dir)

    def test_config_file_values_reach_controller(self):
        path = self.write_config("""
            max_iterations: 42
            random_seed: 7
            llm:
              models:
                - name: "file-model"
                  weight: 1.0
                  api_base: "http://file-base/v1"
                  api_key: "file-key"
            """)
        code, out, engine_class = self.run_cli("--config", path)
        self.assertEqual(code, 0, out)
        config = self.passed_config(engine_class)
        self.assertEqual(config.max_iterations, 42)
        self.assertEqual(config.random_seed, 7)
        self.assertEqual([m.name for m in config.llm.models], ["file-model"])
        self.assertEqual(config.llm.models[0].api_base, "http://file-base/v1")

    def test_short_config_flag(self):
        path = self.write_config("max_iterations: 11\n")
        code, out, engine_class = self.run_cli("-c", path)
        self.assertEqual(code, 0, out)
        self.assertEqual(self.passed_config(engine_class).max_iterations, 11)

    def test_api_base_overrides_config_file_models(self):
        path = self.write_config("""
            llm:
              api_base: "http://file-base/v1"
              models:
                - name: "a"
                  api_base: "http://model-a/v1"
                - name: "b"
            """)
        code, out, engine_class = self.run_cli("--config", path, "--api-base", "http://cli/v1")
        self.assertEqual(code, 0, out)
        config = self.passed_config(engine_class)
        self.assertEqual(config.llm.api_base, "http://cli/v1")
        # Requests use the per-model value, so every model must be overridden,
        # including one that set its own api_base in the file
        self.assertEqual({m.api_base for m in config.llm.models}, {"http://cli/v1"})
        self.assertEqual({m.api_base for m in config.llm.evaluator_models}, {"http://cli/v1"})

    def test_primary_and_secondary_model_override(self):
        path = self.write_config("""
            llm:
              models:
                - name: "file-model"
                  weight: 1.0
            """)
        code, out, engine_class = self.run_cli(
            "--config", path, "--primary-model", "p-model", "--secondary-model", "s-model"
        )
        self.assertEqual(code, 0, out)
        config = self.passed_config(engine_class)
        self.assertEqual(config.llm.primary_model, "p-model")
        self.assertEqual(config.llm.secondary_model, "s-model")
        self.assertEqual([m.name for m in config.llm.models], ["p-model", "s-model"])
        self.assertEqual([m.weight for m in config.llm.models], [1.0, 0.2])

    def test_primary_model_only_replaces_models(self):
        code, out, engine_class = self.run_cli("--primary-model", "only-model")
        self.assertEqual(code, 0, out)
        config = self.passed_config(engine_class)
        self.assertEqual([m.name for m in config.llm.models], ["only-model"])

    def test_api_base_applies_to_cli_model_overrides(self):
        code, out, engine_class = self.run_cli(
            "--primary-model", "p-model", "--api-base", "http://cli/v1"
        )
        self.assertEqual(code, 0, out)
        config = self.passed_config(engine_class)
        self.assertEqual([m.name for m in config.llm.models], ["p-model"])
        self.assertEqual(config.llm.models[0].api_base, "http://cli/v1")

    def test_evaluator_args_reach_config(self):
        code, out, engine_class = self.run_cli("--evaluator-args", '{"weight": 2.0, "n": 3}')
        self.assertEqual(code, 0, out)
        config = self.passed_config(engine_class)
        self.assertEqual(config.evaluator.evaluator_args, {"weight": 2.0, "n": 3})

    def test_evaluator_args_values_not_echoed(self):
        # Values may be secrets; only keys may be shown
        code, out, _ = self.run_cli("--evaluator-args", '{"token": "s3cr3t-value"}')
        self.assertEqual(code, 0, out)
        self.assertNotIn("s3cr3t-value", out)

    def test_logger_prefix_reaches_config(self):
        code, out, engine_class = self.run_cli("--logger-prefix", "run1")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.passed_config(engine_class).logger_prefix, "run1")

    def test_log_level_sets_openevolve_logger(self):
        code, out, _ = self.run_cli("--log-level", "DEBUG")
        self.assertEqual(code, 0, out)
        self.assertEqual(logging.getLogger("openevolve").level, logging.DEBUG)
        self.assertEqual(logging.getLogger().level, logging.DEBUG)

    def test_log_level_reaches_config(self):
        """Worker processes set up their logging from the config, not from the parent's loggers"""
        path = self.write_config("log_level: INFO")
        code, out, engine_class = self.run_cli("--config", path, "--log-level", "ERROR")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.passed_config(engine_class).log_level, "ERROR")

    def test_log_level_defaults_to_config_file(self):
        path = self.write_config("log_level: WARNING")
        code, out, engine_class = self.run_cli("--config", path)
        self.assertEqual(code, 0, out)
        self.assertEqual(self.passed_config(engine_class).log_level, "WARNING")

    def test_checkpoint_resume(self):
        checkpoint = os.path.join(self.root, "checkpoints", "checkpoint_7")
        os.makedirs(checkpoint)
        code, out, _ = self.run_cli("--checkpoint", checkpoint, "--iterations", "2")
        self.assertEqual(code, 0, out)
        self.engine.database.load.assert_called_once_with(checkpoint)
        self.engine.run.assert_awaited_once_with(
            iterations=2, target_score=None, checkpoint_path=checkpoint
        )

    def test_no_override_flags_leave_file_models_untouched(self):
        path = self.write_config("""
            llm:
              models:
                - name: "keep-me"
                  api_base: "http://keep/v1"
            """)
        code, out, engine_class = self.run_cli("--config", path)
        self.assertEqual(code, 0, out)
        config = self.passed_config(engine_class)
        self.assertEqual([m.name for m in config.llm.models], ["keep-me"])
        self.assertEqual(config.llm.models[0].api_base, "http://keep/v1")
        self.assertIsNone(config.evaluator.evaluator_args)


class TestSuccessfulRunSummary(CliTestCase):
    def test_mixed_metric_types_do_not_fail_run(self):
        metrics = {"combined_score": 0.25, "passed": True, "label": "fast", "count": 3}
        code, out, _ = self.run_cli(engine=self.make_engine(metrics=metrics))
        self.assertEqual(code, 0, out)
        for name in metrics:
            self.assertIn(name, out)
        self.assertIn("fast", out)

    def test_no_checkpoints_folder_is_fine(self):
        # output_dir does not exist at all
        code, out, _ = self.run_cli()
        self.assertEqual(code, 0, out)
        self.assertNotIn("--checkpoint", out)


class TestErrorExits(CliTestCase):
    def test_missing_initial_program(self):
        missing = os.path.join(self.root, "nope.py")
        code, out, engine_class = self.run_cli(positional=[missing, self.evaluator])
        self.assertEqual(code, 1)
        self.assertIn(missing, out)
        engine_class.assert_not_called()

    def test_missing_evaluation_file(self):
        missing = os.path.join(self.root, "nope_eval.py")
        code, out, engine_class = self.run_cli(positional=[self.program, missing])
        self.assertEqual(code, 1)
        self.assertIn(missing, out)
        engine_class.assert_not_called()

    def test_missing_config_file(self):
        missing = os.path.join(self.root, "missing.yaml")
        code, out, engine_class = self.run_cli("--config", missing)
        self.assertEqual(code, 1)
        self.assertIn(missing, out)
        engine_class.assert_not_called()

    def test_missing_checkpoint_does_not_run(self):
        missing = os.path.join(self.root, "checkpoints", "checkpoint_99")
        code, out, _ = self.run_cli("--checkpoint", missing)
        self.assertEqual(code, 1)
        self.assertIn(missing, out)
        self.engine.database.load.assert_not_called()
        self.engine.run.assert_not_awaited()

    def test_invalid_evaluator_args_json(self):
        code, _, engine_class = self.run_cli("--evaluator-args", "{not json")
        self.assertEqual(code, 1)
        engine_class.assert_not_called()

    def test_evaluator_args_must_be_object(self):
        for raw in ("[1, 2]", '"x"', "3"):
            with self.subTest(raw=raw):
                code, _, engine_class = self.run_cli("--evaluator-args", raw)
                self.assertEqual(code, 1)
                engine_class.assert_not_called()

    def test_evolution_failed_error_exits_1_without_traceback(self):
        engine = self.make_engine(run_side_effect=EvolutionFailedError("no candidates"))
        code, out, _ = self.run_cli(engine=engine)
        self.assertEqual(code, 1)
        self.assertIn("no candidates", out)
        self.assertNotIn("Traceback", out)

    def test_unexpected_run_error_exits_1(self):
        engine = self.make_engine(run_side_effect=RuntimeError("boom"))
        code, out, _ = self.run_cli(engine=engine)
        self.assertEqual(code, 1)
        self.assertIn("boom", out)

    def test_controller_construction_error_exits_1(self):
        code, out, _ = self.run_cli(engine_side_effect=ValueError("bad setup"))
        self.assertEqual(code, 1)
        self.assertIn("bad setup", out)

    def test_argparse_errors_exit_2(self):
        cases = [
            [],  # missing both positionals
            [self.program],  # missing evaluation file
            [self.program, self.evaluator, "--iterations", "abc"],
            [self.program, self.evaluator, "--target-score", "high"],
            [self.program, self.evaluator, "--log-level", "VERBOSE"],
            [self.program, self.evaluator, "--no-such-flag"],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                with (
                    patch("sys.argv", ["openevolve-run", *argv]),
                    patch.object(cli, "OpenEvolve") as engine_class,
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    with self.assertRaises(SystemExit) as ctx:
                        asyncio.run(cli.main_async())
                self.assertEqual(ctx.exception.code, 2)
                engine_class.assert_not_called()


class TestSyncEntryPoint(CliTestCase):
    def test_main_returns_exit_code(self):
        engine = self.make_engine()
        argv = ["openevolve-run", self.program, self.evaluator]
        with patch("sys.argv", argv), patch.object(cli, "OpenEvolve", return_value=engine):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(), 0)
        missing = ["openevolve-run", os.path.join(self.root, "x.py"), self.evaluator]
        with patch("sys.argv", missing), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(), 1)

    def test_console_script_points_at_cli_main(self):
        try:
            import tomllib  # Python 3.11+
        except ModuleNotFoundError:
            try:
                import tomli as tomllib  # Python 3.10
            except ModuleNotFoundError:
                self.skipTest("needs tomllib (3.11+) or tomli")

        with open(os.path.join(REPO_ROOT, "pyproject.toml"), "rb") as f:
            scripts = tomllib.load(f)["project"]["scripts"]
        self.assertEqual(scripts["openevolve-run"], "openevolve.cli:main")


class TestScriptSubprocess(CliTestCase):
    """Run the real entry scripts in a subprocess (no LLM is reached)."""

    def _run(self, *args):
        env = dict(os.environ, OPENAI_API_KEY="test", PYTHONPATH=REPO_ROOT)
        return subprocess.run(
            [sys.executable, *args],
            capture_output=True,
            text=True,
            env=env,
            cwd=self.root,
            timeout=60,
        )

    def test_root_script_help(self):
        result = self._run(os.path.join(REPO_ROOT, "openevolve-run.py"), "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        for flag in (
            "--config",
            "--output",
            "--iterations",
            "--target-score",
            "--log-level",
            "--checkpoint",
            "--api-base",
            "--primary-model",
            "--secondary-model",
            "--evaluator-args",
            "--logger-prefix",
        ):
            self.assertIn(flag, result.stdout)

    def test_malformed_config_exits_nonzero(self):
        bad = self.write_config("llm: [unclosed\n")
        result = self._run("-m", "openevolve.cli", self.program, self.evaluator, "--config", bad)
        self.assertEqual(result.returncode, 1)
        self.assertNotIn("Evolution complete", result.stdout)
        # Reported as a clean error, like a missing file, not a traceback
        self.assertIn("Error: Could not load configuration", result.stdout)
        self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
