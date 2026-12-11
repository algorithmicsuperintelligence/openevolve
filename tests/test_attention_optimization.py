"""Regression tests for examples/attention_optimization (issue #633).

Covers the three defects:
1. the hardcoded ``/tmp/`` prefix check rejected every candidate written
   outside a Linux tempdir (macOS ``/var/folders/...``, Windows ``%TEMP%``);
2. crash and compile-failure penalties (``{"error": 1000.0}`` /
   ``{"error": 100.0}``) without ``combined_score`` gave failed candidates
   the highest fitness, and valid runs reported their lower-is-better
   miss distance as ``error`` (which #629 semantics classify as failure);
3. config.yaml keys that dacite silently drops (``allow_full_rewrites``,
   ``max_program_length``, ``cascade_evaluation`` without stage functions).

All tests mock ``shutil.which`` and ``subprocess.run``: no mlir-opt
binary, shell script, or platform-specific tempdir is required, and the
suite runs identically on POSIX and Windows.
"""

import importlib.util
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from openevolve.utils.metrics_utils import get_fitness_score, is_failed_evaluation

EXAMPLE_DIR = Path(__file__).parent.parent / "examples" / "attention_optimization"

BASELINE_MLIR = """module {
  %0 = arith.addf %a, %b : f32
  %1 = scf.for %i = %c0 to %c10 step %c1 {
    %2 = memref.load %m[%i] : memref<10xf32>
  }
  linalg.matmul ins(%a, %b: memref<8x8xf32>, memref<8x8xf32>) outs(%c: memref<8x8xf32>)
}
"""

CANDIDATE = """def optimize_attention():
    return {"unroll_factor": 2, "use_shared_memory": True, "target_speedup": 1.32}
"""


class AttentionOptimizationExampleTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self._tmp, ignore_errors=True)

        spec = importlib.util.spec_from_file_location(
            "attention_optimization_evaluator", EXAMPLE_DIR / "evaluator.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        # No real mlir-opt is needed: every subprocess call is mocked below.
        with patch("shutil.which", return_value="/usr/bin/mlir-opt"):
            spec.loader.exec_module(module)
        self.evaluate = module.evaluate
        # The example's baseline MLIR path is CWD-relative; provide the
        # baseline directly so the tests run from any directory.
        module.evaluator.baseline_mlir = BASELINE_MLIR
        module.evaluator.baseline_metrics = module.evaluator.analyze_ir_complexity(BASELINE_MLIR)

        # Controllable mlir-opt stand-in: by default it echoes the input
        # file as the "optimized" IR (exit 0); queued CompletedProcess
        # objects are returned instead, e.g. to simulate compile failures.
        self._queued_results = []

        def fake_run(cmd, **kwargs):
            if self._queued_results:
                return self._queued_results.pop(0)
            with open(cmd[1], "r", encoding="utf-8") as handle:
                optimized = handle.read()
            return subprocess.CompletedProcess(cmd, 0, stdout=optimized, stderr="")

        run_ctx = patch.object(module.subprocess, "run", side_effect=fake_run)
        run_ctx.__enter__()
        self.addCleanup(run_ctx.__exit__, None, None, None)

    def test_candidate_file_outside_linux_tmp_is_loaded(self):
        # A candidate written anywhere the platform's tempdir lives must be
        # accepted. A relative path in the current directory never starts
        # with /tmp/, which the old prefix check required.
        with tempfile.NamedTemporaryFile(
            dir=".", suffix=".py", mode="w", delete=False
        ) as candidate:
            candidate.write(CANDIDATE)
            candidate_path = os.path.relpath(candidate.name)
        try:
            result = self.evaluate(candidate_path)
        finally:
            os.unlink(candidate_path)
        self.assertIn("combined_score", result)
        self.assertEqual(result["combined_score"], result["speedup"])

    def test_dataclass_candidate_loads(self):
        """Standard @dataclass candidates look up their module in
        sys.modules; the loader must register the module (a bare
        module_from_spec + exec_module makes them score 0.0)."""
        candidate = (
            # future annotations make the dataclass decorator resolve types
            # through sys.modules - the exact path the bare loader broke
            "from __future__ import annotations\n"
            "from dataclasses import dataclass\n"
            "\n"
            "@dataclass\n"
            "class Params:\n"
            "    unroll_factor: int = 2\n"
            "\n"
            "def optimize_attention():\n"
            "    return vars(Params())\n"
        )
        with tempfile.NamedTemporaryFile(dir=".", suffix=".py", mode="w", delete=False) as f:
            f.write(candidate)
            candidate_path = os.path.relpath(f.name)
        try:
            result = self.evaluate(candidate_path)
        finally:
            os.unlink(candidate_path)
        self.assertIn("combined_score", result)
        self.assertNotIn("error", result)

    def test_identical_inputs_score_identically(self):
        """The performance simulation is seeded per scoring call, so the
        same parameters must produce the same combined_score on every
        evaluation (the shared instance RNG advanced across calls)."""
        first = self.evaluate({"unroll_factor": 2, "target_speedup": 1.32})
        second = self.evaluate({"unroll_factor": 2, "target_speedup": 1.32})
        self.assertEqual(first["combined_score"], second["combined_score"])

    def test_valid_run_is_not_marked_failed_when_target_missed(self):
        # With speedup ~1.0x against the 1.32x target the old evaluator
        # returned a positive numeric "error" (miss distance), which
        # is_failed_evaluation treats as a failed run (#629).
        result = self.evaluate({"unroll_factor": 2, "target_speedup": 1.32})
        self.assertNotIn("error", result)
        self.assertFalse(is_failed_evaluation(result))
        self.assertGreater(result["target_miss"], 0.0)

    def test_compile_failure_scores_zero_and_is_marked_failed(self):
        self._queued_results.append(
            subprocess.CompletedProcess([], 1, stdout="", stderr="mlir-opt: bad pass")
        )
        result = self.evaluate({"unroll_factor": 2})
        self.assertEqual(result["combined_score"], 0.0)
        self.assertEqual(get_fitness_score(result), 0.0)
        self.assertTrue(is_failed_evaluation(result))

    def test_crashing_candidate_scores_zero_and_is_marked_failed(self):
        def exploding_params():
            raise RuntimeError("candidate exploded")

        result = self.evaluate(exploding_params)
        self.assertEqual(result["combined_score"], 0.0)
        self.assertEqual(get_fitness_score(result), 0.0)
        self.assertTrue(is_failed_evaluation(result))

    def test_working_result_outranks_failed_ones(self):
        # The inversion regression: {"error": 1000.0} used to give crashed
        # candidates fitness 1000 while working optimizations scored ~1.5.
        working = self.evaluate({"unroll_factor": 2, "target_speedup": 1.32})
        self._queued_results.append(subprocess.CompletedProcess([], 1, stdout="", stderr=""))
        failed = self.evaluate({"unroll_factor": 2})
        self.assertGreater(get_fitness_score(working), get_fitness_score(failed))

    @patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key-for-validation"})
    def test_config_uses_recognized_keys(self):
        from openevolve.config import load_config

        config = load_config(str(EXAMPLE_DIR / "config.yaml"))
        self.assertEqual(config.max_code_length, 55000)
        self.assertEqual(config.full_rewrite_probability, 0.0)
        self.assertTrue(config.diff_based_evolution)
        # No evaluate_stage1 exists in the evaluator, so cascade evaluation
        # would only warn and fall back to direct evaluation.
        self.assertFalse(config.evaluator.cascade_evaluation)

        raw = (EXAMPLE_DIR / "config.yaml").read_text()
        import yaml

        parsed = yaml.safe_load(raw)
        for dead_key in ("allow_full_rewrites", "max_program_length"):
            self.assertNotIn(dead_key, parsed, f"config.yaml still sets unrecognized {dead_key}")
        for dead_evaluator_key in ("cascade_thresholds",):
            self.assertNotIn(
                dead_evaluator_key,
                parsed["evaluator"],
                f"config.yaml still sets {dead_evaluator_key}",
            )


class TestSuccessfulCompileCleanup(unittest.TestCase):
    """A successful compile must stay successful: the .mlir temp file is
    closed before mlir-opt runs and unlinked afterwards, so no cleanup
    error can override the result (the old code unlinked inside the open
    context, which raises PermissionError on Windows)."""

    def test_successful_compile_survives_temp_file_cleanup(self):
        spec = importlib.util.spec_from_file_location(
            "attention_optimization_evaluator_cleanup", EXAMPLE_DIR / "evaluator.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        with patch("shutil.which", return_value="/usr/bin/mlir-opt"):
            # No real mlir-opt needed: subprocess.run is mocked below.
            spec.loader.exec_module(module)
        module.evaluator.baseline_mlir = BASELINE_MLIR
        module.evaluator.baseline_metrics = module.evaluator.analyze_ir_complexity(BASELINE_MLIR)

        # The framework writes UTF-8 candidates; a non-UTF-8 platform
        # default must not change how they load, so the candidate carries
        # non-ASCII text.
        unicode_candidate = "# caf\u00e9 \u2713 non-ASCII comment\n" + CANDIDATE
        with tempfile.TemporaryDirectory() as tmp:
            candidate = Path(tmp) / "candidate.py"
            candidate.write_text(unicode_candidate, encoding="utf-8")
            with patch.object(
                module.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, stdout=BASELINE_MLIR, stderr=""),
            ):
                result = module.evaluate(str(candidate))

        self.assertNotIn("error", result)
        self.assertIn("combined_score", result)
        self.assertGreater(result["combined_score"], 0.0)


if __name__ == "__main__":
    unittest.main()
