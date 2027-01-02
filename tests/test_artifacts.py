"""
Test suite for artifacts functionality
"""

import asyncio
import os
import tempfile
import unittest
from pathlib import PurePosixPath
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from openevolve.config import DatabaseConfig, EvaluatorConfig, PromptConfig
from openevolve.database import Program, ProgramDatabase
from openevolve.evaluation_result import EvaluationResult
from openevolve.evaluator import Evaluator
from openevolve.prompt.sampler import PromptSampler


class TestEvaluationResult(unittest.TestCase):
    """Test the EvaluationResult dataclass"""

    def test_from_dict_compatibility(self):
        """Test that dict -> EvaluationResult -> dict roundtrip works"""
        original_dict = {"accuracy": 0.95, "speed": 0.8}

        # Convert to EvaluationResult
        eval_result = EvaluationResult.from_dict(original_dict)

        # Check structure
        self.assertEqual(eval_result.metrics, original_dict)
        self.assertEqual(eval_result.artifacts, {})

        # Convert back to dict
        result_dict = eval_result.to_dict()
        self.assertEqual(result_dict, original_dict)

    def test_evaluation_result_with_artifacts(self):
        """Test EvaluationResult with artifacts"""
        metrics = {"accuracy": 0.95}
        artifacts = {"stderr": "compilation error", "stdout": "test output"}

        eval_result = EvaluationResult(metrics=metrics, artifacts=artifacts)

        self.assertEqual(eval_result.metrics, metrics)
        self.assertEqual(eval_result.artifacts, artifacts)
        self.assertTrue(eval_result.has_artifacts())
        self.assertEqual(eval_result.get_artifact_keys(), ["stderr", "stdout"])

    def test_artifact_size_calculation(self):
        """Test artifact size calculation"""
        eval_result = EvaluationResult(
            metrics={"score": 1.0}, artifacts={"text": "hello world", "binary": b"binary data"}
        )

        # Text should be encoded to bytes for size calculation
        text_size = eval_result.get_artifact_size("text")
        self.assertEqual(text_size, len("hello world".encode("utf-8")))

        # Binary should return length directly
        binary_size = eval_result.get_artifact_size("binary")
        self.assertEqual(binary_size, len(b"binary data"))

        # Total size
        total_size = eval_result.get_total_artifact_size()
        self.assertEqual(total_size, text_size + binary_size)


class TestDatabaseArtifacts(unittest.TestCase):
    """Test artifact storage in the database"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        config = DatabaseConfig(db_path=self.temp_dir)
        self.database = ProgramDatabase(config)

        # Create a test program
        self.program = Program(id="test_program_1", code="print('hello')", metrics={"score": 0.5})
        self.database.add(self.program)

    def test_store_small_artifacts(self):
        """Test storing small artifacts in JSON"""
        artifacts = {"stderr": "small error message", "stdout": "small output"}

        self.database.store_artifacts(self.program.id, artifacts)

        # Retrieve artifacts
        retrieved = self.database.get_artifacts(self.program.id)
        self.assertEqual(retrieved, artifacts)

        # Check that program has artifacts_json set
        program = self.database.get(self.program.id)
        self.assertIsNotNone(program.artifacts_json)

    def test_store_small_bytes_artifacts(self):
        """Test that small bytes artifacts round-trip as bytes"""
        artifacts = {"blob": b"\x00\x01binary"}

        self.database.store_artifacts(self.program.id, artifacts)

        retrieved = self.database.get_artifacts(self.program.id)
        self.assertEqual(retrieved, artifacts)

    def test_store_numpy_artifacts(self):
        """Test that numpy payloads are stored inline as plain values"""
        artifacts = {
            "stderr": "residuals above tolerance",
            "residuals": np.array([0.5, 1.5]),
            "cases": [{"id": np.int64(3), "score": np.float32(0.25)}],
        }

        self.database.store_artifacts(self.program.id, artifacts)

        self.assertEqual(
            self.database.get_artifacts(self.program.id),
            {
                "stderr": "residuals above tolerance",
                "residuals": [0.5, 1.5],
                "cases": [{"id": 3, "score": 0.25}],
            },
        )

    def test_store_artifacts_that_json_does_not_know(self):
        """Test that other objects are stored inline as text, and bytes stay bytes"""
        artifacts = {
            "failed_cases": {3},
            "log": PurePosixPath("runs/7.log"),
            "exception": ValueError("no solution"),
            "cells": {(1, 2): b"\x00"},
            "wide": np.longdouble(0.5),
        }

        self.database.store_artifacts(self.program.id, artifacts)

        self.assertEqual(
            self.database.get_artifacts(self.program.id),
            {
                "failed_cases": [3],
                "log": "runs/7.log",
                "exception": "no solution",
                "cells": {"(1, 2)": b"\x00"},
                "wide": "0.5",
            },
        )

    def test_store_large_numpy_artifact(self):
        """Test that a large array goes to disk in full, not as numpy's shortened repr"""
        values = np.arange(20000)

        self.database.store_artifacts(self.program.id, {"values": values})

        self.assertIsNone(self.program.artifacts_json)
        self.assertEqual(
            self.database.get_artifacts(self.program.id)["values"], str(values.tolist())
        )

    def test_store_large_artifacts(self):
        """Test storing large artifacts to disk"""
        large_content = "x" * (50 * 1024)  # 50KB
        artifacts = {"large_output": large_content}

        self.database.store_artifacts(self.program.id, artifacts)

        # Retrieve artifacts
        retrieved = self.database.get_artifacts(self.program.id)
        self.assertEqual(retrieved["large_output"], large_content)

        # Check that program has artifact_dir set
        program = self.database.get(self.program.id)
        self.assertIsNotNone(program.artifact_dir)

    def test_store_large_artifacts_keeps_names(self):
        """Test that large artifacts keep their names, so similar names do not collide"""
        large_content = "x" * (50 * 1024)  # 50KB
        artifacts = {
            name: large_content + name for name in ("train loss", "train/loss", "trainloss", "100%")
        }

        self.database.store_artifacts(self.program.id, artifacts)

        retrieved = self.database.get_artifacts(self.program.id)
        self.assertEqual(sorted(retrieved), sorted(artifacts))
        self.assertEqual(retrieved, artifacts)

    def test_store_large_artifacts_with_unusual_names(self):
        """Test that names a filename can't hold in full still keep their content"""
        large_content = "x" * (50 * 1024)  # 50KB

        self.database.store_artifacts(
            self.program.id, {"word " * 40: large_content + "1", "a\ud800": large_content + "2"}
        )

        self.assertEqual(
            self.database.get_artifacts(self.program.id),
            {"word" * 40: large_content + "1", "a?": large_content + "2"},
        )

    def test_store_mixed_artifacts(self):
        """Test storing both small and large artifacts"""
        small_content = "small message"
        large_content = "y" * (50 * 1024)  # 50KB

        artifacts = {"stderr": small_content, "large_log": large_content}

        self.database.store_artifacts(self.program.id, artifacts)

        # Retrieve all artifacts
        retrieved = self.database.get_artifacts(self.program.id)
        self.assertEqual(retrieved["stderr"], small_content)
        self.assertEqual(retrieved["large_log"], large_content)

    def test_artifacts_disabled(self):
        """Test that artifacts are skipped when disabled"""
        with patch.dict(os.environ, {"ENABLE_ARTIFACTS": "false"}):
            artifacts = {"stderr": "error message"}

            # Should not store artifacts when disabled
            self.database.store_artifacts(self.program.id, artifacts)

            # Should return empty dict
            retrieved = self.database.get_artifacts(self.program.id)
            self.assertEqual(retrieved, {})


class TestEvaluatorArtifacts(unittest.TestCase):
    """Test artifact handling in the evaluator"""

    def setUp(self):
        # Set up event loop for async operations in tests
        try:
            self.loop = asyncio.get_event_loop()
        except RuntimeError:
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)

        # Create a mock evaluation file
        self.temp_eval_file = tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False)
        self.temp_eval_file.write(
            """
def evaluate(program_path):
    return {"score": 0.5}
"""
        )
        self.temp_eval_file.close()

        config = EvaluatorConfig()
        self.evaluator = Evaluator(config, self.temp_eval_file.name)

    def tearDown(self):
        os.unlink(self.temp_eval_file.name)
        # Clean up event loop if we created one
        if hasattr(self, "loop") and self.loop and not self.loop.is_closed():
            # Cancel any pending tasks
            pending = asyncio.all_tasks(self.loop)
            for task in pending:
                task.cancel()
            # Run the loop briefly to let cancellations process
            if pending:
                self.loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))

    def test_evaluate_program_backward_compatibility(self):
        """Test that old evaluators still work unchanged"""

        async def run_test():
            result = await self.evaluator.evaluate_program("print('test')", "test_id")
            self.assertIsInstance(result, dict)
            self.assertIn("score", result)

        asyncio.run(run_test())

    def test_process_evaluation_result_dict(self):
        """Test processing dict results"""
        dict_result = {"accuracy": 0.9, "speed": 0.7}
        eval_result = self.evaluator._process_evaluation_result(dict_result)

        self.assertIsInstance(eval_result, EvaluationResult)
        self.assertEqual(eval_result.metrics, dict_result)
        self.assertEqual(eval_result.artifacts, {})

    def test_process_evaluation_result_evaluation_result(self):
        """Test processing EvaluationResult objects"""
        original = EvaluationResult(metrics={"score": 0.8}, artifacts={"stderr": "warning message"})

        result = self.evaluator._process_evaluation_result(original)
        self.assertEqual(result, original)

    def test_pending_artifacts(self):
        """Test pending artifacts storage and retrieval"""
        program_id = "test_program"
        artifacts = {"stderr": "error", "stdout": "output"}

        # Store artifacts
        self.evaluator._pending_artifacts[program_id] = artifacts

        # Retrieve and check that they're cleared
        retrieved = self.evaluator.get_pending_artifacts(program_id)
        self.assertEqual(retrieved, artifacts)

        # Should be None after retrieval
        second_retrieval = self.evaluator.get_pending_artifacts(program_id)
        self.assertIsNone(second_retrieval)

    def test_successful_retry_drops_failed_attempt_artifacts(self):
        """A retry that succeeds must not report the failed attempt's traceback"""
        returns = {
            "dict": "{'combined_score': 0.75}",
            "EvaluationResult": (
                "EvaluationResult(metrics={'combined_score': 0.75}, "
                "artifacts={'stdout': 'all tests passed'})"
            ),
        }
        expected_artifacts = {"dict": None, "EvaluationResult": {"stdout": "all tests passed"}}

        for kind, returned in returns.items():
            with self.subTest(returns=kind):
                with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
                    f.write(
                        "from openevolve.evaluation_result import EvaluationResult\n"
                        "calls = 0\n"
                        "def evaluate(program_path):\n"
                        "    global calls\n"
                        "    calls += 1\n"
                        "    if calls == 1:\n"
                        "        raise RuntimeError('transient failure')\n"
                        f"    return {returned}\n"
                    )
                self.addCleanup(os.unlink, f.name)
                evaluator = Evaluator(
                    EvaluatorConfig(cascade_evaluation=False, max_retries=1), f.name
                )

                # Skip the 1s back-off between attempts
                with patch("openevolve.evaluator.asyncio.sleep", new=AsyncMock()):
                    metrics = asyncio.run(evaluator.evaluate_program("x = 1", "retried"))

                self.assertEqual(metrics, {"combined_score": 0.75})
                self.assertEqual(
                    evaluator.get_pending_artifacts("retried"), expected_artifacts[kind]
                )


class TestPromptArtifacts(unittest.TestCase):
    """Test artifact rendering in prompts"""

    def setUp(self):
        config = PromptConfig()
        self.sampler = PromptSampler(config)

    def test_render_artifacts_all_items(self):
        """Test that all artifacts are included using .items() without prioritization"""
        artifacts = {
            "stderr": "error message",
            "stdout": "output message",
            "traceback": "stack trace",
            "other": "other data",
        }

        rendered = self.sampler._render_artifacts(artifacts)

        # All artifacts should be present (no prioritization)
        for key in artifacts.keys():
            self.assertIn(key, rendered)

        # Check that all content is included
        for value in artifacts.values():
            self.assertIn(value, rendered)

    def test_render_artifacts_generic(self):
        """Test that all artifacts are included using .items()"""
        artifacts = {"log1": "first log", "log2": "second log", "config": "configuration data"}

        rendered = self.sampler._render_artifacts(artifacts)

        # All artifacts should be present
        for key in artifacts.keys():
            self.assertIn(key, rendered)

    def test_render_artifacts_truncation(self):
        """Test artifact truncation for large content"""
        # Create content larger than 20KB to trigger truncation
        large_content = "This is a very long log message. " * 700  # Creates ~23KB of text
        artifacts = {"large_log": large_content}

        rendered = self.sampler._render_artifacts(artifacts)

        # Should contain truncation indicator
        self.assertIn("(truncated)", rendered)

    def test_render_artifacts_security_filter(self):
        """Test that security filter redacts potential tokens"""
        # Mixed letters and digits distinguish a token from a long code identifier.
        token_like_content = "A1b2C3d4Z9x8Y7w6" * 3
        artifacts = {"suspicious_log": token_like_content}

        rendered = self.sampler._render_artifacts(artifacts)

        # Should be redacted by security filter
        self.assertIn("<REDACTED_TOKEN>", rendered)

    def test_security_filter_preserves_compiler_identifiers(self):
        text = (
            "Metal error: kIOGPUCommandBufferCallbackErrorInvalidResource\n"
            "Java error: UnsupportedOperationExceptionInStageTwo\n"
            "Commit: 01cb16ad23d40de836f58ecaf9283318bd4d52c6"
        )

        filtered = self.sampler._apply_security_filter(text)

        self.assertEqual(filtered, text)

    def test_security_filter_preserves_parser_token_diagnostics(self):
        text = (
            "SyntaxError: unexpected token: '}' at line 14\n"
            "Parser: expected token: ';' at line 7\n"
            "Parser: expected token: IDENTIFIER at line 9"
        )

        filtered = self.sampler._apply_security_filter(text)

        self.assertEqual(filtered, text)

    def test_security_filter_redacts_secret_assignments(self):
        text = "\n".join(
            [
                "API_TOKEN=example-access-token",
                "password: example-password",
                "key=sk-" + "A" * 48,
            ]
        )

        filtered = self.sampler._apply_security_filter(text)

        self.assertNotIn("example-access-token", filtered)
        self.assertNotIn("example-password", filtered)
        self.assertIn("API_TOKEN=<REDACTED>", filtered)
        self.assertIn("password=<REDACTED>", filtered)
        self.assertIn("key=<REDACTED_API_KEY>", filtered)
        self.assertNotIn("<REDACTED_TOKEN>", filtered)

    def test_safe_decode_artifact_string(self):
        """Test safe decoding of string artifacts"""
        text = "hello world"
        decoded = self.sampler._safe_decode_artifact(text)
        self.assertEqual(decoded, text)

    def test_safe_decode_artifact_bytes(self):
        """Test safe decoding of bytes artifacts"""
        text = "hello world"
        binary = text.encode("utf-8")
        decoded = self.sampler._safe_decode_artifact(binary)
        self.assertEqual(decoded, text)

    def test_safe_decode_artifact_invalid_bytes(self):
        """Test safe decoding of invalid bytes"""
        invalid_bytes = b"\xff\xfe\xfd"
        decoded = self.sampler._safe_decode_artifact(invalid_bytes)
        # Should not raise exception and should contain some indication of binary data
        self.assertIsInstance(decoded, str)

    def test_build_prompt_with_artifacts(self):
        """Test building prompt with artifacts"""
        artifacts = {"stderr": "compilation error"}

        prompt = self.sampler.build_prompt(
            current_program="print('test')",
            parent_program="print('test')",
            program_metrics={"score": 0.5},
            previous_programs=[],
            top_programs=[],
            program_artifacts=artifacts,
        )

        # Artifacts should be included in the user message (case-insensitive check)
        self.assertIn("stderr", prompt["user"].lower())
        self.assertIn("compilation error", prompt["user"])

    def test_build_prompt_without_artifacts(self):
        """Test building prompt without artifacts"""
        prompt = self.sampler.build_prompt(
            current_program="print('test')",
            parent_program="print('test')",
            program_metrics={"score": 0.5},
            previous_programs=[],
            top_programs=[],
        )

        # Should work normally without artifacts
        self.assertIn("system", prompt)
        self.assertIn("user", prompt)


if __name__ == "__main__":
    unittest.main()
