"""
Tests for PromptSampler in openevolve.prompt.sampler
"""

import json
import re
import tempfile
import unittest
from pathlib import Path

from openevolve.config import Config
from openevolve.prompt.sampler import PromptSampler
from openevolve.prompt.templates import DEFAULT_TEMPLATES


class TestPromptSampler(unittest.TestCase):
    """Tests for prompt sampler"""

    def setUp(self):
        """Set up test prompt sampler"""
        config = Config()
        self.prompt_sampler = PromptSampler(config.prompt)

    def test_fitness_trend_uses_the_current_programs_parent(self):
        for peer_score in (0.8, 0.3):
            with self.subTest(peer_score=peer_score):
                prompt = self.prompt_sampler.build_prompt(
                    program_metrics={"combined_score": 0.8},
                    lineage_parent_metrics={"combined_score": 0.95},
                    previous_programs=[{"metrics": {"combined_score": peer_score}}],
                )["user"]
                self.assertIn("Fitness declined: 0.9500 → 0.8000", prompt)

    def test_zero_is_a_valid_parent_score(self):
        prompt = self.prompt_sampler.build_prompt(
            program_metrics={"combined_score": 0.8},
            lineage_parent_metrics={"combined_score": 0.0},
        )["user"]
        self.assertIn("Fitness improved: 0.0000 → 0.8000", prompt)

    def test_seed_has_no_fitness_trend_or_history_outcome_against_zero(self):
        metrics = {"combined_score": 0.8}
        prompt = self.prompt_sampler.build_prompt(
            program_metrics=metrics,
            previous_programs=[{"metrics": metrics}],
        )["user"]
        self.assertNotIn("Fitness unchanged", prompt)
        self.assertIn("No comparable parent metrics", prompt)

    def test_history_compares_only_metrics_present_in_both_versions(self):
        prompt = self.prompt_sampler.build_prompt(
            previous_programs=[
                {
                    "metrics": {"score": 0.0, "new_metric": 1.0},
                    "metadata": {"parent_metrics": {"score": 1.0}},
                }
            ],
        )["user"]
        self.assertIn("Regression in all metrics with a baseline", prompt)

    def test_build_prompt(self):
        """Test building a prompt"""
        current_program = "def test(): pass"
        parent_program = "def test(): pass"
        program_metrics = {"score": 0.5}
        previous_programs = [
            {
                "id": "prev1",
                "code": "def prev1(): pass",
                "metrics": {"score": 0.4},
            }
        ]
        top_programs = [
            {
                "id": "top1",
                "code": "def top1(): pass",
                "metrics": {"score": 0.6},
            }
        ]

        prompt = self.prompt_sampler.build_prompt(
            current_program=current_program,
            parent_program=parent_program,
            program_metrics=program_metrics,
            previous_programs=previous_programs,
            top_programs=top_programs,
        )

        self.assertIn("system", prompt)
        self.assertIn("user", prompt)
        self.assertIn("def test(): pass", prompt["user"])
        # Check that the score value appears in the prompt (either as fitness or metrics)
        self.assertIn("0.5", prompt["user"])

    def test_history_section_limits(self):
        programs = [
            {"id": str(i), "code": f"code_{i}", "metadata": {"changes": f"change_{i}"}}
            for i in range(5)
        ]
        for attempts, inspirations, expected_changes, expected_codes in [
            (None, None, [4, 3, 2], [1, 2, 3, 4]),
            (4, 1, [4, 3, 2, 1], [1]),
            (0, 0, [], []),
            (10, 10, [4, 3, 2, 1, 0], [1, 2, 3, 4]),
        ]:
            with self.subTest(attempts=attempts, inspirations=inspirations):
                config = Config.from_dict(
                    {
                        "prompt": {
                            "num_top_programs": 1,
                            "num_previous_attempts": attempts,
                            "num_inspirations": inspirations,
                        }
                    }
                )
                prompt = PromptSampler(config.prompt).build_prompt(
                    current_program="current",
                    previous_programs=programs,
                    top_programs=programs[:1],
                    inspirations=programs,
                )["user"]
                self.assertEqual(
                    [int(i) for i in re.findall(r"- Changes: change_(\d+)", prompt)],
                    expected_changes,
                )
                self.assertEqual([i for i in range(1, 5) if f"code_{i}" in prompt], expected_codes)
                self.assertEqual(prompt.count("code_0"), 1)

    def test_negative_history_limits_are_rejected(self):
        for name in ("num_previous_attempts", "num_inspirations"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                Config.from_dict({"prompt": {name: -1}})

    def test_top_program_metrics_use_neutral_descriptions(self):
        """Report metric values without inferring that they indicate good performance."""
        cases = [
            ("score", 0.0, "0.0000"),
            ("score", -1.0, "-1.0000"),
            ("error", "evaluation failed", "evaluation failed"),
            ("latency", 10000.0, "10000.0000"),
        ]
        for name, value, formatted_value in cases:
            with self.subTest(metric=name, value=value):
                prompt = self.prompt_sampler.build_prompt(
                    top_programs=[{"id": "top1", "metrics": {name: value}}],
                )

                self.assertIn(f"Key features: Metric: {name} ({formatted_value})", prompt["user"])
                self.assertNotIn("Performs well on", prompt["user"])

    def test_top_program_explicit_key_features_are_preserved(self):
        """Keep caller-provided descriptions instead of generating metric descriptions."""
        prompt = self.prompt_sampler.build_prompt(
            top_programs=[
                {
                    "id": "top1",
                    "metrics": {"score": 0.0},
                    "key_features": ["Uses memoization", "Avoids repeated work"],
                }
            ],
        )

        self.assertIn("Key features: Uses memoization, Avoids repeated work", prompt["user"])
        self.assertNotIn("Metric: score", prompt["user"])

    def test_top_program_metrics_prefix_can_be_overridden(self):
        """Load a custom metric prefix through the configured template directory."""
        with tempfile.TemporaryDirectory() as template_dir:
            fragments_path = Path(template_dir) / "fragments.json"
            fragments_path.write_text(
                json.dumps({"top_program_metrics_prefix": "Observed:"}), encoding="utf-8"
            )
            config = Config()
            config.prompt.template_dir = template_dir
            sampler = PromptSampler(config.prompt)

            prompt = sampler.build_prompt(
                top_programs=[{"id": "top1", "metrics": {"score": 0.0}}],
            )

        self.assertIn("Key features: Observed: score (0.0000)", prompt["user"])
        self.assertNotIn("Metric: score", prompt["user"])

    def test_inspiration_shows_its_change_and_standout_metrics(self):
        prompt = self.prompt_sampler.build_prompt(
            inspirations=[
                {
                    "code": "x = 1",
                    "metrics": {"score": 0.95, "speed": 0.2},
                    "metadata": {"changes": "Use a faster loop"},
                }
            ],
        )["user"]
        self.assertIn(
            "Unique approach: Modification: Use a faster loop, "
            "Excellent score (0.950), Alternative speed approach\n",
            prompt,
        )

    def test_inspiration_keeps_a_multi_line_change_on_one_line(self):
        changes = "Change 1: 'x = 1' to 'x = 2'\nChange 2: Replace:\n  y = 1\nwith:\n  y = 2"
        prompt = self.prompt_sampler.build_prompt(
            inspirations=[{"metrics": {"score": 0.95}, "metadata": {"changes": changes}}],
        )["user"]
        self.assertIn(
            "Unique approach: Modification: Change 1: 'x = 1' to 'x = 2' "
            "Change 2: Replace: y = 1 with: y = 2, Excellent score (0.950)\n",
            prompt,
        )

    def test_inspiration_without_standout_features_shows_its_type(self):
        prompt = self.prompt_sampler.build_prompt(inspirations=[{"metrics": {"score": 0.5}}])[
            "user"
        ]
        self.assertIn("Unique approach: Experimental approach to the problem\n", prompt)

    def test_no_bundled_fragment_is_missing_or_fails_to_format(self):
        config = Config()
        config.prompt.num_previous_attempts = 4
        config.prompt.num_top_programs = 7  # also the limit of features per inspiration
        sampler = PromptSampler(config.prompt)
        busy_code = (
            "import numpy\nclass A:\n  def __init__(self):\n    for i in x:\n      while i: pass"
        )
        shared = {
            "current_program": "x" * 501,
            "program_metrics": {"combined_score": 0.5, "size": 3},
            "previous_programs": [
                {"metrics": {"a": 1, "b": 1}, "metadata": {"parent_metrics": parent}}
                for parent in ({"a": 0, "b": 0}, {"a": 2, "b": 2}, {"a": 0, "b": 2}, {})
            ],
            "top_programs": [{"metrics": {"score": 0.5}}] * 8,
            "inspirations": [
                {
                    "code": busy_code,
                    "metrics": {"score": 0.95, "speed": 0.2},
                    "metadata": {"changes": "Use a faster loop"},
                },
                {"code": "x = 1\n" * 50},
                *({"metrics": {"combined_score": score}} for score in (0.85, 0.7, 0.5, 0.35)),
                *({"metadata": {marker: True}} for marker in ("diverse", "migrant", "random")),
            ],
            "program_artifacts": {"stdout": "ok"},
        }
        prompts = [
            sampler.build_prompt(
                **shared,
                lineage_parent_metrics={"combined_score": parent_score},
                feature_dimensions=dimensions,
            )["user"]
            for parent_score, dimensions in ((0.4, ["size"]), (0.5, ["missing"]), (0.6, None))
        ]
        prompts.append(sampler.build_prompt()["user"])
        for prompt in prompts:
            self.assertNotIn("[Fragment formatting error", prompt)
            self.assertNotIn("[Missing fragment", prompt)

    def test_evaluation_template_shows_numeric_scalar_scores(self):
        """Bracketed placeholders like [score] make small judges answer with arrays."""
        templates = {
            "prompts/defaults/evaluation.txt": self.prompt_sampler.template_manager.get_template(
                "evaluation"
            ),
            "templates.EVALUATION_TEMPLATE": DEFAULT_TEMPLATES["evaluation"],
        }
        for source, template in templates.items():
            with self.subTest(source=source):
                rendered = template.format(current_program="x = 1")
                self.assertNotIn("[score]", rendered)
                example = json.loads(rendered[rendered.rindex("{") : rendered.rindex("}") + 1])
                for metric in ("readability", "maintainability", "efficiency"):
                    self.assertIs(type(example[metric]), float)


if __name__ == "__main__":
    unittest.main()
