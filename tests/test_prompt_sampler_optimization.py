"""Equivalence, None-safety, and performance regression tests for PromptSampler."""

import random
import unittest
from unittest.mock import patch

from openevolve.config import PromptConfig
from openevolve.prompt.sampler import PromptSampler
from openevolve.utils.metrics_utils import get_fitness_score as real_get_fitness_score


class TestPromptSamplerOptimization(unittest.TestCase):
    """Verify formatting equivalence, None-field safety, and non-redundant fitness scoring."""

    def test_none_metadata_and_metrics_do_not_crash(self):
        sampler = PromptSampler(PromptConfig(num_top_programs=3, num_diverse_programs=2))
        prev = [
            {
                "id": "p1",
                "code": "x = 1",
                "changes_description": None,
                "metadata": None,
                "metrics": None,
            },
            {
                "id": "p2",
                "code": "x = 2",
                "changes_description": "",
                "metadata": {"changes": None, "parent_metrics": None},
                "metrics": {"a": 1.0},
            },
        ]
        top = [
            {"id": "t1", "code": "def f(): return 1", "metadata": None, "metrics": None},
            {
                "id": "t2",
                "code": "def f(): return 2",
                "metadata": None,
                "metrics": {"combined_score": 0.7},
            },
            {
                "id": "t3",
                "code": "def f(): return 3",
                "metadata": None,
                "metrics": {"combined_score": 0.5},
            },
        ]
        insp = [
            {"id": "i1", "code": "def g(): return 1", "metadata": None, "metrics": None},
            {
                "id": "i2",
                "code": "class A:\n    def __init__(self): pass\n",
                "metadata": {"changes": None},
                "metrics": {"a": 0.95, "b": 0.1},
            },
        ]
        # Must not raise AttributeError or TypeError on explicit None values
        prompt = sampler.build_prompt(
            current_program="x = 3",
            program_metrics={"combined_score": 0.6},
            previous_programs=prev,
            top_programs=top,
            inspirations=insp,
            feature_dimensions=["complexity"],
        )
        self.assertIn("def f(): return 1", prompt["user"])
        self.assertIn("Experimental", prompt["user"])
        self.assertEqual(
            sampler._format_metrics({"a": 1.23456, "b": True, "c": 10**400}),
            "- a: 1.2346\n- b: True\n- c: " + str(10**400),
        )

    def test_inspirations_section_does_not_recompute_fitness_score(self):
        sampler = PromptSampler(PromptConfig(num_inspirations=4, num_top_programs=5))
        insp = [
            {
                "id": f"i{k}",
                "code": f"def f_{k}():\n    return {k}\n",
                "metrics": {"combined_score": 0.15 + 0.25 * k, "speed": 0.05 * k},
                "metadata": {},
            }
            for k in range(4)
        ]
        # 4 inspirations -> exactly 1 get_fitness_score call per inspiration (not 2)
        with patch(
            "openevolve.prompt.sampler.get_fitness_score", wraps=real_get_fitness_score
        ) as spy:
            section = sampler._format_inspirations_section(insp, "python", ["complexity"])
        self.assertEqual(spy.call_count, 4)
        self.assertIn("High-Performer", section)
        self.assertIn("Exploratory", section)

    def test_extract_unique_features_line_counting_and_extreme_metrics(self):
        cfg = PromptConfig(
            num_top_programs=10,
            concise_implementation_max_lines=3,
            comprehensive_implementation_min_lines=6,
        )
        sampler = PromptSampler(cfg)

        concise_code = "a = 1\nb = 2\nc = 3"
        self.assertIn(
            "Concise implementation", sampler._extract_unique_features({"code": concise_code})
        )

        comprehensive_code = "\n".join(f"x_{i} = {i}" for i in range(5)) + "\n"
        # 5 newlines -> 6 lines (matches len(code.split("\n")) == 6)
        self.assertIn(
            "Comprehensive implementation",
            sampler._extract_unique_features({"code": comprehensive_code}),
        )

        # Huge overflowing positive/negative ints, bools, and NaN must be skipped just like fits_in_float
        metrics = {
            "huge_pos": 10**400,
            "huge_neg": -(10**400),
            "flag_true": True,
            "nan_val": float("nan"),
            "inf_val": float("inf"),
            "great": 0.95,
            "low": 0.2,
        }
        out = sampler._extract_unique_features({"code": "", "metrics": metrics})
        self.assertIn("Excellent great (0.950)", out)
        self.assertIn("Alternative low approach", out)
        self.assertIn("Excellent inf_val (inf)", out)
        self.assertNotIn("huge_pos", out)
        self.assertNotIn("huge_neg", out)
        self.assertNotIn("flag_true", out)
        self.assertNotIn("nan_val", out)

    def test_evolution_history_equivalence_and_deduplication(self):
        cfg = PromptConfig(
            num_top_programs=3,
            num_diverse_programs=2,
            num_inspirations=3,
            num_previous_attempts=3,
        )
        sampler = PromptSampler(cfg)
        code_cur = "def cur():\n    return 42\n"
        prev = [
            {
                "id": "p1",
                "code": "x = 1",
                "changes_description": "Tried baseline",
                "metrics": {"combined_score": 0.4, "speed": 0.2, "valid": False},
                "metadata": {
                    "parent_metrics": {"combined_score": 0.5, "speed": 0.3, "valid": True}
                },
            },
            {
                "id": "p2",
                "code": "x = 2",
                "changes_description": "Improved speed",
                "metrics": {"combined_score": 0.8, "speed": 0.9, "valid": True},
                "metadata": {
                    "parent_metrics": {"combined_score": 0.5, "speed": 0.3, "valid": False}
                },
            },
        ]
        top = [
            {"id": "t0", "code": code_cur, "metrics": {"combined_score": 0.95, "speed": 0.9}},
            {
                "id": "t1",
                "code": "def a(): return 1",
                "metrics": {"combined_score": 0.85, "speed": 0.7},
            },
            {
                "id": "t2",
                "code": "def b(): return 2",
                "metrics": {"combined_score": 0.75, "speed": 0.6},
            },
            {
                "id": "t3",
                "code": "def c(): return 3",
                "metrics": {"combined_score": 0.65, "speed": 0.5},
            },
            {
                "id": "t4",
                "code": "def d(): return 4",
                "metrics": {"combined_score": 0.55, "speed": 0.4},
            },
        ]
        # i0 duplicates t0 (should be deduplicated); i1 has no id (kept)
        insp = [
            {"id": "t0", "code": code_cur, "metrics": {"combined_score": 0.95}},
            {
                "code": "def e(): return 5",
                "metrics": {"combined_score": 0.7},
                "metadata": {"diverse": True},
            },
        ]

        random.seed(123)
        out_a = sampler._format_evolution_history(
            prev, top, insp, "python", ["complexity"], current_program=code_cur
        )
        random.seed(123)
        out_b = sampler._format_evolution_history(
            prev, top, insp, "python", ["complexity"], current_program=code_cur
        )
        self.assertEqual(out_a, out_b)
        # t0 is shown once as top program and deduplicated from inspirations (replaced by reference)
        self.assertEqual(out_a.count("### Program 1"), 1)
        self.assertEqual(out_a.count("### Inspiration"), 1)
        self.assertIn("Regression in all metrics", out_a)
        self.assertIn("Improvement in all metrics", out_a)
        self.assertIn("Diverse", out_a)


if __name__ == "__main__":
    unittest.main()
