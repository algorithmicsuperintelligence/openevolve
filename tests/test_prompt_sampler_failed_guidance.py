"""Regression tests for PromptSampler._identify_improvement_areas() with failed evaluations.

Failed or timed-out evaluations must not produce misleading 'Fitness improved' or
'Fitness declined' guidance when compared against valid negative-score parents.
"""

import math
import unittest

from openevolve.config import PromptConfig
from openevolve.prompt.sampler import PromptSampler


class TestPromptSamplerFailedImprovementGuidance(unittest.TestCase):
    def setUp(self):
        self.sampler = PromptSampler(PromptConfig())

    def test_failed_child_against_negative_valid_parent_does_not_claim_improvement(self):
        for failed_metrics in (
            {"combined_score": 0.0, "error": "SyntaxError"},
            {"error": 0.0, "timeout": True},
            {"combined_score": 0.0, "stage2_passed": 0.0, "error": 0.0},
            {"combined_score": float("inf")},
        ):
            with self.subTest(failed_metrics=failed_metrics):
                areas = self.sampler._identify_improvement_areas(
                    current_program="x = 1",
                    metrics=failed_metrics,
                    lineage_parent_metrics={"combined_score": -5.0},
                )
                self.assertNotIn("Fitness improved", areas)
                self.assertNotIn("Fitness declined", areas)
                self.assertNotIn("Fitness unchanged", areas)
                self.assertIn("Focus on improving fitness", areas)

    def test_valid_negative_child_against_failed_parent_does_not_claim_decline(self):
        areas = self.sampler._identify_improvement_areas(
            current_program="x = 1",
            metrics={"combined_score": -5.0},
            lineage_parent_metrics={"combined_score": 0.0, "error": "SyntaxError"},
        )
        self.assertNotIn("Fitness declined", areas)
        self.assertNotIn("Fitness improved", areas)
        self.assertIn("Focus on improving fitness", areas)

    def test_valid_parent_and_child_still_report_improvement_and_decline(self):
        improved = self.sampler._identify_improvement_areas(
            current_program="x = 1",
            metrics={"combined_score": -2.0, "error": 0.0},
            lineage_parent_metrics={"combined_score": -5.0, "error": 0.0},
        )
        self.assertIn("Fitness improved: -5.0000 → -2.0000", improved)

        declined = self.sampler._identify_improvement_areas(
            current_program="x = 1",
            metrics={"combined_score": -8.0},
            lineage_parent_metrics={"combined_score": -5.0},
        )
        self.assertIn("Fitness declined: -5.0000 → -8.0000", declined)

        non_finite = self.sampler._identify_improvement_areas(
            current_program="x = 1",
            metrics={"combined_score": math.inf},
            lineage_parent_metrics={"combined_score": -math.inf},
        )
        self.assertNotIn("Fitness improved", non_finite)
        self.assertNotIn("Fitness declined", non_finite)


if __name__ == "__main__":
    unittest.main()
