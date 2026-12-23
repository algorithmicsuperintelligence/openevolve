"""
Tests that inspiration programs are not duplicated with the top/diverse programs
already shown in the prompt (GitHub issue #452, point 3).
"""

import unittest

from openevolve.config import Config
from openevolve.prompt.sampler import PromptSampler


class TestInspirationDedup(unittest.TestCase):
    def setUp(self):
        config = Config()
        config.prompt.num_top_programs = 2
        config.prompt.num_diverse_programs = 0  # keep the "diverse" sub-section out of the way
        config.prompt.include_artifacts = False
        self.sampler = PromptSampler(config.prompt)

    def _prog(self, pid, marker, score):
        # Unique code marker per program so we can count its appearances in the prompt
        return {"id": pid, "code": f"def {marker}(): return {score}", "metrics": {"score": score}}

    def test_overlapping_inspiration_not_shown_twice(self):
        top = [
            self._prog("A", "prog_A", 0.9),
            self._prog("B", "prog_B", 0.8),
        ]
        # Inspirations include A (already a top program) and a unique program C.
        inspirations = [
            self._prog("A", "prog_A", 0.9),
            self._prog("C", "prog_C", 0.3),
        ]

        user = self.sampler.build_prompt(
            current_program="def cur(): pass",
            parent_program="def cur(): pass",
            program_metrics={"score": 0.5},
            top_programs=top,
            inspirations=inspirations,
        )["user"]

        # A appears only once (in the top section), not re-listed as an inspiration.
        self.assertEqual(
            user.count("def prog_A()"), 1, "Overlapping program must not be duplicated"
        )
        # The unique inspiration C is still present.
        self.assertIn("def prog_C()", user)
        # B (top) present as usual.
        self.assertIn("def prog_B()", user)

    def test_current_source_is_only_in_the_edit_target(self):
        current = self._prog("A", "current_algorithm", 0.9)
        other = self._prog("B", "other_algorithm", 0.8)
        current["key_features"] = ["fast lookup"]
        for diff in (True, False):
            for position in ("top", "diverse"):
                with self.subTest(diff=diff, position=position):
                    self.sampler.config.num_top_programs = 1
                    self.sampler.config.num_diverse_programs = 1
                    programs = [current, other] if position == "top" else [other, current]
                    user = self.sampler.build_prompt(
                        current_program=current["code"],
                        top_programs=programs,
                        inspirations=[current],
                        diff_based_evolution=diff,
                    )["user"]

                    history, target = user.split("# Current Program\n")
                    self.assertNotIn(current["code"], history)
                    self.assertIn(current["code"], target)
                    self.assertIn("See Current Program.", history)
                    self.assertIn("fast lookup", history)
                    self.assertIn("Score: 0.9000", history)
                    self.assertEqual(history.count(other["code"]), 1)

    def test_custom_template_can_rely_on_history_for_source(self):
        current = self._prog("A", "current_algorithm", 0.9)
        self.sampler.template_manager.add_template("diff_user", "{evolution_history}")
        user = self.sampler.build_prompt(
            current_program=current["code"],
            top_programs=[current],
        )["user"]
        self.assertIn(current["code"], user)

    def test_variation_replacing_current_program_keeps_history_source(self):
        current = self._prog("A", "current_algorithm", 0.9)
        self.sampler.config.template_variations = {"current_program": ["omitted"]}
        user = self.sampler.build_prompt(
            current_program=current["code"],
            top_programs=[current],
        )["user"]
        self.assertIn(current["code"], user)

    def test_similar_source_remains_in_history(self):
        current = self._prog("A", "current_algorithm", 0.9)
        other = self._prog("B", "current_algorithm", 0.8)
        user = self.sampler.build_prompt(
            current_program=current["code"],
            top_programs=[current, other],
        )["user"]
        self.assertIn(other["code"], user)

    def test_changes_description_is_not_a_source_copy(self):
        current = self._prog("A", "current_algorithm", 0.9)
        current["changes_description"] = "Use a lookup table"
        self.sampler.config.programs_as_changes_description = True
        user = self.sampler.build_prompt(
            current_program=current["code"],
            current_changes_description="Earlier changes",
            top_programs=[current],
        )["user"]
        self.assertIn(current["changes_description"], user)

    def test_non_overlapping_inspirations_all_shown(self):
        top = [self._prog("A", "prog_A", 0.9)]
        inspirations = [self._prog("C", "prog_C", 0.3), self._prog("D", "prog_D", 0.2)]

        user = self.sampler.build_prompt(
            current_program="def cur(): pass",
            parent_program="def cur(): pass",
            program_metrics={"score": 0.5},
            top_programs=top,
            inspirations=inspirations,
        )["user"]

        self.assertIn("def prog_C()", user)
        self.assertIn("def prog_D()", user)

    def test_inspirations_without_ids_are_kept(self):
        # Programs lacking an "id" cannot be deduped and must be preserved.
        top = [self._prog("A", "prog_A", 0.9)]
        inspirations = [{"code": "def prog_noid(): pass", "metrics": {"score": 0.1}}]

        user = self.sampler.build_prompt(
            current_program="def cur(): pass",
            parent_program="def cur(): pass",
            program_metrics={"score": 0.5},
            top_programs=top,
            inspirations=inspirations,
        )["user"]

        self.assertIn("def prog_noid()", user)


if __name__ == "__main__":
    unittest.main()
