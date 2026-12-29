"""Changes-description routing must use the patch application's matching rules."""

import unittest

from test_diff_format_validation_worker import _WorkerTestBase

from openevolve.utils.code_utils import apply_diff_blocks, split_diffs_by_target


class TestChangesDescriptionRouting(unittest.TestCase):
    def test_routes_search_with_trailing_whitespace_difference(self):
        for source, search in [("x = 1   ", "x = 1"), ("x = 1", "x = 1   ")]:
            with self.subTest(source=source, search=search):
                blocks = [(search, "x = 2"), ("Old description", "New description")]
                code, description, unmatched = split_diffs_by_target(
                    blocks, code_text=source, changes_description_text="Old description   "
                )
                self.assertEqual(unmatched, [])
                self.assertEqual(apply_diff_blocks(source, code), ("x = 2", 1))
                self.assertEqual(
                    apply_diff_blocks("Old description   ", description), ("New description", 1)
                )

    def test_whitespace_ambiguity_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Ambiguous diff block"):
            split_diffs_by_target(
                [("shared", "replacement")],
                code_text="shared",
                changes_description_text="shared   ",
            )

    def test_leading_indentation_is_still_significant(self):
        block = ("    return 1", "    return 2")
        result = split_diffs_by_target(
            [block], code_text="return 1", changes_description_text="Unrelated description"
        )
        self.assertEqual(result, ([], [], [block]))


class TestChangesDescriptionWorkerRouting(_WorkerTestBase):
    def setUp(self):
        super().setUp()
        self.config.prompt.programs_as_changes_description = True
        self.snapshot["programs"]["parent"]["changes_description"] = "Old description   "

    def test_worker_applies_both_code_and_description_diffs(self):
        response = (
            "<<<<<<< SEARCH\nx = 1   \n=======\nx = 2\n>>>>>>> REPLACE\n"
            "<<<<<<< SEARCH\nOld description\n=======\nNew description\n>>>>>>> REPLACE\n"
        )
        result = self._run(response)
        self.assertIsNone(result.error)
        self.assertEqual(self.evaluated_code(), "x = 2\ny = 1")
        self.assertEqual(result.child_program_dict["changes_description"], "New description")

    def test_empty_search_fills_an_empty_description(self):
        # initial_changes_description is empty by default, so no other SEARCH can match it
        parent = self.snapshot["programs"]["parent"]
        parent["changes_description"] = ""
        parent["code"] = "x = 1\n\ny = 1"
        response = (
            "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n"
            "<<<<<<< SEARCH\n=======\nRaised x\n>>>>>>> REPLACE\n"
        )
        result = self._run(response)
        self.assertIsNone(result.error)
        self.assertEqual(self.evaluated_code(), "x = 2\n\ny = 1")
        self.assertEqual(result.child_program_dict["changes_description"], "Raised x")

    def test_worker_rejects_new_description_when_code_diff_does_not_match(self):
        response = (
            "<<<<<<< SEARCH\nz = 99\n=======\nz = 100\n>>>>>>> REPLACE\n"
            "<<<<<<< SEARCH\nOld description\n=======\nRaised z to 100\n>>>>>>> REPLACE\n"
        )
        self.assert_rejected(
            self._run(response),
            "Diff did not change the parent program (1 of 2 SEARCH block(s) matched neither",
        )

    def test_worker_rejects_new_description_without_code_diff(self):
        response = "<<<<<<< SEARCH\nOld description\n=======\nRaised x\n>>>>>>> REPLACE\n"
        self.assert_rejected(self._run(response), "Diff did not change the parent program")

    def test_worker_warns_when_only_some_code_diffs_match(self):
        response = (
            "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n"
            "<<<<<<< SEARCH\nz = 99\n=======\nz = 100\n>>>>>>> REPLACE\n"
            "<<<<<<< SEARCH\nOld description\n=======\nRaised x\n>>>>>>> REPLACE\n"
        )
        with self.assertLogs("openevolve.process_parallel", "WARNING") as logs:
            result = self._run(response)
        self.assertIsNone(result.error)
        self.assertEqual(self.evaluated_code(), "x = 2\ny = 1")
        self.assertIn("1 of 3 SEARCH block(s) matched neither", logs.output[0])

    def test_worker_rejects_ambiguous_whitespace_match(self):
        self.snapshot["programs"]["parent"]["changes_description"] = "x = 1   "
        response = "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n"
        self.assert_rejected(self._run(response), "Ambiguous diff block")


if __name__ == "__main__":
    unittest.main()
