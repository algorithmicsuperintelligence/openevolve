"""Checkpoint trace extraction must read the prompt schema that is saved.

Programs are checkpointed with prompts stored as
``{template_key: {"system", "user", "responses"}}`` (see ``ProgramDatabase.log_prompt``).
``extract_evolution_trace_from_checkpoint()`` looked for flat ``"prompt"`` and
``"response"`` keys, so ``include_prompts=True`` silently produced traces with no
prompt and no LLM response.
"""

import json
import tempfile
import unittest
from pathlib import Path

from openevolve.config import DatabaseConfig
from openevolve.database import Program, ProgramDatabase
from openevolve.evolution_trace import (
    extract_evolution_trace_from_checkpoint,
    extract_full_lineage_traces,
)


def write_program(directory, program_id, parent_id, prompts=None):
    data = {
        "id": program_id,
        "code": f"def func_{program_id}(): pass",
        "language": "python",
        "parent_id": parent_id,
        "iteration_found": 1,
        "generation": 0 if parent_id is None else 1,
        "timestamp": 1.0,
        "metrics": {"combined_score": 1.0},
        "metadata": {"island": 0},
    }
    if prompts is not None:
        data["prompts"] = prompts
    (Path(directory) / "programs" / f"{program_id}.json").write_text(
        json.dumps(data), encoding="utf-8"
    )


class TestCheckpointPromptExtraction(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.dir = Path(self.temp.name)
        (self.dir / "programs").mkdir()
        write_program(self.dir, "parent", None)
        write_program(
            self.dir,
            "child",
            "parent",
            {"diff_user": {"system": "SYS", "user": "USR", "responses": ["RESP"]}},
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_prompts_extracted_from_template_schema(self):
        [trace] = extract_evolution_trace_from_checkpoint(self.dir)

        self.assertEqual(trace.prompt, {"system": "SYS", "user": "USR"})
        self.assertEqual(trace.llm_response, "RESP")

    def test_include_prompts_false_strips_them(self):
        [trace] = extract_evolution_trace_from_checkpoint(self.dir, include_prompts=False)

        self.assertIsNone(trace.prompt)
        self.assertIsNone(trace.llm_response)

    def test_empty_prompts_are_handled(self):
        write_program(self.dir, "child2", "parent", {})

        traces = extract_evolution_trace_from_checkpoint(self.dir)

        child2 = next(t for t in traces if t.child_id == "child2")
        self.assertIsNone(child2.prompt)
        self.assertIsNone(child2.llm_response)

    def test_empty_responses_keep_prompt(self):
        write_program(
            self.dir,
            "child3",
            "parent",
            {"full_rewrite_user": {"system": "S", "user": "U", "responses": []}},
        )

        traces = extract_evolution_trace_from_checkpoint(self.dir)

        child3 = next(t for t in traces if t.child_id == "child3")
        self.assertEqual(child3.prompt, {"system": "S", "user": "U"})
        self.assertIsNone(child3.llm_response)

    def test_full_lineage_with_a_migrated_copy(self):
        """Nothing was asked for a migrated copy, so its checkpoint entry has no prompts."""
        database = ProgramDatabase(
            DatabaseConfig(num_islands=2, feature_dimensions=["size"], random_seed=1)
        )
        database.add(
            Program(id="seed", code="a", metrics={"combined_score": 0.1, "size": 1}),
            target_island=0,
        )
        database.add(
            Program(
                id="best",
                code="b",
                parent_id="seed",
                generation=1,
                metrics={"combined_score": 0.9, "size": 9},
            ),
            target_island=0,
        )
        database.log_prompt("best", "diff_user", {"system": "S", "user": "U"}, responses=["R"])
        database.migrate_programs()
        checkpoint = self.dir / "checkpoint"
        database.save(str(checkpoint), iteration=1)

        traces = extract_full_lineage_traces(checkpoint)

        [copy] = [t for t in traces if t["generation_depth"] == 3]
        made, migrated = copy["improvement_steps"]
        self.assertEqual(made["action"]["llm_response"], "R")
        self.assertEqual(migrated["parent_id"], "best")
        self.assertIsNone(migrated["action"])


if __name__ == "__main__":
    unittest.main()
