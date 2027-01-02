"""Tests for batched trace JSONL/gzip I/O, EvolutionTrace.to_dict, and O(N) cycle-safe lineage."""

import dataclasses
import gzip
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from openevolve.database import Program
from openevolve.evolution_trace import (
    EvolutionTrace,
    EvolutionTracer,
    extract_full_lineage_traces,
)
from openevolve.utils.trace_export_utils import (
    append_trace_jsonl,
    append_traces_jsonl,
    export_traces_jsonl,
    load_traces_jsonl,
)


class TestBatchedTraceIOAndToDict(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _sample_traces(self, n: int = 50):
        traces = []
        for i in range(n):
            t = EvolutionTrace(
                iteration=i,
                timestamp=1700000000.0 + i,
                parent_id=f"p{i - 1}",
                child_id=f"p{i}",
                parent_metrics={"combined_score": float(i), "latency": 10.0 - i * 0.01},
                child_metrics={"combined_score": float(i + 1), "latency": 10.0 - (i + 1) * 0.01},
                parent_code=f"def f(x): return x + {i}",
                child_code=f"def f(x): return x + {i + 1}",
                prompt={"system": "sys", "user": f"u{i}"},
                llm_response=f"resp{i}",
                island_id=i % 3,
                generation=i,
                artifacts={
                    "stdout": f"ok-{i}",
                    "arr": np.array([1.0, float(i)], dtype=np.float32),
                    "scalar": np.int64(i),
                    "raw": f"bin-{i}".encode("utf-8"),
                },
                metadata={"mode": "diff"},
            )
            t.improvement_delta = t.calculate_improvement()
            traces.append(t)
        return traces

    def test_append_traces_jsonl_empty_and_batched_roundtrip(self):
        path = self.dir / "batch.jsonl"
        self.assertEqual(append_traces_jsonl([], path), 0)
        self.assertFalse(path.exists())

        traces = self._sample_traces(300)  # > 128 write batch size
        written = append_traces_jsonl(traces, path, compress=False)
        self.assertEqual(written, 300)

        # Append via generator iterable too
        written_gen = append_traces_jsonl((t for t in traces[:10]), path, compress=False)
        self.assertEqual(written_gen, 10)

        loaded = load_traces_jsonl(path, compress=False)
        self.assertEqual(len(loaded), 310)
        self.assertEqual(loaded[:300], [t.to_dict() for t in traces])
        self.assertEqual(loaded[300:], [t.to_dict() for t in traces[:10]])

    def test_append_traces_jsonl_compressed_and_tracer_gz_suffix(self):
        # Passing a path already ending in .jsonl.gz must not double to .jsonl.jsonl.gz
        gz_explicit = self.dir / "explicit.jsonl.gz"
        with EvolutionTracer(
            output_path=str(gz_explicit), format="jsonl", buffer_size=15, compress=True
        ) as tracer:
            self.assertEqual(tracer.output_path, gz_explicit)
            for i in range(35):
                tracer.log_trace(
                    iteration=i,
                    parent_program=Program(
                        id=f"p{i - 1}", code=f"x={i}", metrics={"combined_score": float(i)}
                    ),
                    child_program=Program(
                        id=f"p{i}",
                        code=f"x={i + 1}",
                        metrics={"combined_score": float(i + 1)},
                        generation=i,
                    ),
                    artifacts={"raw": bytes([i % 256, 0, 255])},
                )

        loaded = load_traces_jsonl(gz_explicit, compress=True)
        self.assertEqual(len(loaded), 35)
        self.assertEqual([row["iteration"] for row in loaded], list(range(35)))
        self.assertFalse((self.dir / "explicit.jsonl.jsonl.gz").exists())

    def test_evolution_trace_to_dict_subclass_and_jsonl_export(self):
        @dataclasses.dataclass
        class CustomTrace(EvolutionTrace):
            custom_note: str = "extra"

        ct = CustomTrace(
            iteration=7,
            timestamp=123.0,
            parent_id="a",
            child_id="b",
            parent_metrics={"combined_score": 1.0},
            child_metrics={"combined_score": 2.0},
            custom_note="kept",
        )
        d = ct.to_dict()
        self.assertEqual(d["custom_note"], "kept")
        self.assertNotIn("parent_code", d)

        # Export & single append produce identical records
        p1 = self.dir / "exp.jsonl"
        p2 = self.dir / "app.jsonl"
        traces = self._sample_traces(20)
        export_traces_jsonl(traces, p1, compress=True)
        for t in traces:
            append_trace_jsonl(t, p2, compress=True)
        self.assertEqual(
            load_traces_jsonl(self.dir / "exp.jsonl.gz", compress=True),
            load_traces_jsonl(self.dir / "app.jsonl.gz", compress=True),
        )


class TestLinearCycleSafeLineageExtraction(unittest.TestCase):
    def _write_checkpoint(self, root: Path, programs: list):
        pdir = root / "programs"
        pdir.mkdir(parents=True, exist_ok=True)
        for p in programs:
            (pdir / f"{p['id']}.json").write_text(json.dumps(p), encoding="utf-8")

    def test_deep_branching_lineage_exact_equivalence_across_orders(self):
        rng = random.Random(2027)
        programs = []
        # Build 4 chains of depth 25 with branching off mid-chain nodes
        for chain_idx in range(4):
            prev_id = None
            for depth in range(25):
                pid = f"c{chain_idx}_n{depth}"
                parent_id = (
                    f"c{chain_idx}_n{depth - 3}" if depth in (10, 20) and chain_idx % 2 else prev_id
                )
                programs.append(
                    {
                        "id": pid,
                        "parent_id": parent_id,
                        "generation": depth,
                        "iteration_found": chain_idx * 100 + depth,
                        "timestamp": 1700000000.0 + chain_idx * 100 + depth,
                        "language": "python",
                        "metrics": {
                            "combined_score": 0.01 * depth,
                            "loss": 10.0 - 0.1 * depth,
                            "label": "ok",
                        },
                        "prompts": {
                            "diff_user": {
                                "system": f"sys-{pid}",
                                "user": f"user-{pid}",
                                "responses": [f"resp-{pid}"],
                            }
                        },
                        "metadata": {"island": chain_idx},
                        "changes_description": f"step {pid}",
                    }
                )
                prev_id = pid

        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            self._write_checkpoint(Path(tmp1), programs)
            shuffled = list(programs)
            rng.shuffle(shuffled)
            self._write_checkpoint(Path(tmp2), shuffled)

            t1 = extract_full_lineage_traces(tmp1)
            t2 = extract_full_lineage_traces(tmp2)

            by_id_1 = {row["final_program_id"]: row for row in t1}
            by_id_2 = {row["final_program_id"]: row for row in t2}
            self.assertEqual(set(by_id_1.keys()), set(by_id_2.keys()))

            for pid, row1 in by_id_1.items():
                row2 = by_id_2[pid]
                self.assertEqual(row1["generation_depth"], row2["generation_depth"])
                self.assertEqual(row1["improvement_steps"], row2["improvement_steps"])
                for idx, step in enumerate(row1["improvement_steps"]):
                    self.assertEqual(step["step"], idx)

            # Also check format='jsonl' output export
            out_jsonl = Path(tmp1) / "lineage_out.jsonl"
            extract_full_lineage_traces(tmp1, output_path=str(out_jsonl), format="jsonl")
            loaded = load_traces_jsonl(out_jsonl)
            self.assertEqual(len(loaded), len(t1))

    def test_cyclic_parent_ids_terminate_without_hanging(self):
        # Self-loop, 2-cycle, 3-cycle, and lasso into a 2-cycle
        programs = [
            {"id": "self", "parent_id": "self", "metrics": {"s": 1.0}},
            {"id": "a", "parent_id": "b", "metrics": {"s": 2.0}},
            {"id": "b", "parent_id": "a", "metrics": {"s": 3.0}},
            {"id": "c1", "parent_id": "c2", "metrics": {"s": 1.0}},
            {"id": "c2", "parent_id": "c3", "metrics": {"s": 2.0}},
            {"id": "c3", "parent_id": "c1", "metrics": {"s": 3.0}},
            {"id": "root", "parent_id": None, "metrics": {"s": 0.5}},
            {"id": "tail", "parent_id": "a", "metrics": {"s": 4.0}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            self._write_checkpoint(Path(tmp), programs)
            traces = extract_full_lineage_traces(tmp)
            by_id = {row["final_program_id"]: row for row in traces}
            # Self-loop has no parent->child steps; all other chains are finite
            self.assertNotIn("self", by_id)
            self.assertIn("tail", by_id)
            self.assertEqual(by_id["tail"]["generation_depth"], 3)  # a -> b -> tail
            for row in traces:
                ids_in_steps = [s["child_id"] for s in row["improvement_steps"]]
                # No duplicate child_id along any extracted lineage
                self.assertEqual(len(ids_in_steps), len(set(ids_in_steps)))


if __name__ == "__main__":
    unittest.main()
