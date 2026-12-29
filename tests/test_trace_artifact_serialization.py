"""Regression tests for binary artifacts in evolution traces.

EvaluationResult.artifacts is Dict[str, str | bytes], and process_parallel passes
those artifacts straight into EvolutionTracer.log_trace(). json.dump() rejects bytes,
so any evaluator returning binary artifacts made every trace export (jsonl, json and
hdf5) raise TypeError -- log_trace swallows the error and tracing silently stops.
"""

import base64
import json
import tempfile
import unittest
from pathlib import Path, PurePosixPath

import numpy as np

from openevolve.evolution_trace import EvolutionTrace
from openevolve.utils.trace_export_utils import (
    append_trace_jsonl,
    export_traces,
    export_traces_json,
    load_traces,
)

try:
    import h5py  # noqa: F401

    H5PY_AVAILABLE = True
except ImportError:
    H5PY_AVAILABLE = False

BINARY = b"\x00\x01binary\xff"


def make_trace():
    return EvolutionTrace(
        iteration=3,
        timestamp=123.0,
        parent_id="parent",
        child_id="child",
        parent_metrics={"combined_score": 1.0},
        child_metrics={"combined_score": 2.0},
        artifacts={
            "blob": BINARY,
            "nested": {"parts": [b"a", "text", 3]},
            "text": "ok",
        },
    )


class TestTraceArtifactSerialization(unittest.TestCase):
    def test_to_dict_encodes_bytes_and_stays_json_serializable(self):
        trace = make_trace()

        encoded = json.dumps(trace.to_dict())
        decoded = json.loads(encoded)

        blob = {"__bytes__": base64.b64encode(BINARY).decode("ascii")}
        self.assertEqual(decoded["artifacts"]["blob"], blob)
        self.assertEqual(
            decoded["artifacts"]["nested"]["parts"],
            [{"__bytes__": base64.b64encode(b"a").decode("ascii")}, "text", 3],
        )
        self.assertEqual(decoded["artifacts"]["text"], "ok")
        # The in-memory trace is not mutated by serialization.
        self.assertEqual(trace.artifacts["blob"], BINARY)

    def test_jsonl_export_accepts_binary_artifacts(self):
        trace = make_trace()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            append_trace_jsonl(trace, path)
            record = json.loads(path.read_text().strip())

        self.assertEqual(record["child_id"], "child")
        self.assertEqual(
            record["artifacts"]["blob"],
            {"__bytes__": base64.b64encode(BINARY).decode("ascii")},
        )

    def test_jsonl_export_stores_other_objects_as_text(self):
        trace = make_trace()
        trace.artifacts = {"failed_cases": {3}, "log": PurePosixPath("runs/7.log")}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            append_trace_jsonl(trace, path)
            record = json.loads(path.read_text().strip())

        self.assertEqual(record["artifacts"], {"failed_cases": [3], "log": "runs/7.log"})

    def test_json_export_accepts_binary_artifacts(self):
        trace = make_trace()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            export_traces_json([trace], path)
            exported = json.loads(path.read_text())

        self.assertEqual(exported["traces"][0]["artifacts"]["text"], "ok")
        self.assertIn("__bytes__", exported["traces"][0]["artifacts"]["blob"])

    def test_to_dict_normalizes_numpy_artifacts(self):
        grid = np.array([[0, 1], [2, 3]], dtype=np.float32)
        trace = EvolutionTrace(
            iteration=4,
            timestamp=124.0,
            parent_id="parent",
            child_id="child",
            parent_metrics={"combined_score": 1.0},
            child_metrics={"combined_score": 2.0},
            artifacts={
                "grid": grid,
                "score": np.float32(0.5),
                "mask": np.bool_(True),
                "nested": [np.int64(3)],
            },
        )

        encoded = json.loads(json.dumps(trace.to_dict()))

        self.assertEqual(encoded["artifacts"]["grid"], [[0.0, 1.0], [2.0, 3.0]])
        self.assertEqual(encoded["artifacts"]["score"], 0.5)
        self.assertIs(encoded["artifacts"]["mask"], True)
        self.assertEqual(encoded["artifacts"]["nested"], [3])
        # The in-memory payload is not mutated by serialization.
        self.assertIsInstance(trace.artifacts["grid"], np.ndarray)

    @unittest.skipUnless(H5PY_AVAILABLE, "h5py is not installed")
    def test_hdf5_export_accepts_binary_artifacts(self):
        trace = make_trace()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.h5"
            export_traces([trace], path, format="hdf5")
            traces, _ = load_traces(path)

        self.assertEqual(
            traces[0]["artifacts"]["blob"],
            {"__bytes__": base64.b64encode(BINARY).decode("ascii")},
        )


if __name__ == "__main__":
    unittest.main()
