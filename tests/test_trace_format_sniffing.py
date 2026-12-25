"""
load_traces must pick the right format for files without a known extension,
including a JSONL file holding a single record.
"""

import json
import tempfile
import unittest
from pathlib import Path

from openevolve.utils.trace_export_utils import export_traces, load_traces


class TestTraceFormatSniffing(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_single_record_jsonl_without_extension(self):
        path = self.root / "noext"
        export_traces([{"a": 1}], path, format="jsonl")
        self.assertEqual(load_traces(path), [{"a": 1}])

    def test_multi_record_jsonl_without_extension(self):
        path = self.root / "noext"
        export_traces([{"a": 1}, {"b": 2}], path, format="jsonl")
        self.assertEqual(load_traces(path), [{"a": 1}, {"b": 2}])

    def test_indented_json_export_without_extension(self):
        path = self.root / "noext"
        export_traces([{"a": 1}], path, format="json", metadata={"run": "x"})
        traces, metadata = load_traces(path)
        self.assertEqual(traces, [{"a": 1}])
        self.assertEqual(metadata["run"], "x")

    def test_compact_single_line_json_without_extension(self):
        path = self.root / "noext"
        path.write_text(json.dumps({"metadata": {"run": "y"}, "traces": [{"a": 1}]}) + "\n")
        traces, metadata = load_traces(path)
        self.assertEqual(traces, [{"a": 1}])
        self.assertEqual(metadata["run"], "y")


if __name__ == "__main__":
    unittest.main()
