"""Regression tests for openevolve.utils.trace_export_utils.

EvolutionTracer streams traces with append_trace_jsonl and writes final exports with
export_traces / export_traces_json; users read them back with load_traces. These tests
pin the round trips and format detection those callers rely on.
"""

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from openevolve.utils.trace_export_utils import (
    append_trace_jsonl,
    export_traces,
    export_traces_json,
    export_traces_jsonl,
    load_traces,
    load_traces_json,
    load_traces_jsonl,
)

try:
    import h5py  # noqa: F401

    H5PY_AVAILABLE = True
except ImportError:
    H5PY_AVAILABLE = False


class _Trace:
    """Minimal stand-in for EvolutionTrace: anything with to_dict()."""

    def __init__(self, data):
        self._data = data

    def to_dict(self):
        return dict(self._data)


TRACES = [
    {
        "iteration": 1,
        "parent_id": "p-1",
        "child_id": "c-1",
        "child_metrics": {"combined_score": 0.5, "valid": True},
        "llm_response": None,
        "tags": ["mutation", "diff"],
    },
    {
        "iteration": 2,
        "parent_id": "c-1",
        "child_id": "c-2",
        "child_metrics": {"combined_score": 0.75},
        "code": "print('héllo, 世界 ✓')\n",
        "summary": '{"looks": "like json"}',
        "tags": [],
    },
]


class TestJsonlRoundTrip(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_export_then_load_returns_same_records(self):
        path = self.dir / "traces.jsonl"
        export_traces(TRACES, path)
        self.assertEqual(load_traces(path), TRACES)
        self.assertEqual(len(path.read_text().splitlines()), len(TRACES))

    def test_objects_with_to_dict_are_serialized(self):
        path = self.dir / "traces.jsonl"
        export_traces_jsonl([_Trace(t) for t in TRACES], path)
        self.assertEqual(load_traces_jsonl(path), TRACES)

    def test_export_creates_missing_parent_directories(self):
        path = self.dir / "a" / "b" / "traces.jsonl"
        export_traces_jsonl(TRACES, path)
        self.assertEqual(load_traces_jsonl(path), TRACES)

    def test_empty_export_loads_as_empty_list(self):
        path = self.dir / "empty.jsonl"
        export_traces_jsonl([], path)
        self.assertTrue(path.exists())
        self.assertEqual(load_traces(path), [])

    def test_blank_lines_are_ignored_on_load(self):
        path = self.dir / "traces.jsonl"
        path.write_text('{"a": 1}\n\n   \n{"a": 2}\n')
        self.assertEqual(load_traces_jsonl(path), [{"a": 1}, {"a": 2}])

    def test_corrupt_line_raises(self):
        path = self.dir / "traces.jsonl"
        path.write_text('{"a": 1}\n{not json\n')
        with self.assertRaises(json.JSONDecodeError):
            load_traces_jsonl(path)

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_traces(self.dir / "missing.jsonl")

    def test_append_accumulates_records_in_order(self):
        path = self.dir / "stream.jsonl"
        for trace in TRACES:
            append_trace_jsonl(_Trace(trace), path)
        append_trace_jsonl({"iteration": 3}, path)
        self.assertEqual(load_traces(path), TRACES + [{"iteration": 3}])

    def test_append_after_export_extends_file(self):
        path = self.dir / "stream.jsonl"
        export_traces_jsonl(TRACES[:1], path)
        append_trace_jsonl(TRACES[1], path)
        self.assertEqual(load_traces(path), TRACES)

    def test_non_serializable_values_raise(self):
        with self.assertRaises(TypeError):
            export_traces_jsonl([{"blob": object()}], self.dir / "bad.jsonl")


class TestCompressedJsonl(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_compress_adds_gz_suffix_and_is_gzip(self):
        export_traces(TRACES, self.dir / "traces.jsonl", compress=True)
        gz_path = self.dir / "traces.jsonl.gz"
        self.assertTrue(gz_path.exists())
        self.assertFalse((self.dir / "traces.jsonl").exists())
        with gzip.open(gz_path, "rt") as f:
            self.assertEqual([json.loads(line) for line in f], TRACES)

    def test_compress_keeps_existing_gz_suffix(self):
        export_traces_jsonl(TRACES, self.dir / "traces.jsonl.gz", compress=True)
        self.assertTrue((self.dir / "traces.jsonl.gz").exists())
        self.assertFalse((self.dir / "traces.jsonl.gz.gz").exists())

    def test_load_autodetects_gzip_from_suffix(self):
        export_traces_jsonl(TRACES, self.dir / "traces.jsonl", compress=True)
        self.assertEqual(load_traces(self.dir / "traces.jsonl.gz"), TRACES)

    def test_compressed_append_matches_tracer_usage(self):
        # EvolutionTracer passes the un-suffixed path with compress=True on every append
        path = self.dir / "stream.jsonl"
        for trace in TRACES:
            append_trace_jsonl(trace, path, compress=True)
        self.assertEqual(load_traces_jsonl(self.dir / "stream.jsonl.gz", compress=True), TRACES)


class TestJsonRoundTrip(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_export_then_load_returns_traces_and_metadata(self):
        path = self.dir / "traces.json"
        metadata = {"run": "ünïcode-run", "config": {"islands": 3}}
        export_traces(TRACES, path, format="json", metadata=metadata)
        traces, loaded = load_traces(path)
        self.assertEqual(traces, TRACES)
        self.assertEqual(loaded["run"], "ünïcode-run")
        self.assertEqual(loaded["config"], {"islands": 3})
        self.assertEqual(loaded["total_traces"], 2)
        self.assertIn("exported_at", loaded)

    def test_objects_with_to_dict_are_serialized(self):
        path = self.dir / "traces.json"
        export_traces_json([_Trace(t) for t in TRACES], path)
        traces, _ = load_traces_json(path)
        self.assertEqual(traces, TRACES)

    def test_caller_metadata_is_not_mutated(self):
        metadata = {"run": "x"}
        export_traces_json(TRACES, self.dir / "traces.json", metadata)
        self.assertEqual(metadata, {"run": "x"})

    def test_load_tolerates_missing_sections(self):
        path = self.dir / "bare.json"
        path.write_text("{}")
        self.assertEqual(load_traces_json(path), ([], {}))

    def test_format_name_is_case_insensitive(self):
        path = self.dir / "traces.json"
        export_traces(TRACES, path, format="JSON")
        traces, _ = load_traces(path, format="Json")
        self.assertEqual(traces, TRACES)


class TestFormatSelection(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_unsupported_export_format_raises(self):
        with self.assertRaises(ValueError):
            export_traces(TRACES, self.dir / "traces.csv", format="csv")
        self.assertFalse((self.dir / "traces.csv").exists())

    def test_unsupported_load_format_raises(self):
        path = self.dir / "traces.jsonl"
        export_traces(TRACES, path)
        with self.assertRaises(ValueError):
            load_traces(path, format="csv")

    def test_explicit_format_overrides_extension(self):
        path = self.dir / "traces.log"
        export_traces(TRACES, path, format="json")
        traces, _ = load_traces(path, format="json")
        self.assertEqual(traces, TRACES)

    def test_content_sniffing_detects_json_export(self):
        path = self.dir / "traces.out"
        export_traces(TRACES, path, format="json", metadata={"run": "x"})
        traces, metadata = load_traces(path)
        self.assertEqual(traces, TRACES)
        self.assertEqual(metadata["run"], "x")

    def test_content_sniffing_detects_multi_record_jsonl(self):
        path = self.dir / "traces.out"
        export_traces(TRACES, path, format="jsonl")
        self.assertEqual(load_traces(path), TRACES)

    def test_content_sniffing_defaults_to_jsonl(self):
        path = self.dir / "traces.out"
        path.write_text("\n")
        self.assertEqual(load_traces(path), [])


class TestHdf5Unavailable(unittest.TestCase):
    """Runs whether or not h5py is installed or already imported."""

    def test_hdf5_export_and_load_without_h5py_raise_import_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "traces.h5"
            # A None entry in sys.modules makes `import h5py` raise ImportError
            with patch.dict(sys.modules, {"h5py": None}):
                with self.assertRaises(ImportError):
                    export_traces(TRACES, path, format="hdf5")
                self.assertFalse(path.exists())
                path.write_bytes(b"\x89HDF\r\n\x1a\n")
                with self.assertRaises(ImportError):
                    load_traces(path)


@unittest.skipUnless(H5PY_AVAILABLE, "h5py is not installed")
class TestHdf5RoundTrip(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_trace_fields_round_trip(self):
        path = self.dir / "traces.h5"
        export_traces([_Trace(t) for t in TRACES], path, format="hdf5", metadata={"run": "x"})
        traces, metadata = load_traces(path)

        self.assertEqual(len(traces), 2)
        first, second = traces
        self.assertEqual(first["iteration"], 1)
        self.assertEqual(first["child_id"], "c-1")
        self.assertEqual(first["child_metrics"], {"combined_score": 0.5, "valid": True})
        self.assertEqual(first["tags"], ["mutation", "diff"])
        # None values are dropped rather than stored
        self.assertNotIn("llm_response", first)
        self.assertEqual(second["code"], "print('héllo, 世界 ✓')\n")
        # Plain strings that look like JSON stay strings (#585)
        self.assertEqual(second["summary"], '{"looks": "like json"}')
        self.assertEqual(metadata["run"], "x")
        self.assertEqual(metadata["total_traces"], 2)

    def test_numeric_lists_round_trip(self):
        path = self.dir / "traces.h5"
        export_traces([{"scores": [0.1, 0.2, 0.3]}], path, format="hdf5")
        traces, _ = load_traces(path)
        self.assertEqual(traces[0]["scores"], [0.1, 0.2, 0.3])

    def test_empty_export_round_trips(self):
        path = self.dir / "traces.h5"
        export_traces([], path, format="hdf5")
        traces, metadata = load_traces(path)
        self.assertEqual(traces, [])
        self.assertEqual(metadata["total_traces"], 0)

    def test_content_sniffing_detects_hdf5(self):
        path = self.dir / "traces.bin"
        export_traces(TRACES, path, format="hdf5")
        traces, _ = load_traces(path)
        self.assertEqual(len(traces), 2)


if __name__ == "__main__":
    unittest.main()
