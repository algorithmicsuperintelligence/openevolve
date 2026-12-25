"""
HDF5 trace export must load plain strings back as strings, even when they
start with "{" or "[" (issue #585), and still decode real JSON payloads.
"""

import json
import tempfile
import unittest
from pathlib import Path

try:
    import h5py  # noqa: F401

    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False

from openevolve.utils.trace_export_utils import export_traces_hdf5, load_traces_hdf5


@unittest.skipUnless(HAS_H5PY, "h5py not installed")
class TestHDF5TraceStrings(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "traces.h5"

    def tearDown(self):
        self._tmp.cleanup()

    def _roundtrip(self, trace):
        export_traces_hdf5([trace], self.path)
        traces, _ = load_traces_hdf5(self.path)
        self.assertEqual(len(traces), 1)
        return traces[0]

    def test_json_looking_strings_stay_strings(self):
        trace = {
            "llm_response": '{"a": 1}',
            "code": "[1, 2, 3]",
            "prompt": "{not json",
        }
        loaded = self._roundtrip(trace)
        self.assertEqual(loaded["llm_response"], '{"a": 1}')
        self.assertEqual(loaded["code"], "[1, 2, 3]")
        self.assertEqual(loaded["prompt"], "{not json")

    def test_dicts_and_mixed_lists_still_decode(self):
        trace = {
            "metrics": {"score": 0.5, "nested": {"x": 1}},
            "mixed": [1, "two", {"three": 3}],
            "name": "plain",
        }
        loaded = self._roundtrip(trace)
        self.assertEqual(loaded["metrics"], {"score": 0.5, "nested": {"x": 1}})
        self.assertEqual(loaded["mixed"], [1, "two", {"three": 3}])
        self.assertEqual(loaded["name"], "plain")
        self.assertNotIn("__json_encoded_keys__", loaded)

    def test_files_without_key_list_keep_legacy_decoding(self):
        import h5py

        with h5py.File(self.path, "w") as f:
            group = f.create_group("traces").create_group("trace_000000")
            group.attrs["metrics"] = json.dumps({"score": 1.0})
            group.attrs["note"] = "{broken"
        traces, _ = load_traces_hdf5(self.path)
        self.assertEqual(traces[0]["metrics"], {"score": 1.0})
        self.assertEqual(traces[0]["note"], "{broken")


if __name__ == "__main__":
    unittest.main()
