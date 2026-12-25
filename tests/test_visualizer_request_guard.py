"""The visualizer refuses requests another web page could make on the user's behalf.

In manual mode an answer posted to the visualizer becomes the "LLM response",
and so code the evaluator runs. A page on another site must not be able to
post one (cross-site form POST), or read tasks through a hostname it points at
127.0.0.1 (DNS rebinding). Run data shown in the UI must be escaped, not
rendered as HTML.
"""

import json
import os
import re
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import flask
except ImportError:  # pragma: no cover - visualizer extras not installed
    flask = None

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
VISUALIZER = SCRIPTS / "visualizer.py"
STATIC_JS = SCRIPTS / "static" / "js"


@unittest.skipIf(flask is None, "flask is not installed")
class TestVisualizerRequestGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
            cls.ns = runpy.run_path(str(VISUALIZER))
        cls.app = cls.ns["app"]
        cls.app.config["TESTING"] = True

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_root = Path(tmp.name)
        dirname = runpy.run_path(str(SCRIPTS / "manual.py"))["QUEUE_DIRNAME"]
        self.qdir = self.run_root / dirname
        self.qdir.mkdir()
        (self.qdir / "task1.json").write_text(
            json.dumps({"id": "task1", "created_at": "now", "model": "m", "display_prompt": "p"}),
            encoding="utf-8",
        )
        env = patch.dict(os.environ, {"EVOLVE_OUTPUT": str(self.run_root)})
        env.start()
        self.addCleanup(env.stop)
        self.app.config["LOOPBACK_ONLY"] = True
        self.client = self.app.test_client()

    def _answer(self, base_url="http://127.0.0.1:8080", **headers):
        return self.client.post(
            "/manual/api/tasks/task1/answer",
            data={"answer": "print('hi')"},
            base_url=base_url,
            headers=headers,
        )

    def _answered(self):
        return (self.qdir / "task1.answer.json").exists()

    def test_same_origin_answer_is_accepted(self):
        response = self._answer(Origin="http://127.0.0.1:8080", **{"Sec-Fetch-Site": "same-origin"})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(self._answered())

    def test_answer_without_browser_headers_is_accepted(self):
        # curl and scripts send neither Origin nor Sec-Fetch-Site
        self.assertEqual(self._answer().status_code, 200)
        self.assertTrue(self._answered())

    def test_cross_site_answer_is_refused(self):
        response = self._answer(**{"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(response.status_code, 403)
        self.assertFalse(self._answered())

    def test_foreign_origin_answer_is_refused(self):
        # Older browsers send Origin but not Sec-Fetch-Site
        response = self._answer(Origin="http://evil.example")
        self.assertEqual(response.status_code, 403)
        self.assertFalse(self._answered())

    def test_rebound_hostname_is_refused_on_loopback(self):
        response = self.client.get("/manual/api/tasks", base_url="http://evil.example:8080")
        self.assertEqual(response.status_code, 403)
        response = self._answer(base_url="http://evil.example:8080")
        self.assertEqual(response.status_code, 403)
        self.assertFalse(self._answered())

    def test_loopback_hostnames_are_allowed(self):
        for base in ("http://127.0.0.1:8080", "http://localhost:8080", "http://[::1]:8080"):
            with self.subTest(base=base):
                self.assertEqual(
                    self.client.get("/manual/api/tasks", base_url=base).status_code, 200
                )

    def test_other_hostnames_allowed_when_bound_to_a_public_address(self):
        self.app.config["LOOPBACK_ONLY"] = False
        response = self.client.get("/manual/api/tasks", base_url="http://10.0.0.5:8080")
        self.assertEqual(response.status_code, 200)

    def test_main_sets_loopback_mode_from_host(self):
        is_loopback = self.ns["_is_loopback"]
        for host in ("127.0.0.1", "localhost", "::1", "[::1]:8080", "LOCALHOST:80"):
            self.assertTrue(is_loopback(host), host)
        for host in ("0.0.0.0", "10.0.0.5", "evil.example", "127.0.0.1.evil.example"):
            self.assertFalse(is_loopback(host), host)


@unittest.skipIf(flask is None, "flask is not installed")
class TestManualTaskIds(unittest.TestCase):
    """Task ids name files in the queue directory and must not reach outside it."""

    @classmethod
    def setUpClass(cls):
        cls.manual = runpy.run_path(str(SCRIPTS / "manual.py"))

    def test_uuid_task_ids_are_valid(self):
        self.assertTrue(self.manual["_valid_task_id"]("0b8f6a1e-2c3d-4e5f-8a9b-0c1d2e3f4a5b"))

    def test_path_like_task_ids_are_rejected(self):
        for bad in ("..", ".hidden", "..\\..\\secret", "a/b", "", "a" * 200, "x.json"):
            with self.subTest(task_id=bad):
                self.assertFalse(self.manual["_valid_task_id"](bad))

    def test_read_and_write_refuse_invalid_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            qdir = Path(tmp) / "queue"
            qdir.mkdir()
            (Path(tmp) / "outside.json").write_text("{}", encoding="utf-8")
            self.assertIsNone(self.manual["_read_task"](qdir, "..\\outside"))
            with self.assertRaises(ValueError):
                self.manual["_write_answer"](qdir, "..\\outside", "code")
            self.assertEqual(list(qdir.iterdir()), [])


class TestVisualizerEscapesRunData(unittest.TestCase):
    """Run data (LLM responses, prompts, metric names) must not be inserted as raw HTML."""

    def _source(self, name):
        return (STATIC_JS / name).read_text(encoding="utf-8")

    def test_prompts_are_escaped(self):
        sidebar = self._source("sidebar.js")
        self.assertIn("import { escapeHtml } from './escape.js';", sidebar)
        self.assertIn("${escapeHtml(promptVal ?? '')}", sidebar)
        self.assertNotRegex(sidebar, r"<pre[^>]*>\$\{promptVal")

    def test_metric_names_and_values_are_escaped(self):
        self.assertIn("${escapeHtml(k)}", self._source("main.js"))
        list_js = self._source("list.js")
        self.assertIn("${escapeHtml(k)}", list_js)
        self.assertIn("${escapeHtml(val)}", list_js)

    def test_manual_task_cards_are_escaped(self):
        manual = self._source("manual.js")
        self.assertIn('data-id="${escapeHtml(t.id)}"', manual)
        self.assertIn("${escapeHtml(t.model", manual)

    def test_metric_keyed_maps_have_no_prototype(self):
        # A metric named "__proto__" must not reach Object.prototype
        self.assertIn("let metricMinMax = Object.create(null);", self._source("main.js"))
        self.assertNotIn("metricMinMax = {};", self._source("main.js"))

    def test_no_raw_ids_in_html(self):
        for name in ("sidebar.js", "list.js"):
            source = self._source(name)
            raw = re.findall(r">\$\{(?:d|node|child|clone)\.(?:id|parent_id)\b", source)
            self.assertEqual(raw, [], name)


if __name__ == "__main__":
    unittest.main()
