"""
Example configs that call Anthropic's OpenAI-compatible endpoint must use
models that are still served and sampling settings those models accept.
"""

import os
import unittest
from pathlib import Path

from openevolve.config import load_config

REPO_ROOT = Path(__file__).resolve().parent.parent

# Model IDs Anthropic has retired or scheduled for retirement.
RETIRED_MODEL_IDS = {
    "claude-sonnet-4-5-20250929",
    "claude-opus-4-5-20251101",
}


def _anthropic_configs():
    for path in sorted((REPO_ROOT / "examples").rglob("*.yaml")):
        if "api.anthropic.com" in path.read_text(encoding="utf-8"):
            yield path


class TestAnthropicExampleConfigs(unittest.TestCase):
    def setUp(self):
        self._saved_key = os.environ.get("ANTHROPIC_API_KEY")
        os.environ["ANTHROPIC_API_KEY"] = "test"

    def tearDown(self):
        if self._saved_key is None:
            os.environ.pop("ANTHROPIC_API_KEY", None)
        else:
            os.environ["ANTHROPIC_API_KEY"] = self._saved_key

    def test_configs_found(self):
        self.assertTrue(list(_anthropic_configs()), "expected at least one Anthropic config")

    def test_no_retired_models_and_accepted_temperature(self):
        for path in _anthropic_configs():
            with self.subTest(config=str(path.relative_to(REPO_ROOT))):
                config = load_config(str(path))
                self.assertTrue(config.llm.models)
                for model in config.llm.models:
                    self.assertNotIn(model.name, RETIRED_MODEL_IDS)
                    # Claude 4.7 and later reject temperature below 1 and any
                    # top_p other than the default on this endpoint.
                    self.assertGreaterEqual(model.temperature, 1.0)
                    self.assertIsNone(model.top_p)


if __name__ == "__main__":
    unittest.main()
