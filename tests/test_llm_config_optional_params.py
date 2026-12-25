"""
Tests for optional LLM parameters (temperature, top_p).
Ensures Anthropic model compatibility where both params cannot be specified together.
"""

import asyncio
import os
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

from openevolve import process_parallel
from openevolve.config import Config, LLMConfig, LLMModelConfig, load_config
from openevolve.database import ProgramDatabase
from openevolve.llm.ensemble import LLMEnsemble
from openevolve.process_parallel import ProcessParallelController

# Worker globals set by _worker_init; restored after each use
_WORKER_GLOBALS = (
    "_worker_config",
    "_worker_evaluation_file",
    "_worker_evaluator",
    "_worker_llm_ensemble",
    "_worker_prompt_sampler",
    "_worker_event_loop",
    "_worker_embedding_client",
    "_worker_novelty_llm",
)


class TestOptionalTemperatureTopP(unittest.TestCase):
    """Tests for optional temperature and top_p parameters"""

    def test_llm_config_temperature_default(self):
        """Test that temperature defaults to 0.7 in LLMConfig"""
        config = LLMConfig()
        self.assertEqual(config.temperature, 0.7)

    def test_llm_config_top_p_default_is_none(self):
        """Test that top_p defaults to None in LLMConfig (for Anthropic compatibility)"""
        config = LLMConfig()
        self.assertIsNone(config.top_p)

    def test_model_config_temperature_none_by_default(self):
        """Test that LLMModelConfig temperature is None by default"""
        config = LLMModelConfig()
        self.assertIsNone(config.temperature)

    def test_model_config_top_p_none_by_default(self):
        """Test that LLMModelConfig top_p is None by default"""
        config = LLMModelConfig()
        self.assertIsNone(config.top_p)

    def test_type_annotation_allows_none(self):
        """Test that temperature and top_p can be set to None"""
        config = LLMModelConfig(temperature=None, top_p=None)
        self.assertIsNone(config.temperature)
        self.assertIsNone(config.top_p)

    def test_type_annotation_allows_float(self):
        """Test that temperature and top_p can be set to float values"""
        config = LLMModelConfig(temperature=0.5, top_p=0.9)
        self.assertEqual(config.temperature, 0.5)
        self.assertEqual(config.top_p, 0.9)


class TestConfigFromDictWithOptionalParams(unittest.TestCase):
    """Tests for loading config with optional temperature/top_p from dict"""

    def test_config_with_null_temperature(self):
        """Test loading config with null temperature keeps it unset"""
        config_dict = {
            "llm": {
                "primary_model": "claude-sonnet",
                "api_base": "https://api.anthropic.com/v1",
                "temperature": None,
            }
        }
        config = Config.from_dict(config_dict)
        self.assertIsNone(config.llm.temperature)

    def test_config_with_null_top_p(self):
        """Test loading config with null top_p"""
        config_dict = {
            "llm": {
                "primary_model": "gpt-4",
                "top_p": None,
            }
        }
        config = Config.from_dict(config_dict)
        self.assertIsNone(config.llm.top_p)

    def test_config_with_only_temperature(self):
        """Test config with only temperature set (typical for Anthropic)"""
        config_dict = {
            "llm": {
                "primary_model": "claude-sonnet",
                "temperature": 0.9,
            }
        }
        config = Config.from_dict(config_dict)
        self.assertEqual(config.llm.temperature, 0.9)
        self.assertIsNone(config.llm.top_p)

    def test_config_with_only_top_p(self):
        """Test config with only top_p set"""
        config_dict = {
            "llm": {
                "primary_model": "gpt-4",
                "temperature": None,
                "top_p": 0.95,
            }
        }
        config = Config.from_dict(config_dict)
        self.assertEqual(config.llm.top_p, 0.95)

    def test_config_with_both_params(self):
        """Test config with both temperature and top_p set (OpenAI compatible)"""
        config_dict = {
            "llm": {
                "primary_model": "gpt-4",
                "temperature": 0.8,
                "top_p": 0.9,
            }
        }
        config = Config.from_dict(config_dict)
        self.assertEqual(config.llm.temperature, 0.8)
        self.assertEqual(config.llm.top_p, 0.9)

    def test_model_objects_in_the_dict_inherit_temperature(self):
        """Test that from_dict also takes LLMModelConfig objects"""
        config = Config.from_dict({"llm": {"models": [LLMModelConfig(name="gpt-4")]}})
        self.assertEqual(config.llm.models[0].temperature, 0.7)

    def test_models_inherit_optional_params(self):
        """Test that models inherit temperature/top_p from parent config"""
        config_dict = {
            "llm": {
                "primary_model": "gpt-4",
                "temperature": 0.5,
                "top_p": None,
            }
        }
        config = Config.from_dict(config_dict)
        # Check that models inherited the temperature
        for model in config.llm.models:
            self.assertEqual(model.temperature, 0.5)


class TestNullTemperatureIsNotSent(unittest.TestCase):
    """`temperature: null` leaves the field out of the requests that a worker sends"""

    def _load(self, llm_yaml):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.yaml")
            with open(path, "w", encoding="utf-8") as f:
                f.write("llm:\n  api_key: test\n" + llm_yaml)
            return load_config(path)

    def _sent(self, config, **kwargs):
        """The temperature in the request of each model, for evolution and for evaluation"""
        controller = ProcessParallelController(
            config, "evaluator.py", ProgramDatabase(config.database)
        )
        with patch.multiple(process_parallel, create=True, **dict.fromkeys(_WORKER_GLOBALS)):
            process_parallel._worker_init(
                controller._serialize_config(config), "evaluator.py", None
            )
            llm = process_parallel._worker_config.llm

        response = Mock(choices=[Mock(message=Mock(content="ok"))], usage=None)
        sent = []
        for models in (llm.models, llm.evaluator_models):
            with patch("openai.AsyncOpenAI") as client:
                create = client.return_value.chat.completions.create = AsyncMock(
                    return_value=response
                )
                for model in LLMEnsemble(models).models:
                    asyncio.run(model.generate("hi", **kwargs))
            requests = [call.kwargs for call in create.await_args_list]
            sent.append({r["model"]: r.get("temperature", "not sent") for r in requests})
        return tuple(sent)

    def test_for_all_models(self):
        config = self._load("  primary_model: a\n  secondary_model: b\n  temperature: null\n")
        expected = {"a": "not sent", "b": "not sent"}
        self.assertEqual(self._sent(config), (expected, expected))

    def test_for_one_model(self):
        """The others keep their own temperature, or the shared one"""
        config = self._load(
            "  temperature: 0.8\n"
            "  models:\n"
            "    - {name: a, temperature: null}\n"
            "    - {name: b, temperature: 0}\n"
            "    - {name: c}\n"
        )
        expected = {"a": "not sent", "b": 0, "c": 0.8}
        self.assertEqual(self._sent(config), (expected, expected))
        self.assertEqual(config.llm.models[0].system_message, config.prompt.system_message)

    def test_one_model_can_still_be_overridden(self):
        config = self._load("  models: [{name: a, temperature: null}]\n")
        config.llm.update_model_params({"temperature": 0.4}, overwrite=True)
        self.assertEqual(self._sent(config), ({"a": 0.4}, {"a": 0.4}))
        self.assertEqual(self._sent(config, temperature=0.2), ({"a": 0.2}, {"a": 0.2}))

    def test_for_an_evaluator_model(self):
        config = self._load(
            "  models: [{name: a}]\n  evaluator_models: [{name: b, temperature: null}]\n"
        )
        self.assertEqual(self._sent(config), ({"a": 0.7}, {"b": "not sent"}))

    def test_model_can_set_its_own_when_the_shared_one_is_null(self):
        config = self._load(
            "  temperature: null\n  models: [{name: a}, {name: b, temperature: 1}]\n"
        )
        expected = {"a": "not sent", "b": 1}
        self.assertEqual(self._sent(config), (expected, expected))


if __name__ == "__main__":
    unittest.main()
