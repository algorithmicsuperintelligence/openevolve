"""Tests for llm.structured_output: diff replies as a parsed object instead of SEARCH/REPLACE text"""

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

try:
    import httpx
except ImportError:
    import httpx2 as httpx
import openai
from test_diff_format_validation_worker import MODEL, USAGE, _WorkerTestBase

from openevolve import process_parallel as process_parallel_module
from openevolve.config import Config, LLMModelConfig, PromptConfig
from openevolve.llm.ensemble import LLMEnsemble
from openevolve.llm.openai import OpenAILLM
from openevolve.llm.structured import CodeEdit, EditReply, EditReplyWithChangesDescription
from openevolve.prompt.sampler import PromptSampler

REPLY = EditReply(explanation="bump x", edits=[CodeEdit(search="x = 1", replace="x = 2")])
REPLY_JSON = REPLY.model_dump_json()
USAGE_CHAT = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}


def _config_dict(**llm):
    return {"llm": {"primary_model": "test-model", **llm}}


class TestStructuredOutputConfig(unittest.TestCase):
    def test_off_by_default(self):
        config = Config.from_dict(_config_dict())
        self.assertFalse(config.llm.structured_output)
        self.assertFalse(config.llm.models[0].structured_output)

    def test_top_level_value_reaches_every_model(self):
        config = Config.from_dict(_config_dict(structured_output=True))
        self.assertTrue(config.llm.models[0].structured_output)
        self.assertTrue(config.llm.evaluator_models[0].structured_output)

    def test_model_may_override_it(self):
        config = Config.from_dict(
            {
                "llm": {
                    "structured_output": True,
                    "models": [{"name": "a"}, {"name": "b", "structured_output": False}],
                }
            }
        )
        self.assertEqual([m.structured_output for m in config.llm.models], [True, False])

    def test_requires_diff_based_evolution(self):
        with self.assertRaisesRegex(ValueError, "structured_output=true requires"):
            Config.from_dict(
                {**_config_dict(structured_output=True), "diff_based_evolution": False}
            )

    def test_requires_no_full_rewrites(self):
        with self.assertRaisesRegex(ValueError, "full_rewrite_probability=0"):
            Config.from_dict(
                {**_config_dict(structured_output=True), "full_rewrite_probability": 0.2}
            )

    def test_a_model_with_it_off_allows_full_rewrites(self):
        config = Config.from_dict(
            {**_config_dict(structured_output=False), "full_rewrite_probability": 0.2}
        )
        self.assertEqual(config.full_rewrite_probability, 0.2)

    def test_other_provider_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "needs the OpenAI provider.*'claude_code'"):
            Config.from_dict(_config_dict(structured_output=True, provider="claude_code"))

    def test_manual_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "manual_mode"):
            Config.from_dict(_config_dict(structured_output=True, manual_mode=True))

    def test_worker_config_keeps_it(self):
        config = Config.from_dict(_config_dict(structured_output=True))
        llm = config.to_dict()["llm"]
        self.assertTrue(LLMModelConfig(**llm["models"][0]).structured_output)


class TestStructuredOutputPrompts(unittest.TestCase):
    def _prompt(self, structured_output, **prompt_config):
        sampler = PromptSampler(PromptConfig(**prompt_config))
        return sampler.build_prompt(
            current_program="x = 1",
            program_metrics={"combined_score": 0.5},
            current_changes_description="1. Start",
            structured_output=structured_output,
        )

    def test_diff_user_asks_for_edits_not_search_replace(self):
        prompt = self._prompt(True)
        self.assertNotIn("SEARCH", prompt["user"])
        self.assertIn("`search` must be lines copied", prompt["user"])

    def test_text_replies_keep_search_replace(self):
        self.assertIn("SEARCH/REPLACE", self._prompt(False)["user"])

    def test_changes_description_mode_asks_for_the_field(self):
        prompt = self._prompt(True, programs_as_changes_description=True)
        for message in prompt.values():
            self.assertNotIn("SEARCH", message)
        self.assertIn('"changes_description" field', prompt["system"])
        self.assertIn("`changes_description` field MUST hold this whole", prompt["user"])
        self.assertIn("1. Start", prompt["user"])

    def test_changes_description_text_mode_is_unchanged(self):
        prompt = self._prompt(False, programs_as_changes_description=True)
        self.assertIn("SEARCH & REPLACE blocks", prompt["system"])
        self.assertIn("MUST be updated using SEARCH/REPLACE diffs", prompt["user"])

    def test_custom_changes_description_system_message_is_kept(self):
        prompt = self._prompt(
            True,
            programs_as_changes_description=True,
            system_message_changes_description="Custom rule",
        )
        self.assertIn("Custom rule", prompt["system"])


class TestStructuredOutputWorker(_WorkerTestBase):
    """The worker applies a parsed reply's edits and description with the text path's rules"""

    def _run(self, reply, llm_error=None):
        self.llm_response = None if reply is None else reply.model_dump_json()
        llm = MagicMock()
        llm.generate_structured_with_context = AsyncMock(return_value=reply, side_effect=llm_error)
        llm.generate_with_context = AsyncMock()
        llm.last_usage = USAGE
        llm.last_model = MODEL
        llm.sample_index.return_value = 1
        llm.models_cfg = [
            LLMModelConfig(name="text-model"),
            LLMModelConfig(name=MODEL, structured_output=True),
        ]
        self.llm = llm
        with patch.multiple(
            process_parallel_module,
            create=True,
            _worker_config=self.config,
            _worker_llm_ensemble=llm,
            _worker_prompt_sampler=self.sampler,
            _worker_evaluator=self.evaluator,
        ):
            return process_parallel_module._run_iteration_worker(3, self.snapshot, "parent", [])

    def _reply(self, *edits, **fields):
        edits = [CodeEdit(search=search, replace=replace) for search, replace in edits]
        if self.config.prompt.programs_as_changes_description:
            return EditReplyWithChangesDescription(explanation="why", edits=edits, **fields)
        return EditReply(explanation="why", edits=edits)

    def _use_changes_description(self):
        self.config.prompt.programs_as_changes_description = True
        self.snapshot["programs"]["parent"]["changes_description"] = "1. Old"

    def test_edits_are_applied_and_evaluated(self):
        result = self._run(self._reply(("x = 1", "x = 2")))
        self.assertIsNone(result.error)
        self.assertEqual(self.evaluated_code(), "x = 2\ny = 1")
        self.assertEqual(result.llm_response, self.llm_response)
        self.assertEqual(json.loads(result.llm_response)["edits"][0]["replace"], "x = 2")
        self.assertEqual(self.sampler.build_prompt.call_args.kwargs["structured_output"], True)
        kwargs = self.llm.generate_structured_with_context.call_args.kwargs
        self.assertIs(kwargs["output_type"], EditReply)
        self.assertEqual(kwargs["model_index"], 1)
        self.llm.generate_with_context.assert_not_called()

    def test_model_with_it_off_gets_a_text_prompt(self):
        self.llm_response = "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n"
        llm = MagicMock()
        llm.generate_with_context = AsyncMock(return_value=self.llm_response)
        llm.last_usage = USAGE
        llm.sample_index.return_value = 0
        llm.models_cfg = [LLMModelConfig(name="text-model")]
        with patch.multiple(
            process_parallel_module,
            create=True,
            _worker_config=self.config,
            _worker_llm_ensemble=llm,
            _worker_prompt_sampler=self.sampler,
            _worker_evaluator=self.evaluator,
        ):
            result = process_parallel_module._run_iteration_worker(3, self.snapshot, "parent", [])
        self.assertIsNone(result.error)
        self.assertFalse(self.sampler.build_prompt.call_args.kwargs["structured_output"])
        self.assertEqual(llm.generate_with_context.call_args.kwargs["model_index"], 0)
        llm.generate_structured_with_context.assert_not_called()

    def test_edits_ending_in_a_newline_are_applied(self):
        # A model ends its edits with a newline or CRLF as often as not; the edits are
        # normalized as the text path's blocks are, so they still match line-wise
        result = self._run(self._reply(("x = 1\n", "x = 2\r\n"), ("y = 1\n", "y = 3\n")))
        self.assertIsNone(result.error)
        self.assertEqual(self.evaluated_code(), "x = 2\ny = 3")

    def test_no_edits_is_rejected(self):
        self.assert_rejected(self._run(self._reply()), "No valid diffs found in response")

    def test_no_matching_edit_is_rejected(self):
        result = self._run(self._reply(("z = 1", "z = 2")))
        self.assert_rejected(result, "None of the 1 SEARCH block(s) matched")

    def test_edit_that_changes_nothing_is_rejected(self):
        result = self._run(self._reply(("x = 1", "x = 1")))
        self.assert_rejected(result, "Diff did not change the parent program")

    def test_llm_error_is_rejected(self):
        result = self._run(None, llm_error=ValueError("test-model refused the request: no"))
        self.assertIn("LLM generation failed: test-model refused the request", result.error)
        self.assertIsNone(result.llm_response)
        self.evaluator.evaluate_program.assert_not_called()

    def test_changes_description_is_the_field(self):
        self._use_changes_description()
        reply = self._reply(("x = 1", "x = 2"), changes_description="1. Old\n2. Bump x")
        result = self._run(reply)
        self.assertIsNone(result.error)
        self.assertEqual(self.evaluated_code(), "x = 2\ny = 1")
        self.assertEqual(result.child_program_dict["changes_description"], "1. Old\n2. Bump x")
        kwargs = self.llm.generate_structured_with_context.call_args.kwargs
        self.assertIs(kwargs["output_type"], EditReplyWithChangesDescription)

    def test_unchanged_changes_description_is_rejected(self):
        self._use_changes_description()
        result = self._run(self._reply(("x = 1", "x = 2"), changes_description="1. Old  "))
        self.assert_rejected(result, "changes_description was not updated or empty")

    def test_empty_changes_description_is_rejected(self):
        self._use_changes_description()
        result = self._run(self._reply(("x = 1", "x = 2"), changes_description=" \n"))
        self.assert_rejected(result, "changes_description was not updated or empty")


def _make_llm(api_type, handler, **overrides):
    """An OpenAILLM whose real SDK client sends its requests to `handler`"""
    values = {
        "name": "test-model",
        "system_message": "system",
        "temperature": 0.7,
        "max_tokens": 100,
        "timeout": 60,
        "retries": 0,
        "retry_delay": 0,
        "api_base": "https://example.com/v1",
        "api_key": "test-key",
        "api_type": api_type,
    }
    values.update(overrides)
    llm = OpenAILLM(LLMModelConfig(**values))
    llm.client = openai.AsyncOpenAI(
        api_key="test-key",
        base_url="https://example.com/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    return llm


def _chat_completion(content=REPLY_JSON, refusal=None):
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content, "refusal": refusal},
            }
        ],
        "usage": USAGE_CHAT,
    }


def _response(content):
    return {
        "id": "resp_test",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "test-model",
        "output": [
            {
                "id": "msg_test",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [content],
            }
        ],
        "usage": {
            "input_tokens": 11,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 7,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 18,
        },
    }


class _Endpoint:
    """Answers every request with `body` and keeps the requests"""

    def __init__(self, body):
        self.body = body
        self.requests = []

    def __call__(self, request):
        self.requests.append(json.loads(request.content))
        return httpx.Response(200, json=self.body)


def _generate(llm, output_type=EditReply):
    async def run():
        try:
            return await llm.generate_structured_with_context(
                "system", [{"role": "user", "content": "hi"}], output_type
            )
        finally:
            await llm.client.close()

    return asyncio.run(run())


class TestStructuredOutputOpenAI(unittest.TestCase):
    def test_chat_completions_reply_is_parsed(self):
        endpoint = _Endpoint(_chat_completion())
        reply = _generate(_make_llm("chat_completions", endpoint))
        self.assertEqual(reply, REPLY)
        request = endpoint.requests[0]
        self.assertEqual(request["response_format"]["type"], "json_schema")
        self.assertEqual(request["response_format"]["json_schema"]["name"], "EditReply")
        self.assertEqual(request["messages"][0], {"role": "system", "content": "system"})
        self.assertEqual(request["max_tokens"], 100)

    def test_chat_completions_usage_is_recorded(self):
        llm = _make_llm("chat_completions", _Endpoint(_chat_completion()))
        _generate(llm)
        self.assertEqual(llm.last_usage["total_tokens"], 18)

    def test_chat_completions_refusal_raises(self):
        endpoint = _Endpoint(_chat_completion(content=None, refusal="I can't help with that."))
        with self.assertRaisesRegex(ValueError, "refused the request: I can't help"):
            _generate(_make_llm("chat_completions", endpoint))

    def test_chat_completions_invalid_reply_raises(self):
        endpoint = _Endpoint(_chat_completion(content='{"explanation": "no edits field"}'))
        with self.assertRaises(ValueError):
            _generate(_make_llm("chat_completions", endpoint))

    def test_responses_reply_is_parsed(self):
        endpoint = _Endpoint(
            _response({"type": "output_text", "text": REPLY_JSON, "annotations": []})
        )
        reply = _generate(_make_llm("responses", endpoint))
        self.assertEqual(reply, REPLY)
        request = endpoint.requests[0]
        self.assertEqual(request["text"]["format"]["type"], "json_schema")
        self.assertEqual(request["text"]["format"]["name"], "EditReply")
        self.assertEqual(request["instructions"], "system")
        self.assertIs(request["stream"], False)

    def test_responses_refusal_raises(self):
        endpoint = _Endpoint(_response({"type": "refusal", "refusal": "I can't help with that."}))
        with self.assertRaisesRegex(ValueError, "refused the request: I can't help"):
            _generate(_make_llm("responses", endpoint))

    def test_failed_attempt_is_retried(self):
        replies = iter([_chat_completion(content="not json"), _chat_completion()])

        def handler(request):
            return httpx.Response(200, json=next(replies))

        llm = _make_llm("chat_completions", handler, retries=1)
        with self.assertLogs("openevolve.llm.openai", level="WARNING"):
            self.assertEqual(_generate(llm), REPLY)

    def test_manual_mode_is_rejected(self):
        llm = _make_llm("chat_completions", _Endpoint(_chat_completion()))
        llm.manual_mode = True
        with self.assertRaisesRegex(ValueError, "manual mode"):
            _generate(llm)


class TestStructuredOutputEnsemble(unittest.TestCase):
    def test_uses_the_given_model_and_the_iteration_seed(self):
        endpoints = [_Endpoint(_chat_completion()), _Endpoint(_chat_completion())]
        configs = [
            LLMModelConfig(name=name, weight=0.5, random_seed=7, api_key="k") for name in ("a", "b")
        ]
        ensemble = LLMEnsemble(configs)
        ensemble.models = [
            _make_llm("chat_completions", endpoint, name=cfg.name, random_seed=7)
            for endpoint, cfg in zip(endpoints, configs)
        ]
        ensemble.reseed(3)

        async def run():
            try:
                return await ensemble.generate_structured_with_context(
                    "system", [{"role": "user", "content": "hi"}], EditReply, model_index=1
                )
            finally:
                for model in ensemble.models:
                    await model.client.close()

        self.assertEqual(asyncio.run(run()), REPLY)
        self.assertEqual(endpoints[0].requests, [])
        expected_seed = ensemble._request_kwargs(1, {})["seed"]
        self.assertEqual(endpoints[1].requests[0]["seed"], expected_seed)
        self.assertEqual(ensemble.take_usage()["calls"], 1)


if __name__ == "__main__":
    unittest.main()
