"""
Regression tests for the OpenAI-compatible client (openevolve/llm/openai.py).

No network: the AsyncOpenAI client is patched and chat.completions.create /
responses.create are replaced with AsyncMocks. Retry delays and manual-mode
polling are short-circuited so the whole module runs in well under a second.
"""

import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from openevolve.llm import openai as openai_module
from openevolve.llm.openai import OpenAILLM, _build_display_prompt

_LOGGER = openai_module.logger
_saved_level = None


def setUpModule():
    # Retry and fallback paths log by design; keep test output readable.
    # assertLogs still works because it sets its own level while active.
    global _saved_level
    _saved_level = _LOGGER.level
    _LOGGER.setLevel("CRITICAL")


def tearDownModule():
    _LOGGER.setLevel(_saved_level)


def _cfg(**overrides):
    values = dict(
        name="gpt-4o-mini",
        system_message="system prompt",
        temperature=0.7,
        top_p=None,
        max_tokens=256,
        timeout=60,
        retries=0,
        retry_delay=0,
        api_base="https://api.openai.com/v1",
        api_key="test",
        random_seed=None,
        reasoning_effort=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _make_llm(**overrides):
    with patch("openai.AsyncOpenAI"):
        return OpenAILLM(_cfg(**overrides))


def _response(content="hello", finish_reason="stop", usage=True):
    response = Mock()
    response.choices = [Mock()]
    response.choices[0].message.content = content
    response.choices[0].finish_reason = finish_reason
    if usage:
        response.usage.prompt_tokens = 11
        response.usage.completion_tokens = 7
        response.usage.total_tokens = 18
    else:
        response.usage = None
    return response


def _sent_params(llm):
    create = llm.client.chat.completions.create
    create.assert_awaited()
    return create.await_args.kwargs


def _run(coro):
    return asyncio.run(coro)


class TestRequestParameters(unittest.TestCase):
    """Which parameters are sent depends on the model family and endpoint."""

    def test_standard_model_sends_sampling_parameters(self):
        llm = _make_llm(top_p=0.9, random_seed=42)
        llm.client.chat.completions.create = AsyncMock(return_value=_response())
        self.assertEqual(_run(llm.generate("hi")), "hello")
        params = _sent_params(llm)
        self.assertEqual(params["model"], "gpt-4o-mini")
        self.assertEqual(params["temperature"], 0.7)
        self.assertEqual(params["top_p"], 0.9)
        self.assertEqual(params["max_tokens"], 256)
        self.assertEqual(params["seed"], 42)
        self.assertIs(params["stream"], False)
        self.assertNotIn("max_completion_tokens", params)
        self.assertNotIn("reasoning_effort", params)
        self.assertEqual(
            params["messages"],
            [
                {"role": "system", "content": "system prompt"},
                {"role": "user", "content": "hi"},
            ],
        )

    def test_top_p_omitted_when_unset(self):
        llm = _make_llm(top_p=None)
        llm.client.chat.completions.create = AsyncMock(return_value=_response())
        _run(llm.generate("hi"))
        self.assertNotIn("top_p", _sent_params(llm))

    def test_kwargs_override_configured_values(self):
        llm = _make_llm(top_p=0.9)
        llm.client.chat.completions.create = AsyncMock(return_value=_response())
        _run(
            llm.generate_with_context(
                "sys",
                [{"role": "user", "content": "x"}],
                temperature=0.1,
                top_p=0.5,
                max_tokens=12,
                seed=7,
            )
        )
        params = _sent_params(llm)
        self.assertEqual(
            (params["temperature"], params["top_p"], params["max_tokens"], params["seed"]),
            (0.1, 0.5, 12, 7),
        )
        self.assertEqual(params["messages"][0], {"role": "system", "content": "sys"})

    def test_open_source_model_forwards_reasoning_effort(self):
        llm = _make_llm(name="qwen3-32b", api_base="http://localhost:8000/v1")
        llm.client.chat.completions.create = AsyncMock(return_value=_response())
        _run(llm.generate("hi", reasoning_effort="low"))
        params = _sent_params(llm)
        self.assertEqual(params["reasoning_effort"], "low")
        self.assertEqual(params["temperature"], 0.7)
        self.assertEqual(params["max_tokens"], 256)

    def test_reasoning_models_use_max_completion_tokens(self):
        # Detection is by model name, so it must hold for OpenAI, Azure (regional
        # hosts), and self-hosted OpenAI-compatible endpoints alike.
        endpoints = (
            "https://api.openai.com/v1",
            "https://eastus2.api.cognitive.microsoft.com/openai/v1",
            "https://my-resource.openai.azure.com/openai/v1",
            "http://localhost:8000/v1",
        )
        models = ("o1", "o1-mini", "o3", "o3-mini", "o4-mini", "gpt-5", "gpt-5-nano", "GPT-5")
        for api_base in endpoints:
            for model in models:
                with self.subTest(api_base=api_base, model=model):
                    llm = _make_llm(name=model, api_base=api_base, top_p=0.9)
                    llm.client.chat.completions.create = AsyncMock(return_value=_response())
                    _run(llm.generate("hi"))
                    params = _sent_params(llm)
                    self.assertEqual(params["max_completion_tokens"], 256)
                    for rejected in ("temperature", "top_p", "max_tokens"):
                        self.assertNotIn(rejected, params)

    def test_gpt_oss_models_are_reasoning_models(self):
        for model in ("gpt-oss-120b", "gpt-oss-20b"):
            with self.subTest(model=model):
                llm = _make_llm(name=model, api_base="http://localhost:8000/v1")
                llm.client.chat.completions.create = AsyncMock(return_value=_response())
                _run(llm.generate("hi"))
                self.assertIn("max_completion_tokens", _sent_params(llm))

    def test_provider_prefixed_reasoning_models_detected(self):
        # OpenRouter and LiteLLM style IDs carry a provider prefix
        for model in ("openai/o3-mini", "openai/gpt-5", "azure/o4-mini", "openai/gpt-oss-120b"):
            with self.subTest(model=model):
                llm = _make_llm(name=model, api_base="https://openrouter.ai/api/v1")
                llm.client.chat.completions.create = AsyncMock(return_value=_response())
                _run(llm.generate("hi"))
                params = _sent_params(llm)
                self.assertEqual(params["max_completion_tokens"], 256)
                for rejected in ("temperature", "top_p", "max_tokens"):
                    self.assertNotIn(rejected, params)

    def test_non_reasoning_lookalikes_keep_sampling_parameters(self):
        for model in (
            "gpt-4o",
            "gpt-4.1-mini",
            "llama-3-o1-distill",
            "gemini-2.5-pro",
            "openai/gpt-4o",
            "meta-llama/llama-3-o1-distill",
        ):
            with self.subTest(model=model):
                llm = _make_llm(name=model)
                llm.client.chat.completions.create = AsyncMock(return_value=_response())
                _run(llm.generate("hi"))
                params = _sent_params(llm)
                self.assertIn("temperature", params)
                self.assertNotIn("max_completion_tokens", params)

    def test_reasoning_model_effort_and_verbosity(self):
        llm = _make_llm(name="gpt-5-mini", reasoning_effort="high")
        llm.client.chat.completions.create = AsyncMock(return_value=_response())
        _run(llm.generate("hi", verbosity="low", max_tokens=99))
        params = _sent_params(llm)
        self.assertEqual(params["reasoning_effort"], "high")
        self.assertEqual(params["verbosity"], "low")
        self.assertEqual(params["max_completion_tokens"], 99)

        llm = _make_llm(name="o3")
        llm.client.chat.completions.create = AsyncMock(return_value=_response())
        _run(llm.generate("hi"))
        params = _sent_params(llm)
        self.assertNotIn("reasoning_effort", params)
        self.assertNotIn("verbosity", params)

    def test_seed_routing_per_endpoint(self):
        cases = (
            ("https://api.openai.com/v1", {"seed": 5}),
            ("https://api.mistral.ai/v1", {"extra_body": {"random_seed": 5}}),
            ("https://generativelanguage.googleapis.com/v1beta/openai/", {}),
        )
        for api_base, expected in cases:
            with self.subTest(api_base=api_base):
                llm = _make_llm(api_base=api_base, random_seed=5)
                llm.client.chat.completions.create = AsyncMock(return_value=_response())
                _run(llm.generate("hi"))
                params = _sent_params(llm)
                for key in ("seed", "extra_body"):
                    if key in expected:
                        self.assertEqual(params[key], expected[key])
                    else:
                        self.assertNotIn(key, params)

    def test_sdk_retries_disabled_so_attempts_are_not_multiplied(self):
        # generate_with_context owns retries; SDK retries underneath would turn
        # retries=3 into up to 16 HTTP calls and skip retry_delay
        for retries in (0, 3, None):
            with self.subTest(retries=retries):
                with patch("openai.AsyncOpenAI") as client_cls:
                    OpenAILLM(_cfg(retries=retries))
                self.assertEqual(client_cls.call_args.kwargs["max_retries"], 0)

    def test_invalid_api_type_rejected(self):
        with self.assertRaisesRegex(ValueError, "api_type"):
            _make_llm(api_type="completions")

    def test_client_constructed_with_endpoint_settings(self):
        with patch("openai.AsyncOpenAI") as client_cls:
            OpenAILLM(_cfg(retries=None, timeout=12, api_base="http://h/v1", api_key="k"))
        client_cls.assert_called_once_with(
            api_key="k", base_url="http://h/v1", timeout=12, max_retries=0
        )


class TestRetries(unittest.TestCase):
    """The outer retry loop: attempt count, delay between attempts, final error."""

    def test_exception_retried_then_succeeds(self):
        llm = _make_llm(retries=3, retry_delay=4)
        llm.client.chat.completions.create = AsyncMock(
            side_effect=[RuntimeError("boom"), RuntimeError("boom"), _response("ok")]
        )
        with patch("asyncio.sleep", new=AsyncMock()) as sleep:
            self.assertEqual(_run(llm.generate("hi")), "ok")
        self.assertEqual(llm.client.chat.completions.create.await_count, 3)
        self.assertEqual([c.args for c in sleep.await_args_list], [(4,), (4,)])

    def test_last_exception_raised_after_all_attempts(self):
        llm = _make_llm(retries=2, retry_delay=1)
        llm.client.chat.completions.create = AsyncMock(
            side_effect=[RuntimeError("first"), RuntimeError("second"), RuntimeError("third")]
        )
        with patch("asyncio.sleep", new=AsyncMock()) as sleep:
            with self.assertRaisesRegex(RuntimeError, "third"):
                _run(llm.generate("hi"))
        self.assertEqual(llm.client.chat.completions.create.await_count, 3)
        # No delay after the final attempt.
        self.assertEqual(sleep.await_count, 2)

    def test_zero_retries_means_one_attempt_and_no_sleep(self):
        llm = _make_llm(retries=0)
        llm.client.chat.completions.create = AsyncMock(side_effect=ValueError("bad"))
        with patch("asyncio.sleep", new=AsyncMock()) as sleep:
            with self.assertRaises(ValueError):
                _run(llm.generate("hi"))
        self.assertEqual(llm.client.chat.completions.create.await_count, 1)
        sleep.assert_not_awaited()

    def test_kwargs_override_retries_and_delay(self):
        llm = _make_llm(retries=5, retry_delay=9)
        llm.client.chat.completions.create = AsyncMock(side_effect=RuntimeError("x"))
        with patch("asyncio.sleep", new=AsyncMock()) as sleep:
            with self.assertRaises(RuntimeError):
                _run(llm.generate("hi", retries=1, retry_delay=0.25))
        self.assertEqual(llm.client.chat.completions.create.await_count, 2)
        self.assertEqual([c.args for c in sleep.await_args_list], [(0.25,)])

    def test_timeout_retried_then_raised(self):
        llm = _make_llm(retries=2, retry_delay=3, timeout=0.01)

        async def hang(**kwargs):
            await asyncio.Event().wait()

        llm.client.chat.completions.create = AsyncMock(side_effect=hang)
        with patch("asyncio.sleep", new=AsyncMock()) as sleep:
            with self.assertRaises(asyncio.TimeoutError):
                _run(llm.generate("hi"))
        self.assertEqual(llm.client.chat.completions.create.await_count, 3)
        self.assertEqual([c.args for c in sleep.await_args_list], [(3,), (3,)])

    def test_timeout_then_success(self):
        llm = _make_llm(retries=1, retry_delay=0)
        calls = []

        async def flaky(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                await asyncio.Event().wait()
            return _response("late")

        llm.client.chat.completions.create = AsyncMock(side_effect=flaky)
        with patch("asyncio.sleep", new=AsyncMock()):
            self.assertEqual(_run(llm.generate("hi", timeout=0.01)), "late")
        self.assertEqual(len(calls), 2)


class TestResponseParsing(unittest.TestCase):
    def test_token_usage_recorded(self):
        llm = _make_llm()
        llm.client.chat.completions.create = AsyncMock(return_value=_response())
        _run(llm.generate("hi"))
        self.assertEqual(
            llm.last_usage,
            {
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
                "model": "gpt-4o-mini",
                "finish_reason": "stop",
            },
        )

    def test_total_tokens_derived_when_missing(self):
        llm = _make_llm()
        response = _response()
        response.usage.total_tokens = None
        llm.client.chat.completions.create = AsyncMock(return_value=response)
        _run(llm.generate("hi"))
        self.assertEqual(llm.last_usage["total_tokens"], 18)

    def test_missing_usage_clears_previous_usage(self):
        llm = _make_llm()
        llm.client.chat.completions.create = AsyncMock(
            side_effect=[_response(), _response(usage=False)]
        )
        _run(llm.generate("hi"))
        self.assertIsNotNone(llm.last_usage)
        self.assertEqual(_run(llm.generate("hi")), "hello")
        self.assertIsNone(llm.last_usage)

    def test_none_content_returned_as_none(self):
        llm = _make_llm()
        llm.client.chat.completions.create = AsyncMock(return_value=_response(content=None))
        with self.assertLogs("openevolve.llm.openai", level="WARNING"):
            self.assertIsNone(_run(llm.generate("hi")))

    def test_empty_string_content_returned_unchanged(self):
        llm = _make_llm()
        llm.client.chat.completions.create = AsyncMock(return_value=_response(content=""))
        self.assertEqual(_run(llm.generate("hi")), "")

    def test_list_content_keeps_only_text_chunks(self):
        llm = _make_llm()
        chunks = [
            {"type": "thinking", "thinking": "hmm"},
            {"type": "text", "text": "a"},
            {"type": "text", "text": "b"},
        ]
        llm.client.chat.completions.create = AsyncMock(return_value=_response(content=chunks))
        self.assertEqual(_run(llm.generate("hi")), "ab")

    def test_list_without_text_chunks_is_an_error(self):
        llm = _make_llm()
        llm.client.chat.completions.create = AsyncMock(
            return_value=_response(content=[{"type": "thinking", "thinking": "hmm"}])
        )
        with self.assertRaisesRegex(ValueError, "no text content"):
            _run(llm.generate("hi"))

    def test_raw_string_response_is_an_error(self):
        llm = _make_llm()
        llm.client.chat.completions.create = AsyncMock(return_value="data: {...}")
        with self.assertRaisesRegex(ValueError, "raw string"):
            _run(llm.generate("hi"))

    def test_call_api_without_client(self):
        llm = _make_llm()
        llm.client = None
        with self.assertRaisesRegex(RuntimeError, "not initialized"):
            _run(llm._call_api({"model": "m", "messages": []}))


class TestResponsesApiEdges(unittest.TestCase):
    def _responses_llm(self):
        return _make_llm(api_type="responses")

    def test_missing_responses_attribute(self):
        llm = self._responses_llm()
        llm.client = SimpleNamespace()
        with self.assertRaisesRegex(RuntimeError, "client.responses"):
            _run(llm.generate("hi"))

    def test_raw_string_from_responses(self):
        llm = self._responses_llm()
        llm.client.responses.create = AsyncMock(return_value="event: x")
        with self.assertRaisesRegex(ValueError, "raw string"):
            _run(llm.generate("hi"))

    def test_responses_without_usage(self):
        llm = self._responses_llm()
        llm.last_usage = {"stale": True}
        response = SimpleNamespace(
            output_text="done", status="completed", incomplete_details=None, usage=None
        )
        llm.client.responses.create = AsyncMock(return_value=response)
        self.assertEqual(_run(llm.generate("hi")), "done")
        self.assertIsNone(llm.last_usage)


def _manual_llm(queue_dir, **overrides):
    cfg = _cfg(manual_mode=True, _manual_queue_dir=str(queue_dir), **overrides)
    with patch("openai.AsyncOpenAI") as client_cls:
        llm = OpenAILLM(cfg)
    client_cls.assert_not_called()
    return llm


def _answering_sleep(queue_dir, answers):
    """Replace the manual-mode poll sleep: each poll writes the next answer body."""
    real_sleep = asyncio.sleep
    remaining = list(answers)
    polls = []

    async def fake_sleep(delay):
        polls.append(delay)
        tasks = [p for p in Path(queue_dir).glob("*.json") if not p.name.endswith(".answer.json")]
        if remaining and tasks:
            body = remaining.pop(0)
            answer = tasks[0].with_name(tasks[0].stem + ".answer.json")
            answer.write_text(body, encoding="utf-8")
        await real_sleep(0)

    return fake_sleep, polls


class TestManualMode(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.queue = Path(self.tmp.name) / "queue"

    def test_requires_queue_dir(self):
        with self.assertRaisesRegex(ValueError, "manual_queue_dir"):
            OpenAILLM(_cfg(manual_mode=True, _manual_queue_dir=None))

    def test_truthy_non_bool_does_not_enable_manual_mode(self):
        # Only a real True enables it, so a Mock or a "yes" string cannot.
        with patch("openai.AsyncOpenAI"):
            llm = OpenAILLM(_cfg(manual_mode="yes"))
        self.assertFalse(llm.manual_mode)
        self.assertIsNotNone(llm.client)

    def test_answer_file_round_trip(self):
        llm = _manual_llm(self.queue, random_seed=3)
        self.assertTrue(self.queue.is_dir())
        self.assertIsNone(llm.client)
        fake_sleep, _ = _answering_sleep(self.queue, [json.dumps({"answer": "evolved code"})])
        with patch("asyncio.sleep", new=fake_sleep):
            result = _run(llm.generate("improve this"))
        self.assertEqual(result, "evolved code")

        (task_file,) = [p for p in self.queue.glob("*.json") if ".answer" not in p.name]
        task = json.loads(task_file.read_text(encoding="utf-8"))
        self.assertEqual(task_file.stem, task["id"])
        self.assertEqual(task["model"], "gpt-4o-mini")
        self.assertEqual(task["messages"][-1], {"role": "user", "content": "improve this"})
        self.assertIn("### SYSTEM\nsystem prompt", task["display_prompt"])
        self.assertIn("### USER\nimprove this", task["display_prompt"])
        self.assertEqual(task["meta"]["max_tokens"], 256)
        self.assertEqual(task["meta"]["temperature"], 0.7)
        self.assertIn("created_at", task)
        # No temp file is left behind by the atomic write.
        self.assertEqual(list(self.queue.glob(".*.tmp")), [])

    def test_reasoning_model_meta(self):
        llm = _manual_llm(self.queue, name="o3-mini", reasoning_effort="medium")
        fake_sleep, _ = _answering_sleep(self.queue, [json.dumps({"answer": "x"})])
        with patch("asyncio.sleep", new=fake_sleep):
            _run(llm.generate("hi"))
        (task_file,) = [p for p in self.queue.glob("*.json") if ".answer" not in p.name]
        meta = json.loads(task_file.read_text(encoding="utf-8"))["meta"]
        self.assertEqual(meta["max_completion_tokens"], 256)
        self.assertIsNone(meta["max_tokens"])
        self.assertEqual(meta["reasoning_effort"], "medium")

    def test_invalid_answer_json_is_retried(self):
        llm = _manual_llm(self.queue)
        fake_sleep, polls = _answering_sleep(
            self.queue, ["{not json", json.dumps({"answer": "fixed"})]
        )
        with patch("asyncio.sleep", new=fake_sleep):
            with self.assertLogs("openevolve.llm.openai", level="WARNING") as logs:
                self.assertEqual(_run(llm.generate("hi")), "fixed")
        self.assertTrue(any("Failed to parse answer JSON" in m for m in logs.output))
        self.assertGreaterEqual(len(polls), 2)

    def test_null_or_missing_answer_becomes_empty_string(self):
        for body in (json.dumps({"answer": None}), json.dumps({})):
            with self.subTest(body=body):
                queue = self.queue / str(abs(hash(body)))
                llm = _manual_llm(queue)
                fake_sleep, _ = _answering_sleep(queue, [body])
                with patch("asyncio.sleep", new=fake_sleep):
                    self.assertEqual(_run(llm.generate("hi")), "")

    def test_manual_mode_skips_retry_loop_and_api(self):
        llm = _manual_llm(self.queue, retries=5)
        fake_sleep, _ = _answering_sleep(self.queue, [json.dumps({"answer": "ok"})])
        with (
            patch("asyncio.sleep", new=fake_sleep),
            patch.object(OpenAILLM, "_call_api", side_effect=AssertionError("no API")),
        ):
            self.assertEqual(_run(llm.generate("hi")), "ok")

    def test_timeout_raises(self):
        llm = _manual_llm(self.queue)
        clock = Mock()
        clock.time.side_effect = [100.0, 100.5, 200.0]
        with (
            patch("asyncio.sleep", new=AsyncMock()),
            patch.object(openai_module, "time", clock),
        ):
            with self.assertRaisesRegex(asyncio.TimeoutError, "timed out after 5"):
                _run(llm.generate("hi", timeout=5))

    def test_manual_wait_requires_queue_dir(self):
        llm = _manual_llm(self.queue)
        llm.manual_queue_dir = None
        with self.assertRaisesRegex(RuntimeError, "manual_queue_dir"):
            _run(llm._manual_wait_for_answer({"messages": []}, timeout=None))

    def test_display_prompt_defaults(self):
        self.assertEqual(
            _build_display_prompt([{"content": "a"}, {"role": "assistant"}]),
            "### USER\na\n\n### ASSISTANT\n",
        )


if __name__ == "__main__":
    unittest.main()
