"""
Tests that a response with content=None (a thinking model that spent its
entire completion budget on reasoning, or an endpoint that returned no text
for another reason) is reported with an actionable warning instead of
surfacing only as an opaque "LLM returned None response" upstream.
"""

import asyncio
import unittest
from unittest.mock import AsyncMock, Mock, patch

from openevolve.llm.openai import OpenAILLM


def _make_llm():
    model_cfg = Mock()
    model_cfg.name = "test-model"
    model_cfg.system_message = "system"
    model_cfg.temperature = 0.7
    model_cfg.top_p = None
    model_cfg.max_tokens = 100
    model_cfg.timeout = 60
    model_cfg.retries = 0
    model_cfg.retry_delay = 0
    model_cfg.api_base = "https://example.com/v1"
    model_cfg.api_key = None  # openai.AsyncOpenAI is patched
    model_cfg.random_seed = None
    model_cfg.reasoning_effort = None
    with patch("openai.AsyncOpenAI"):
        return OpenAILLM(model_cfg)


def _null_response(finish_reason, completion_tokens):
    response = Mock()
    response.choices = [Mock()]
    response.choices[0].message.content = None
    response.choices[0].finish_reason = finish_reason
    response.usage.prompt_tokens = 10660
    response.usage.completion_tokens = completion_tokens
    response.usage.total_tokens = 10660 + completion_tokens
    return response


class TestNullContent(unittest.TestCase):
    def test_exhausted_budget_logs_remedy(self):
        # Numbers from a real budget-exhausted reply: all 32768 tokens were
        # reasoning, so no text was produced.
        llm = _make_llm()
        llm.client.chat.completions.create = AsyncMock(return_value=_null_response("length", 32768))
        params = {"model": "test-model", "messages": [], "max_tokens": 32768}

        with self.assertLogs("openevolve.llm.openai", level="WARNING") as logs:
            result = asyncio.run(llm._call_api(params))
        self.assertIsNone(result)
        # the pre-existing finish_reason=length warning fires first; ours follows
        warning = next(line for line in logs.output if "no content" in line)
        self.assertIn("completion_tokens=32768", warning)
        self.assertIn("max_tokens=32768", warning)
        self.assertIn("finish_reason=length", warning)
        self.assertIn("llm.max_tokens", warning)  # the remedy, not just the field name

    def test_null_below_limit_warns_without_budget_advice(self):
        # Null content with a non-length finish reason and a below-limit
        # count (e.g. a content filter): report the facts, do not tell the
        # user to raise the budget.
        llm = _make_llm()
        llm.client.chat.completions.create = AsyncMock(
            return_value=_null_response("content_filter", 1)
        )
        params = {"model": "test-model", "messages": [], "max_tokens": 4096}

        with self.assertLogs("openevolve.llm.openai", level="WARNING") as logs:
            result = asyncio.run(llm._call_api(params))
        self.assertIsNone(result)
        warning = next(line for line in logs.output if "no content" in line)
        self.assertIn("completion_tokens=1", warning)
        self.assertIn("finish_reason=content_filter", warning)
        self.assertIn("no text for this request", warning)
        self.assertNotIn("llm.max_tokens", warning)  # no budget advice

    def test_count_at_limit_with_stop_triggers_remedy(self):
        # finish_reason can be "stop" while the count sits at the limit;
        # the count alone is enough evidence for the budget advice.
        llm = _make_llm()
        llm.client.chat.completions.create = AsyncMock(return_value=_null_response("stop", 4096))
        params = {"model": "test-model", "messages": [], "max_tokens": 4096}

        with self.assertLogs("openevolve.llm.openai", level="WARNING") as logs:
            result = asyncio.run(llm._call_api(params))
        self.assertIsNone(result)
        warning = next(line for line in logs.output if "no content" in line)
        self.assertIn("completion_tokens=4096", warning)
        self.assertIn("max_tokens=4096", warning)
        self.assertIn("llm.max_tokens", warning)

    def test_content_present_does_not_warn(self):
        llm = _make_llm()
        response = _null_response("stop", 120)
        response.choices[0].message.content = "a real diff"
        llm.client.chat.completions.create = AsyncMock(return_value=response)
        params = {"model": "test-model", "messages": [], "max_completion_tokens": 4096}

        with self.assertNoLogs("openevolve.llm.openai", level="WARNING"):
            result = asyncio.run(llm._call_api(params))
        self.assertEqual(result, "a real diff")


if __name__ == "__main__":
    unittest.main()
