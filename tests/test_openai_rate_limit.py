"""
Waiting as long as a rate-limited endpoint asks, instead of a fixed retry_delay.

The errors come from the real OpenAI SDK over a local HTTP server, so the headers and
bodies reach the retry loop the way a provider's do.
"""

import asyncio
import json
import threading
import time
import unittest
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from openevolve.llm import openai as openai_module
from openevolve.llm.openai import OpenAILLM

COMPLETION = {
    "id": "1",
    "object": "chat.completion",
    "created": 0,
    "model": "m",
    "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}
    ],
}


def gemini_error(retry_delay):
    """A 429 of Gemini's OpenAI-compatible endpoint: a list, and no Retry-After header"""
    return [
        {
            "error": {
                "code": 429,
                "message": "You exceeded your current quota.",
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": []},
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": retry_delay,
                    },
                ],
            }
        }
    ]


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        status, headers, body = self.server.replies.pop(0)
        payload = json.dumps(body).encode()
        self.send_response(status)
        for name, value in {"Content-Type": "application/json", **headers}.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class TestRateLimitDelay(unittest.TestCase):
    def setUp(self):
        self.server = HTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        previous = openai_module.logger.level
        openai_module.logger.setLevel("CRITICAL")
        self.addCleanup(openai_module.logger.setLevel, previous)

    def delay_after(self, headers=None, body=None, status=429, **overrides):
        """The pause between a rejected request and the one that succeeds"""
        self.server.replies = [
            (status, headers or {}, body or {"error": {"message": "slow down"}}),
            (200, {}, COMPLETION),
        ]
        config = dict(
            name="m",
            system_message="s",
            temperature=None,
            top_p=None,
            max_tokens=16,
            timeout=60,
            retries=1,
            retry_delay=5,
            api_base=f"http://127.0.0.1:{self.server.server_port}/v1",
            api_key="test",
        )
        llm = OpenAILLM(SimpleNamespace(**{**config, **overrides}))

        # Only the retry loop must not sleep. The HTTP client uses asyncio.sleep() too.
        sleep = AsyncMock()
        fake_asyncio = SimpleNamespace(**{**vars(asyncio), "sleep": sleep})

        async def generate():
            with patch.object(openai_module, "asyncio", fake_asyncio):
                self.assertEqual(await llm.generate("hi"), "ok")
            await llm.client.close()

        asyncio.run(generate())
        self.assertEqual(sleep.await_count, 1)
        return sleep.await_args.args[0]

    def test_waits_as_long_as_the_server_asks(self):
        cases = {
            "seconds": dict(headers={"Retry-After": "30"}),
            "milliseconds": dict(headers={"Retry-After-Ms": "30000", "Retry-After": "31"}),
            "gemini": dict(body=gemini_error("30s")),
            "overloaded": dict(headers={"Retry-After": "30"}, status=503),
        }
        for name, reply in cases.items():
            with self.subTest(name):
                self.assertEqual(self.delay_after(**reply), 30)

    def test_waits_until_a_date(self):
        delay = self.delay_after({"Retry-After": formatdate(time.time() + 30, usegmt=True)})
        self.assertAlmostEqual(delay, 30, delta=3)

    def test_keeps_retry_delay(self):
        cases = {
            "no hint": dict(),
            "shorter": dict(headers={"Retry-After": "1"}),
            "past date": dict(headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}),
            "unreadable": dict(headers={"Retry-After": "soon"}),
            "gemini without a delay": dict(body=[{"error": {"message": "no", "details": None}}]),
            # A daily quota: the watchdog would give up on the iteration long before
            "longer than the attempt may take": dict(body=gemini_error("45706.3s")),
        }
        for name, reply in cases.items():
            with self.subTest(name):
                self.assertEqual(self.delay_after(**reply), 5)

    def test_limit_is_the_time_budget_of_one_attempt(self):
        self.assertEqual(self.delay_after({"Retry-After": "60"}), 60)
        self.assertEqual(self.delay_after({"Retry-After": "60"}, timeout=20), 5)


if __name__ == "__main__":
    unittest.main()
