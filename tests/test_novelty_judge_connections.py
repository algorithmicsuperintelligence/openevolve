"""The novelty judge must work on every check, not only on its first one."""

import asyncio
import http.server
import json
import threading
import unittest

from openevolve.config import LLMModelConfig
from openevolve.database import Program, llm_judge_novelty
from openevolve.llm.ensemble import LLMEnsemble


class _JudgeHandler(http.server.BaseHTTPRequestHandler):
    """Chat completions endpoint that keeps connections open, as hosted APIs do"""

    protocol_version = "HTTP/1.1"
    requests = 0

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        type(self).requests += 1
        body = json.dumps(
            {
                "id": "judge",
                "object": "chat.completion",
                "created": 0,
                "model": "judge",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "NOT_NOVEL: same program"},
                    }
                ],
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class TestNoveltyJudgeConnections(unittest.TestCase):
    CHECKS = 4

    def setUp(self):
        _JudgeHandler.requests = 0
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _JudgeHandler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.novelty_llm = LLMEnsemble(
            [
                LLMModelConfig(
                    name="judge",
                    api_base=f"http://127.0.0.1:{self.server.server_port}/v1",
                    api_key="test-key",
                    max_tokens=16,
                    timeout=20,
                    retries=0,
                    retry_delay=0,
                )
            ]
        )

    def _judge_repeatedly(self):
        existing = Program(id="existing", code="return 1")
        proposed = Program(id="proposed", code="return  1")
        return [llm_judge_novelty(proposed, existing, self.novelty_llm) for _ in range(self.CHECKS)]

    def test_every_check_uses_the_answer_of_the_judge(self):
        self.assertEqual(self._judge_repeatedly(), [False] * self.CHECKS)
        self.assertEqual(_JudgeHandler.requests, self.CHECKS)

    def test_every_check_uses_the_answer_of_the_judge_inside_a_running_loop(self):
        async def judge():
            return self._judge_repeatedly()

        self.assertEqual(asyncio.run(judge()), [False] * self.CHECKS)
        self.assertEqual(_JudgeHandler.requests, self.CHECKS)


if __name__ == "__main__":
    unittest.main()
