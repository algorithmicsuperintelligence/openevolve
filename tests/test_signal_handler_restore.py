import signal
import tempfile
import unittest

from openevolve import Config, run_evolution
from openevolve.config import LLMModelConfig
from openevolve.controller import EvolutionFailedError


class OfflineModel:
    def __init__(self, response):
        self.response = response

    async def generate_with_context(self, system_message, messages, **kwargs):
        return self.response


def evaluate(program_path):
    return {"combined_score": 0.5}


class TestSignalHandlerRestore(unittest.TestCase):
    """run_evolution() must leave Ctrl+C and SIGTERM to the program that called it"""

    def setUp(self):
        self.signals = (signal.SIGINT, signal.SIGTERM)
        for signum in self.signals:
            self.addCleanup(signal.signal, signum, signal.getsignal(signum))

    def evolve(self, response):
        config = Config()
        config.llm.models = [
            LLMModelConfig(name="offline-model", init_client=lambda _: OfflineModel(response))
        ]
        config.evaluator.parallel_evaluations = 1
        config.diff_based_evolution = False
        with tempfile.TemporaryDirectory() as directory:
            return run_evolution(
                initial_program="def solve():\n    return 42\n",
                evaluator=evaluate,
                config=config,
                output_dir=directory,
                iterations=1,
            )

    def test_handlers_of_the_caller_are_back_after_a_run(self):
        def handler(signum, frame):
            pass

        for signum in self.signals:
            signal.signal(signum, handler)
        self.evolve("```python\ndef solve():\n    return 84\n```")
        for signum in self.signals:
            self.assertIs(signal.getsignal(signum), handler)

    def test_default_handlers_are_back_after_a_failed_run(self):
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        with self.assertRaises(EvolutionFailedError):
            self.evolve("")
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)
        self.assertEqual(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)
