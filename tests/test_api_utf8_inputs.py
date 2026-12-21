"""The library API writes inputs as UTF-8 even when the locale default is not."""

import builtins
import os
import tempfile
import unittest
from unittest import mock

import openevolve.api as api


class TestApiUtf8Inputs(unittest.TestCase):
    def test_inputs_stay_utf8_with_non_utf8_default(self):
        text = "\u4e2d\u6587\U0001f9ea"
        program = "# " + text + "\nx = 1\n"
        evaluator = (
            "# " + text + '\ndef evaluate(program_path):\n    return {"combined_score": 1.0}\n'
        )

        # Simulate a locale whose default text encoding cannot hold the source.
        # Explicit encodings in the API must win; the old code wrote with the
        # default and then OpenEvolve's own UTF-8 reads failed on the result.
        real_open = builtins.open

        def ascii_default_open(file, mode="r", *args, **kwargs):
            if "b" not in mode and "encoding" not in kwargs and not args:
                kwargs["encoding"] = "ascii"
            return real_open(file, mode, *args, **kwargs)

        with tempfile.TemporaryDirectory() as root:
            with mock.patch("builtins.open", ascii_default_open):
                program_path = api._prepare_program(program, root, [])
                evaluator_path = api._prepare_evaluator(evaluator, root, [])

                for path in (program_path, evaluator_path):
                    with real_open(path, "rb") as f:
                        self.assertIn(text, f.read().decode("utf-8"))

                config = api.Config()
                config.evaluator.cascade_evaluation = True
                config.llm.models = [api.LLMModelConfig(name="stub", api_key="stub")]

                class StubController:
                    def __init__(self, **kwargs):
                        self.output_dir = kwargs.get("output_dir")

                    async def run(self, **kwargs):
                        return None

                with mock.patch.object(api, "OpenEvolve", StubController):
                    api.asyncio.run(
                        api._run_evolution_async(
                            program_path,
                            evaluator_path,
                            config,
                            1,
                            os.path.join(root, "output"),
                            False,
                        )
                    )


if __name__ == "__main__":
    unittest.main()
