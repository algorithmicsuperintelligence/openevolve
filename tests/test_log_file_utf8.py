"""Log files are UTF-8 whatever the locale, as some messages contain emoji."""

import os
import subprocess
import sys
import unittest

CHECK_LOG_FILES = r"""
import locale
import logging
import os
import sys
import tempfile

if locale.getpreferredencoding(False).lower().replace('-', '') == 'utf8':
    sys.exit(77)

from openevolve.config import Config
from openevolve.controller import OpenEvolve
from openevolve.process_parallel import ProcessParallelController, _worker_init
from openevolve.utils.logging_utils import set_current_run_id

text = chr(0x2705) + ' ' + chr(0x4E2D) + chr(0x6587)


def read_log(path):
    with open(path, 'rb') as f:
        return f.read().decode('utf-8')


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
    program, evaluator = (os.path.join(root, name) for name in ('initial.py', 'evaluator.py'))
    with open(program, 'w') as f:
        f.write('x = 1')
    with open(evaluator, 'w') as f:
        f.write('def evaluate(program_path): return {}')

    controller = OpenEvolve(program, evaluator, Config(), os.path.join(root, 'output'))
    set_current_run_id(controller.run_id)
    logging.getLogger('openevolve.controller').info('controller ' + text)
    controller.close()
    assert 'controller ' + text in read_log(controller._log_file)

    worker_log = os.path.join(root, 'worker.log')
    workers = ProcessParallelController(controller.config, evaluator, controller.database)
    config_dict = workers._serialize_config(controller.config)
    _worker_init(config_dict, evaluator, None, worker_log)
    logging.getLogger('openevolve.evaluator').info('worker ' + text)
    logging.shutdown()
    assert 'worker ' + text in read_log(worker_log)
"""


class TestLogFileUtf8(unittest.TestCase):
    def test_log_files_keep_non_ascii_messages_under_non_utf8_locale(self):
        env = dict(
            os.environ,
            LC_ALL="C",
            PYTHONUTF8="0",
            PYTHONCOERCECLOCALE="0",
            OPENAI_API_KEY="test",
        )
        result = subprocess.run(
            [sys.executable, "-c", CHECK_LOG_FILES],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            env=env,
        )
        if result.returncode == 77:
            self.skipTest("This platform retains a UTF-8 default locale")
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
