"""The Tools form must return a job id before the consumer reads its pasted stdin."""

import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from coreglass import app_tools
from coreglass.__main__ import build_parser


class PastedStdin(unittest.TestCase):
    def test_pasted_input_does_not_block_launch_and_reaches_the_worker(self):
        data = "λ message\n" * 30000  # below the HTTP cap, above a normal pipe buffer
        popen = subprocess.Popen
        processes = []
        worker = """
import json, pathlib, sys, time
release = pathlib.Path(sys.argv[1])
deadline = time.monotonic() + 20
while not release.exists():
    if time.monotonic() >= deadline:
        raise SystemExit('the form did not hand back the job')
    time.sleep(.01)
body = sys.stdin.buffer.read()
print(json.dumps({'bytes': len(body), 'lines': body.count(b'\\n'), 'valid': body == ('λ message\\n' * 30000).encode()}))
"""

        def stand_in(argv, **kwargs):
            self.assertEqual(argv[1:4], ["-m", "coreglass", "gpu-rpc"])
            proc = popen([sys.executable, "-c", worker, str(release)], **kwargs)
            processes.append(proc)
            return proc

        with tempfile.TemporaryDirectory() as tmp:
            release = Path(tmp) / "read-now"
            with mock.patch.object(app_tools.subprocess, "Popen", stand_in):
                tools = app_tools.Tools(Path(tmp), build_parser())
                with ThreadPoolExecutor(max_workers=1) as pool:
                    launch = pool.submit(tools.start, "gpu-rpc", {"capture": "fixture.jsonl"}, data)
                    try:
                        job = launch.result(timeout=5)
                        self.assertTrue(job["running"] and job["id"])
                    finally:
                        release.touch()
                for proc in processes:
                    proc.wait(timeout=10)
                done = tools.status(job["id"])
        self.assertEqual(done["code"], 0)
        self.assertEqual(done["json"], {"bytes": len(data.encode()), "lines": 30000, "valid": True})


if __name__ == "__main__":
    unittest.main()
