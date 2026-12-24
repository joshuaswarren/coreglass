"""Stop in the Tools view of the app is the Ctrl-C of a terminal: the command finishes its work. Kill ends it at once.

The commands are written for Ctrl-C. `live` prints what it recorded, `ledger run` frees the machine that it reserved, and
`abab` ends its benchmark. A Stop that sends SIGTERM skips all of that.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from coreglass import app_tools, apppage, theme
from coreglass.__main__ import build_parser

# The second sample comes an hour after the first, so a replay of this waits until something ends it.
CAPTURE = [{"meta": {"host": "m2", "hz": 10}}, {"cpu": {"busy": 0.3}, "t": 0.0}, {"cpu": {"busy": 0.4}, "t": 3600.0}]
RECORDED = "in.jsonl: 1 samples, 0.0 s"  # what `live` prints after Ctrl-C
BENCHMARK = f"sleep 61.{os.getpid()}"  # no other run of these tests has this one


def wait(done, seconds=60):
    """True when `done()` holds within `seconds`. On a busy machine Python takes seconds to start."""
    end = time.monotonic() + seconds
    while not done() and time.monotonic() < end:
        time.sleep(0.1)
    return bool(done())


def processes():
    """The command lines of the machine, without abab itself, which names the benchmark in its options."""
    rows = subprocess.run(["ps", "-A", "-ww", "-o", "command="], capture_output=True, text=True, check=False).stdout.splitlines()
    return "\n".join(row for row in rows if "abab" not in row)


class Stop(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tools = app_tools.Tools(tmp.name, build_parser())
        self.addCleanup(self.end)
        (Path(tmp.name) / "in.jsonl").write_text("".join(json.dumps(row) + "\n" for row in CAPTURE))

    def end(self):
        """Nothing that a test started outlives it, also when Stop is broken."""
        for job in self.tools.jobs.values():
            if job["proc"].poll() is None:
                for pid in app_tools._family(job["proc"].pid):
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        continue
                job["proc"].wait()

    def abab(self):
        """The job of an abab that runs its benchmark."""
        job = self.tools.start("abab", {"--a": BENCHMARK, "--b": BENCHMARK, "--load": ["x"]})["id"]
        self.assertTrue(wait(lambda: BENCHMARK in processes() or not self.tools.status(job)["running"]))
        self.assertTrue(self.tools.status(job)["running"], self.tools.status(job))
        return job

    def replay(self):
        """The job of a replay that runs and waits for its second sample."""
        job = self.tools.start("live", {"host": "x", "--replay": "in.jsonl", "--headless": True})["id"]
        self.assertTrue(wait(lambda: "live:" in self.tools.status(job).get("text", "")), self.tools.status(job))
        return job

    def deaf(self, start):
        """What `start` gives, for a command that ignores the interrupt, as one that hangs does."""
        before = signal.signal(signal.SIGINT, signal.SIG_IGN)  # a new process takes this over
        try:
            return start()
        finally:
            signal.signal(signal.SIGINT, before)

    def test_stop_is_the_interrupt_of_a_terminal(self):
        job = self.replay()
        self.assertFalse(self.tools.status(job)["stopping"])
        ended = self.tools.stop(job)
        self.assertEqual((ended["running"], ended["stopping"], ended["code"]), (False, False, 0), ended)
        self.assertIn(RECORDED, ended["text"])

    def test_closing_the_app_interrupts_every_command(self):
        jobs = [self.replay(), self.replay()]
        self.tools.stop_all()
        for job in jobs:
            ended = self.tools.status(job)
            self.assertEqual(ended["code"], 0, ended)
            self.assertIn(RECORDED, ended["text"])

    def test_an_interrupted_command_ends_its_benchmark(self):
        job = self.abab()
        ended = self.tools.stop(job)
        self.assertEqual((ended["running"], ended["code"]), (False, -signal.SIGINT), ended)
        self.assertIn("KeyboardInterrupt", ended["errors"])
        self.assertTrue(wait(lambda: BENCHMARK not in processes(), 10), "the benchmark that the command started still runs")

    def test_a_second_stop_kills_a_command_that_does_not_end(self):
        job = self.deaf(self.replay)
        first = threading.Thread(target=self.tools.stop, args=(job,))
        first.start()
        self.assertTrue(wait(lambda: self.tools.status(job)["stopping"]))
        time.sleep(1.5)
        self.assertTrue(self.tools.status(job)["running"], "the first Stop must leave the command time to finish")
        ended = self.tools.stop(job)
        self.assertEqual((ended["running"], ended["stopping"], ended["code"]), (False, False, -signal.SIGTERM), ended)
        self.assertNotIn(RECORDED, ended["text"])
        first.join(30)
        self.assertFalse(first.is_alive(), "the first Stop still waits for a command that has ended")

    def test_a_command_that_does_not_end_in_its_time_is_killed(self):
        job = self.deaf(self.replay)
        ended = self.tools.stop(job, grace=1)
        self.assertEqual((ended["running"], ended["code"]), (False, -signal.SIGTERM), ended)

    def test_a_killed_command_leaves_no_benchmark(self):
        """abab starts its benchmark in a session of its own and ends it after Ctrl-C. A killed abab cannot do that."""
        job = self.deaf(self.abab)
        ended = self.tools.stop(job, grace=1)
        self.assertEqual((ended["running"], ended["code"]), (False, -signal.SIGTERM), ended)
        self.assertTrue(wait(lambda: BENCHMARK not in processes(), 10), "the benchmark that the command started still runs")

    def test_an_app_that_ignores_the_interrupt_does_not_wait_for_its_commands(self):
        """A script that starts the app with `&` makes it ignore SIGINT, and its commands with it."""
        job = self.deaf(self.replay)
        begun = time.monotonic()
        with mock.patch.object(signal, "getsignal", return_value=signal.SIG_IGN):
            ended = self.tools.stop(job)
        self.assertEqual((ended["running"], ended["code"]), (False, -signal.SIGTERM), ended)
        self.assertLess(time.monotonic() - begun, app_tools.Tools.GRACE / 2)


# The script of the page with one card around it. It prints the Stop button and the state line for each job on stdin.
SHOW = """
const el=new Proxy(function(){},{get:(t,k)=>k===Symbol.toPrimitive?()=>'':k==='value'?'':el,set:()=>true,apply:()=>el});
const halt={},out={},box={querySelector:s=>s==='.halt'?halt:out};
Object.assign(globalThis,{document:{querySelector:s=>s==='#card0'?box:el,addEventListener(){}},location:{hash:'',pathname:'/'},
  sessionStorage:{},history:{replaceState(){}},matchMedia:()=>({matches:true}),fetch:()=>new Promise(()=>{}),setInterval:()=>0,
  setTimeout:()=>0});
const fs=require('fs'),job=JSON.parse(fs.readFileSync(0,'utf8'));
(0,eval)(job.script+';globalThis.shown=j=>{cards=[{job:j.id,fields:[]}];showJob(0,j);return [halt.hidden,halt.textContent,out.innerHTML]}');
fs.writeSync(1,JSON.stringify(job.jobs.map(shown)));process.exit(0)
"""


# In CI a missing Node is a failure. A check that skips itself there would guard nothing.
@unittest.skipUnless(shutil.which("node") or os.environ.get("CI"), "node runs the script of the page")
class Page(unittest.TestCase):
    def test_the_button_says_what_the_next_press_does(self):
        script = re.search(r"<script>(.*)</script>", apppage.render(theme.get("synthwave")), re.S)[1]
        job = {"id": "1", "line": "coreglass live x", "seconds": 2, "errors": "", "folder": "/f", "text": "", "code": None}
        jobs = [{**job, "running": True, "stopping": False}, {**job, "running": True, "stopping": True},
                {**job, "running": False, "stopping": False, "code": 0}]
        done = subprocess.run(["node", "-e", SHOW], input=json.dumps({"script": script, "jobs": jobs}), capture_output=True,
                              text=True, timeout=60, check=False)
        self.assertEqual(done.returncode, 0, done.stderr)
        running, stopping, ended = json.loads(done.stdout)
        self.assertEqual(running[:2], [False, "Stop"])
        self.assertIn("running · 2 s", running[2])
        self.assertEqual(stopping[:2], [False, "Kill"])
        self.assertIn("stopping · 2 s", stopping[2])
        self.assertEqual(ended[:2], [True, "Stop"])
        self.assertIn("exit 0 · 2 s", ended[2])


if __name__ == "__main__":
    unittest.main()
