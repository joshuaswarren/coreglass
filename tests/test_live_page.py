import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

from coreglass import live, livepage, page, theme


class Hub(unittest.TestCase):
    def test_meta_sets_the_event_and_reaches_new_subscribers_first(self):
        hub = live.Hub(None)
        hub.publish(json.dumps({"cpu": {"busy": 0.1}, "t": 1.0}))
        hub.publish(json.dumps({"meta": {"host": "h1", "hz": 10}}))
        hub.publish(json.dumps({"cpu": {"busy": 0.2}, "t": 2.0}))
        self.assertTrue(hub.has_meta.is_set())
        self.assertEqual(hub.count, 2)
        self.assertEqual(hub.t, 2.0)
        q = hub.subscribe()
        self.assertEqual(json.loads(q.get_nowait())["meta"]["host"], "h1")
        self.assertEqual(json.loads(q.get_nowait())["cpu"]["busy"], 0.1)
        self.assertEqual(json.loads(q.get_nowait())["t"], 2.0)

    def test_record_file_gets_every_published_line_and_marks_keep_hub_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = Path(tmp) / "cap.jsonl"
            hub = live.Hub(rec)
            hub.publish(json.dumps({"meta": {"host": "h"}}))
            hub.publish(json.dumps({"cpu": {}, "t": 3.5}))
            hub.publish(json.dumps({"mark": "m1", "t": hub.t}))
            hub.record.close()
            lines = rec.read_text().splitlines()
            self.assertEqual(len(lines), 3)
            self.assertEqual(json.loads(lines[2])["mark"], "m1")
            self.assertEqual(json.loads(lines[2])["t"], 3.5)

    def test_the_backlog_is_bounded(self):
        hub = live.Hub(None)
        for i in range(live.BACKLOG + 10):
            hub.publish(json.dumps({"cpu": {}, "t": float(i)}))
        q = hub.subscribe()
        self.assertEqual(q.qsize(), live.BACKLOG)
        self.assertEqual(json.loads(q.get_nowait())["t"], 10.0)

    def test_unsubscribe_stops_delivery(self):
        hub = live.Hub(None)
        q = hub.subscribe()
        hub.unsubscribe(q)
        hub.publish(json.dumps({"cpu": {}, "t": 1.0}))
        self.assertTrue(q.empty())


class ReplaySession(unittest.TestCase):
    def test_a_replay_publishes_meta_and_samples_and_stops_at_eof(self):
        with tempfile.TemporaryDirectory() as tmp:
            cap = Path(tmp) / "in.jsonl"
            cap.write_text("\n".join([
                json.dumps({"meta": {"host": "m2", "hz": 10}}),
                json.dumps({"cpu": {"busy": 0.3}, "t": 10.0}),
                json.dumps({"cpu": {"busy": 0.4}, "t": 10.1}),
            ]) + "\n")
            out = Path(tmp) / "out.jsonl"
            session = live.Session("ignored", record=str(out), replay=str(cap), speed=1000.0)
            session.start()
            self.assertTrue(session.stopped.wait(5))  # the replay thread sets it at EOF
            session.hub.record.close()
            self.assertEqual(session.hub.count, 2)
            self.assertEqual(session.hub.t, 10.1)
            # the replay names its source in the meta line
            self.assertEqual(session.meta["replay"], cap.name)
            self.assertEqual(session.meta["host"], "m2")
            self.assertEqual(len(out.read_text().splitlines()), 3)


class Render(unittest.TestCase):
    def test_render_escapes_names_and_rows_and_embeds_the_summary(self):
        frames = [('<img onerror=x>', "<svg><text>f</text></svg>")]
        summary = {"title": "t&<",
                   "findings": [{"factor": 2.5, "kind": "k<b>", "component": "c", "what": "w",
                                 "prov": "measured", "src": "s\"q"}]}
        doc = page.render(frames, summary, "# md\n", theme.SYNTHWAVE)
        self.assertIn("Coreglass · t&amp;&lt;", doc)
        self.assertIn("&lt;img onerror=x&gt;", doc)
        self.assertIn("k&lt;b&gt;", doc)
        blob = doc.split('id="coreglass-summary">', 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(blob)["findings"][0]["factor"], 2.5)
        self.assertNotIn("</scr" + "ipt>", blob)  # "</" is escaped inside the JSON blob


@unittest.skipUnless(shutil.which("node"), "runs the page's script in node")
class LiveIrqAverage(unittest.TestCase):
    def sirq(self, hz, rates):
        """The page's own SSE handler, fed one meta line and `rates` samples; returns the last 1 s IRQ average."""
        handler = re.search(r"es\.onmessage=e=>\{(.*?)\}\};\n", livepage.render("t"), re.S).group(1) + "}"
        js = ("let meta=null,S=[],marks=[],toks=[],paused=false,lastRecv=0;const WINDOW=60;"
              "const avg=a=>a.length?a.reduce((x,y)=>x+y,0)/a.length:0;"
              f"const on=e=>{{{handler}}};const send=m=>on({{data:JSON.stringify(m)}});"
              f"send({{meta:{{hz:{hz}}}}});for(const r of {json.dumps(rates)})send({{t:0,cpu:[0],irq:{{gpu_fw:r}}}});"
              "console.log(S[S.length-1].sirq.gpu_fw)")
        return float(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)

    def test_at_one_hz_the_one_second_average_is_the_last_sample(self):
        self.assertEqual(self.sirq(1, [100, 100, 100, 0]), 0.0)

    def test_at_ten_hz_it_averages_the_last_ten_samples(self):
        self.assertEqual(self.sirq(10, [100] * 12 + [0] * 5), 50.0)


class SessionKnobs(unittest.TestCase):
    """`--hz` and `--speed` were raw floats: `live --hz 0` sent `--hz 0` to the sampler, which divides
    `1 / hz` in its tick loop (ZeroDivisionError on the target), and `live --speed 0` crashed the replay
    thread on `(t - prev) / speed`. Both are refused before a stream starts now."""

    def test_hz_must_be_a_positive_finite_number(self):
        for bad in (0, -2.5, float("nan"), float("inf"), "10"):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                live.Session("local", hz=bad)

    def test_speed_must_be_a_positive_finite_number(self):
        for bad in (0.0, -1.0, float("nan"), float("inf"), "fast"):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                live.Session("local", replay="cap.jsonl", speed=bad)

    def test_valid_knobs_build_a_session(self):
        s = live.Session("local", hz=2, replay="cap.jsonl", speed=4.0)
        self.assertEqual((s.hz, s.speed), (2, 4.0))


if __name__ == "__main__":
    unittest.main()
