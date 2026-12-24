"""The export of the app gives what `coreglass export` gives, and the page says so when it leaves something out.

A browser that draws the PNG is replaced by a script, so no test needs Chrome.
"""

import http.client
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import test_gui_help as gh
import test_gui_parity as gui
from coreglass import app as appmod
from coreglass import app_tools, build, export, theme
from coreglass.__main__ import build_parser

RECEIPT = gui.EXAMPLES / "roofline.json"
DRAWS = "import sys\nopen(next(a for a in sys.argv if a.startswith('--screenshot='))[13:], 'wb').write(b'\\x89PNG drawn')\n"
# The script of the page with answers for its requests. It exports once and tells what it asked, opened and said.
EXPORT = """
const el=new Proxy(function(){},{get:(t,k)=>k===Symbol.toPrimitive?()=>'':k==='value'?'':el,set:()=>true,apply:()=>el});
const fs=require('fs'),job=JSON.parse(fs.readFileSync(0,'utf8')),seen={asked:[],opened:[],said:[],closed:0,early:false};
const answer=u=>{const fmt=/^\\/api\\/export.*[?&]fmt=(\\w+)/.exec(String(u));if(!fmt)return new Promise(()=>{});
  seen.asked.push(fmt[1]);return Promise.resolve({json:async()=>job.answers[fmt[1]]})};
Object.assign(globalThis,{document:{querySelector:()=>el,addEventListener(){}},location:{hash:'',pathname:'/',origin:'http://app'},
  sessionStorage:{},history:{replaceState(){}},matchMedia:()=>({matches:true}),fetch:answer,setInterval:()=>0});
globalThis.seen=seen;globalThis.window={open:()=>{seen.early=!seen.asked.length;
  return job.blocked?null:{document:{body:{}},close(){seen.closed++},set location(u){seen.opened.push(u)}}}};
(0,eval)(job.script+`;toast=m=>seen.said.push(m);globalThis.go=png=>{st={mode:'idle',png};return exportImg('xray','&name=a')}`);
go(job.png).then(()=>{fs.writeSync(1,JSON.stringify(seen));process.exit(0)},e=>{console.error(e);process.exit(1)});
"""


def raw(port, path):
    """GET without the clean-up of `..` that a browser or urllib may do."""
    link = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        link.request("GET", path)
        answer = link.getresponse()
        return answer.status, answer.read()
    finally:
        link.close()


def browser(folder, code):
    """A program that stands in for Chrome."""
    path = Path(folder) / "chromium"
    path.write_text(f"#!{sys.executable}\n{code}")
    path.chmod(0o755)
    return mock.patch.object(build, "browser", return_value=str(path))


@gh.needs_node
class Page(unittest.TestCase):
    def export(self, png, answers, blocked=False):
        job = {"script": re.search(r"<script>(.*)</script>", gh.PAGE, re.S)[1], "png": png, "answers": answers, "blocked": blocked}
        done = subprocess.run(["node", "-e", EXPORT], input=json.dumps(job), capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout)

    def test_the_button_gives_the_png_that_it_promises(self):
        seen = self.export(True, {"png": {"svg": "/out/a.svg", "png": "/out/a.png"}})
        self.assertEqual(seen, {"asked": ["png"], "opened": ["/out/a.png"], "said": [], "closed": 0, "early": True})

    def test_a_machine_without_a_browser_gives_the_svg(self):
        seen = self.export(False, {"svg": {"svg": "/out/a.svg"}})
        self.assertEqual((seen["asked"], seen["opened"], seen["said"]), (["svg"], ["/out/a.svg"], []))

    def test_a_png_that_fails_gives_the_svg_and_the_reason(self):
        seen = self.export(True, {"png": {"error": "no display"}, "svg": {"svg": "/out/a.svg"}})
        self.assertEqual((seen["asked"], seen["opened"]), (["png", "svg"], ["/out/a.svg"]))
        self.assertEqual(seen["said"], ["no PNG, so this is the SVG: no display"])

    def test_an_export_that_fails_closes_its_window_and_says_why(self):
        seen = self.export(True, {"png": {"error": "no such receipt"}, "svg": {"error": "no such receipt"}})
        self.assertEqual((seen["opened"], seen["closed"], seen["said"]), ([], 1, ["no such receipt"]))

    def test_a_blocked_window_says_where_the_image_is(self):
        (said,) = self.export(False, {"svg": {"svg": "/out/a.svg"}}, blocked=True)["said"]
        self.assertIn("http://app/out/a.svg", said)

    def test_kernels_that_are_left_out_are_counted(self):
        def page(n):
            kernels = [{"kernel": f"kernel-{i}.", "counters": {"instrs": i}} for i in range(n)]
            return gui.rendered([{"schema": "coreglass/xray-report/v2", "tools": [], "kernels": kernels}])[0]
        self.assertIn("kernel-499.", page(500))
        self.assertNotIn("not shown", page(500))
        cut = page(620)
        self.assertNotIn("kernel-500.", cut)
        self.assertIn("120 more kernels are not shown", cut)


class Server(unittest.TestCase):
    def test_a_png_and_its_svg_are_served(self):
        with tempfile.TemporaryDirectory() as tmp, browser(tmp, DRAWS), gui.served() as (_, port):
            (appmod.DATA / "xray" / RECEIPT.name).write_bytes(RECEIPT.read_bytes())
            self.assertIs(gui.call(port, "/api/state")[1]["png"], True)
            code, made = gui.call(port, f"/api/export?view=xray&name={RECEIPT.name}&fmt=png")
            self.assertEqual((code, sorted(made)), (200, ["png", "svg"]))
            self.assertEqual(raw(port, made["png"]), (200, b"\x89PNG drawn"))
            self.assertIn(b"<svg", raw(port, made["svg"])[1])

    def test_each_frame_of_a_run_is_in_its_own_place(self):
        """The first began at 2250 px of a run of six, and the last ones were below the end."""
        svg = export.render_svg({"view": "run", "capture": "reference"}, theme.get("synthwave"))
        whole = int(re.search(r'viewBox="0 0 1600 (\d+)"', svg)[1])
        frames = re.findall(r'<svg y="(\d+)" width="(\d+)" height="(\d+)" viewBox="0 0 1600 900">', svg)
        self.assertGreater(len(frames), 3)
        self.assertEqual(frames, [(str(y), "1600", "900") for y in range(0, whole, 900)])

    def test_a_png_has_the_shape_of_its_svg(self):
        """It had the shape of one frame: a short receipt was white below, and a tall one or a run was cut off."""
        code = "import sys\nopen(next(a for a in sys.argv if a.startswith('--screenshot='))[13:], 'w').write(next(a for a in sys.argv if '--window-size' in a))\n"
        with tempfile.TemporaryDirectory() as tmp, browser(tmp, code):
            svg, png = Path(tmp) / "a.svg", Path(tmp) / "a.png"
            for text, size in (('<svg viewBox="0 0 1600 346"><svg y="0" viewBox="0 0 1600 900"/></svg>', "1600,346"),
                               ('<svg viewBox="0 0 1600 6300"/>', "1600,6300"), ("<svg/>", "1600,900")):
                with self.subTest(size):
                    svg.write_text(text)
                    build.shoot(svg, png, 2)
                    self.assertEqual(png.read_text(), f"--window-size={size}")

    def test_a_browser_that_fails_is_a_reason_and_no_lost_answer(self):
        with tempfile.TemporaryDirectory() as tmp, browser(tmp, "raise SystemExit(3)\n"), gui.served() as (_, port):
            (appmod.DATA / "xray" / RECEIPT.name).write_bytes(RECEIPT.read_bytes())
            code, said = gui.call(port, f"/api/export?view=xray&name={RECEIPT.name}&fmt=png")
        self.assertEqual(code, 400)
        self.assertIn("drew no PNG", said["error"])

    def test_the_state_says_that_no_browser_is_there(self):
        with mock.patch.object(build, "browser", return_value=None), gui.served() as (_, port):
            self.assertIs(gui.call(port, "/api/state")[1]["png"], False)

    def test_only_exports_are_served(self):
        with gui.served() as (app, port):
            (appmod.DATA / "out" / "a.svg").write_text("<svg/>")
            self.assertEqual(raw(port, "/out/a.svg"), (200, b"<svg/>"))
            self.assertTrue((appmod.DATA / "app.key").is_file())
            for path in ("/out/../app.key", "/out/%2e%2e/app.key", "/out/x/../../app.key"):
                with self.subTest(path):
                    code, body = raw(port, path)
                    self.assertEqual(code, 404)
                    self.assertNotIn(app.key.encode(), body)


class Files(unittest.TestCase):
    def test_an_option_that_reads_a_file_suggests_files(self):
        """`export --before` had the list of files and `export --after` had none."""
        kinds = {(c["command"], f["name"]): f["kind"] for g in app_tools.catalog(build_parser()) for c in g["commands"] for f in c["fields"]}
        for option in (("export", "--before"), ("export", "--after"), ("live", "--replay"), ("live", "--record"), ("run", "--record"),
                       ("parity logprob", "generator"), ("parity logprob", "trainer"), ("forge-profile", "candidate")):
            with self.subTest(option):
                self.assertEqual(kinds[option], "file")


if __name__ == "__main__":
    unittest.main()
