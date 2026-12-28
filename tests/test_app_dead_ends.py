"""Places where the app stopped without a word: a request with no answer, a view that waits for ever, a key that does nothing,
a result that nobody can open again.

The page tests run the real script of the page in node, with an empty document and the answers of the server given by the
test. Each step is JavaScript that runs in the page. It returns what the test looks at.
"""

import contextlib
import http.client
import io
import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from coreglass import __main__ as cli
from coreglass import app as appmod
from coreglass import apppage, remote, theme, xray

FIXTURES = Path(__file__).with_name("fixtures") / "xray"
RECEIPTS = FIXTURES.with_name("receipts")  # one receipt of each type that FIXTURES lacks

PAGE = r"""
const parts={},missing=new Set(),toasts=[],sent=[],opened=[],routes={},timers=[];
const part=s=>parts[s]=parts[s]||{innerHTML:'',style:{},value:'',classList:{add(){},contains:()=>true},firstChild:{},hidden:true,
  querySelectorAll:()=>[],querySelector:q=>part(s+' '+q),scrollIntoView(){opened.push('scrolled to '+s)},
  set textContent(t){this.text=t;if(s==='#toast')toasts.push(t)},get textContent(){return this.text||''}};
// new content of the stage takes the place of the gallery and the forms in it, as in a browser
let staged='';Object.defineProperty(part('#stage'),'innerHTML',{get:()=>staged,set:html=>{staged=html;
  for(const s of Object.keys(parts))if(/^#(gallery|card\d)/.test(s))delete parts[s];
  part('#gallery').innerHTML=(/id="gallery">([^]*)<\/div>$/.exec(html)||['',''])[1]}});
const has=s=>{const id=/^#(gallery|card-?\d+)$/.exec(s);return id?part('#stage').innerHTML.includes(`id="${id[1]}"`):!missing.has(s)};
Object.assign(globalThis,{parts,part,toasts,sent,opened,routes,timers,
  document:{querySelector:s=>has(s)?part(s):null,addEventListener:(_,f)=>{globalThis.onkey=f}},
  location:{hash:'#key=k',pathname:'/'},sessionStorage:{},history:{replaceState(){}},matchMedia:()=>({matches:true}),setInterval:()=>0,
  window:{open:u=>{if(u)opened.push(u);return {document:{body:{}},close(){},set location(to){opened.push(to)}}}},setTimeout:(f,ms)=>{timers.push([ms,f]);return 0},
  fetch:(path,o)=>{sent.push(path);const at=Object.keys(routes).filter(k=>path.startsWith(k)).sort((a,b)=>b.length-a.length)[0];
    if(at===undefined)return new Promise(()=>{});const found=routes[at];
    return found===null?Promise.reject(new TypeError('fetch failed')):Promise.resolve({status:200,json:async()=>typeof found==='function'?found():found})}});
const rest=()=>new Promise(r=>setImmediate(()=>setImmediate(r)));
globalThis.press=async k=>{onkey({key:k,target:{closest:()=>null},preventDefault(){}});await rest()};
globalThis.click=async(html,text)=>{const at=[...html.matchAll(/<(?:button|div)[^>]*onclick="([^"]*)"[^>]*>([^]*?)<\/(?:button|div)>/g)].find(m=>m[2].includes(text));
  if(!at)throw Error('nothing to click with '+text);globalThis.inPage(at[1]);await rest()};
globalThis.rest=rest;
process.on('unhandledRejection',e=>{process.stderr.write(String(e&&e.stack||e));process.exit(1)});
const job=JSON.parse(require('fs').readFileSync(0,'utf8'));
(0,eval)(job.script+';globalThis.inPage=code=>eval(code)');
(async()=>{const out=[];for(const step of job.steps)out.push(await inPage(`(async()=>{${step}})()`));
  require('fs').writeSync(1,JSON.stringify(out));process.exit(0)})();
"""

CAPTURE = "{name:'a.jsonl',host:'m2',model:'M2',seconds:1,steps:[],kind:'live',when:'',built:false}"
PHASES = "routes['/api/phases']={phases:[{phase:'idle',n:3,p_busy:0.1}],results:[]};"
TOOL = "{command:'spc',help:'',stdin:false,fields:[]}"
MENU = f"menu={{groups:[{{group:'g',commands:[{TOOL}]}}],screens:[],receipts:[],files:[]}};"


def page(*steps):
    """What each step returns in the page."""
    script = re.search(r"<script>(.*)</script>", apppage.render(theme.get("synthwave")), re.S)[1]
    done = subprocess.run(["node", "-e", PAGE], input=json.dumps({"script": script, "steps": steps}), capture_output=True, text=True, timeout=120)
    if done.returncode or not done.stdout:
        raise AssertionError(done.stderr or "a step never came to its end")
    return json.loads(done.stdout)


@unittest.skipUnless(shutil.which("node"), "node runs the script of the page")
class Keys(unittest.TestCase):
    def test_a_failed_build_gives_its_reason_and_brings_the_old_frames_back(self):
        (gallery,) = page(PHASES + f"caps=[{{...{CAPTURE},built:true}}];pickCap(0);await rest();"
                          "routes['/api/build']={error:'no <font>'};await press('b');return part('#gallery').innerHTML")
        self.assertIn("no frames: no &lt;font&gt;", gallery)
        self.assertNotIn("rendering frames", gallery)
        self.assertIn("frames/hero.svg", gallery)

    def test_a_failed_comparison_gives_its_reason(self):
        (gallery,) = page(PHASES + f"caps=[{CAPTURE}];pickCap(0);await rest();"
                          "routes['/api/compare']={error:'no LLM step'};await press('c');return part('#gallery').innerHTML")
        self.assertIn("no comparison: no LLM step", gallery)

    def test_b_and_c_open_the_picked_capture_from_another_screen(self):
        for key, route in (("b", "/api/build"), ("c", "/api/compare")):
            with self.subTest(key=key):
                (found,) = page(PHASES + MENU + f"caps=[{CAPTURE}];ci=0;showTool(0,0);routes['{route}']={{error:'x'}};sent.length=0;"
                                f"await press('{key}');return [sent.map(s=>s.split('?')[0]),part('#stage').innerHTML]")
                self.assertEqual(found[0][:2], ["/api/phases", route])
                self.assertIn("<h2>a</h2>", found[1])

    def test_frames_that_are_done_late_leave_the_screen_alone(self):
        (found,) = page(PHASES + MENU + f"caps=[{CAPTURE}];pickCap(0);await rest();let done;routes['/api/build']=()=>new Promise(r=>done=r);"
                        "await press('b');const drawn=part('#gallery').innerHTML;showTool(0,0);done({frames:['hero']});await rest();"
                        "return [drawn,part('#stage').innerHTML,caps[0].built]")
        self.assertIn("rendering frames", found[0])
        self.assertIn('id="card0"', found[1])
        self.assertTrue(found[2])

    def test_a_key_that_needs_a_capture_says_so(self):
        for key in ("b", "c", "Enter"):
            with self.subTest(key=key):
                (said,) = page(f"await press('{key}');return toasts")
                self.assertEqual(said, ["pick a capture first"])

    def test_e_does_not_export_a_capture_from_a_screen_without_an_image(self):
        for view in ("tool", "screen", "receipts", "hawkeye"):
            with self.subTest(view=view):
                (found,) = page(f"caps=[{CAPTURE}];ci=0;screenKey='{view}';sent.length=0;await press('e');return [sent,toasts]")
                self.assertEqual(found[0], [])
                self.assertIn("no image", found[1][0])

    def test_e_still_exports_the_capture_that_is_open(self):
        (found,) = page(PHASES + f"caps=[{CAPTURE}];pickCap(0);await rest();routes['/api/export']={{svg:'/out/x.svg'}};await press('e');return opened")
        self.assertEqual(found, ["/out/x.svg"])

    def test_k_opens_the_matrix_and_k_goes_back_to_it(self):
        first, chip, back = page(
            "routes['/api/hawkeye']={chips:[{id:'agx',name:'AGX',vendor:'v',language:'l',backend:'b'}],strategies:[{id:'pipes',title:'Pipes'}],"
            "cells:{agx:{pipes:{status:'ready',problems:[]}}}};await press('k');return part('#stage').innerHTML",
            "await click(part('#hawkeyes').innerHTML,'agx');return part('#stage').innerHTML",
            "await press('k');return part('#stage').innerHTML")
        self.assertIn("Hawkeye kernel matrix", first)
        self.assertIn(">ready</td>", first)
        self.assertIn("<h2>AGX</h2>", chip)
        self.assertEqual(back, first)


@unittest.skipUnless(shutil.which("node"), "node runs the script of the page")
class Said(unittest.TestCase):
    def test_a_receipt_or_a_chip_says_why_it_does_not_open_during_a_live_view(self):
        (said,) = page("st={mode:'live',target:'m2'};xrays=[{name:'r',bytes:1}];xi=0;await showXray();hk={chips:[],strategies:[],cells:{}};await showHawkeye();return toasts")
        self.assertEqual(said, ["stop the live view first"] * 2)

    def test_before_is_the_receipt_on_the_page_after_a_new_one_moved_it(self):
        report = "{tools:[],attribution:[]}"
        (found,) = page(f"routes['/api/xray/report']={report};xrays=[{{name:'mine',bytes:1}}];xi=0;await showXray();const html=part('#stage').innerHTML;"
                        "routes['/api/xray']={dir:'d',files:[{name:'newer',bytes:1},{name:'mine',bytes:1}]};await press('x');"
                        "await click(html,'set BEFORE');return [xb,part('#stage').innerHTML]")
        self.assertEqual(found[0], "mine")
        self.assertIn("<h2>mine</h2>", found[1])

    def test_a_receipt_that_was_taken_in_opens(self):
        (stage,) = page("routes['/api/xray/report']={tools:[],attribution:[]};part('#xpath').value='/x/old';"
                        "routes['/api/xray/ingest']={files:[{name:'new',bytes:1},{name:'old',bytes:1}],name:'old'};await xIngest();await rest();return part('#stage').innerHTML")
        self.assertIn("<h2>old</h2>", stage)

    def test_the_page_says_that_the_app_is_gone_and_comes_back(self):
        gone, back = page("routes['/api/state']=routes['/api/stop']=null;await poll();await post('/api/stop');return [part('#status').textContent,part('#status').className,[...toasts]]",
                          "routes['/api/state']={mode:'idle',error:'an old error',palette:'p',theme:'synthwave',runs:[]};await poll();return [part('#status').textContent,part('#status').className]")
        self.assertEqual(gone, ["app not running", "pill down", ["no answer from the app: is it still running?"]])
        self.assertEqual(back, ["idle", "pill"])

    def test_the_reason_of_a_failed_list_takes_the_place_of_the_list(self):
        for load, route, box in (("loadHosts", "/api/hosts", "#hosts"), ("loadCaps", "/api/captures", "#caps"),
                                 ("loadHawkeye", "/api/hawkeye", "#hawkeyes"), ("loadTools", "/api/tools", "#tools")):
            for answer, said in (("{error:'line 1 <b>'}", "line 1 &lt;b&gt;"), ("null", "no answer from the app")):
                with self.subTest(load=load, answer=answer):
                    (shown,) = page(f"routes['{route}']={answer};await {load}();return part('{box}').innerHTML")
                    self.assertIn(said, shown)

    def test_a_capture_without_phases_says_why(self):
        (stage,) = page(f"routes['/api/phases']={{error:'a.jsonl: no samples'}};caps=[{CAPTURE}];pickCap(0);await rest();return part('#stage').innerHTML")
        self.assertIn("no phases or results: a.jsonl: no samples", stage)
        self.assertIn("Replay", stage)

    def test_an_empty_result_is_named(self):
        plan = xray.ingest([FIXTURES / "hwxc-plan.json"])
        legacy = dict(plan, attribution=[])  # saved plans predating the compile counters
        views = ({"kind": "macos-thermal", "ok": True, "findings": []}, [], xray.ingest([FIXTURES / "unrecognized.txt"]),
                 xray.diff(*[xray.ingest([FIXTURES / "perf-stat.csv"])] * 2), xray.diff(plan, plan), xray.diff(legacy, legacy))
        guard, empty, unread, same, plans, old = page(*(f"return resultView({json.dumps(v)})" for v in views))
        self.assertIn("<th>findings</th><td>none</td>", guard)
        self.assertIn("an empty result", empty)
        self.assertIn("No measurement was read from this file", unread)
        self.assertIn("No value moved between the two receipts", same)
        self.assertIn("No value moved between the two receipts", plans)
        self.assertIn("neither receipt has one", old)

    def test_a_result_with_rows_has_no_such_note(self):
        plan = dict(xray.ingest([FIXTURES / "hwxc-plan.json"]), attribution=[])  # compile rows only
        moved = xray.diff(xray.ingest([FIXTURES / "perf-stat.csv"]), xray.ingest([FIXTURES / "shaderdb-agx.log"]))
        for html in page(*(f"return resultView({json.dumps(v)})" for v in (plan, moved))):
            self.assertNotIn("No measurement was read", html)
            self.assertNotIn("Nothing to compare", html)
            self.assertNotIn("No value moved", html)

    def test_a_receipt_with_a_caveat_and_no_numbers_is_no_file_that_cannot_be_read(self):
        local = xray.ingest([RECEIPTS / "cuobjdump-resource.txt"])  # local memory in one function: a caveat, no row
        self.assertEqual([local[rows] for rows in ("attribution", "headroom", "compile", "skipped")], [[], [], [], []])
        (html,) = page(f"return resultView({json.dumps(local)})")
        self.assertIn("cuobjdump LOCAL != 0 on 1 function(s)", html)
        self.assertNotIn("No measurement was read", html)  # it sent the reader to the list of files that can be read


@unittest.skipUnless(shutil.which("node"), "node runs the script of the page")
class RunsOnThePage(unittest.TestCase):
    JOB = "{id:'7',command:'spc',line:'coreglass spc a.json',running:%s,code:%s,seconds:2,errors:'',folder:'f',text:'%s'}"
    STATE = "routes['/api/state']={mode:'idle',palette:'p',theme:'synthwave',runs:[{id:'7',command:'spc',code:%s}]};await poll();"

    def test_a_running_command_can_be_stopped_after_its_form_was_closed(self):
        listed, stopped = page(
            MENU + self.STATE % "null" + f"routes['/api/tools/job']={self.JOB % ('true', 'null', '')};"
            "await click(part('#runs').innerHTML,'spc');return [part('#runs').innerHTML,part('#stage').innerHTML,part('#card0 .halt').hidden,part('#card0 .jobout').innerHTML]",
            f"routes['/api/tools/stop']={self.JOB % ('false', '-15', '')};await click(part('#stage').innerHTML,'Stop');"
            "return [sent.at(-1),part('#card0 .jobout').innerHTML]")
        self.assertIn("RUNNING", listed[0])
        self.assertIn("<h4>spc</h4>", listed[1])
        self.assertIs(listed[2], False)
        self.assertIn("coreglass spc a.json", listed[3])
        self.assertEqual(stopped[0], "/api/tools")  # the files to pick from, after the end
        self.assertIn("exit -15", stopped[1])

    def test_a_finished_command_shows_its_result_again(self):
        (found,) = page(MENU + self.STATE % "1" + f"routes['/api/tools/job']={self.JOB % ('false', '1', 'unstable')};"
                        "await click(part('#runs').innerHTML,'spc');return [part('#runs').innerHTML,part('#card0 .jobout').innerHTML]")
        self.assertIn("exit 1", found[0])
        self.assertIn("unstable", found[1])

    def test_a_form_that_shows_the_command_is_not_opened_over(self):
        (found,) = page(MENU + self.STATE % "null" + "showTool(0,0);cards[0].job='7';sent.length=0;await openRun(0);return [sent,opened]")
        self.assertEqual(found, [[], ["scrolled to #card0"]])

    def test_a_missed_answer_does_not_end_the_watch(self):
        missed, back = page(MENU + f"showTool(0,0);cards[0].job='7';showJob(0,{self.JOB % ('true', 'null', '')});routes['/api/tools/job']=null;"
                            "timers.filter(([ms])=>ms===500).at(-1)[1]();await rest();return part('#card0 .jobstate').textContent",
                            f"routes['/api/tools/job']={self.JOB % ('false', '0', '')};timers.filter(([ms])=>ms===3000).at(-1)[1]();await rest();return part('#card0 .jobout').innerHTML")
        self.assertIn("state unknown", missed)
        self.assertIn("exit 0", back)
        self.assertIn("the command printed nothing", back)


@contextlib.contextmanager
def served():
    """(app, its data folder, a function that gets a path from it), with a hosts.toml of its own."""
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data"
        with mock.patch.object(appmod, "DATA", data), mock.patch.object(appmod, "PREFS", data / "app.json"), \
                mock.patch.object(remote, "HOSTS_FILE", Path(tmp) / "hosts.toml"):
            app = appmod.App()
            server = ThreadingHTTPServer(("127.0.0.1", 0), appmod.handler(app))
            threading.Thread(target=server.serve_forever, daemon=True).start()

            def get(path):
                line = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=60)
                line.request("GET", path)
                answer = line.getresponse()
                return answer.status, json.loads(answer.read())
            try:
                yield app, data, get
            finally:
                app.tools.stop_all()
                server.shutdown()
                server.server_close()


META = json.dumps({"meta": {"host": "m2", "model": "M2", "rails": [], "irq": []}}) + "\n"


class Server(unittest.TestCase):
    def test_a_hosts_file_that_is_not_toml_is_an_answer(self):
        with served() as (_, _, get):
            for text in ("[m2\nssh=", 'm2 = "an address"'):
                with self.subTest(text=text):
                    remote.HOSTS_FILE.write_text(text)
                    code, body = get("/api/hosts")
                    self.assertEqual(code, 500)
                    self.assertIn("hosts.toml: ", body["error"])

    def test_a_damaged_capture_leaves_the_others_in_the_list(self):
        with served() as (_, data, get):
            caps = data / "captures"
            (caps / "good.jsonl").write_text(META)
            (caps / "cut.jsonl").write_text(META[:20] + "\n")
            (caps / "manifest.jsonl").write_text(META)
            (caps / "manifest.run.json").write_text('{"steps": [')
            code, rows = get("/api/captures")
            self.assertEqual((code, {r["name"]: r["kind"] for r in rows}),
                             (200, {"good.jsonl": "live", "cut.jsonl": "damaged", "manifest.jsonl": "damaged"}))

    def test_phases_that_cannot_be_read_are_an_answer(self):
        with served() as (_, data, get):
            (data / "captures" / "early.jsonl").write_text(META)
            code, body = get("/api/phases?name=early.jsonl")
            self.assertEqual((code, body["error"]), (500, "early.jsonl: no samples, the recording ended before the first one"))
            self.assertEqual(get("/api/phases?name=none.jsonl"), (500, {"error": "none.jsonl: No such file or directory"}))
            self.assertEqual(get("/api/phases")[0], 400)

    def test_the_command_line_gives_the_same_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / "early.jsonl"
            capture.write_text(META)
            with self.assertRaisesRegex(SystemExit, "no samples"), contextlib.redirect_stdout(io.StringIO()):
                cli.main(["phases", str(capture)])

    def test_every_receipt_that_xray_reads_can_be_taken_in(self):
        """`coreglass xray FILE` reports on a file unless it names it as skipped. The app takes in the same files: the
        listing of `cuobjdump -res-usage` was refused as "not a parseable xray receipt", since it has a caveat and no row."""
        reports = {p: xray.load_report(p) for folder in (FIXTURES, RECEIPTS) for p in sorted(folder.iterdir()) if p.is_file()}
        self.assertEqual([p.name for p, report in reports.items() if report["skipped"]], ["unrecognized.txt"])
        with served() as (app, _, _):
            for path, report in reports.items():
                with self.subTest(receipt=path.name):
                    if not report["skipped"]:
                        found = app.xray_ingest(str(path))
                        self.assertEqual(found["name"], path.name)
                        self.assertIn(path.name, [f["name"] for f in found["files"]])
                    else:
                        self.assertRaises(SystemExit, app.xray_ingest, str(path))

    def test_the_state_lists_the_commands_and_not_what_they_print(self):
        with served() as (app, _, get):
            self.assertEqual(get("/api/state")[1]["runs"], [])
            first = app.tools.start("roofline", {"--list": True})["id"]
            proc = app.tools.jobs[first]["proc"]
            proc.wait(120)
            second = app.tools.start("roofline", {"--gpu": "no-such-gpu"})["id"]
            app.tools.jobs[second]["proc"].wait(120)
            self.assertEqual(get("/api/state")[1]["runs"], [{"id": second, "command": "roofline", "code": 2}, {"id": first, "command": "roofline", "code": 0}])

    def test_the_time_of_a_command_stops_when_it_ends_and_not_when_it_is_looked_at(self):
        with served() as (app, _, _):
            job = app.tools.start("roofline", {"--list": True})["id"]
            app.tools.jobs[job]["proc"].wait(120)
            app.tools.runs()
            with mock.patch.object(time, "monotonic", return_value=time.monotonic() + 600):
                self.assertLess(app.tools.status(job)["seconds"], 300)


if __name__ == "__main__":
    unittest.main()
