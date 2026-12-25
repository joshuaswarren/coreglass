"""What an option changes.

tests/test_gui_parity.py proves that the app has each option, and tests/test_app_every_run.py that a run from the app ends
like the same run from a shell. Both pass for an option that does nothing. Here a command runs with an option, and what it
prints, writes or decides must follow. It has the options that no other test looked at when it was written.
"""
import contextlib
import html
import http.server
import inspect
import io
import json
import math
import os
import re
import shlex
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import test_dead_scan
import test_fused_pass
import test_gate
import test_gguf_audit
import test_kernel_attest
import test_kv_cert_probe
import test_kvqsa_probe
import test_metal_nax
import test_msl_lint
import test_prefix_cache_probe
import test_race_timing_tools as timing
import test_train_health
import test_vulkan_stats
import test_weights_audit
from test_gui_export import browser
from test_ledger_and_build import write_capture
from test_model_stats import QWEN_MD, make_gguf

from coreglass import __main__ as cli
from coreglass import app, doctor, ledger, live, model, remote, sharpness, theme
from coreglass import eval as evaluator

PARSER = cli.build_parser()  # it takes a while to build, and nothing changes it
EXAMPLES = Path(__file__).parent / "fixtures" / "receipts"
OTHER_THEME = {**theme.SYNTHWAVE, "name": "mine", "bg": "#123456"}


def run(*words, code=0):
    """What a command prints. A traceback fails the test, and so does another exit code."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), mock.patch.object(cli, "build_parser", return_value=PARSER):
        try:
            cli.main([str(word) for word in words])
            ended = 0
        except SystemExit as end:
            ended = end.code or 0
    if ended != code:
        raise AssertionError(f"exit {ended}, not {code}: {words}\n{out.getvalue()}{err.getvalue()}")
    return out.getvalue() + (err.getvalue() if code == 2 else "")


class InAFolder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)


def write(name, content):
    path = Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content) if isinstance(content, bytes) else path.write_text(content if isinstance(content, str) else json.dumps(content))
    return name


def weights(name, rows, dtype="F32"):
    """A safetensors file with one matrix."""
    test_dead_scan.write_safetensors(Path(name), {"w": (dtype, [len(rows), len(rows[0])], [v for row in rows for v in row])})
    return name


def abab(**loads):
    """A receipt of `abab` for loads of [A, B] pairs."""
    write("samples.json", {"better": "lower", "metric": "ms", "loads": [{"load": name, "pairs": pairs} for name, pairs in loads.items()]})
    run("abab", "--samples", "samples.json", "--emit", "abab.json")
    return "abab.json"


MODEL = make_gguf(QWEN_MD, [("token_embd.weight", (16, 8), 0), ("blk.0.attn_q.weight", (16, 16), 0), ("output.weight", (16, 8), 0)])
CLEAR = [[10.0, 9.0], [10.1, 9.1], [10.0, 9.0], [9.9, 8.9], [10.0, 9.1]]


class Reports(InAFolder):
    """A command that checks a file says the same as text, with --json and in the file of --emit."""

    def commands(self):
        placement = timing.PlacementTest
        yield ("gate", write("case.json", test_gate.base_case())), 0
        yield ("race-audit", abab(**{f"l{i}": CLEAR for i in range(6)})), 0
        yield ("inspect-quant", write("q.gguf", make_gguf({}, [("token_embd.weight", (64, 8), 10), ("output.weight", (64, 8), 10)]))), 1
        yield ("kv-cert-probe", write("kv.json", test_kv_cert_probe.telemetry(test_kv_cert_probe.layer(0, 100, 1, priming=100_000)))), 0
        yield ("kvqsa-probe", write("kvqsa.json", test_kvqsa_probe.telemetry(model=test_kvqsa_probe.MODEL))), 0
        yield ("prefix-cache-probe", write("prefix.json", test_prefix_cache_probe.telemetry(
            snapshots=[test_prefix_cache_probe.snapshot(generation=1, reused_by=[test_prefix_cache_probe.reuse(generation=9)])]))), 1
        yield ("dead-scan", weights("dead.safetensors", [[0.0, 0.0], [1.0, 2.0]])), 1
        yield ("metal-nax", write("k.metallib", test_metal_nax._metallib([]))), 0
        yield ("train-health", write("train.json", {"run": test_train_health.RUN})), 0
        yield ("race-diverge", write("i.json", timing.series(100.0, 20.0, 0.5, load="k")), write("d.json", timing.series(45.0, -1.0, 0.05))), 1
        yield ("stage-repeat", write("s.json", timing.StageRepeatTest.doc(moe=([100.0, 101.0, 99.0], [140.0, 141.0, 139.0])))), 0
        yield ("cache-place", write("p.json", placement.search(0.05, 0.004, **placement.GEOMETRY))), 1
        yield ("fused-pass", "report", test_fused_pass.FIXTURES / "fusespec-fig3.json"), 0
        yield ("fused-pass", "model", write("m.gguf", MODEL), "--device=gb10"), 0

    def check(self, words, code):
        text, printed = run(*words, code=code), run(*words, "--json", code=code)
        report = json.loads(printed)
        self.assertNotEqual(text.strip(), "")
        self.assertNotIn(text[0], "{[")
        self.assertEqual(run(*words, "--emit", "out.json", code=code), text)
        self.assertEqual(json.loads(Path("out.json").read_text()), report)
        return report

    def test_text_json_and_receipt_agree(self):
        for words, code in self.commands():
            with self.subTest(words[:2]):
                self.check(words, code)

    def test_sharpness_without_a_model(self):
        """The probe needs MLX and a model. The command around it does not."""
        found = {**sharpness.probe(lambda i, scale: 1.0 + i + scale), "schema": "coreglass/sharpness/v1", "model": "m", "texts": 1, "tokens": 2, "texts_cut": 0}
        with mock.patch.object(sharpness, "inspect", return_value=found) as probe:
            self.check(("sharpness", "model-dir", "texts.txt"), 0)
        self.assertEqual([str(a) for a in probe.call_args.args], ["model-dir", "texts.txt"])


class Limits(InAFolder):
    """An option that is a limit decides between a clean result and a finding."""

    def test_dead_scan(self):
        file = weights("w.safetensors", [[0.5, 0.5], [0.5, 0.5]])
        run("dead-scan", file, "--near-fail-pct=50")
        run("dead-scan", file, "--near-rms=0.4", "--near-fail-pct=50")
        run("dead-scan", file, "--near-rms=0.6", "--near-fail-pct=50", code=1)

    def test_race_audit(self):
        flips = [[10.0, 9.0]] * 21 + [[9.0, 10.0]] * 3
        file = abab(**{f"l{i}": flips for i in range(6)})
        budgets = [json.loads(run("race-audit", file, f"--flip-budget={share}", "--json", code=code))["flip_budget"]
                   for share, code in ((0.0, 1), (0.5, 0))]
        self.assertEqual(budgets, [0.0, 0.5])

    def test_abba_stats(self):
        words = ("abba-stats", "--trials=8", "--sigma=1", "--advantage=2.5")
        run(*words, "--alpha=0.9")
        run(*words, "--alpha=0.0001", code=1)

    def test_xray_limits(self):
        gguf = str(test_gguf_audit.write_gguf(Path("kv.gguf"), [("blk.0.attn_k.weight", [256, 256], test_gguf_audit.Q4_K)]))
        self.assertNotIn("attn_k", run("xray", "--audit-gguf", gguf))
        self.assertIn("attn_k", run("xray", "--audit-gguf", gguf, "--audit-kv-min-bpw=6", code=1))
        log = write("log.txt", test_vulkan_stats.SHADERSTATS_CLEAN)
        words = ("xray", "--vulkan-stats", log, "--workset-bytes=1000")
        run(*words, "--l3-bytes=999")
        self.assertIn("hot-set", run(*words, "--l3-bytes=1001", code=1))

    def test_weight_audit_thresholds(self):
        embed, head = test_weights_audit._uniform_rows(16, 8), test_weights_audit._alt_rows(16, 8, base=0.07)
        embed[7] = [v * 1.01 for v in embed[7]]  # a little longer than the others
        lean = [0.4 if i == 3 else 0.001 * (i % 5) for i in range(16)]  # row 3 leans to its sibling, the others hardly
        head = [[h + part * e for h, e in zip(*rows)] for part, *rows in zip(lean, head, embed)]
        Path("model").mkdir()
        test_weights_audit._write_safetensors(Path("model/m.safetensors"), {
            "model.embed_tokens.weight": ("F32", [16, 8], test_weights_audit._flat(embed)),
            "lm_head.weight": ("F32", [16, 8], test_weights_audit._flat(head))})

        def kinds(*limits):
            flagged = json.loads(run("xray", "--audit-weights", "model", "--json", *limits))["boundary"]["flagged"]
            return {(row["kind"], row["index"]) for row in flagged}

        wide = ("--audit-z=1e9", "--audit-cos-z=1e9", "--audit-cos-abs=1")
        self.assertEqual(kinds(*wide), set())
        self.assertIn(("row-norm", 7), kinds("--audit-z=6", *wide[1:]))
        self.assertIn(("cosine-abs", 3), kinds(*wide[:2], "--audit-cos-abs=0.1"))
        self.assertEqual({index for _, index in kinds(wide[0], "--audit-cos-z=6", wide[2])}, {3})

    def test_fused_pass(self):
        fig3 = test_fused_pass.FIXTURES / "fusespec-fig3.json"
        base = json.loads(run("fused-pass", "report", fig3, "--json"))
        for option in ("--ridge-pct=60", "--free-pct=20"):
            self.assertNotEqual(json.loads(run("fused-pass", "report", fig3, "--json", option)), base, option)
        words = ("fused-pass", "model", write("m.gguf", MODEL), "--device=gb10", "--json")
        base = json.loads(run(*words))
        drafts = json.loads(run(*words, "--drafts=1-3"))
        self.assertEqual({row["m"] for s in drafts["slices"] for row in s["rows"]}, {1, 2, 3})
        for option in ("--proposal=64", "--ridge-pct=0.001", "--free-pct=0"):
            self.assertNotEqual(json.loads(run(*words, option)), base, option)
        self.assertGreater(len(run(*words[:-1], "--curves").splitlines()), len(run(*words[:-1]).splitlines()))

    def test_msl_lint(self):
        body = test_msl_lint.PreprocessorTest.BODY.format(f"\n#if !BROKEN\n{test_msl_lint.BARRIER}\n#endif\n")
        source = write("k.metal", test_msl_lint.kernel(body))
        clean, broken = (json.loads(run("msl-lint", source, f"-DBROKEN={on}", "--json", code=on)) for on in (0, 1))
        self.assertEqual(clean["findings"], [])
        self.assertNotEqual(broken["findings"], [])


class Commands(InAFolder):
    """The tools that run a command of the user."""

    def test_jitter_race(self):
        cmd = 'echo "$COREGLASS_JITTER_SEED $COREGLASS_JITTER_NS" >>{}; echo {}'
        words = ("jitter-race", "--cmd", cmd.format("seen", "same"), "--control", cmd.format("control", "$([ $COREGLASS_JITTER_NS = 0 ] && echo same || echo $COREGLASS_JITTER_SEED)"),
                 "--runs=3", "--seed=40", "--delay-ns=777")
        text, report = run(*words), json.loads(run(*words, "--json", "--emit", "out.json"))
        self.assertEqual(json.loads(Path("out.json").read_text()), report)
        self.assertNotIn(text[0], "{[")
        for name in ("seen", "control"):
            jittered = [line.split() for line in Path(name).read_text().splitlines() if line.split()[1:] == ["777"]]
            self.assertEqual({seed for seed, _ in jittered}, {"40", "41", "42"}, name)
        run(*words[:3], "--control", "echo same", "--runs=3", code=1)  # a control that the delays do not break proves nothing

    def test_a_command_that_hangs_is_stopped(self):
        for words in (("jitter-race", "--cmd", "sleep 600", "--runs=1"), ("abab", "--a", "sleep 600", "--b", "true", "--load", "x", "--pairs=5")):
            self.assertIn("0.2", run(*words, "--timeout=0.2", code=2), words)

    def test_fused_pass_run(self):
        engine = write("engine.py", "import json, os\nseen = ' '.join(os.environ['COREGLASS_FUSED_' + k] for k in ('M', 'REQUESTS', 'CONTEXT'))\n"
                                    "open('log', 'a').write(seen + '\\n')\nm = int(os.environ['COREGLASS_FUSED_M'])\n"
                                    "print(json.dumps({'round_ms': [4.0 + m], 'tau': 1.0 + m} if m else {'round_ms': [4.0]}))\n")
        words = ("fused-pass", "run", "--cmd", shlex.join([sys.executable, engine]), "--device", "d", "--model", "m", "--drafts=1-2", "--requests=1",
                 "--contexts=1024", "--out", "sweep.json")

        def cells(*options):
            Path("log").unlink(missing_ok=True)
            run(*words, *options)
            return Path("log").read_text().splitlines()

        self.assertEqual(cells("--passes=1"), ["1 1 1024", "2 1 1024"])
        self.assertEqual(len(cells("--passes=3")), 6)
        self.assertIn("0 1 1024", cells("--passes=1", "--baseline"))
        for option, field in (("--recurrent-layers=7", "recurrent_layers"), ("--proposal=32", "proposal")):
            cells("--passes=1", option)
            self.assertEqual(json.loads(Path("sweep.json").read_text())[field], int(option.split("=")[1]))
        report = json.loads(run(*words, "--passes=1", "--json", "--emit", "out.json"))
        self.assertEqual(json.loads(Path("out.json").read_text()), report)
        for option in ("--ridge-pct=90", "--free-pct=90"):
            self.assertNotEqual(json.loads(run(*words, "--passes=1", "--json", option)), report, option)
        self.assertGreater(len(run(*words, "--passes=1", "--curves")), len(run(*words, "--passes=1")))
        hangs = [w if w != words[3] else "sleep 600" for w in words]
        self.assertIn("timeout after 0.2 s", run(*hangs, "--passes=1", "--timeout=0.2", code=2))


class Files(InAFolder):
    def test_attest_one_kernel(self):
        words = ("xray", "--attest", write("p.json", test_kernel_attest._PROFILE), "--attest-key", write("seed", "11" * 32), "--json")
        self.assertEqual(len(json.loads(run(*words))["kernels"]), 2)
        self.assertEqual([k["kernel"] for k in json.loads(run(*words, "--attest-kernel=rmsnorm_kernel"))["kernels"]], ["rmsnorm_kernel"])

    def test_audit_range_reads_no_more_than_its_budget(self):
        size = 32 * 64 * 4  # 8 KiB, all rows of one tensor
        head = json.dumps({f"blk.{i}.ffn.up.weight": {"dtype": "F32", "shape": [32, 64], "data_offsets": [i * size, (i + 1) * size]}
                           for i in range(3)}).encode()
        blob, asked = struct.pack("<Q", len(head)) + head + struct.pack("<f", 0.5) * (3 * 32 * 64), []

        class Hub(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                first, _, last = self.headers["Range"][6:].partition("-")
                first, last = int(first), min(int(last or len(blob)), len(blob) - 1)
                asked.append((first, last))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {first}-{last}/{len(blob)}")
                self.send_header("Content-Length", str(last - first + 1))
                self.end_headers()
                self.wfile.write(blob[first:last + 1])

            def log_message(self, *_):
                pass

        hub = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
        threading.Thread(target=hub.serve_forever, daemon=True).start()
        self.addCleanup(hub.server_close)
        self.addCleanup(hub.shutdown)
        data = 8 + len(head)
        for budget, tensors, partly in ((size, 1, 0), (1.5 * size, 1.5, 1), (2 * size, 2, 0), (3 * size, 3, 0)):
            asked.clear()
            report = json.loads(run("xray", "--audit-range", f"http://127.0.0.1:{hub.server_address[1]}/m.safetensors",
                                    f"--range-max-mib={budget / 2**20}", "--json"))
            self.assertEqual(sum(last - first + 1 for first, last in asked if first >= data), tensors * size)
            left = [f["detail"] for f in report["probes"][0]["findings"] if f["kind"] == "tensors_not_read"]
            unread = 3 - math.ceil(tensors)
            self.assertEqual([detail.split(":")[0] for detail in left],
                             [f"of 3 tensors, {unread} were not read and {partly} only in part"] if tensors < 3 else [])

    def test_tco_diff(self):
        for name, speed in (("a.json", 40), ("b.json", 20)):
            write(name, run("tco", "--device", "rx_9070", "--tok-s", speed, "--json"))
        printed = run("tco-diff", "a.json", "b.json", "--json")
        self.assertIn("deep/out.json", run("tco-diff", "a.json", "b.json", "--json", "--out", "deep/out.json"))
        self.assertEqual(Path("deep/out.json").read_text(), printed)

    def test_phases(self):
        write_capture(".")
        table, means = run("phases", "run.jsonl"), json.loads(run("phases", "run.jsonl", "--json"))
        self.assertIn("ANE", table)
        self.assertIn("ANE", json.dumps(means))

    def test_cgroup(self):
        for name, value in (("current", "1000"), ("peak", "2000"), ("max", "max")):
            write(f"cg/memory.{name}", value)
        sized = json.loads(run("cgroup", "cg", "--size", "--headroom=2", "--json"))
        self.assertEqual((sized["recommended_max_bytes"], sized["headroom"]), (4000, 2.0))
        self.assertIn("4000", run("cgroup", "cg", "--size", "--headroom=2"))
        seen = json.loads(run("cgroup", "cg", "--seconds=0.05", "--hz=50", "--json"))
        self.assertEqual((seen["seconds"], seen["hz"], seen["peak_bytes"]), (0.05, 50.0, 2000))

    def test_eval_prices_and_buckets(self):
        words = ("eval", EXAMPLES / "roofline.json", "--stream", write("step.json", {"coreglass_result": {}, "token_unix": [0.5 * i for i in range(40)]}), "--json")
        base = json.loads(run(*words, "--device=rx_9070"))
        for option in ("--bucket-s=2", "--tco-ref=rtx_5060_ti", "--amortization-hours=1000", "--usd-per-kwh=9"):
            other = json.loads(run(*words, "--device=rx_9070", option))
            self.assertNotEqual(other, base, option)
        self.assertNotEqual(json.loads(run(*words)), base)

    def test_ingest_lab(self):
        arms = [{"k": "pat", "arm": f"{arm}_r8", "med_wall_gb_s": speed} for arm, speed in (("null", 100.0), ("contiguous", 200.0))]
        for window in ("w1", "w2"):
            write(f"lab/GemvBw/{window}/q.ndjson", "\n".join(map(json.dumps, arms)))
        write("lab/Ane/r1/enc-0.log", "exec ms over 20 calls: min 1 p10 2 median 254.5 max 9\n")
        run("ingest-lab", "--root=lab", "--gemv=lab/GemvBw/w1", "--ane=lab/Ane/r1", "--ane-macos-ms=89", "--ane-label=my label", "--ane-host=m2",
            "--ane-id=ane.x", "--out=deep/lab.json")
        bundle = json.loads(Path("deep/lab.json").read_text())
        self.assertEqual(bundle["sources"], ["GemvBw/w1", "Ane/r1"])
        (pair,) = bundle["paired"]
        self.assertEqual((pair["id"], pair["linux_ms"], pair["macos_ms"]), ("ane.x", 254.5, 89.0))
        self.assertIn("my label", json.dumps(pair))
        self.assertIn("m2", json.dumps(bundle))
        self.assertEqual(json.loads(run("ingest-lab", "--root=lab", "--gemv=lab/GemvBw/w2", "--out=-"))["sources"], ["GemvBw/w2"])
        with mock.patch.object(cli.ingest, "host_profile", return_value={"limits": []}) as profile:
            Path("lab/HostProfile/run").mkdir(parents=True)
            run("ingest-lab", "--root=lab", "--host-profile=lab/HostProfile/run", "--out=-")
        self.assertEqual(profile.call_args.args[0].name, "run")


class Images(InAFolder):
    """build, compare and export. A script stands in for Chrome, and tells what it was asked."""

    def setUp(self):
        super().setUp()
        write_capture(".")
        draws = "import json, sys\nout = next(a for a in sys.argv if a.startswith('--screenshot='))[13:]\nopen(out, 'w').write(json.dumps(sys.argv))\n"
        for patch in (browser(os.getcwd(), draws), mock.patch.object(theme, "omarchy", return_value=OTHER_THEME)):
            patch.start()
            self.addCleanup(patch.stop)

    def scale(self, png):
        return re.search(r"--force-device-scale-factor=([\d.]+)", Path(png).read_text())[1]

    def test_build(self):
        said = run("build", "reference", "run.jsonl", "--out", "site", "--theme=omarchy", "--png", "--scale=3", "--print", "--demo")
        frames = sorted(Path("site/frames").glob("*.svg"))
        self.assertGreater(len(frames), 3)
        self.assertIn(Path("site/summary.md").read_text().strip(), said)
        for frame in frames:
            self.assertIn(OTHER_THEME["bg"], frame.read_text())
            self.assertIn("DEMO", frame.read_text())
            self.assertEqual(float(self.scale(frame.with_suffix(".png"))), 3)
        run("build", "run.jsonl", "--out", "plain")
        self.assertFalse(list(Path("plain/frames").glob("*.png")))

    def test_no_image_that_is_anonymized_names_its_host(self):
        """The name was replaced in the JSON text of the bundle: "gpu" broke its keys, and "büro" was not found. It can also
        stand in a step, a rail, a cluster or the path of a model, in upper or lower case."""
        lines = Path("run.jsonl").read_text().splitlines()
        plain, steps = json.loads(lines[0])["meta"], json.loads(Path("run.run.json").read_text())["steps"]

        def files(folder):
            return "\n".join(html.unescape(p.read_text()) for p in sorted(Path(folder).rglob("*")) if p.is_file())

        for host in ("Zq9-Host", "Büro-Mac", "it's", "gpu", "cpu", "ane", "lab", "m2", "m", "measured", "label", "power"):
            forms = (host, host.lower(), f"x_{host}_y", f"{host}.local", f"/home/{host}/m.gguf", *([f"{host}2"] if len(host) > 3 else []))
            for form in forms:
                with self.subTest(host=host, form=form):
                    name, kernel = f"{host}-20261224T000000Z", f"7.1-{host}-ARCH"
                    clusters = [{**plain["clusters"][0], "label": f"P {form}"}, *plain["clusters"][1:]]
                    write(f"{name}.jsonl", "\n".join([json.dumps({"meta": {**plain, "host": host, "kernel": kernel, "clusters": clusters,
                                                                           "rails": [f"{form} heatpipe"]}}), *lines[1:]]))
                    write(f"{name}.run.json", {"steps": [{**s, "label": f"{s['label']} {form}", **({"result": {**s["result"], "model": form, "unit": form, "prov": "measured", "at": {"lane": form}}}
                                                                                                if "result" in s else {})} for s in steps]})
                    spec = f"{name}.jsonl#Q8 · mlx {form}"
                    for command in (("build", f"{name}.jsonl"), ("compare", f"{spec}=before {form}", f"{spec}=after")):
                        run(*command, "--out", "hidden", "--anonymize")
                        found = files("hidden").lower()
                        for secret in (name, kernel, f"/home/{host}/", f"{host}.local", *([host] if host in ("Zq9-Host", "Büro-Mac") else [])):
                            for text in (secret.lower(), json.dumps(secret.lower())[1:-1]):
                                self.assertNotIn(text, found, command[0])
        run("build", f"{name}.jsonl", "--out", "named")
        self.assertIn(name, files("named"))

    def test_a_short_host_name_leaves_the_chip_and_the_numbers(self):
        found = model.scrub({"model": "MacBook Pro (M2 Max)", "prov": "m2", "label": "m2 · m2max", "clocks": {"P m2": 1}, "m2": 3},
                            {"m2": "target"}, model.CODED)
        self.assertEqual(found, {"model": "MacBook Pro (M2 Max)", "prov": "m2", "label": "target · m2max", "clocks": {"P target": 1}, "m2": 3})

    def test_a_host_name_inside_a_longer_word_leaves_it(self):
        def scrubbed(text, host="arch"):
            return model.scrub({"x": text, "lane": [host]}, {host: "target", "7.1.12-2-11.38-sep-ARCH": ""}, model.CODED)

        for text, left in (("beam search over 4 cores, monarch", "beam search over 4 cores, monarch"), ("on Arch, arch2 and x_arch_y", "on target, target2 and x_target_y"),
                           ("Linux 7.1.12-2-11.38-sep-ARCH x86", "Linux  x86"), ("Linux 6.9.0-1-ARCH", "Linux 6.9.0-1-target")):
            self.assertEqual(scrubbed(text), {"x": left, "lane": ["arch"]})
        self.assertEqual(scrubbed("minimum", "mini")["x"], "minimum")

    def test_compare(self):
        words = ("compare", "run.jsonl#Q8 · mlx=before", "run.jsonl#Q8 · mlx=after")
        run(*words, "--out", "cmp", "--title", "My title", "--theme=omarchy", "--png")
        svg = Path("cmp/compare.svg").read_text()
        self.assertIn("My title", svg)
        self.assertIn(OTHER_THEME["bg"], svg)
        self.assertEqual(float(self.scale("cmp/compare.png")), 2)
        self.assertEqual(json.loads(Path("cmp/compare.json").read_text())["baseline"], "before")
        run(*words, "--out", "plain")
        self.assertFalse(Path("plain/compare.png").exists())
        for suffix in (".jsonl", ".run.json"):
            write(f"other{suffix}", Path(f"run{suffix}").read_text())
        for second, title in (("run", "Inference engines on Linux"), ("other", "Before and after")):
            for hide in ((), ("--anonymize",)):
                run(words[0], words[1], f"{second}.jsonl#Q8 · mlx=after", "--out", "two", *hide)
                self.assertIn(title, Path("two/compare.svg").read_text(), (second, hide))

    def test_export(self):
        run("export", "--view=compare", "--names", "run.jsonl#Q8 · mlx=before,run.jsonl#Q8 · mlx=after", "--out", "a.png", "--scale=1.5", "--theme=omarchy")
        svg = Path("a.svg").read_text()
        for text in ("before", "after", OTHER_THEME["bg"]):
            self.assertIn(text, svg)
        self.assertEqual(float(self.scale("a.png")), 1.5)

    def test_replay_records_nothing(self):
        said = run("live", "local", "--replay", "run.jsonl", "--headless", "--seconds=0.1", "--speed=1000", "--record", "new.jsonl")
        self.assertIn("run.jsonl", said)
        self.assertFalse(Path("new.jsonl").exists())


class Install(InAFolder):
    def test_the_launcher_gets_an_entry_and_an_icon(self):
        with mock.patch.dict(os.environ, {"HOME": os.getcwd(), "XDG_DATA_HOME": ""}), mock.patch.object(Path, "home", return_value=Path.cwd()):
            said = run("install")
        entry, icon = (Path(line) for line in said.splitlines()[:2])
        self.assertTrue(entry.is_relative_to(Path.cwd()) and icon.is_relative_to(Path.cwd()), said)
        self.assertIn(f"Icon={icon}", entry.read_text())
        self.assertIn("<svg", icon.read_text())


class Ledger(InAFolder):
    def test_render_and_mark_rewrite_the_page(self):
        root = Path(cli.__file__).resolve().parent.parent
        write("docs/ledger.json", (root / "docs" / "ledger.json").read_text())
        write("ledger.toml", (root / "ledger.example.toml").read_text())
        config = ledger.load_config("ledger.toml")
        row = json.loads(Path("docs/ledger.json").read_text())[-1]
        with mock.patch.object(ledger, "DOCS", Path("docs").resolve()), mock.patch.object(ledger, "load_config", return_value=config):
            self.assertIn("LEDGER.md", run("ledger", "render"))
            before = Path("docs/LEDGER.md").read_text()
            run("ledger", "mark", row["date"], row["chip"], row["stack"], "the fan was off")
        self.assertNotIn("the fan was off", before)
        self.assertIn("the fan was off", Path("docs/LEDGER.md").read_text())


def given(module, name, *words):
    """{parameter: value} that a command gives to the function behind it."""
    real = getattr(module, name)
    with mock.patch.object(module, name, autospec=True) as called:
        run(*words)
    (call,) = called.call_args_list
    found = inspect.signature(real).bind(*call.args, **call.kwargs)
    found.apply_defaults()
    return found.arguments


class Targets(unittest.TestCase):
    """Commands that need another machine or a window. The CLI gives most values by position, so an option that lands in the
    parameter beside its own would run without an error."""

    def check(self, module, name, words, expected):
        found = given(module, name, *words)
        self.assertEqual({key: found[key] for key in expected}, expected)

    def test_run(self):
        self.check(remote, "run_cmd", ("run", "m1", "--step=a=b=c", "--gpu-step=g=true", "--probe", "--seconds=3", "--baseline=4", "--gap=5", "--hz=6",
                                       "--port=7", "--headless", "--force", "--wait=8m", "--record=r.jsonl", "--set=llm_prompt_tokens=9"),
                   {"name": "m1", "steps": [["a", "b=c"]], "gpu_steps": [["g", "true"]], "probe": True, "secs": 3.0, "baseline": 4.0, "gap": 5.0, "hz": 6.0,
                    "port": 7, "serve": False, "force": True, "wait": 480.0, "record": "r.jsonl", "overrides": {"llm_prompt_tokens": 9}})
        self.check(remote, "run_cmd", ("run", "m1"), {"probe": False, "serve": True, "force": False, "port": 8777, "wait": 0, "record": None})

    def test_live(self):
        words = ("live", "local", "--hz=3", "--record=r.jsonl", "--port=4", "--seconds=5", "--speed=6")
        self.check(live, "run", words, {"ssh": "local", "hz": 3.0, "record": "r.jsonl", "port": 4, "seconds": 5.0, "serve": True, "replay": None, "speed": 6.0})
        self.check(live, "run", (*words, "--headless", "--replay=c.jsonl"), {"serve": False, "replay": "c.jsonl"})

    def test_app(self):
        self.check(app, "run", ("app", "--port=99", "--no-window"), {"port": 99, "window": False})
        self.check(app, "run", ("app",), {"port": 8777, "window": True})

    def test_hosts_and_doctor(self):
        self.check(remote, "hosts_cmd", ("hosts", "a", "b"), {"names": ["a", "b"]})
        for name in ("doctor", "probe"):
            found = given(doctor, "doctor_cmd", name, "m1", "--json")
            self.assertEqual(list(found.values())[:2], ["m1", True])
            self.assertEqual(list(given(doctor, "doctor_cmd", name).values())[:2], ["local", False])

    def test_doctor_on_this_machine(self):
        report = json.loads(run("doctor", "--json"))
        self.assertIn("backends", report)

    def test_ledger(self):
        self.check(ledger, "run_cmd", ("ledger", "run", "--only=a", "--only=b", "--no-reference", "--stack=s", "--late"),
                   dict(zip(list(inspect.signature(ledger.run_cmd).parameters)[:3], (["a", "b"], False, ["s"]))) | {"cells_only": False, "late": True})
        self.check(ledger, "run_cmd", ("ledger", "run", "--cells-only"), {"cells_only": True, "late": False})
        found = given(ledger, "add_cmd", "ledger", "add", "m1", "stack", "a.jsonl", "b.jsonl")
        self.assertEqual(list(found.values())[:3], ["m1", "stack", ["a.jsonl", "b.jsonl"]])

    def test_eval(self):
        answer = ([], [], [], "m1")
        with mock.patch.object(evaluator, "host_eval", autospec=True, return_value=answer) as probe:
            run("eval", "--host=m1", "--force", "--prompt-tokens=5", "--gen-tokens=6", "--realtime-tok-s=7")
        self.assertEqual(probe.call_args, mock.call("m1", force=True, prompt_tokens=5, gen_tokens=6, realtime_tok_s=7.0))


if __name__ == "__main__":
    unittest.main()
