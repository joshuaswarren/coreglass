"""Terminal view of `coreglass xray`: summary tables, the per-kernel waterfall and the context meter."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from coreglass import __main__ as cli
from coreglass import context_meter, xray, xray_schema, xray_term

FIX = Path(__file__).parent / "fixtures" / "xray"


def sushi(*spans):
    return "\n".join(json.dumps({"lane": lane, "ts_ns": ts, "dur_ns": dur, "event": "gpu.dispatch",
                                 "meta": {"kernel": name}}) for lane, name, ts, dur in spans)


def ingest(text, name="t.ndjson"):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        path.write_text(text)
        return xray.ingest([path])


def run(*argv, tty=False):
    out = io.StringIO()
    out.isatty = lambda: tty
    with mock.patch("sys.argv", ["coreglass", *argv]), redirect_stdout(out):
        try:
            cli.main()
            code = 0
        except SystemExit as exc:
            code = exc.code or 0
    return code, out.getvalue()


class Waterfall(unittest.TestCase):
    def test_bins_place_each_kernel_in_the_shared_window(self):
        rep = ingest(sushi(("gpu", "early", 1000, 500), ("gpu", "late", 1500, 500)))
        early, late = rep["waterfall"]
        half = xray.WATERFALL_BINS // 2
        self.assertEqual((early["name"], early["start_ms"], early["window_ms"]), ("early", 0.0, 0.001))
        self.assertEqual(early["bins"], [1.0] * half + [0.0] * half)
        self.assertEqual(late["bins"], [0.0] * half + [1.0] * half)
        self.assertEqual(xray_schema.report_findings(rep), [])

    def test_overlapping_spans_never_fill_a_bin_past_one(self):
        (row,) = ingest(sushi(("gpu", "k", 0, 1000), ("gpu", "k", 0, 1000)))["waterfall"]
        self.assertEqual(row["bins"], [1.0] * xray.WATERFALL_BINS)

    def test_overlap_counts_once_in_a_partly_filled_bin(self):
        end = ("gpu", "finish", 3900, 100)  # 4000 ns window: bins of 100 ns
        overlap = ingest(sushi(("gpu", "k", 0, 50), ("gpu", "k", 0, 50), end))["waterfall"][0]
        apart = ingest(sushi(("gpu", "k", 0, 50), ("gpu", "k", 50, 50), end))["waterfall"][0]
        self.assertEqual((overlap["bins"][0], overlap["busy_ms"], overlap["spans"]), (0.5, 0.00005, 2))
        self.assertEqual((apart["bins"][0], apart["busy_ms"]), (1.0, 0.0001))

    def test_rows_are_in_start_order_and_instant_spans_are_left_out(self):
        rep = ingest(sushi(("gpu", "big", 500, 900), ("gpu", "first", 0, 100), ("gpu", "mark", 200, 0)))
        self.assertEqual([w["name"] for w in rep["waterfall"]], ["first", "big"])

    def test_totals_only_receipt_has_no_waterfall_and_the_view_says_so(self):
        rep = xray.ingest([FIX / "lfm3-metal-dispatch.json"])
        self.assertNotIn("waterfall", rep)
        self.assertIn("not captured", xray_term.render(rep))

    def test_schema_rejects_a_bad_bin(self):
        rep = ingest(sushi(("gpu", "k", 0, 1000), ("gpu", "k", 2000, 1000)))
        rep["waterfall"][0]["bins"][0] = 1.4
        self.assertTrue(xray_schema.has_errors(xray_schema.report_findings(rep)))


class TerminalView(unittest.TestCase):
    def test_every_apple_fixture_fits_the_width(self):
        for name in ("metal-timeline.ndjson", "gpu-profile.ndjson", "lfm3-metal-dispatch.json", "metal-analyze.json",
                     "hk-anatomy.log", "ane-run.log", "shaderdb-agx.log", "vulkan-compile.json", "unrecognized.txt"):
            for width in (60, 80, 100):
                with self.subTest(name=name, width=width):
                    text = xray_term.render(xray.ingest([FIX / name]), width=width)
                    self.assertLessEqual(max(map(len, text.splitlines())), width)

    def test_waterfall_rows_show_kernel_and_time(self):
        text = xray_term.render(xray.ingest([FIX / "metal-timeline.ndjson"]), width=100)
        row = next(ln for ln in text.splitlines() if "fixture_attn" in ln and "|" in ln)
        self.assertRegex(row, r"\| +▂█{13}▁ +\| 0\.3 ms")

    def test_clipped_kernel_names_stay_distinct(self):
        text = xray_term.render(xray.ingest([FIX / "hk-anatomy.log"]), width=80)
        names = [ln.split("|")[0] for ln in text.splitlines() if ln.count("|") == 2]
        self.assertEqual(len(set(names)), 3, names)

    def test_header_names_each_chip_once(self):
        path = FIX / "metal-nax-swizzle.json"
        rep = xray.ingest([path, path, FIX / "metal-nax-snakebeta.json"])
        self.assertEqual(len(rep["devices"]), 2)
        head = xray_term.render(rep, width=100).split("\n\n")[0]
        for device in rep["devices"]:
            self.assertEqual(head.count(device), 1, head)
        self.assertFalse(xray_schema.has_errors(xray_schema.report_findings(rep)))  # the repeat only warns

    def test_chip_object_shows_its_name_and_never_its_repr(self):
        receipt = json.loads((FIX / "metal-analyze.json").read_text())
        for chip, want in (({"chip_id": "m5_max", "display_name": "M5 Max"}, ["M5 Max"]), ({"cores": 40}, None), (7, None)):
            with self.subTest(chip=chip):
                rep = ingest(json.dumps({**receipt, "chip": chip}), "a.json")
                self.assertEqual(rep.get("devices"), want)

    def test_no_device_line_when_no_receipt_names_one(self):
        rep = xray.ingest([FIX / "metal-timeline.ndjson"])
        self.assertNotIn("devices", rep)
        self.assertNotIn("device:", xray_term.render(rep))

    def test_schema_rejects_a_device_that_is_not_a_name(self):
        rep = xray.ingest([FIX / "metal-nax-swizzle.json"])
        rep["devices"] = [7]
        self.assertTrue(xray_schema.has_errors(xray_schema.report_findings(rep)))
    def test_top_caps_rows_and_names_what_it_left_out(self):
        text = xray_term.render(xray.ingest([FIX / "metal-timeline.ndjson"]), top=2)
        self.assertRegex(text, r"\+3 more")

    def test_control_characters_in_a_kernel_name_never_reach_the_terminal(self):
        text = xray_term.render(ingest(sushi(("gpu", "\x1b[2Jevil\nname", 0, 1000), ("gpu", "ok", 1000, 1000))))
        self.assertNotIn("\x1b", text)
        self.assertIn("evil?name", text)

    def test_priced_rows_stay_visible(self):
        rec = {"tool": "t", "kind": "k", "attribution": [xray._att("gpu", "decode", 100.0, "tok/s", "r.json")],
               "headroom": [], "flags": []}
        text = xray_term.render(xray.build_report([rec], [], device="apple_m5"), width=120)
        self.assertRegex(text, r"PER DOLLAR \(modeled\)\n.*\n +100 +apple_m5 .*x .*decode")

    def test_pipe_keeps_markdown_and_a_terminal_gets_the_view(self):
        path = str(FIX / "metal-timeline.ndjson")
        piped = run("xray", path)[1]
        self.assertEqual(piped, xray.markdown(xray.ingest([path])))
        shown = run("xray", path, tty=True)[1]
        self.assertIn("BOTTLENECKS", shown)
        self.assertEqual(run("xray", path, "--term")[1], shown)
        self.assertEqual(json.loads(run("xray", path, "--json", tty=True)[1])["schema"], xray.REPORT_SCHEMA)


GIB = 2**30
STATS = {"model": "m", "file": "m.gguf", "weight_bytes": 8 * GIB, "kv_bytes_per_token": 2**20, "assumptions": ["F16"],
         "unmodeled": []}


class ContextMeter(unittest.TestCase):
    def meter(self, context, stats=STATS, gb=16):
        with mock.patch.object(context_meter.model_stats, "model_stats", return_value=stats), \
                mock.patch.object(context_meter.sampler, "darwin_gpus", return_value={}):
            return context_meter.meter("m.gguf", context, gb)

    def test_fits_and_names_the_largest_context(self):
        r = self.meter(4096)
        self.assertEqual((r["kv_bytes"], r["used_pct"], r["max_context"], r["ok"]), (4 * GIB, 75.0, 8192, True))
        text = context_meter.text(r)
        self.assertIn("75.0%", text)
        self.assertIn("8,192 tokens", text)

    def test_exact_fit_is_ok_and_one_token_more_is_not(self):
        self.assertTrue(self.meter(8192)["ok"])
        over = self.meter(8193)
        self.assertFalse(over["ok"])
        self.assertIn("OVER", context_meter.text(over))

    def test_weights_alone_too_big(self):
        r = self.meter(1, gb=4)
        self.assertEqual((r["max_context"], r["ok"]), (0, False))

    def test_unknown_kv_is_not_captured_never_zero(self):
        r = self.meter(4096, {**STATS, "kv_bytes_per_token": None})
        self.assertEqual((r["kv_bytes"], r["max_context"], r["ok"]), (None, None, None))
        self.assertIn("not captured", context_meter.text(r))

    def test_undercounted_weights_never_certify_a_fit(self):
        r = self.meter(1, {**STATS, "unmodeled": ["tensor x: unmodeled dtype F8_E4M3"]})
        self.assertEqual((r["ok"], r["max_context"]), (None, None))
        shown = context_meter.text(r)
        self.assertIn("undercount", shown)
        self.assertNotIn("fits", shown)
        self.assertFalse(self.meter(1, {**STATS, "unmodeled": ["x"]}, gb=4)["ok"])  # already too big: still a miss

    def test_wired_limit_is_the_ceiling_when_set(self):
        done = mock.Mock(stdout="12288\n")
        with mock.patch.object(context_meter.sampler, "DARWIN", True), \
                mock.patch.object(context_meter.subprocess, "run", return_value=done):
            self.assertEqual(context_meter.local_memory()[0], 12 * GIB)

    def test_metal_limit_is_the_ceiling_by_default(self):
        unset = mock.Mock(stdout="0\n")
        with mock.patch.object(context_meter.sampler, "DARWIN", True), \
                mock.patch.object(context_meter, "_metal_limit", return_value=11 * GIB), \
                mock.patch.object(context_meter.subprocess, "run", return_value=unset):
            self.assertEqual(context_meter.local_memory(), (11 * GIB, "Metal recommendedMaxWorkingSetSize"))

    def test_no_sysctl_and_no_metal_falls_back_to_ram(self):
        with mock.patch.object(context_meter.sampler, "DARWIN", True), \
                mock.patch.object(context_meter.ctypes, "CDLL", side_effect=OSError), \
                mock.patch.object(context_meter.subprocess, "run", side_effect=FileNotFoundError):
            limit, source = context_meter.local_memory()
        self.assertGreater(limit, 0)
        self.assertIn("total RAM", source)

    def test_no_metal_device_is_no_limit(self):
        metal = mock.MagicMock()
        metal.MTLCreateSystemDefaultDevice.return_value = None
        with mock.patch.object(context_meter.ctypes, "CDLL", return_value=metal):
            self.assertIsNone(context_meter._metal_limit())

    @unittest.skipUnless(context_meter.sampler.DARWIN, "needs macOS")
    def test_real_metal_limit_is_below_ram(self):
        limit = context_meter._metal_limit()
        if limit is None:
            self.skipTest("no Metal device")
        self.assertTrue(GIB < limit < context_meter._ram(), limit)

    def test_cli_reports_an_unreadable_model(self):
        with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            code, _ = run("xray", "--context-meter", "/nonexistent.gguf")
        self.assertEqual(code, 2)
        self.assertIn("context-meter:", err.getvalue())

    def test_cli_exit_status_tells_a_fit_a_miss_and_no_answer_apart(self):
        unsized = {**STATS, "unmodeled": ["tensor x: unmodeled dtype F8_E4M3"]}
        for stats, gb, ok, status in ((STATS, "32", True, 0), (STATS, "4", False, 1), (unsized, "32", None, 2),
                                      ({**STATS, "kv_bytes_per_token": None}, "32", None, 2)):
            with self.subTest(ok=ok, status=status), \
                    mock.patch.object(context_meter.model_stats, "model_stats", return_value=stats), \
                    mock.patch.object(context_meter.sampler, "darwin_gpus", return_value={}):
                code, out = run("xray", "--context-meter", "m.gguf", "--memory-gb", gb, "--json")
                self.assertEqual((code, json.loads(out)["ok"]), (status, ok))


if __name__ == "__main__":
    unittest.main()
