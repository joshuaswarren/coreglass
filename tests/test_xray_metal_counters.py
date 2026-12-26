"""Apple GPU counters in `coreglass xray`: Neural Accelerator throughput, register
pressure and occupancy, from xctrace, Xcode and gpudebug exports.

Fixtures under tests/fixtures/xray:

  metal-counters-gpudebug.json  measured on an M5 Ultra (BF16 attention kernel); values
                                rounded from github.com/luix93/ComfyUI-AppleSilicon-Optimized
                                benchmarks/m5-ultra-h3-gpu-counters.md, as is L1_THRASH below
  metal-counters-xcode.csv      measured on an M5 (three compute encoders); values from
                                github.com/zhangzachary834-commits/Earthcall
                                GPU_RAY_TRANSPORT_M5_COUNTER_PROFILE_6DJ_2026-10-25.json,
                                with the labels replaced and a render encoder added
  metal-counters-xctrace.xml    synthetic values in the exported table layout
"""

import contextlib
import copy
import csv
import io
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import metal_counters, xray, xray_schema

FIXTURES = Path(__file__).parent / "fixtures" / "xray"
GPUDEBUG = FIXTURES / "metal-counters-gpudebug.json"
XCODE = FIXTURES / "metal-counters-xcode.csv"
XCTRACE = FIXTURES / "metal-counters-xctrace.xml"

# The same attention kernel with a 32-row query tile: same output bytes, far slower.
L1_THRASH = {
    "neural_accelerator--neural_accelerator_limiter": 22.13,
    "neural_accelerator--neural_accelerator_utilization": 20.16,
    "occupancy--kernel_occupancy": 16.27,
    "occupancy_manager--occupancy_manager_target": 17.2,
    "occupancy_target_influences--register_pressure_influence": 0,
    "occupancy_target_influences--l1_cache_pressure_influence": 49.66,
    "occupancy_target_influences--memory_request_stalls_influence": 18.51,
}


def values(rec, scope=None):
    return {r["counter"]: r["value"] for r in rec["attribution"] if r.get("counter") and r["scope"] == scope}


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def write(self, name, content):
        path = self.tmp / name
        path.write_text(content if isinstance(content, str) else json.dumps(content))
        return path

    def l1_thrash(self):
        doc = json.loads(GPUDEBUG.read_text())
        doc["frame"]["GPU time"] = "3162.2504 ms"
        del doc["shader"]  # the published control has no shader statistics
        doc["counters"] = {k: {"average": v, "unit": "%"} for k, v in L1_THRASH.items()}
        return doc


class CounterNames(unittest.TestCase):
    def test_every_spelling_reaches_one_key(self):
        for name in ("Kernel Occupancy", "3.Kernel Occupancy", "occupancy--kernel_occupancy", "kernel_occupancy"):
            self.assertEqual(metal_counters.counter_key(name), "kernel_occupancy")

    def test_labels_round_trip_to_their_key(self):
        for key, (label, _unit) in metal_counters.LABELS.items():
            self.assertEqual(metal_counters.counter_key(label), key)


class Gpudebug(Case):
    def test_nax_register_and_occupancy_rows(self):
        rec = xray.parse(GPUDEBUG)
        self.assertEqual((rec["tool"], rec["kind"]), ("gpudebug", "gpu-counters"))
        v = values(rec)
        self.assertEqual((v["neural_accelerator_utilization"], v["neural_accelerator_limiter"]), (80.88, 82.44))
        self.assertEqual((v["kernel_occupancy"], v["occupancy_manager_target"]), (17.09, 18.32))
        self.assertEqual((v["register_pressure_influence"], v["temp_registers"], v["spilled_bytes"]), (0, 126, 352))
        time = next(r for r in rec["attribution"] if r["label"] == "profiled GPU time")
        self.assertEqual((time["value"], time["unit"]), (530.2064, "ms"))

    def test_nax_is_a_gpu_unit_not_the_ane(self):
        self.assertEqual({r["component"] for r in xray.parse(GPUDEBUG)["attribution"]}, {"gpu"})

    def test_counters_claim_no_share_of_run_time(self):
        self.assertFalse([r for r in xray.parse(GPUDEBUG)["attribution"] if "share" in r])

    def test_fed_matrix_units_and_harmless_spills(self):
        flags = " | ".join(xray.parse(GPUDEBUG)["flags"])
        self.assertIn("top limiter: Neural Accelerator 82.4%, stalled 1.6 points (the matrix units are fed", flags)
        self.assertIn("352 B spilled, register pressure influence 0.0%: the spills are not what limits", flags)
        self.assertNotIn("held down", flags)
        self.assertNotIn("well under", flags)  # 17% occupancy is normal for a matrix kernel

    def test_nax_headroom_against_peak(self):
        head = xray.parse(GPUDEBUG)["headroom"]
        self.assertEqual([(h["value"], h["ceiling"], h["headroom_pct"]) for h in head], [(80.88, 100.0, 19.1)])

    def test_pressure_leads_when_it_caps_occupancy(self):
        flags = xray.parse(self.write("a.json", self.l1_thrash()))["flags"]
        self.assertEqual(flags[0], "occupancy is held down by L1 Cache Pressure (influence 49.7%)")

    def test_spills_that_cost_occupancy(self):
        doc = json.loads(GPUDEBUG.read_text())
        doc["counters"]["occupancy_target_influences--register_pressure_influence"]["average"] = 40
        flags = " | ".join(xray.parse(self.write("a.json", doc))["flags"])
        self.assertIn("held down by Register Pressure (influence 40.0%)", flags)
        self.assertIn("the spills cost occupancy", flags)

    def test_counters_nested_by_group(self):
        flat = json.loads(GPUDEBUG.read_text())
        nested = copy.deepcopy(flat)
        nested["counters"] = {}
        for name, stat in flat["counters"].items():
            group, counter = name.split("--")
            nested["counters"].setdefault(group, {})[counter] = stat
        self.assertEqual(values(xray.parse(self.write("n.json", nested))), values(xray.parse(GPUDEBUG)))

    def test_missing_counters_stay_missing(self):
        doc = {"counters": {"occupancy--kernel_occupancy": {"average": 20.0},
                            "neural_accelerator--neural_accelerator_utilization": {"average": None},
                            "neural_accelerator--neural_accelerator_limiter": {"average": "n/a"}}}
        rec = xray.parse(self.write("a.json", doc))
        self.assertEqual(values(rec), {"kernel_occupancy": 20.0})
        self.assertEqual(rec["headroom"], [])
        self.assertEqual(len(rec["flags"]), 1)
        self.assertIn("Neural Accelerator Utilization, Neural Accelerator Limiter", rec["flags"][0])

    def test_unstable_performance_state_is_flagged(self):
        doc = json.loads(GPUDEBUG.read_text())
        doc["frame"]["Consistent state"] = "no"
        self.assertTrue(any("did not hold its performance state" in f
                            for f in xray.parse(self.write("a.json", doc))["flags"]))

    def test_unrelated_counters_object_is_not_claimed(self):
        for counters in ({"jobs": 3}, {"latency": {"average": 3}}, ["kernel_occupancy"], None):
            self.assertIsNone(xray.parse(self.write("a.json", {"counters": counters})))


class XcodeCsv(Case):
    def test_each_compute_encoder_gets_its_own_limit(self):
        rec = xray.parse(XCODE)
        self.assertEqual((rec["tool"], rec["kind"]), ("xcode", "gpu-counters"))
        self.assertEqual({r["scope"] for r in rec["attribution"]},
                         {"frame / trace rays", "frame / resolve", "frame / readback"})
        flags = rec["flags"]
        self.assertIn("frame / trace rays: occupancy is held down by L1 Cache Pressure (influence 100.0%)", flags)
        self.assertIn("frame / resolve: top limiter: F32 62.2%, stalled 4.3 points", flags)
        self.assertIn("frame / readback: top limiter: L1 Cache 40.4%, stalled 39.5 points "
                      "(the unit has work but waits)", flags)
        self.assertIn("frame / resolve: the Neural Accelerators did no work", flags)

    def test_low_occupancy_without_pressure_is_flagged(self):
        flags = [f for f in xray.parse(XCODE)["flags"] if "well under" in f]
        self.assertEqual(len(flags), 1)
        self.assertTrue(flags[0].startswith("frame / resolve: kernel occupancy 14.3% is well under the 29.4% target"))

    def test_render_encoder_is_left_out_and_counted(self):
        self.assertIn("1 encoder(s) without kernel occupancy left out", xray.parse(XCODE)["flags"])

    def test_idle_nax_offers_no_headroom(self):
        self.assertEqual(xray.parse(XCODE)["headroom"], [])

    def test_equal_labels_stay_separate(self):
        lines = XCODE.read_text().splitlines()
        rec = xray.parse(self.write("c.csv", "\n".join([lines[0], lines[1], lines[1]])))
        self.assertEqual({r["scope"] for r in rec["attribution"]}, {"frame / trace rays", "frame / trace rays #2"})

    def test_bom_blank_cells_and_short_rows(self):
        text = ("\ufeffIndex,Encoder FunctionIndex,CommandBuffer Label,Encoder Label,Kernel Occupancy,F32 Limiter\r\n"
                '1,12,,"a, b",20.5,\r\n2,13,,,10\r\n')
        rec = xray.parse(self.write("c.csv", text))
        self.assertEqual(values(rec, "a, b"), {"kernel_occupancy": 20.5})
        self.assertEqual(values(rec, "encoder 2"), {"kernel_occupancy": 10.0})

    def test_projection_keeps_first_duplicate_and_report_order(self):
        text = (
            "Index,Encoder Label,Ignored,Neural Accelerator Utilization,F32 Limiter,"
            "Kernel Occupancy,3.Kernel Occupancy,CommandBuffer Label\r\n"
            '1,"  encoder, one  ",ignored, 4,11,,99, frame \r\n'
            "2,render,ignored,0,12,0,99,frame\r\n"
            " 3 ,,ignored,0,bad,18\r\n"
        )
        report = metal_counters.parse_xcode_csv(text)
        self.assertEqual(report["meta"], {"compute_encoders": 2})
        self.assertEqual(report["flags"], ["1 encoder(s) without kernel occupancy left out"])
        first, second = report["scopes"]
        self.assertEqual(first["name"], "frame / encoder, one")
        self.assertEqual(list(first["counters"]), ["neural_accelerator_utilization", "f32_limiter"])
        self.assertEqual(first["counters"], {
            "neural_accelerator_utilization": {"value": 4.0},
            "f32_limiter": {"value": 11.0},
        })
        self.assertEqual(second, {"name": "encoder 3", "counters": {
            "neural_accelerator_utilization": {"value": 0.0},
            "kernel_occupancy": {"value": 18.0},
        }})
        self.assertEqual(list(second["counters"]), ["neural_accelerator_utilization", "kernel_occupancy"])

    def test_readings_are_capped_and_say_so(self):
        lines = XCODE.read_text().splitlines()
        rec = xray.parse(self.write("c.csv", "\n".join([lines[0]] + [lines[1]] * 15)))
        read = [f for f in rec["flags"] if "occupancy is held down by" in f]
        self.assertEqual(len(read), metal_counters.MAX_ENCODERS)
        self.assertIn("readings cover the first 12 of 15 compute encoders; the rows and --diff cover them all",
                      rec["flags"])


class ManyEncoders(Case):
    """A capture with more encoders than the readings cover. The counter gate judges the filed rows,
    so an encoder without rows would pass it unseen."""

    def capture(self, name, labels, **pressure):
        """The fixture's quiet `resolve` encoder once per label; `pressure` sets the register
        pressure influence of the encoders it names."""
        table = list(csv.reader(io.StringIO(XCODE.read_text())))
        header, quiet = table[0], table[2]
        out = io.StringIO()
        write = csv.writer(out).writerow
        write(header)
        for label in labels:
            row = list(quiet)
            row[header.index("Encoder Label")] = label
            row[header.index("Register Pressure Influence")] = str(pressure.get(label, 0))
            write(row)
        return self.write(name, out.getvalue())

    def gate(self, before, after, threshold=20):
        out, err, code = io.StringIO(), io.StringIO(), 0
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                cli.main(["xray", "--diff", str(before), str(after), "--compare", "--counter-gate", str(threshold)])
            except SystemExit as exc:
                code = exc.code or 0
        return code, out.getvalue(), err.getvalue()

    LABELS = tuple(f"e{i}" for i in range(1, 16))

    def test_every_encoder_is_filed(self):
        rec = xray.parse(self.capture("a.csv", self.LABELS, e15=40))
        self.assertEqual(list(dict.fromkeys(r["scope"] for r in rec["attribution"])),
                         [f"frame / {label}" for label in self.LABELS])
        self.assertEqual(values(rec, "frame / e15")["register_pressure_influence"], 40.0)

    def test_the_gate_trips_on_any_encoder(self):
        before, labels = self.capture("a.csv", self.LABELS), ("e1", "e12", "e13", "e15")
        runs = {label: self.gate(before, self.capture("b.csv", self.LABELS, **{label: 40})) for label in labels}
        self.assertEqual({label: code for label, (code, _out, _err) in runs.items()}, dict.fromkeys(labels, 3))
        for label, (_code, _out, err) in runs.items():
            self.assertIn(f"'frame / {label}' register pressure influence 0 -> 40 %, worse by 40.0 points", err)

    def test_an_added_encoder_does_not_push_another_out(self):
        code, _out, err = self.gate(self.capture("a.csv", self.LABELS[:12]),
                                    self.capture("b.csv", ["new", *self.LABELS[:12]], e12=40))
        self.assertEqual(code, 3)
        self.assertIn("'frame / e12'", err)

    def test_equal_captures_pass(self):
        code, _out, err = self.gate(self.capture("a.csv", self.LABELS), self.capture("b.csv", self.LABELS), 0)
        self.assertEqual((code, err), (0, ""))

    def test_a_saved_report_keeps_every_encoder(self):
        paths = [self.capture("a.csv", self.LABELS), self.capture("b.csv", self.LABELS, e15=40)]
        reports = [xray.ingest([p]) for p in paths]
        for report in reports:
            self.assertEqual(xray_schema.report_findings(report), [])
        saved = [self.write(f"{i}.report.json", report) for i, report in enumerate(reports)]
        scopes = [xray.diff(*map(xray.load_report, pair))["metal_counters"] for pair in (paths, saved)]
        self.assertEqual(scopes[0], scopes[1])
        self.assertEqual(len(scopes[1]), 15)

    def test_the_printed_comparison_is_bounded_and_opens_with_the_worst(self):
        _code, out, _err = self.gate(self.capture("a.csv", self.LABELS), self.capture("b.csv", self.LABELS, e15=40))
        titles = [line for line in out.splitlines() if line.startswith("## Metal counters: ")]
        self.assertEqual(titles[0], "## Metal counters: frame / e15")
        self.assertEqual(len(titles), metal_counters.MAX_ENCODERS)
        self.assertIn("3 more scope(s) compared: leave out --compare to list them all", out)


class Xctrace(Case):
    def test_samples_weigh_by_their_time_inside_compute_work(self):
        rec = xray.parse(XCTRACE)
        self.assertEqual((rec["tool"], rec["kind"]), ("xctrace", "gpu-counters"))
        # 90 for 0.5 ms and 60 for 1.0 ms; the 0 sample lies outside compute work
        self.assertEqual(values(rec), {"neural_accelerator_utilization": 70.0, "neural_accelerator_limiter": 95.0,
                                       "kernel_occupancy": 18.5, "register_pressure_influence": 22.0,
                                       "neural_accelerator_stall_points": 25.0})
        self.assertEqual(rec["meta"], {"device": "Apple M5", "gpu_work_ms": 1.5})

    def test_starved_nax_and_register_pressure(self):
        self.assertEqual(xray.parse(XCTRACE)["flags"], [
            "occupancy is held down by Register Pressure (influence 22.0%)",
            "top limiter: Neural Accelerator 95.0%, stalled 25.0 points (the unit has work but waits)"])

    def test_without_gpu_intervals_idle_time_counts_and_is_flagged(self):
        text = XCTRACE.read_text()
        # keep the ids the counter rows refer to, under a table name the parser does not use
        rec = xray.parse(self.write("c.xml", text.replace("metal-gpu-intervals", "other-table")))
        self.assertAlmostEqual(values(rec)["neural_accelerator_utilization"], (90 * 0.5 + 60 + 0) / 2.5)
        self.assertTrue(any("idle GPU time included" in f for f in rec["flags"]))

    def test_recording_without_a_counter_set(self):
        text = XCTRACE.read_text()
        cut = text.index("<row>", text.index("metal-gpu-counter-intervals"))
        rec = xray.parse(self.write("c.xml", text[:cut] + "</node></trace-query-result>"))
        self.assertEqual(rec["attribution"], [])
        self.assertIn("no rows: record with a GPU counter set", rec["flags"][0])

    def test_id_only_table_names_the_right_export(self):
        rec = xray.parse(self.write("c.xml", '<trace-query-result><node><schema name="gpu-counter-value"/>'
                                             "</node></trace-query-result>"))
        self.assertIn("export the metal-gpu-counter-intervals table instead", rec["flags"][0])

    def test_other_and_broken_exports_are_skipped(self):
        other = self.write("o.xml", '<trace-query-result><node><schema name="time-profile"/></node></trace-query-result>')
        broken = self.write("b.xml", XCTRACE.read_text()[:3000])
        report = xray.ingest([other, broken])
        self.assertEqual([s["error"].split(":")[0] for s in report["skipped"]],
                         ["unrecognized receipt format", "parser failed"])

    def test_memory_stays_bounded_on_a_long_export(self):
        head, row = XCTRACE.read_text().split("<node", 1)[0], "<row><start-time>1</start-time></row>"
        path = self.write("big.xml", f'{head}<node><schema name="t"><col><mnemonic>start</mnemonic></col></schema>'
                                     f"{row * 20000}</node></trace-query-result>")
        rows = metal_counters._rows(path, set())
        nodes = []
        real = metal_counters.ElementTree.iterparse

        def spy(*args, **kwargs):
            for event, el in real(*args, **kwargs):
                if event == "start" and el.tag == "node":
                    nodes.append(el)
                yield event, el

        with unittest.mock.patch.object(metal_counters.ElementTree, "iterparse", spy):
            peak = max(len(nodes[0]) for _ in rows)
        self.assertLess(peak, 5000)  # one parser read of 64 KB, not all 20,000 rows


class Report(Case):
    def test_reports_validate(self):
        report = xray.ingest([GPUDEBUG, XCODE, XCTRACE])
        self.assertEqual(report["skipped"], [])
        self.assertEqual(xray_schema.report_findings(report), [])

    def test_markdown_opens_with_the_limit(self):
        text = xray.markdown(xray.ingest([XCTRACE]))
        self.assertLess(text.index("held down by Register Pressure"), text.index("## Bottleneck attribution"))


class Diff(Case):
    def diff(self, before, after):
        return xray.diff(xray.load_report(before), xray.load_report(after))

    def test_regression_names_the_new_limit(self):
        d = self.diff(GPUDEBUG, self.write("a.json", self.l1_thrash()))
        (scope,) = d["metal_counters"]
        self.assertEqual(scope["shift"], "Neural Accelerator limiter 82.4% -> "
                                         "L1 Cache Pressure on occupancy, Neural Accelerator limiter 22.1%")
        change = {r["counter"]: (r["delta"], r["change"]) for r in scope["rows"]}
        self.assertEqual(change["neural_accelerator_utilization"], (-60.72, "worse"))
        self.assertEqual(change["l1_cache_pressure_influence"], (49.66, "worse"))
        self.assertEqual(change["register_pressure_influence"], (0, "flat"))
        self.assertEqual(change["neural_accelerator_limiter"][1], "changed")
        self.assertEqual(change["kernel_occupancy"][1], "flat")
        self.assertNotIn("spilled_bytes", change)  # not captured on one side: no invented zero

    def test_reverse_is_better(self):
        d = self.diff(self.write("a.json", self.l1_thrash()), GPUDEBUG)
        change = {r["counter"]: r["change"] for r in d["metal_counters"][0]["rows"]}
        self.assertEqual((change["neural_accelerator_utilization"], change["l1_cache_pressure_influence"]),
                         ("better", "better"))

    def test_gate_stays_on_time(self):
        # 0 -> 0.5 influence would be an infinite regression if percentages gated
        doc = json.loads(GPUDEBUG.read_text())
        doc["counters"]["occupancy_target_influences--register_pressure_influence"]["average"] = 0.5
        self.assertIsNone(self.diff(GPUDEBUG, self.write("a.json", doc))["gate_worst"])
        worst = self.diff(GPUDEBUG, self.write("b.json", self.l1_thrash()))["gate_worst"]
        self.assertEqual(worst["row"]["label"], "profiled GPU time")

    def test_a_counter_rate_drop_is_changed_never_a_regression(self):
        # A -99% GiB/s counter drop is diagnostic, not a rate regression: counter
        # rows keep their better/worse call in metal_counters and never gate.
        doc = json.loads(GPUDEBUG.read_text())
        doc["counters"]["l1_read_bandwidth--register_l1_read_bandwidth"]["average"] = 0.2
        d = self.diff(GPUDEBUG, self.write("a.json", doc))
        row = next(r for r in d["deltas"] if r["label"] == "Register L1 Read Bandwidth")
        self.assertEqual((row["counter"], row["direction"]), ("register_l1_read_bandwidth", "changed"))
        self.assertIsNone(d["gate_worst"])

    def test_percentages_are_never_totalled(self):
        d = self.diff(GPUDEBUG, self.write("a.json", self.l1_thrash()))
        self.assertEqual(set(d["value_totals"]), {"ms"})

    def test_saved_reports_diff_like_receipts(self):
        after = self.write("a.json", self.l1_thrash())
        saved = [self.write(f"{i}.report.json", xray.ingest([p])) for i, p in enumerate((GPUDEBUG, after))]
        self.assertEqual(self.diff(*saved)["metal_counters"], self.diff(GPUDEBUG, after)["metal_counters"])

    def test_encoders_match_by_label(self):
        after = XCODE.read_text().replace(",resolve,", ",resolve v2,")
        d = self.diff(XCODE, self.write("a.csv", after))
        self.assertEqual([s["scope"] for s in d["metal_counters"]], ["frame / trace rays", "frame / readback"])

    def test_different_tools_are_not_compared(self):
        self.assertNotIn("metal_counters", self.diff(GPUDEBUG, XCTRACE))

    def test_two_receipts_in_one_report_are_ambiguous(self):
        both = xray.ingest([GPUDEBUG, self.write("a.json", self.l1_thrash())])
        d = xray.diff(both, xray.ingest([GPUDEBUG]))
        self.assertNotIn("kernel_occupancy", [r["counter"] for s in d.get("metal_counters", []) for r in s["rows"]])

    def test_other_receipts_keep_their_diff_shape(self):
        shader = FIXTURES / "metal-dispatch-profile.json"
        self.assertNotIn("metal_counters", self.diff(shader, shader))

    def test_cli_prints_the_shift(self):
        after = self.write("a.json", self.l1_thrash())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                cli.main(["xray", "--diff", str(GPUDEBUG), str(after), "--compare"])
            except SystemExit as exc:
                self.assertIn(exc.code, (0, None))
        text = out.getvalue()
        self.assertIn("limit: Neural Accelerator limiter 82.4% -> L1 Cache Pressure on occupancy", text)
        self.assertIn("| counter | before | after | delta | change |", text)
        self.assertIn("| Neural Accelerator Utilization | 80.88% | 20.16% | -60.72 points | worse |", text)


if __name__ == "__main__":
    unittest.main()
