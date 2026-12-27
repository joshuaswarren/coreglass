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
from xml.etree import ElementTree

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

    def test_inline_value_ids_survive_untracked_counters_and_redefinition(self):
        text = XCTRACE.read_text()
        extra = (
            '<row><start-time ref="1"/><duration ref="2"/><uint32 ref="30"/>'
            '<gpu-counter-name ref="31"/><formatted-label ref="13"/>'
            '<fixed-decimal id="19" fmt="23%">23</fixed-decimal><sentinel/><uint32 ref="17"/>'
            '<metal-device-name ref="18"/></row>\n'
            '<row><start-time ref="1"/><duration ref="2"/><uint32 ref="11"/>'
            '<gpu-counter-name ref="12"/><formatted-label ref="13"/>'
            '<fixed-decimal ref="19"/><sentinel/><uint32 ref="17"/>'
            '<metal-device-name ref="18"/></row>\n'
        )
        first, last = text.rsplit("</node>", 1)
        first = first.replace('<fixed-decimal id="20" fmt="0">0</fixed-decimal>', '<fixed-decimal ref="19"/>')
        _, report = self._assert_matches_reference("counter-value-ids.xml", first + extra + "</node>" + last)
        nax = report["scopes"][0]["counters"]["neural_accelerator_utilization"]
        self.assertEqual((nax["samples"], nax["min"], nax["max"]), (3, 23.0, 90.0))
        self.assertEqual(nax["value"], 51.2)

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

    @staticmethod
    def _reference_parse_xctrace(path):
        """Exact two-pass ElementTree reference implementation from before single-pass optimization."""
        def scan(windows=None):
            found = {"tables": set(), "sums": {}, "rows": 0, "device": None, "compute": [], "work": []}
            for table, cells in metal_counters._rows(path, found["tables"]):
                span = metal_counters._span(cells)
                if table == metal_counters.WINDOW_TABLE and span and windows is None:
                    channel = cells.get("channel-name") or ("", "")
                    found["compute" if "compute" in (channel[1] or channel[0]).lower() else "work"].append(span)
                if table != metal_counters.COUNTER_TABLE:
                    continue
                found["rows"] += 1
                gpu, name = cells.get("gpu"), cells.get("name")
                found["device"] = found["device"] or (gpu and (gpu[1] or gpu[0])) or None
                key = metal_counters.counter_key(name[1] or name[0]) if name else None
                value = metal_counters._number((cells.get("value") or ("",))[0])
                if key not in metal_counters.COUNTERS or span is None or value is None:
                    continue
                weight = span[1] - span[0] if windows is None else metal_counters._covered(windows, *span)
                if weight <= 0:
                    continue
                total = found["sums"].setdefault(key, [0.0, 0.0, value, value, 0])
                total[0] += value * weight
                total[1] += weight
                total[2], total[3] = min(total[2], value), max(total[3], value)
                total[4] += 1
            return found

        found = scan()
        if metal_counters.COUNTER_TABLE not in found["tables"]:
            if metal_counters.RAW_TABLE not in found["tables"]:
                return None
            return {"tool": "xctrace", "scopes": [], "meta": {}, "flags": [
                f"{metal_counters.RAW_TABLE} rows carry counter ids without names: export the "
                f"{metal_counters.COUNTER_TABLE} table instead"]}
        windows = metal_counters._merge(found["compute"] or found["work"])
        sums = scan(windows)["sums"] if windows else found["sums"]
        counters = {key: {"value": weighted / weight, "min": low, "max": high, "samples": count}
                    for key, (weighted, weight, low, high, count) in sums.items()}
        flags = []
        if not found["rows"]:
            flags.append("the export has a counter table but no rows: record with a GPU counter set "
                         "(Instruments > Recording Options > Performance Limiters)")
        elif not counters:
            flags.append("no occupancy, register-pressure or Neural Accelerator samples during GPU work: "
                         "record with the Performance Limiters counter set")
        elif not windows:
            flags.append("counters are averaged over the whole recording, idle GPU time included: put the "
                         f"{metal_counters.WINDOW_TABLE} table in the same file to count compute work only")
        return {"tool": "xctrace", "scopes": [{"name": None, "counters": counters}] if counters else [],
                "meta": {"device": found["device"],
                         "gpu_work_ms": round(sum(e - b for b, e in windows) / 1e6, 3) if windows else None},
                "flags": flags}

    def _assert_matches_reference(self, name, content):
        path = self.write(name, content)
        expected = self._reference_parse_xctrace(path)
        actual = metal_counters.parse_xctrace(path)
        self.assertEqual(json.dumps(actual), json.dumps(expected), f"parity failed for {name}")
        return path, actual

    def test_reversed_tables_and_buffer_overflow_match_reference(self):
        # Put metal-gpu-counter-intervals BEFORE metal-gpu-intervals, with out-of-order timestamps,
        # straddling windows, non-finite values, zero durations, and ref-deduplicated values.
        xml = (
            '<?xml version="1.0"?>\n'
            "<trace-query-result>\n"
            '<node xpath="//table[96]"><schema name="metal-gpu-counter-intervals">'
            "<col><mnemonic>start</mnemonic><engineering-type>start-time</engineering-type></col>"
            "<col><mnemonic>duration</mnemonic><engineering-type>duration</engineering-type></col>"
            "<col><mnemonic>counter-id</mnemonic><engineering-type>uint32</engineering-type></col>"
            "<col><mnemonic>name</mnemonic><engineering-type>gpu-counter-name</engineering-type></col>"
            "<col><mnemonic>label</mnemonic><engineering-type>formatted-label</engineering-type></col>"
            "<col><mnemonic>value</mnemonic><engineering-type>fixed-decimal</engineering-type></col>"
            "<col><mnemonic>gpu</mnemonic><engineering-type>metal-device-name</engineering-type></col>"
            "</schema>\n"
            # Row 1: non-tracked counter defines ids referenced by later tracked rows AND sets device.
            '<row><start-time id="s0">1000</start-time><duration id="d0">600</duration>'
            '<uint32 id="c0">61</uint32>'
            '<gpu-counter-name id="n0" fmt="Vertex Shader Launch Limiter">1.Vertex</gpu-counter-name>'
            '<formatted-label id="l0"><gpu-counter-name ref="n0"/><string id="p0">%</string></formatted-label>'
            '<fixed-decimal id="v75">75.5</fixed-decimal>'
            '<metal-device-name id="g0" fmt="Apple M5 Max">Apple M5 Max</metal-device-name></row>\n'
            # Tracked rows referencing ids defined on the non-tracked row above.
            '<row><start-time ref="s0"/><duration ref="d0"/><uint32 ref="c0"/>'
            '<gpu-counter-name id="n1" fmt="Neural Accelerator Utilization">1.NAX</gpu-counter-name>'
            '<formatted-label ref="l0"/><fixed-decimal ref="v75"/><metal-device-name ref="g0"/></row>\n'
            # Straddles gap between two windows [1000, 1500) and [1800, 2400)
            '<row><start-time id="s1">1400</start-time><duration id="d1">600</duration><uint32 ref="c0"/>'
            '<gpu-counter-name ref="n1"/><formatted-label ref="l0"/>'
            '<fixed-decimal id="v40">40</fixed-decimal><metal-device-name ref="g0"/></row>\n'
            # Out-of-order (goes backward in time to 1100)
            '<row><start-time id="s2">1100</start-time><duration ref="d0"/><uint32 ref="c0"/>'
            '<gpu-counter-name id="n2" fmt="Kernel Occupancy">Kernel Occupancy</gpu-counter-name>'
            '<formatted-label ref="l0"/><fixed-decimal>25</fixed-decimal><metal-device-name ref="g0"/></row>\n'
            # Non-finite value, zero duration, fp64 ulp-underflow duration, sentinel value: all skipped cleanly
            '<row><start-time ref="s1"/><duration ref="d0"/><uint32 ref="c0"/>'
            '<gpu-counter-name ref="n1"/><formatted-label ref="l0"/>'
            '<fixed-decimal>NaN</fixed-decimal><metal-device-name ref="g0"/></row>\n'
            '<row><start-time ref="s1"/><duration>0</duration><uint32 ref="c0"/>'
            '<gpu-counter-name ref="n1"/><formatted-label ref="l0"/>'
            '<fixed-decimal>99</fixed-decimal><metal-device-name ref="g0"/></row>\n'
            '<row><start-time id="s_huge">1000000000000000000</start-time><duration id="d_ulp">1</duration><uint32 ref="c0"/>'
            '<gpu-counter-name ref="n1"/><formatted-label ref="l0"/>'
            '<fixed-decimal ref="v75"/><metal-device-name ref="g0"/></row>\n'
            '<row><start-time ref="s_huge"/><duration ref="d_ulp"/><uint32 ref="c0"/>'
            '<gpu-counter-name ref="n1"/><formatted-label ref="l0"/>'
            '<fixed-decimal ref="v75"/><metal-device-name ref="g0"/></row>\n'
            '<row><start-time ref="s2"/><duration ref="d1"/><uint32 ref="c0"/>'
            '<gpu-counter-name ref="n2"/><formatted-label ref="l0"/>'
            '<sentinel/><metal-device-name ref="g0"/></row>\n'
            # Additional rows to exceed tiny buffer cap
            '<row><start-time id="s3">2000</start-time><duration ref="d1"/><uint32 ref="c0"/>'
            '<gpu-counter-name ref="n1"/><formatted-label ref="l0"/>'
            '<fixed-decimal ref="v40"/><metal-device-name ref="g0"/></row>\n'
            '<row><start-time ref="s3"/><duration ref="d1"/><uint32 ref="c0"/>'
            '<gpu-counter-name ref="n2"/><formatted-label ref="l0"/>'
            '<fixed-decimal ref="v75"/><metal-device-name ref="g0"/></row>\n'
            "</node>\n"
            '<node xpath="//table[90]"><schema name="metal-gpu-intervals">'
            "<col><mnemonic>start</mnemonic><engineering-type>start-time</engineering-type></col>"
            "<col><mnemonic>duration</mnemonic><engineering-type>duration</engineering-type></col>"
            "<col><mnemonic>channel-name</mnemonic><engineering-type>gpu-channel-name</engineering-type></col>"
            "</schema>\n"
            '<row><start-time>1000</start-time><duration>500</duration><gpu-channel-name>Compute</gpu-channel-name></row>\n'
            '<row><start-time>1200</start-time><duration>300</duration><gpu-channel-name>Compute</gpu-channel-name></row>\n'
            '<row><start-time>1800</start-time><duration>600</duration><gpu-channel-name>Compute</gpu-channel-name></row>\n'
            '<row><start-time>5000</start-time><duration>500</duration><gpu-channel-name>Fragment</gpu-channel-name></row>\n'
            "</node>\n"
            "</trace-query-result>\n"
        )
        path, actual = self._assert_matches_reference("reversed.xml", xml)
        self.assertEqual(actual["meta"]["device"], "Apple M5 Max")
        # Force reversed-order buffer overflow -> second streaming pass must match identically.
        with unittest.mock.patch.object(metal_counters, "_XCTRACE_SAMPLE_BUFFER_LIMIT", 2):
            overflow = metal_counters.parse_xctrace(path)
        self.assertEqual(json.dumps(overflow), json.dumps(actual))

    def test_interleaved_window_and_counter_nodes_match_reference(self):
        # Case A: WINDOW (Fragment only) -> COUNTER -> WINDOW (Compute added later)
        frag_then_comp = (
            '<?xml version="1.0"?>\n<trace-query-result>\n'
            '<node><schema name="metal-gpu-intervals">'
            "<col><mnemonic>start</mnemonic><engineering-type>start-time</engineering-type></col>"
            "<col><mnemonic>duration</mnemonic><engineering-type>duration</engineering-type></col>"
            "<col><mnemonic>channel-name</mnemonic><engineering-type>gpu-channel-name</engineering-type></col>"
            "</schema>\n"
            '<row><start-time>1000</start-time><duration>500</duration><gpu-channel-name>Fragment</gpu-channel-name></row>\n'
            "</node>\n"
            '<node><schema name="metal-gpu-counter-intervals">'
            "<col><mnemonic>start</mnemonic><engineering-type>start-time</engineering-type></col>"
            "<col><mnemonic>duration</mnemonic><engineering-type>duration</engineering-type></col>"
            "<col><mnemonic>name</mnemonic><engineering-type>gpu-counter-name</engineering-type></col>"
            "<col><mnemonic>value</mnemonic><engineering-type>fixed-decimal</engineering-type></col>"
            "</schema>\n"
            '<row><start-time>1000</start-time><duration>500</duration>'
            '<gpu-counter-name>Kernel Occupancy</gpu-counter-name><fixed-decimal>10</fixed-decimal></row>\n'
            '<row><start-time>2000</start-time><duration>500</duration>'
            '<gpu-counter-name>Kernel Occupancy</gpu-counter-name><fixed-decimal>80</fixed-decimal></row>\n'
            "</node>\n"
            '<node><schema name="metal-gpu-intervals">'
            "<col><mnemonic>start</mnemonic><engineering-type>start-time</engineering-type></col>"
            "<col><mnemonic>duration</mnemonic><engineering-type>duration</engineering-type></col>"
            "<col><mnemonic>channel-name</mnemonic><engineering-type>gpu-channel-name</engineering-type></col>"
            "</schema>\n"
            '<row><start-time>2000</start-time><duration>500</duration><gpu-channel-name>Compute</gpu-channel-name></row>\n'
            "</node>\n</trace-query-result>\n"
        )
        _, res_a = self._assert_matches_reference("interleaved_a.xml", frag_then_comp)
        self.assertEqual(res_a["scopes"][0]["counters"]["kernel_occupancy"]["value"], 80.0)

        # Case B: COUNTER -> WINDOW -> COUNTER
        c_w_c = (
            '<?xml version="1.0"?>\n<trace-query-result>\n'
            '<node><schema name="metal-gpu-counter-intervals">'
            "<col><mnemonic>start</mnemonic></col><col><mnemonic>duration</mnemonic></col>"
            "<col><mnemonic>name</mnemonic></col><col><mnemonic>value</mnemonic></col></schema>\n"
            '<row><start-time>1000</start-time><duration>500</duration>'
            '<gpu-counter-name>Kernel Occupancy</gpu-counter-name><fixed-decimal>20</fixed-decimal></row>\n'
            "</node>\n"
            '<node><schema name="metal-gpu-intervals">'
            "<col><mnemonic>start</mnemonic></col><col><mnemonic>duration</mnemonic></col>"
            "<col><mnemonic>channel-name</mnemonic></col></schema>\n"
            '<row><start-time>1000</start-time><duration>1000</duration><gpu-channel-name>Compute</gpu-channel-name></row>\n'
            "</node>\n"
            '<node><schema name="metal-gpu-counter-intervals">'
            "<col><mnemonic>start</mnemonic></col><col><mnemonic>duration</mnemonic></col>"
            "<col><mnemonic>name</mnemonic></col><col><mnemonic>value</mnemonic></col></schema>\n"
            '<row><start-time>1500</start-time><duration>500</duration>'
            '<gpu-counter-name>Kernel Occupancy</gpu-counter-name><fixed-decimal>60</fixed-decimal></row>\n'
            "</node>\n</trace-query-result>\n"
        )
        _, res_b = self._assert_matches_reference("interleaved_b.xml", c_w_c)
        self.assertEqual(res_b["scopes"][0]["counters"]["kernel_occupancy"]["value"], 40.0)

    def test_non_canonical_xml_variants_match_reference(self):
        base = XCTRACE.read_text()
        # 1. Pretty-printed multi-line rows (exercises ElementTree single-pass fallback)
        self._assert_matches_reference("pretty.xml", base.replace("<row>", "  <row>\n    ").replace("</row>", "\n  </row>"))
        # 2. Indented single-line rows (keep <?xml?> at column 0 per XML 1.0; stays on fast path)
        lines = base.splitlines()
        indented = "\n".join([lines[0], *("  " + ln for ln in lines[1:])]) + "\n"
        self._assert_matches_reference("indented.xml", indented)
        # 3. Multiple <row> elements on one line
        self._assert_matches_reference("compact.xml", base.replace("\n", ""))
        # 4. XML comment, entities, reversed attribute order, redefined id, duplicate mnemonic,
        #    short row, same-row forward ref, and non-standard column order without engineering-type.
        tricky = (
            '<?xml version="1.0"?>\n'
            "<!-- Instruments export comment -->\n"
            "<trace-query-result>\n"
            '<node id="nd1"><schema name="metal-gpu-intervals">'
            "<col><mnemonic>channel-name</mnemonic></col>"
            "<col><mnemonic>duration</mnemonic></col>"
            "<col><mnemonic>start</mnemonic></col></schema>\n"
            '<row><gpu-channel-name fmt="Compute">Compute</gpu-channel-name>'
            '<duration id="d1">1000</duration><start-time fmt="0" id="s1">500</start-time></row>\n'
            "</node>\n"
            '<node><schema name="metal-gpu-counter-intervals">'
            "<col><mnemonic>value</mnemonic></col>"
            "<col><mnemonic>start</mnemonic></col>"
            "<col><mnemonic>start</mnemonic></col>"
            "<col><mnemonic>duration</mnemonic></col>"
            "<col><mnemonic>name</mnemonic></col>"
            "<col><mnemonic>gpu</mnemonic></col></schema>\n"
            # Forward ref within the same row + redefined id + XML entity in counter name
            '<row><fixed-decimal ref="vf"/><start-time>100</start-time><start-time ref="s1"/>'
            '<duration ref="d1"/><gpu-counter-name>Integer &amp; Conditional Limiter</gpu-counter-name>'
            '<metal-device-name id="vf">50</metal-device-name></row>\n'
            # Redefine s1 and test entity spelling "Integer and Conditional Limiter"
            '<row><fixed-decimal>30</fixed-decimal><start-time>0</start-time><start-time id="s1">500</start-time>'
            '<duration ref="d1"/><gpu-counter-name>Integer &#x61;nd Conditional Limiter</gpu-counter-name>'
            '<metal-device-name>Apple M5</metal-device-name></row>\n'
            # Short row (fewer cells than schema)
            '<row><fixed-decimal>99</fixed-decimal><start-time ref="s1"/></row>\n'
            "</node>\n</trace-query-result>\n"
        )
        self._assert_matches_reference("tricky.xml", tricky)

    def test_malformed_xml_never_slips_past_fast_path(self):
        valid_head = (
            '<?xml version="1.0"?>\n<trace-query-result>\n'
            '<node><schema name="metal-gpu-counter-intervals">'
            "<col><mnemonic>start</mnemonic><engineering-type>start-time</engineering-type></col>"
            "<col><mnemonic>duration</mnemonic><engineering-type>duration</engineering-type></col>"
            "<col><mnemonic>name</mnemonic><engineering-type>gpu-counter-name</engineering-type></col>"
            "<col><mnemonic>value</mnemonic><engineering-type>fixed-decimal</engineering-type></col>"
            "</schema>\n"
        )
        valid_row = (
            '<row><start-time id="s1">1000</start-time><duration id="d1">500</duration>'
            '<gpu-counter-name id="n1">Kernel Occupancy</gpu-counter-name>'
            '<fixed-decimal>25</fixed-decimal></row>\n'
        )
        valid_tail = "</node>\n</trace-query-result>\n"

        bad_cases = {
            "missing_close_root": valid_head + valid_row + "</node>\n",
            "missing_close_node": valid_head + valid_row + "</trace-query-result>\n",
            "mismatched_tag": valid_head + '<row><start-time>1000</duration><duration>500</duration>'
                                           '<gpu-counter-name>Kernel Occupancy</gpu-counter-name>'
                                           '<fixed-decimal>25</fixed-decimal></row>\n' + valid_tail,
            "duplicate_attr": valid_head + '<row><start-time>1000</start-time><duration>500</duration>'
                                           '<gpu-counter-name>Kernel Occupancy</gpu-counter-name>'
                                           '<fixed-decimal fmt="1" fmt="2">25</fixed-decimal></row>\n' + valid_tail,
            "unescaped_amp": valid_head + '<row><start-time>1000</start-time><duration>500</duration>'
                                          '<gpu-counter-name>A & B</gpu-counter-name>'
                                          '<fixed-decimal>25</fixed-decimal></row>\n' + valid_tail,
            "cdata_end_in_text": valid_head + '<row><start-time>1000</start-time><duration>500</duration>'
                                              '<gpu-counter-name>Kernel ]]> Occupancy</gpu-counter-name>'
                                              '<fixed-decimal>25</fixed-decimal></row>\n' + valid_tail,
            "illegal_ctrl_char": valid_head + '<row><start-time>1000</start-time><duration>500</duration>'
                                              '<gpu-counter-name>Kernel\x01Occupancy</gpu-counter-name>'
                                              '<fixed-decimal>25</fixed-decimal></row>\n' + valid_tail,
            "blank_before_xml_decl": "\n" + valid_head + valid_row + valid_tail,
            "spaces_before_xml_decl": "  " + valid_head + valid_row + valid_tail,
            "trailing_junk": valid_head + valid_row + valid_tail + "<extra/>\n",
        }
        for label, xml in bad_cases.items():
            with self.subTest(case=label):
                path = self.write(f"bad_{label}.xml", xml)
                with self.assertRaises(ElementTree.ParseError):
                    metal_counters.parse_xctrace(path)

        # Invalid UTF-8 bytes must also raise ParseError (not silently succeed or leak UnicodeDecodeError).
        bad_utf8 = self.tmp / "bad_utf8.xml"
        bad_utf8.write_bytes((valid_head + valid_row + valid_tail).encode("utf-8").replace(b"Kernel", b"Ker\xffel"))
        with self.assertRaises(ElementTree.ParseError):
            metal_counters.parse_xctrace(bad_utf8)

    def test_standard_order_parses_in_one_pass_without_sample_buffering(self):
        # When metal-gpu-intervals precedes metal-gpu-counter-intervals, parse_xctrace reads
        # the file once and buffers zero counter samples.
        calls = []
        real_scan = metal_counters._scan_xctrace_lines

        def spy(*args, **kwargs):
            res = real_scan(*args, **kwargs)
            calls.append(res)
            return res

        with unittest.mock.patch.object(metal_counters, "_scan_xctrace_lines", spy):
            report = metal_counters.parse_xctrace(XCTRACE)
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["used_online_windows"])
        self.assertIsNone(calls[0]["buf"][0])
        self.assertEqual(json.dumps(report), json.dumps(self._reference_parse_xctrace(XCTRACE)))

        # Also verify fp64 ulp-underflow (start + dur == start) inside a compute window on the ref fast path.
        ulp_xml = (
            '<?xml version="1.0"?>\n<trace-query-result>\n'
            '<node><schema name="metal-gpu-intervals">'
            "<col><mnemonic>start</mnemonic><engineering-type>start-time</engineering-type></col>"
            "<col><mnemonic>duration</mnemonic><engineering-type>duration</engineering-type></col>"
            "<col><mnemonic>channel-name</mnemonic><engineering-type>gpu-channel-name</engineering-type></col>"
            "</schema>\n"
            '<row><start-time>0</start-time><duration>2000000000000000000</duration>'
            '<gpu-channel-name>Compute</gpu-channel-name></row>\n'
            "</node>\n"
            '<node><schema name="metal-gpu-counter-intervals">'
            "<col><mnemonic>start</mnemonic><engineering-type>start-time</engineering-type></col>"
            "<col><mnemonic>duration</mnemonic><engineering-type>duration</engineering-type></col>"
            "<col><mnemonic>name</mnemonic><engineering-type>gpu-counter-name</engineering-type></col>"
            "<col><mnemonic>value</mnemonic><engineering-type>fixed-decimal</engineering-type></col>"
            "<col><mnemonic>gpu</mnemonic><engineering-type>metal-device-name</engineering-type></col>"
            "</schema>\n"
            '<row><start-time id="s0">1000</start-time><duration id="d0">500</duration>'
            '<gpu-counter-name id="n0">Kernel Occupancy</gpu-counter-name>'
            '<fixed-decimal id="v0">50</fixed-decimal><metal-device-name id="g0">Apple M5</metal-device-name></row>\n'
            '<row><start-time id="sh">1000000000000000000</start-time><duration id="du">1</duration>'
            '<gpu-counter-name ref="n0"/><fixed-decimal>99</fixed-decimal><metal-device-name ref="g0"/></row>\n'
            '<row><start-time ref="sh"/><duration ref="du"/>'
            '<gpu-counter-name ref="n0"/><fixed-decimal>99</fixed-decimal><metal-device-name ref="g0"/></row>\n'
            "</node>\n</trace-query-result>\n"
        )
        _, ulp_report = self._assert_matches_reference("ulp_in_window.xml", ulp_xml)
        self.assertEqual(ulp_report["scopes"][0]["counters"]["kernel_occupancy"]["samples"], 1)

    def test_backward_timestamp_straddling_gap_matches_reference(self):
        # Reproducer: compute windows [0, 10) and [20, 30); rows [25, 27) val=10 then
        # backward [15, 25) val=80. Gap [10, 20) must never subtract from [20, 25) overlap.
        win_node = (
            '<node><schema name="metal-gpu-intervals">'
            "<col><mnemonic>start</mnemonic><engineering-type>start-time</engineering-type></col>"
            "<col><mnemonic>duration</mnemonic><engineering-type>duration</engineering-type></col>"
            "<col><mnemonic>channel-name</mnemonic><engineering-type>gpu-channel-name</engineering-type></col>"
            "</schema>\n"
            '<row><start-time>0</start-time><duration>10</duration><gpu-channel-name>Compute</gpu-channel-name></row>\n'
            '<row><start-time>20</start-time><duration>10</duration><gpu-channel-name>Compute</gpu-channel-name></row>\n'
            "</node>\n"
        )
        cnt_node = (
            '<node><schema name="metal-gpu-counter-intervals">'
            "<col><mnemonic>start</mnemonic><engineering-type>start-time</engineering-type></col>"
            "<col><mnemonic>duration</mnemonic><engineering-type>duration</engineering-type></col>"
            "<col><mnemonic>name</mnemonic><engineering-type>gpu-counter-name</engineering-type></col>"
            "<col><mnemonic>value</mnemonic><engineering-type>fixed-decimal</engineering-type></col>"
            "<col><mnemonic>gpu</mnemonic><engineering-type>metal-device-name</engineering-type></col>"
            "</schema>\n"
            '<row><start-time id="s0">25</start-time><duration id="d0">2</duration>'
            '<gpu-counter-name id="n0">Kernel Occupancy</gpu-counter-name>'
            '<fixed-decimal id="v0">10</fixed-decimal><metal-device-name id="g0">Apple M5</metal-device-name></row>\n'
            '<row><start-time id="s1">15</start-time><duration id="d1">10</duration>'
            '<gpu-counter-name ref="n0"/><fixed-decimal id="v1">80</fixed-decimal><metal-device-name ref="g0"/></row>\n'
            "</node>\n"
        )
        for label, body in (
            ("backward_gap_standard.xml", win_node + cnt_node),
            ("backward_gap_reversed.xml", cnt_node + win_node),
            ("backward_gap_multiline.xml", (win_node + cnt_node).replace("<row>", "<row>\n  ")),
        ):
            _, report = self._assert_matches_reference(
                label, '<?xml version="1.0"?>\n<trace-query-result>\n' + body + "</trace-query-result>\n"
            )
            occ = report["scopes"][0]["counters"]["kernel_occupancy"]
            self.assertEqual(occ["samples"], 2)
            self.assertAlmostEqual(occ["value"], 60.0)

        # Direct sweep stress: arbitrary out-of-order samples across disjoint gaps vs _covered.
        windows = [[0.0, 10.0], [20.0, 30.0], [45.0, 55.0], [80.0, 90.0]]
        state = metal_counters._XctraceState(windows=windows)
        spans = [
            (85.0, 95.0), (15.0, 25.0), (12.0, 18.0), (-5.0, 5.0), (35.0, 85.0),
            (10.0, 20.0), (10.0, 22.0), (28.0, 48.0), (0.0, 90.0), (92.0, 99.0),
            (15.0, 19.0), (15.0, 25.0), (50.0, 52.0), (31.0, 44.0), (31.0, 46.0),
        ]
        for s0, e0 in spans:
            self.assertAlmostEqual(state.covered(s0, e0), metal_counters._covered(windows, s0, e0))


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
