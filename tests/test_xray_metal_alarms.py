"""Workbook #359 (DeeStiz/quench transfer): metal-xray spill/code-size cliffs.

The alarms close the gap where a kernel's compile shape regresses while every
millisecond still looks fine: explicit spill counters appearing or growing, a
PSO maxThreadsPerThreadgroup drop (metal-xray's own "register-spill occupancy
cliff"), a threadgroup-SRAM growth that crosses an Apple7/8 residency tier, and
a shader that balloons (the quench kernel whose fix landed as the mirror-image
cliff: 217 KB code / 2,928 B spill -> 6.6 KB / 0 spill). A null or absent
counter is an unknown — the tests keep the anti-fabrication rule: no absent
field ever manufactures a spill row, and an improvement cliff never alarms.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import test_gui_parity as gui

from coreglass import apppage, theme, xray, xray_schema


def receipt(*, spill_bytes=None, spill_stores=None, spill_loads=None,
            code_size_bytes=None, static_tg_bytes=4096, pso_threads=640,
            function_name="fixture_gemm_kernel"):
    """A minimal metal-xray analyze receipt with the compile-shape fields."""
    air = {"function_name": function_name, "est_live_regs_32b": 96}
    if static_tg_bytes is not None:
        air["static_tg_bytes"] = static_tg_bytes
    if pso_threads is not None:
        air["pso_max_threads_per_tg"] = pso_threads
    if spill_bytes is not None:
        air["spill_bytes"] = spill_bytes
    if spill_stores is not None:
        air["spill_stores"] = spill_stores
    if spill_loads is not None:
        air["spill_loads"] = spill_loads
    if code_size_bytes is not None:
        air["code_size_bytes"] = code_size_bytes
    return {"chip": "m5-max-fixture", "backend": "metal",
            "cost_estimate": {"function_name": function_name, "family": "gemm",
                              "primary_bottleneck": "memory"},
            "air_profile": air}


def parsed(d):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "receipt.json"
        path.write_text(json.dumps(d))
        return xray.parse(path)


def rows(rec, label):
    return [r for r in rec["attribution"] if r["label"] == label]


def report_of(d, tmp, name):
    p = Path(tmp) / name
    p.write_text(json.dumps(d))
    return xray.ingest([p])


def alarm_kinds(d):
    return [a["alarm"] for a in d.get("alarms") or []]


class MetalSpillParse(unittest.TestCase):
    def test_spill_and_code_size_rows_reach_the_record(self):
        rec = parsed(receipt(spill_bytes=2928, code_size_bytes=222208))
        spill = rows(rec, "register spill")
        self.assertEqual(len(spill), 1)
        self.assertEqual(spill[0]["value"], 2928)
        self.assertEqual(spill[0]["unit"], "B")
        code = rows(rec, "shader code size")
        self.assertEqual(len(code), 1)
        self.assertEqual(code[0]["value"], 222208)
        self.assertTrue(any("register spill" in f and "2928" in f for f in rec["flags"]))

    def test_stores_and_loads_alias_sums(self):
        rec = parsed(receipt(spill_stores=1500, spill_loads=1428))
        self.assertEqual(rows(rec, "register spill")[0]["value"], 2928)

    def test_measured_zero_stays_a_row_without_a_flag(self):
        rec = parsed(receipt(spill_bytes=0))
        self.assertEqual(rows(rec, "register spill")[0]["value"], 0)
        self.assertFalse(any("register spill" in f for f in rec["flags"]))

    def test_absent_counters_stay_unknown(self):
        rec = parsed(receipt())
        self.assertEqual(rows(rec, "register spill"), [])
        self.assertEqual(rows(rec, "shader code size"), [])

    def test_new_rows_satisfy_the_schema_contract(self):
        rec = parsed(receipt(spill_bytes=2928, code_size_bytes=222208))
        findings = xray_schema.receipt_findings(rec)
        self.assertFalse(xray_schema.has_errors(findings),
                         json.dumps(xray_schema.summarize(findings), indent=1))
        rep = xray.build_report([rec], [])
        findings = xray_schema.report_findings(rep)
        self.assertFalse(xray_schema.has_errors(findings),
                         json.dumps(xray_schema.summarize(findings), indent=1))


CLEAN = dict(spill_bytes=0, code_size_bytes=6758, static_tg_bytes=4096, pso_threads=640)
REGRESSED = dict(spill_bytes=2928, code_size_bytes=222208, static_tg_bytes=12288, pso_threads=512)


class DiffAlarms(unittest.TestCase):
    def diff(self, before_d, after_d):
        with tempfile.TemporaryDirectory() as tmp:
            b = report_of(before_d, tmp, "before.json")
            a = report_of(after_d, tmp, "after.json")
            return xray.diff(b, a)

    def test_the_full_cliff_fires_every_alarm_and_trips_the_gate(self):
        d = self.diff(receipt(**CLEAN), receipt(**REGRESSED))
        kinds = alarm_kinds(d)
        self.assertEqual(sorted(set(kinds)),
                         sorted(["register_spill", "tg_residency_cliff", "code_size_cliff"]))
        # spill appearing on a zero baseline: the delta row is the tagged regression
        spill_rows = [r for r in d["deltas"] if r["label"] == "register spill"]
        self.assertTrue(spill_rows and spill_rows[0]["alarm"] == "register_spill"
                        and spill_rows[0]["direction"] == "regression")
        worst = xray.diff_gate(d)
        self.assertIsNotNone(worst)  # a 0 -> 2928 B spill move is an infinite-percent trip
        self.assertEqual(worst[1]["label"], "register spill")

    def test_pso_cap_drop_is_a_named_register_spill_alarm(self):
        d = self.diff(receipt(**CLEAN), receipt(**{**CLEAN, "pso_threads": 512}))
        self.assertEqual(alarm_kinds(d), ["register_spill"])
        note = d["alarms"][0]["note"]
        self.assertIn("maxThreadsPerThreadgroup", note)
        self.assertEqual(d["alarms"][0]["before"], 640)
        self.assertEqual(d["alarms"][0]["after"], 512)

    def test_tg_growth_crossing_a_residency_tier_alarms(self):
        d = self.diff(receipt(**CLEAN), receipt(**{**CLEAN, "static_tg_bytes": 12288}))
        self.assertEqual(alarm_kinds(d), ["tg_residency_cliff"])
        self.assertIn("4 -> 2 TGs/core", d["alarms"][0]["note"])

    def test_tier_edge_thresholds(self):
        from coreglass import xray as xr
        self.assertEqual(xr._tg_residency_tier(8192), 4)
        self.assertEqual(xr._tg_residency_tier(8193), 3)
        self.assertEqual(xr._tg_residency_tier(10922), 3)
        self.assertEqual(xr._tg_residency_tier(16384), 2)
        self.assertEqual(xr._tg_residency_tier(32768), 1)
        self.assertEqual(xr._tg_residency_tier(32769), 0)
        self.assertIsNone(xr._tg_residency_tier(None))
        self.assertIsNone(xr._tg_residency_tier("4096"))

    def test_small_edits_never_alarm(self):
        d = self.diff(receipt(**CLEAN),
                      receipt(**{**CLEAN, "code_size_bytes": 12288, "static_tg_bytes": 8192}))
        self.assertEqual(d.get("alarms"), None)
        self.assertIsNone(xray.diff_gate(d))

    def test_the_quench_win_direction_is_not_an_alarm(self):
        # 217 KB / 2,928 B spill -> 6.6 KB / 0 spill: the cliff that caught the win
        d = self.diff(receipt(**REGRESSED), receipt(**CLEAN))
        self.assertEqual(d.get("alarms"), None)
        spill_rows = [r for r in d["deltas"] if r["label"] == "register spill"]
        self.assertTrue(spill_rows and spill_rows[0]["before"] == 2928
                        and spill_rows[0]["after"] == 0)

    def test_a_new_kernel_with_spills_alarms_without_a_gate_trip(self):
        # the baseline never measured a spill counter, so the row is new, not matched
        d = self.diff(receipt(code_size_bytes=6758), receipt(spill_bytes=2928, code_size_bytes=6758))
        self.assertEqual(alarm_kinds(d), ["register_spill"])
        self.assertIsNone(d["alarms"][0]["before"])  # no baseline to measure against
        new_rows = [r for r in d["new"] if r["label"] == "register spill"]
        self.assertTrue(new_rows and new_rows[0]["alarm"] == "register_spill")
        self.assertIsNone(xray.diff_gate(d))  # new rows never trip the gate

    def test_unchanged_spills_are_not_an_alarm(self):
        d = self.diff(receipt(**{**CLEAN, "spill_bytes": 2928}),
                      receipt(**{**REGRESSED, "spill_bytes": 2928, "pso_threads": 640}))
        self.assertEqual(alarm_kinds(d),
                         ["tg_residency_cliff", "code_size_cliff"])  # spill move, not a spill alarm

    def test_non_metal_rows_never_alarm(self):
        rows_ = [{"component": "gpu", "label": "register spill", "value": 2928,
                  "unit": "B", "tool": "cuda-xray:analyze", "tool_name": "cuda-xray",
                  "tool_kind": "cuda-xray:analyze", "src": "s", "prov": "measured"}]
        b = {"schema": xray.REPORT_SCHEMA, "tools": [], "sources": [], "flags": [],
             "skipped": [], "attribution": [dict(rows_[0], value=0)]}
        a = {"schema": xray.REPORT_SCHEMA, "tools": [], "sources": [], "flags": [],
             "skipped": [], "attribution": rows_}
        self.assertEqual(xray.diff(b, a).get("alarms"), None)


class CliAndGuiParity(unittest.TestCase):
    """The alarms reach the CLI JSON, the markdown, the ci-gate and the X-Ray
    page as the same rows — one model, four faces."""

    def write_reports(self, folder):
        b = xray.ingest([_receipt_file(folder, "b-raw.json", receipt(**CLEAN))])
        a = xray.ingest([_receipt_file(folder, "a-raw.json", receipt(**REGRESSED))])
        (folder / "before.json").write_text(json.dumps(b))
        (folder / "after.json").write_text(json.dumps(a))
        return xray.diff(b, a)

    def test_cli_json_markdown_and_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            expected = self.write_reports(folder)
            cli = subprocess.run(
                [sys.executable, "-m", "coreglass", "xray", "--diff",
                 str(folder / "before.json"), str(folder / "after.json")],
                text=True, capture_output=True, timeout=30, check=False)
            self.assertEqual(cli.returncode, 0, cli.stderr)

            def bad_constant(value):
                self.fail(f"the CLI wrote a non-JSON number: {value}")

            on_cli = json.loads(cli.stdout, parse_constant=bad_constant)
            self.assertEqual(on_cli.get("alarms"), expected.get("alarms"))
            md = subprocess.run(
                [sys.executable, "-m", "coreglass", "xray", "--diff",
                 str(folder / "before.json"), str(folder / "after.json"), "--compare"],
                text=True, capture_output=True, timeout=30, check=False)
            self.assertIn("## Alarms", md.stdout)
            self.assertIn("register_spill", md.stdout)
            self.assertIn("code_size_cliff", md.stdout)
            gate = subprocess.run(
                [sys.executable, "-m", "coreglass", "xray", "--diff",
                 str(folder / "before.json"), str(folder / "after.json"), "--ci-gate", "5"],
                text=True, capture_output=True, timeout=30, check=False)
            self.assertEqual(gate.returncode, 3, gate.stderr)
            self.assertIn("register spill", gate.stderr)

    def test_gui_diff_api_carries_the_same_alarms(self):
        with gui.served() as (_, port):
            folder = gui_folder()
            expected = self.write_reports(folder)
            code, on_page = gui.call(port, "/api/xray/diff?before=before.json&after=after.json")
            self.assertEqual(code, 200, on_page)
            self.assertEqual(on_page.get("alarms"), expected.get("alarms"))

    def test_page_renders_alarm_blocks(self):
        page = apppage.render(theme.SYNTHWAVE)
        self.assertIn("d.alarms", page)
        self.assertIn("a.alarm", page)


def gui_folder():
    from coreglass import app as appmod
    folder = appmod.DATA / "xray"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _receipt_file(folder, name, d):
    p = folder / name
    p.write_text(json.dumps(d))
    return p


if __name__ == "__main__":
    unittest.main()
