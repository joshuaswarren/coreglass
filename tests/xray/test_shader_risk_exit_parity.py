"""G12: broadcast, bank-conflict and spill-risk receipts end `xray` with the same exit code in the app as in a shell.

The three signals are static evidence of a Metal AIR profile or of Vulkan shader statistics. tests/test_xray_kernel_resources.py
has their numbers. Here each receipt runs from the form of the app (POST /api/tools/run) and as its own process, and the text,
the error and the written file must be the same too. A signal never decides the code of a read: only a receipt that does not
parse (2), a finding of the Vulkan audit or of --validate (1), or a counter that a gate reads (3) does.
"""
import json
import subprocess
import sys
import tempfile
import unittest
import urllib.parse
from pathlib import Path

import test_app_cli_runs as app_runs
import test_gui_parity as gui
from xray.test_metal_air_metrics import PROFILE

from coreglass import xray
from coreglass.__main__ import build_parser

REPORT = "saved.json"
BROADCAST, BANK, SPILL = "subgroup_broadcast", "threadgroup_bank_conflict", "register_spill"
# every field of the profile that one of the three signals reads
SIGNALS = ("subgroup_broadcasts", "simd_broadcasts", "uniform_loads", "loop_uniform_loads", "workgroup_stride_bytes",
           "threadgroup_stride_bytes", "tg_arrays", "bank_conflict_details", "bank_conflict_arrays",
           "spill_bytes", "spill_stores", "spill_loads", "vgprs", "gprs", "registers")


def metal(**air):
    """A metal-xray profile that carries no signal except those in `air`."""
    doc = json.loads(PROFILE.read_text())
    profile = doc["air_profile"]
    for key in SIGNALS:
        profile.pop(key, None)
    profile.update({"est_live_regs_32b": 0, **air})
    return json.dumps(doc).encode()


def vulkan(**stats):
    """The statistics of one RADV shader. An underscore in a name stands for a space."""
    lines = {"SGPRs": 32, "VGPRs": 64, **{key.replace("_", " "): value for key, value in stats.items()}}
    body = "".join(f"{key}: {value}\n" for key, value in lines.items())
    return f"tile:\n*** SHADER STATS ***\n{body}********************\n".encode()


# receipt -> (its bytes, the status of each signal in the report)
VALID = {
    "metal-none.json": (metal(), {}),
    "metal-broadcast.json": (metal(simd_broadcasts=3), {BROADCAST: "reported"}),
    "metal-broadcast-zero.json": (metal(simd_broadcasts=0), {BROADCAST: "zero"}),
    "metal-uniform.json": (metal(loop_uniform_loads=5), {BROADCAST: "candidate"}),
    "metal-bank.json": (metal(tg_arrays=[{"name": "tile", "row_stride_bytes": 128}]), {BANK: "risk"}),
    "metal-bank-named.json": (metal(bank_conflict_arrays=["tile[32x64]"]), {BANK: "risk"}),
    "metal-spill.json": (metal(spill_bytes=64), {SPILL: "reported"}),
    "metal-spill-zero.json": (metal(spill_bytes=0), {SPILL: "zero"}),
    "metal-pressure.json": (metal(est_live_regs_32b=252), {SPILL: "risk"}),
    "vulkan-none.log": (vulkan(), {}),
    "vulkan-broadcast.log": (vulkan(Subgroup_broadcasts=2), {BROADCAST: "reported"}),
    "vulkan-uniform.log": (vulkan(Uniform_loads=4), {BROADCAST: "candidate"}),
    "vulkan-bank.log": (vulkan(Workgroup_stride_bytes=128), {BANK: "risk"}),
    "vulkan-padded.log": (vulkan(Workgroup_stride_bytes=132), {}),
    "vulkan-spill.log": (vulkan(Spilled_VGPRs=4, Spilled_SGPRs=0), {SPILL: "reported"}),
    "vulkan-pressure.log": (vulkan(VGPRs=252), {SPILL: "risk"}),
}
# a field that is no whole, nonnegative count is no evidence: the rest of the receipt still reads, and no signal is made up
BAD_COUNTS = (-1, 1.5, "3", True, None, [3], {"ops": 3}, 2**64, 10**400)
BAD_FIELDS = {
    **{f"metal-{field}-{i}.json": (metal(**{field: value}), {})
       for field in ("simd_broadcasts", "spill_bytes", "est_live_regs_32b") for i, value in enumerate(BAD_COUNTS)},
    **{f"metal-stride-{i}.json": (metal(tg_arrays=[{"name": "tile", "row_stride_bytes": value}]), {})
       for i, value in enumerate(BAD_COUNTS)},
    "metal-arrays-text.json": (metal(tg_arrays="tile"), {}),
    "metal-arrays-numbers.json": (metal(bank_conflict_arrays=[3, None, {"a": 1}, " "]), {}),
    "vulkan-broadcast-negative.log": (vulkan(Subgroup_broadcasts=-2), {}),
    "vulkan-broadcast-text.log": (vulkan(Subgroup_broadcasts="two"), {}),
    "vulkan-stride-text.log": (vulkan(Workgroup_stride_bytes="wide"), {}),
}
READS = {name: statuses for name, (_, statuses) in {**VALID, **BAD_FIELDS}.items()}
# receipt -> (its bytes, part of the reason)
REFUSED = {
    "metal-torn.json": (metal(simd_broadcasts=3)[:200], "unrecognized receipt format"),
    "metal-evidence-list.json": (metal(spill_bytes=64, field_evidence=["spill_bytes"]), "parser failed"),
    "metal-profile-list.json": (json.dumps({"cost_estimate": {}, "air_profile": [3]}).encode(), "parser failed"),
    "vulkan-no-stats.log": (b"Subgroup broadcasts: 2\n", "unrecognized receipt format"),
    "empty.json": (b"", "unrecognized receipt format"),
}
FILES = {name: body for name, (body, _) in {**VALID, **BAD_FIELDS, **REFUSED}.items()}
FORMS = ({}, {"--summary": True}, {"--term": True}, {"--json": True, "--out": "out.json"})


def diff(before, after, **more):
    return {"--diff": [before, after], "--counter-gate": "0", "--out": "out.json", **more}


# (what is typed into the form, exit code, part of the error)
DIFFS = (
    (diff("metal-spill-zero.json", "metal-spill-zero.json"), 0, ""),
    (diff("metal-spill-zero.json", "metal-spill.json"), 3, "counter-gate:"),
    (diff("metal-spill.json", "metal-spill-zero.json"), 0, ""),
    (diff("vulkan-none.log", "vulkan-pressure.log"), 3, "counter-gate:"),  # more registers, which are a counter
    # a broadcast or a stride is no counter: a pair that differs only in it trips no gate
    (diff("vulkan-none.log", "vulkan-broadcast.log"), 0, ""),
    (diff("vulkan-none.log", "vulkan-bank.log"), 0, ""),
    (diff("metal-spill-zero.json", "metal-torn.json"), 2, "--diff after: no attribution rows parsed"),
    (diff("metal-spill-zero.json", "missing.json"), 2, "--diff: no such file: missing.json"),
)
AUDITS = (
    ("vulkan-none.log", 0, ""),
    ("vulkan-broadcast.log", 0, ""),
    ("vulkan-uniform.log", 0, ""),
    ("vulkan-bank.log", 0, ""),
    ("vulkan-pressure.log", 0, ""),  # a prediction is no finding
    ("vulkan-spill.log", 1, ""),
    ("vulkan-broadcast-text.log", 0, ""),
    ("missing.log", 2, "missing.log"),
)


class ShaderRiskExitParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = build_parser()

    def alike(self, cases, files=FILES):
        """Run each case on both sides and compare the code, the text, the error and out.json. Return what the shell gave."""
        ends = []
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            for values, code, reason in cases:
                with self.subTest(values=values):
                    in_app, in_shell = app_runs.both(app, port, self.parser, Path(tmp), files, "xray", values)
                    self.assertEqual((in_app[0], in_shell[0]), (code, code), in_shell[2])
                    self.assertEqual(in_app, in_shell)
                    self.assertIn(reason, in_shell[2])
                    if not reason:
                        self.assertEqual(in_shell[2], "")
                    ends.append(in_shell)
        self.assertEqual(len(ends), len(cases))
        return ends

    def test_each_signal_ends_alike_in_each_form_of_the_output(self):
        self.alike([({"paths": [name], **form}, 0, "") for form in FORMS for name in VALID])

    def test_a_refused_receipt_ends_with_2_and_the_reason_in_each_form_of_the_output(self):
        self.alike([({"paths": [name], **form}, 2, reason) for form in FORMS[:-1] for name, (_, reason) in REFUSED.items()])
        # the file that --out leaves names the receipt as skipped and has no kernel
        ends = self.alike([({"paths": [name], **FORMS[-1]}, 2, reason) for name, (_, reason) in REFUSED.items()])
        for (name, (_, reason)), end in zip(REFUSED.items(), ends, strict=True):
            with self.subTest(receipt=name):
                report = json.loads(end[3])
                skipped, = report["skipped"]
                self.assertEqual(skipped["src"], name)
                self.assertIn(reason, skipped["error"])
                self.assertEqual((report["tools"], report.get("kernels")), ([], None))

    def test_a_malformed_field_ends_alike_and_makes_up_no_signal(self):
        # the statuses show that the codes are those of the reader of these signals
        ends = self.alike([({"paths": [name], "--json": True}, 0, "") for name in READS])
        for (name, expected), end in zip(READS.items(), ends, strict=True):
            with self.subTest(receipt=name):
                report = json.loads(end[1])
                kernel, = report["kernels"]
                hints = kernel.get("shader_analysis", {})
                self.assertEqual({kind: hint["status"] for kind, hint in hints.items()}, expected)
                counts = {kind: {status: 1} for kind, status in expected.items()}
                self.assertEqual(report.get("shader_summary"), {"kernels_with_evidence": 1, **counts} if counts else None)

    def test_a_refused_receipt_next_to_a_good_one_is_named_and_ends_with_0(self):
        end, = self.alike([({"paths": ["metal-torn.json", "vulkan-bank.log"], "--json": True}, 0, "")])
        self.assertIn("metal-torn.json", json.dumps(json.loads(end[1])["skipped"]))

    def test_a_gate_reads_the_spill_counter_and_no_prediction(self):
        self.alike(DIFFS)

    def test_the_vulkan_audit_fails_on_a_spill_and_on_no_prediction(self):
        self.alike([({"--vulkan-stats": [name], **form}, code, reason)
                    for form in ({}, {"--json": True, "--out": "out.json"}) for name, code, reason in AUDITS])

    def test_a_saved_report_ends_with_1_when_its_evidence_was_changed(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("metal-pressure.json", "vulkan-uniform.log", "vulkan-bank.log")]
            for path in paths:
                path.write_bytes(FILES[path.name])
            good = json.dumps(xray.ingest(paths))
        self.alike([({"--validate": [REPORT]}, 0, "")], {REPORT: good.encode()})

        def measured(report):
            report["kernels"][0]["shader_analysis"][SPILL]["prov"] = "measured"

        def unknown_status(report):
            report["kernels"][1]["shader_analysis"][BROADCAST]["status"] = "certain"

        def no_object(report):
            report["kernels"][2]["shader_analysis"][BANK] = "risk"

        def miscounted(report):
            report["shader_summary"][BANK]["risk"] = 2

        for change in (measured, unknown_status, no_object, miscounted):
            with self.subTest(change=change.__name__):
                report = json.loads(good)
                change(report)
                end, = self.alike([({"--validate": [REPORT]}, 1, "")], {REPORT: json.dumps(report).encode()})
                self.assertIn("shader_", end[1])

    def test_the_ingest_endpoint_takes_a_receipt_only_when_the_shell_ends_with_0(self):
        codes = {**dict.fromkeys(VALID, 0), "metal-simd_broadcasts-0.json": 0, "metal-spill_bytes-0.json": 0,
                 "metal-stride-0.json": 0, "vulkan-broadcast-text.log": 0, **dict.fromkeys(REFUSED, 2)}
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            app_runs.put(Path(tmp), FILES)
            for name, code in codes.items():
                with self.subTest(receipt=name):
                    path = Path(tmp) / name
                    shell = subprocess.run([sys.executable, "-m", "coreglass", "xray", str(path)], cwd=app_runs.ROOT,
                                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, check=False)
                    query = urllib.parse.urlencode({"path": path})
                    status, answer = gui.call(port, f"/api/xray/ingest?{query}", {}, {app_runs.KEY: app.key})
                    self.assertEqual((shell.returncode, status), (code, 400 if code else 200), answer)
            kept = {file["name"] for file in app.xray_receipts()["files"]}
            self.assertEqual(kept, {name for name, code in codes.items() if code == 0})


if __name__ == "__main__":
    unittest.main()
