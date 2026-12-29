"""Static synchronization sites in Vulkan compute disassembly, not dynamic barrier counts."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import xray, xray_schema
from coreglass.__main__ import main

FIXTURE = Path(__file__).parent / "fixtures" / "receipts" / "spirv-barriers.spvasm"


def cli(*args):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        main(["xray", *map(str, args)])
    return out.getvalue()


class SpirvBarriers(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "shader.txt"
        self.module = FIXTURE.read_text()

    def counters(self, text):
        self.path.write_text(text)
        report = xray.ingest([self.path])
        self.assertEqual(report["skipped"], [])
        return {k["kernel"]: k["counters"] for k in report["kernels"]}

    def test_cli_reports_distinct_sites_per_entry_not_calls_or_dead_code(self):
        report = json.loads(cli(FIXTURE, "--json"))
        self.assertEqual(xray_schema.report_findings(report), [])
        self.assertEqual(report["tools"], ["vulkan:spirv-barriers"])
        self.assertEqual({k["kernel"]: k["counters"] for k in report["kernels"]}, {
            "reduce": {"control_barriers": 2, "workgroup_barriers": 1, "subgroup_barriers": 1, "memory_barriers": 1},
            "copy": {"control_barriers": 1, "workgroup_barriers": 0, "subgroup_barriers": 1, "memory_barriers": 1},
        })
        self.assertEqual({r["prov"] for r in report["compile"]}, {"modeled"})
        self.assertEqual(report["sources"], [str(FIXTURE)])
        self.assertFalse(report["attribution"])
        self.assertIn("2 sites | reduce: OpControlBarrier", cli(FIXTURE))
        term = cli(FIXTURE, "--term")
        self.assertIn("copy: OpMemoryBarrier", term)
        self.assertIn("static", term.lower())

    def test_diff_uses_execution_not_memory_scope_and_does_not_gate_a_scope_change(self):
        self.path.write_text(self.module.replace("OpControlBarrier %workgroup", "OpControlBarrier %subgroup"))
        block = json.loads(cli("--diff", FIXTURE, self.path, "--counter-gate", 0))["kernel_counters"]
        self.assertEqual((block["compared"], block["unchanged"], block["worse"]), (2, 1, 0))
        self.assertEqual({(r["kernel"], r["counter"], r["delta"], r["change"]) for r in block["rows"]}, {
            ("reduce", "workgroup_barriers", -1, "changed"), ("reduce", "subgroup_barriers", 1, "changed"),
        })

    def test_unresolved_scope_keeps_totals_but_not_a_false_split(self):
        text = self.module.replace("%workgroup = OpConstant", "%workgroup = OpSpecConstant")
        rows = self.counters(text)
        self.assertEqual(rows["reduce"], {"control_barriers": 2, "memory_barriers": 1})
        self.assertEqual(rows["copy"]["subgroup_barriers"], 1)
        self.assertIn("reduce", " ".join(xray.parse(self.path)["flags"]))

    def test_multiline_debug_strings_comments_and_other_opcodes_are_not_sites(self):
        debug = ('%source = OpString "source; text\nOpControlBarrier %workgroup %workgroup %none\n'
                 'OpMemoryBarrier %workgroup %acq_rel_wg\n"\n; OpControlBarrier %a %b %c\n')
        text = self.module.replace('"copy"', '"copy; fast"').replace("%third = OpFunctionCall %void %sync", debug)
        text = text.replace("%b = OpLabel", "%b = OpLabel ; OpMemoryBarrier %x %y\nOpControlBarrierWaitEXT %x %y %z")
        rows = self.counters(text)
        self.assertEqual(rows["copy; fast"], dict.fromkeys(rows["reduce"], 0))

    def test_nested_calls_and_non_compute_entries(self):
        text = self.module.replace("GLCompute %copy", "Fragment %copy")
        text = text.replace("%c = OpLabel", "%c = OpLabel\n%nested = OpFunctionCall %void %unused")
        rows = self.counters(text)
        self.assertEqual(set(rows), {"reduce"})
        self.assertEqual(rows["reduce"]["workgroup_barriers"], 2)

    def test_no_report_from_partial_or_unrelated_text(self):
        for text in (self.module.replace("GLCompute", "Fragment"), self.module.split("%sync = OpFunction")[0],
                     self.module.rsplit("OpFunctionEnd", 1)[0],
                     self.module.replace("OpMemoryModel", "; OpMemoryModel"),
                     self.module.replace('"reduce"', '"reduce'),
                     self.module.replace("%c = OpLabel", ""),
                     self.module.replace("%sync = OpFunction", "%x = OpFunction"),
                     self.module.replace("OpMemoryBarrier %workgroup %acq_rel_wg", "OpMemoryBarrier %workgroup"),
                     '; OpEntryPoint GLCompute %main "main"\n; OpMemoryModel Logical GLSL450\n'):
            with self.subTest(end=text[-70:]):
                self.path.write_text(text)
                report = xray.ingest([self.path])
                self.assertEqual(report["tools"], [])
                self.assertEqual(report["compile"], [])
                self.assertEqual(report["skipped"][0]["src"], str(self.path))
