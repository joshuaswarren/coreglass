"""G12: `xray` on what mil-hwxc makes of an ANE MIL program ends with the same exit code in the app as in a shell.

tests/test_xray_dispatch_counters.py has the numbers. Here each receipt of the compiler (dispatch plan, ANEC package, compile
log, benchmark) runs from the form of the app (POST /api/tools/run) and as its own process, and the text, the error and the
written file must be the same too. POST /api/xray/ingest has no exit code: it must take a receipt when the shell ends with 0
and refuse it when the shell does not.
"""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
import urllib.parse
from pathlib import Path

import test_app_cli_runs as app_runs
import test_gui_parity as gui

from coreglass import xray
from coreglass.__main__ import build_parser

FIXTURES = Path(__file__).parents[1] / "fixtures" / "xray"
PLAN, PACKAGE, BENCHMARK = (json.loads((FIXTURES / name).read_text())
                            for name in ("hwxc-plan.json", "ane-package-v2.json", "hwxc-benchmark.json"))
LOG = b"compiled target=H13 artifacts=2 format=anec output=programs\n"
REPORT = "saved.json"


def plan(**first):
    """The plan of the fixture, with other fields in its first program."""
    doc = copy.deepcopy(PLAN)
    doc["programs"][0].update(first)
    return doc


def slower(times):
    doc = copy.deepcopy(BENCHMARK)
    for program in doc["programs"]:
        submit = program["submitSeconds"]
        submit["samples"] = [value * times for value in submit["samples"]]
        submit["medianSeconds"] *= times
    return doc


CHAIN = {"schema": "mil-hwxc.h14-anec-package.v1", "schedule": "chain",
         "programs": [{"operation": "chain", "encoder": "composed-chain", "taskDescriptors": 3, "fused": ["bias_out", "y"]}],
         "tasks": [{"index": i, "operation": op} for i, op in enumerate(("matmul", "matmul", "add"))]}
FILES = {name: json.dumps(doc).encode() for name, doc in {
    "plan.json": PLAN,
    "package.json": PACKAGE,
    "benchmark.json": BENCHMARK,
    "slow.json": slower(10),
    "chain.json": CHAIN,
    # the task map is cut, so the mix of the chain is unknown: that is in the report, and no failed run
    "no-map.json": {**CHAIN, "tasks": CHAIN["tasks"][:1]},
    # a spill, an SRAM budget that is exceeded and 100 times the descriptors: findings, and no failed run
    "spill.json": {**plan(taskDescriptors=400, sramBytes=4096, dmaSpillBytes=512), "sramBudgetBytes": 1024},
    "untrusted.json": plan(taskDescriptors="4", inputs=None),
    "no-program.json": {"schema": PACKAGE["schema"], "programs": []},
    "other-schema.json": {**PLAN, "schema": "mil-hwxc.h13-linux-plan"},
}.items()} | {
    "compile.log": LOG,
    "torn.json": json.dumps(PLAN).encode()[:200],
    "torn.log": LOG.replace(b"=2", b"=two"),
    "empty.json": b"",
}
UNREAD = "nothing to report on. "
# receipt -> (exit code of the plain read, part of the error)
READS = {name: (0, "") for name in ("plan.json", "package.json", "benchmark.json", "chain.json", "no-map.json", "spill.json",
                                    "untrusted.json", "compile.log")}
READS["no-program.json"] = (1, "not a parseable xray receipt: no-program.json")  # it is read, and there is no row in it
READS |= {name: (2, f"{UNREAD}{name}: ") for name in ("other-schema.json", "torn.json", "torn.log", "empty.json")}
FORMS = ({}, {"--json": True}, {"--summary": True}, {"--term": True}, {"--json": True, "--out": "out.json"})
# (what is typed into the form, exit code, part of the error)
MIXED = (
    ({"paths": ["plan.json", "package.json", "compile.log"]}, 0, ""),
    ({"paths": ["torn.json", "plan.json"]}, 0, ""),  # one good receipt is enough
    ({"paths": ["torn.json", "torn.log"]}, 2, UNREAD),
    ({"paths": ["missing.json"]}, 2, "missing.json"),
)


def diff(before, after, gate, percent="0"):
    return {"--diff": [before, after], gate: percent, "--out": "out.json"}


NO_COUNTERS = "no kernel has counters on both sides"
DIFFS = tuple((diff("plan.json", after, gate), code or same, reason or why) for gate, same, why in (
    ("--ci-gate", 0, ""),  # compile counters are no time and no rate, so not even 0% makes them a regression
    ("--counter-gate", 3, NO_COUNTERS),  # nor are they counters of a kernel: the gate checked nothing and fails closed
) for after, code, reason in (
    ("plan.json", 0, ""),
    ("spill.json", 0, ""),
    ("package.json", 0, ""),
    ("torn.json", 2, "--diff after: no attribution rows parsed"),
    ("missing.json", 2, "--diff: no such file: missing.json"),
)) + (
    # the gate does work on a receipt of the same compiler that has times
    (diff("benchmark.json", "benchmark.json", "--ci-gate", "5"), 0, ""),
    (diff("benchmark.json", "slow.json", "--ci-gate", "5"), 3, "ci-gate"),
    (diff("slow.json", "benchmark.json", "--ci-gate", "5"), 0, ""),
)


class AneMilExitParity(unittest.TestCase):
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

    def test_each_receipt_ends_alike_in_each_form_of_the_output(self):
        self.alike([({"paths": [name], **form}, *end) for form in FORMS for name, end in READS.items()])

    def test_the_mil_breakdown_is_in_the_report_that_ends_with_0(self):
        # without this the codes could be those of a reader that knows nothing of MIL
        names = ("plan.json", "package.json", "chain.json", "no-map.json", "spill.json")
        found = []
        for end in self.alike([({"paths": [name], "--json": True}, 0, "") for name in names]):
            report = json.loads(end[1])
            rows = {(row.get("scope"), row["counter"]): row["value"] for row in report["attribution"]}
            found.append((report["tools"], rows, " ".join(report["flags"])))
        of_plan, of_package, of_chain, of_no_map, of_spill = found
        self.assertEqual([tools for tools, _, _ in found],
                         [[f"mil-hwxc:{kind}"] for kind in ("plan", "anec-package", "anec-package", "anec-package", "plan")])
        self.assertEqual((of_plan[1]["MIL conv2d", "ane_op_programs"], of_plan[1]["MIL matmul", "ane_op_programs"]), (1, 1))
        self.assertEqual(of_package[1]["MIL matmul", "ane_op_programs"], 1)
        self.assertEqual((of_chain[1]["MIL matmul", "ane_chain_tasks"], of_chain[1]["MIL add", "ane_chain_tasks"]), (2, 1))
        self.assertEqual(of_chain[1]["program 0 (chain)", "ane_fused_results"], 2)
        self.assertNotIn("ane_chain_tasks", {counter for _, counter in of_no_map[1]})
        self.assertEqual(of_spill[1]["program 0 (conv2d)", "ane_sram_over_budget_bytes"], 3072)
        self.assertIn("512 B reported DMA spill", of_spill[2])
        self.assertNotIn("spill", of_plan[2])

    def test_several_receipts_and_a_missing_one_end_alike(self):
        self.alike(MIXED)

    def test_a_diff_of_two_receipts_ends_alike(self):
        for (values, code, _), end in zip(DIFFS, self.alike(DIFFS)):
            with self.subTest(values=values):
                # a gate that fails leaves its evidence, and a refused run leaves no file
                self.assertEqual(end[3] is not None, code != 2)

    def test_a_saved_report_ends_alike_when_it_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            path.write_bytes(FILES["plan.json"])
            report = xray.ingest([path])
        good = json.dumps(report).encode()
        del report["attribution"][0]["value"]
        self.alike([({"--validate": [REPORT]}, 0, "")], {REPORT: good})
        self.alike([({"--validate": [REPORT]}, 1, "")], {REPORT: json.dumps(report).encode()})

    def test_the_ingest_endpoint_takes_a_receipt_only_when_the_shell_ends_with_0(self):
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            app_runs.put(Path(tmp), FILES)
            for name, (code, _) in READS.items():
                with self.subTest(receipt=name):
                    path = Path(tmp) / name
                    shell = subprocess.run([sys.executable, "-m", "coreglass", "xray", str(path)], cwd=app_runs.ROOT,
                                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, check=False)
                    query = urllib.parse.urlencode({"path": path})
                    status, answer = gui.call(port, f"/api/xray/ingest?{query}", {}, {app_runs.KEY: app.key})
                    self.assertEqual((shell.returncode, status), (code, 400 if code else 200), answer)
            kept = {file["name"] for file in app.xray_receipts()["files"]}
            self.assertEqual(kept, {name for name, (code, _) in READS.items() if code == 0})


if __name__ == "__main__":
    unittest.main()
