"""G12: `xray` on the L2 sectors of a CUDA SASS receipt ends with the same exit code in the app as in a shell.

The receipt is the Source page of Nsight Compute as CSV, with theoretical L2 sectors for each SASS address. The fixture has
sector columns and stall samples. The valid receipts here also come with the sectors alone, so a reader that knows only the
samples cannot end with 0. Exit 2 is also the code of a usage error, so each refusal must name its reason.
"""
import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
import urllib.parse
from pathlib import Path

import test_app_cli_runs as app_runs
import test_gui_parity as gui

from coreglass.__main__ import build_parser

GATHER = Path(__file__).parent.parent / "fixtures" / "ncu-source-gather.csv"
KERNEL, TARGET, HEADER, *PCS = csv.reader(io.StringIO(GATHER.read_text()))
SECTORS = [i for i, column in enumerate(HEADER) if column.startswith("L2 Theoretical Sectors")]
NAMES = [HEADER[i] for i in SECTORS]
EXCESS = "L2 Theoretical Sectors Global Excessive"


def table(*rows):
    text = io.StringIO()
    csv.writer(text, quoting=csv.QUOTE_ALL).writerows(rows)
    return text.getvalue().encode()


def sectors_only(row):
    return [*row[:2], *(row[i] for i in SECTORS)]


ALONE = [sectors_only(row) for row in PCS]
HEAD = (KERNEL, TARGET, sectors_only(HEADER))
TOTALS = {EXCESS: 1920, "L2 Theoretical Sectors Global": 10880, "L2 Theoretical Sectors Global Ideal": 8960,
          "L2 Theoretical Sectors Local": 128}
NO_EXCESS = {**TOTALS, EXCESS: 0, "L2 Theoretical Sectors Global": 8960}
# the gather at 0x20 and the store at 0x30 read no more sectors than the ideal
COALESCED = [[*row[:2], *("0" if name == EXCESS else row[2 + NAMES.index("L2 Theoretical Sectors Global Ideal")]
                          if name == "L2 Theoretical Sectors Global" else cell for name, cell in zip(NAMES, row[2:]))]
             for row in ALONE]
# file -> (its bytes, the total of each sector column)
VALID = {
    "gather.csv": (GATHER.read_bytes(), TOTALS),
    "sectors.csv": (table(*HEAD, *ALONE), TOTALS),
    "coalesced.csv": (table(*HEAD, *COALESCED), NO_EXCESS),  # a zero that was measured is a result
}
MALFORMED = {
    "no-table.csv": table(KERNEL, TARGET),
    "no-rows.csv": table(*HEAD),
    "no-header.csv": table(KERNEL, TARGET, *ALONE),
    "cut-off.csv": table(*HEAD, *ALONE).split(b'"0x10"')[0] + b'"0x10","LDG',
    "text-counts.csv": table(*HEAD, *([*row[:2], *["N/A"] * len(NAMES)] for row in ALONE)),
    "negative.csv": table(*HEAD, *([*row[:2], *["-1"] * len(NAMES)] for row in ALONE)),
    "no-address.csv": table(*HEAD, *(["line 7", *row[1:]] for row in ALONE)),
}
FILES = {**{name: data for name, (data, _) in VALID.items()}, **MALFORMED}
UNREADABLE = "unrecognized receipt format"
FORMS = ({}, {"--json": True}, {"--summary": True}, {"--term": True})
GATES = ("--ci-gate", "--counter-gate")


class CudaL2SectorsExitParity(unittest.TestCase):
    def alike(self, cases):
        """Run each (form values, exit code, part of the error) on both sides, check that code, text, error and out.json
        are the same, and return what the shell gave."""
        parser, ends = build_parser(), []
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            for values, code, reason in cases:
                with self.subTest(values=values):
                    in_app, in_shell = app_runs.both(app, port, parser, Path(tmp), FILES, "xray", values)
                    self.assertEqual((in_app[0], in_shell[0]), (code, code), in_shell[2])
                    self.assertEqual(in_app, in_shell)
                    if reason:
                        self.assertIn(reason, in_shell[2])
                    else:
                        self.assertEqual(in_shell[2], "")
                    ends.append(in_shell)
        self.assertEqual(len(ends), len(cases))
        return ends

    def test_a_valid_receipt_ends_with_0_and_the_sectors_of_each_column(self):
        ends = self.alike([({"paths": [name], "--json": True}, 0, "") for name in VALID])
        for (name, (_, totals)), end in zip(VALID.items(), ends):
            with self.subTest(receipt=name):
                report = json.loads(end[1])
                self.assertEqual((report["tools"], report["skipped"]), (["nsight-compute:ncu-source-counters"], []))
                rows = {row["label"].split(" · ", 1)[1]: row["value"] for row in report["attribution"]}
                self.assertEqual({label: rows.get(label) for label in totals}, totals)
                # the gather, and not the load that reads the most sectors
                self.assertEqual(rows.get(f"{EXCESS} @ 0x20"), 1792 if totals[EXCESS] else None)

    def test_a_malformed_receipt_ends_with_2_and_no_sectors(self):
        ends = self.alike([({"paths": [name], "--json": True}, 2, f"nothing to report on. {name}: {UNREADABLE}")
                           for name in MALFORMED])
        for name, end in zip(MALFORMED, ends):
            with self.subTest(receipt=name):
                report = json.loads(end[1])
                self.assertEqual((report["attribution"], len(report["skipped"])), ([], 1))

    def test_no_form_of_the_output_changes_the_code(self):
        self.alike([({"paths": [name], **form}, code, reason) for form in FORMS
                    for name, code, reason in (("sectors.csv", 0, ""), ("text-counts.csv", 2, "nothing to report on. "))])

    def test_a_malformed_receipt_beside_a_valid_one_is_reported_as_skipped(self):
        end, = self.alike([({"paths": ["text-counts.csv", "sectors.csv"], "--json": True}, 0, "")])
        skipped, = json.loads(end[1])["skipped"]
        self.assertIn(UNREADABLE, skipped["error"])

    def test_the_gates_of_a_diff_end_alike(self):
        worse = ["coalesced.csv", "sectors.csv"]
        self.alike([
            # theoretical sectors are a place to look at and not a cost, so more of them fail no gate
            ({"--diff": worse, "--ci-gate": "0"}, 0, ""),
            # a gate that checked nothing must not pass
            ({"--diff": worse, "--counter-gate": "0"}, 3, "no kernel has counters on both sides"),
            *(({"--diff": pair, gate: "0"}, 2, f"--diff {side}: no attribution rows parsed ({UNREADABLE})")
              for gate in GATES for side, pair in (("before", ["text-counts.csv", "sectors.csv"]),
                                                   ("after", ["sectors.csv", "text-counts.csv"])))])

    def test_the_ingest_endpoint_takes_a_receipt_only_when_the_shell_ends_with_0(self):
        # POST /api/xray/ingest has no exit code: 200 stands for 0, and 400 for a refusal
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            app_runs.put(Path(tmp), FILES)
            for name in FILES:
                with self.subTest(receipt=name):
                    code = 2 if name in MALFORMED else 0
                    path = Path(tmp) / name
                    shell = subprocess.run([sys.executable, "-m", "coreglass", "xray", str(path)], cwd=app_runs.ROOT,
                                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, check=False)
                    query = urllib.parse.urlencode({"path": path})
                    status, answer = gui.call(port, f"/api/xray/ingest?{query}", {}, {app_runs.KEY: app.key})
                    self.assertEqual((shell.returncode, status), (code, 400 if code else 200), answer)
            self.assertEqual({file["name"] for file in app.xray_receipts()["files"]}, set(VALID))


if __name__ == "__main__":
    unittest.main()
