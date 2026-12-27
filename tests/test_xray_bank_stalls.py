"""Distinguish PC samples, shared traffic, and explicit register-bank events."""

import json
import tempfile
import unittest
from pathlib import Path

from coreglass import ncu_source, xray, xray_schema


FIXTURES = Path(__file__).parent / "fixtures"
SOURCE = FIXTURES / "receipts" / "ncu-source-hgt.csv"
METAL = FIXTURES / "xray" / "metal-counters-gpudebug.json"


def read_text(text, suffix):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / ("input" + suffix)
        path.write_text(text, encoding="utf-8")
        return xray.parse(path)


class SourcePage(unittest.TestCase):
    def test_recorded_csv_preserves_sass_pcs_and_sampling_populations(self):
        # Public native output, cited in fixtures/ncu-source-hgt-NOTICE.txt.
        report = xray.ingest([SOURCE])
        self.assertEqual(report["skipped"], [])
        self.assertEqual(xray_schema.report_findings(report), [])
        self.assertEqual(report["tools"], ["nsight-compute:ncu-source-counters"])
        rows = {row["label"].split(" · ", 1)[1]: row for row in report["attribution"]}
        self.assertEqual(rows["Warp samples (all cycles)"]["value"], 74)
        self.assertEqual(rows["Warp samples (not issued)"]["value"], 69)
        self.assertEqual(rows["Warp samples (not issued) @ 0x7fc48541d910"]["value"], 27)
        self.assertTrue(rows["Warp samples (all cycles) @ 0x7fc48541d900"]["note"].startswith("IMAD.MOV.U32 R1"))
        self.assertEqual(rows["Shared-memory excessive wavefronts"]["value"], 0)
        self.assertNotIn("Register-file bank conflicts", rows)
        self.assertTrue(all(row["prov"] == "measured" and "share" not in row for row in rows.values()))

    def test_same_pc_on_two_targets_and_ptx_source_cannot_merge(self):
        text = '''"Kernel Name","gemm"
"CC","8.0"
"Address","Source","stall_long_sb","stall_long_sb (Not Issued)","L1 Wavefronts Shared Excessive"
12,"ld.shared.b32 %r2, [%r1];",999,999,999
0x30,"ld.shared.b32 %r5, [%r3];",999,999,999
0x10,"@P0 LDS R2, [R1]",20,17,0
0x20,"BAR.SYNC 0",0,-,-
"Kernel Name","gemm"
"Architecture","sm_121"
"Address","Source","smsp__pcsamp_warps_issue_stalled_long_scoreboard","smsp__pcsamp_warps_issue_stalled_long_scoreboard_not_issued","Register File Bank Conflicts"
0x10,"LDSM.16.M88.4 R2, [R1]",3,2,4
'''
        record = read_text(text, ".csv")
        rows = {row["label"]: row for row in record["attribution"]}
        old = "gemm sm_80 [source 1] · "
        new = "gemm sm_121 [source 2] · "
        self.assertEqual(rows[old + "Warp samples (all cycles): long_scoreboard"]["value"], 20)
        self.assertEqual(rows[new + "Warp samples (all cycles): long_scoreboard"]["value"], 3)
        self.assertEqual(rows[new + "Warp samples (not issued): long_scoreboard"]["value"], 2)
        self.assertEqual(rows[old + "Shared-memory excessive wavefronts"]["unit"], "wavefronts")
        self.assertNotIn(old + "Register-file bank conflicts", rows)
        self.assertEqual(rows[new + "Register-file bank conflicts"]["value"], 4)

    def test_hotspots_use_most_sampled_pcs_without_losing_totals(self):
        text = 'Address,Source,stall_wait\n' + ''.join(f'{pc:#x},IADD3 R0,{pc}\n' for pc in range(1, 11))
        scope, = ncu_source.parse(text + '0xa,IADD3 R0,10\n')
        total, *top = list(ncu_source.rows([scope]))
        self.assertEqual(total[1], 55)
        self.assertEqual([row[1] for row in top], [10, 9, 8, 7, 6])
        self.assertEqual(scope.duplicate_pcs, 1)

    def test_launch_details_keep_bank_operations_and_sample_units(self):
        text = '''ID,Kernel Name,CC,Metric Name,Metric Unit,Metric Value
0,gemm,12.1,l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum,conflicts,13
0,gemm,12.1,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,conflicts,11
0,gemm,12.1,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,conflicts,2
0,gemm,12.1,register_file_bank_conflicts,%,40
0,gemm,12.1,smsp__pcsamp_warps_issue_stalled_long_scoreboard,samples,30
0,gemm,12.1,smsp__pcsamp_warps_issue_stalled_long_scoreboard_not_issued,samples,9
0,gemm,12.1,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,,4.2
'''
        record = read_text(text, ".csv")
        rows = {row["label"].split(" · ", 1)[1]: (row["value"], row["unit"]) for row in record["attribution"]}
        self.assertEqual(rows["Shared-memory bank conflicts"], (13, "conflicts"))
        self.assertEqual(rows["Shared-memory bank conflicts (loads)"], (11, "conflicts"))
        self.assertEqual(rows["Shared-memory bank conflicts (stores)"], (2, "conflicts"))
        self.assertNotIn("Register-file bank conflicts", rows)
        self.assertEqual(rows["Warp PC samples (all cycles): long_scoreboard"], (30, "samples"))
        self.assertEqual(rows["Warp PC samples (not issued): long_scoreboard"], (9, "samples"))
        self.assertEqual(rows["Warp state: long_scoreboard"], (4.2, "warp cycles/issue-active cycle"))


class MetalBanks(unittest.TestCase):
    def test_real_m5_receipt_has_stall_points_not_register_bank_counts(self):
        rows = {row["label"]: row for row in xray.parse(METAL)["attribution"]}
        stall = rows["Neural Accelerator stall points"]
        self.assertEqual((stall["value"], stall["unit"]), (1.56, "points"))
        self.assertNotIn("share", stall)
        self.assertEqual(rows["Register Pressure Influence"]["value"], 0)
        self.assertNotIn("Register-file bank conflicts", rows)
        self.assertNotIn("Instruction Throughput stall points", rows)  # aggregate, not a single unit

    def test_explicit_metal_register_and_threadgroup_event_counts(self):
        doc = json.loads(METAL.read_text())
        doc["counters"].update({
            "registers--register_file_bank_conflicts": {"average": 0, "unit": "events"},
            "memory--threadgroup_memory_bank_conflicts": {"average": 36, "unit": "conflicts"},
        })
        rows = {row.get("counter"): row for row in read_text(json.dumps(doc), ".json")["attribution"]}
        rf, tg = (rows[key] for key in ("register_file_bank_conflicts", "threadgroup_memory_bank_conflicts"))
        self.assertEqual((rf["value"], tg["value"]), (0, 36))
        self.assertIn("average", tg["note"])
        doc["counters"]["registers--register_file_bank_conflicts"]["unit"] = "%"
        counters = {row.get("counter") for row in read_text(json.dumps(doc), ".json")["attribution"]}
        self.assertNotIn("register_file_bank_conflicts", counters)
        self.assertIn("threadgroup_memory_bank_conflicts", counters)
