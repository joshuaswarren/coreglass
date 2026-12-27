"""The substring gates in the text-parser battery.

Every gate skips work only when a literal the matcher requires is absent, so
the boundary to pin is two-sided: text carrying the marker still claims, and
text without it refuses exactly as an unscanned file always did."""
import tempfile
import unittest
from pathlib import Path

from coreglass import ggml_timings, token_ab, xray


class AneTextGate(unittest.TestCase):
    EXEC = "run exec ms over 4 calls: min 1.0 p10 1.0 p25 1.0 median 2.0 p75 3.0 p90 3.0 p99 3.0 max 4.0"

    def test_exec_line_claims(self):
        rec = xray._ane_text(self.EXEC, "run.log")
        self.assertEqual(rec["kind"], "exec-time")
        self.assertEqual(rec["attribution"][0]["value"], 2.0)

    def test_markers_absent_refuses(self):
        self.assertIsNone(xray._ane_text("a log with no ane summary at all", "run.log"))

    def test_marker_in_unrelated_context_still_refuses(self):
        # the gate only guards the scan; a marker that matches nothing yields
        # the same record as before — None, never an empty claim.
        self.assertIsNone(xray._ane_text("note: exec ms over is a phrase here", "run.log"))

    def test_wall_only_claims(self):
        rec = xray._ane_text("pipeline wall 10.0 ms for 4 calls = 2.5 ms/call throughput (400.0 calls/s)",
                             "run.log")
        self.assertEqual(rec["attribution"][0]["value"], 400.0)


class PprofTextGate(unittest.TestCase):
    def test_pipe_rows_claim(self):
        text = ("| 1 | `work` | 40.0 | 40.0 | 50.0 | `f.c:1` |\n"
                "| 2 | `rest` | 10.0 | 10.0 | 20.0 | `g.c:2` |")
        rec = xray._cpuxray_pprof_text(text, "pprof.md")
        self.assertEqual(rec["meta"]["functions"], 2)

    def test_no_pipes_refuses(self):
        self.assertIsNone(xray._cpuxray_pprof_text("plain text without a table", "pprof.md"))


class RingTimelineGate(unittest.TestCase):
    RING = "2 300 310 320\n1 100 110 120"

    def test_digit_rows_claim(self):
        rec = xray._ring_timeline(self.RING, Path("ane_timeline"))
        self.assertEqual(rec["kind"], "ring-timeline")

    def test_nondigit_line_refuses(self):
        self.assertIsNone(xray._ring_timeline("2 300 310 320\nnope", Path("dump")))

    def test_single_row_still_refuses(self):
        self.assertIsNone(xray._ring_timeline("1 100 110 120", Path("dump")))


class EngineStatsGate(unittest.TestCase):
    def test_kv_rows_claim(self):
        rec = xray._engine_stats("busy_ns 5\njobs 2\npstate 3\n", Path("agx_stats"))
        self.assertEqual(rec["meta"]["keys"], 3)

    def test_text_ending_in_letters_refuses(self):
        self.assertIsNone(xray._engine_stats("alpha beta\ngamma delta\nzeta eta\n", Path("agx_stats")))


class AneCallsGate(unittest.TestCase):
    def test_tab_rows_claim(self):
        text = "\n".join(f"p\t{s}\t1\t{s + 2}.5\t{s + 1}.0" for s in range(4))
        rec = xray._ane_calls(text, "timings.tsv")
        self.assertEqual(rec["kind"], "call-timeline")

    def test_spaces_only_refuses(self):
        self.assertIsNone(xray._ane_calls("p 0 1 2.5 1.0\np 1 1 3.5 1.0", "timings.tsv"))


class HkAnatomyGate(unittest.TestCase):
    def test_header_and_record_claim(self):
        text = ("# hk frame anatomy pid=1 chip=agx(0x1) ts_hz=1 every=1 ts=0 ring_recs=1\n"
                "S s=1 q=0 pt=0 cmds=1 recs=1 dropped=0 cpu_ns=5 result=0")
        rec = xray._hk_anatomy(text, "hk.log")
        self.assertEqual(rec["kind"], "frame-anatomy")

    def test_unmodeled_field_on_record_line_survives(self):
        # fields the grammar does not model are recorded verbatim; the "="
        # gate must not drop them.
        text = ("# hk frame anatomy pid=1 chip=agx(0x1) ts_hz=1 every=1 ts=0 ring_recs=1\n"
                "S s=1 q=0 pt=0 cmds=1 recs=1 dropped=0 cpu_ns=5 result=0 pet=9")
        rec = xray._hk_anatomy(text, "hk.log")
        unknowns = rec.get("evidence", {}).get("unknowns", [])
        self.assertTrue(any("pet" in str(u) for u in unknowns))

    def test_no_markers_refuses(self):
        self.assertIsNone(xray._hk_anatomy("an ordinary log line\nanother", "hk.log"))


class PerfCsvGate(unittest.TestCase):
    def test_digit_rows_claim(self):
        text = "1.5,ms,task-clock,1.0,100.0\n2, ,cpu-cycles,1.0,100.0"
        rows = xray._perf_csv_rows(text)
        self.assertEqual(len(rows[0]), 2)

    def test_not_counted_rows_claim(self):
        text = "<not counted>,ms,task-clock,1.0,100.0\n<not counted>, ,cpu-cycles,1.0,100.0"
        rows = xray._perf_csv_rows(text)
        self.assertEqual(len(rows[0]), 2)
        self.assertTrue(all(r["bad"] for r in rows[0]))

    def test_leading_letters_refuse(self):
        self.assertIsNone(xray._perf_csv_rows("a,b,c,d,e\nf,g,h,i,j"))


class CudaTextGate(unittest.TestCase):
    def test_ptxas_block_claims(self):
        text = ("Compiling entry function 'k' for 'sm_90'\n"
                "Function properties for k\n"
                "Used 10 registers, 24 bytes smem")
        rec = xray._cuda_ptxas_sass_text(text, "ptxas.log")
        self.assertEqual(rec["kind"], "ptxas-sass")
        self.assertEqual(rec["meta"]["kernels"], 1)

    def test_token_free_text_refuses(self):
        self.assertIsNone(xray._cuda_ptxas_sass_text("unrelated words here", "x.log"))


class TokenAbGate(unittest.TestCase):
    def test_row_and_trace_claim(self):
        text = ("== decode 1 arm a load 5\n"
                "x | a | 1.0 | 2.0 | True\n"
                "trace arm a: 3 dispatches, 1 submissions per decode token")
        runs = token_ab.parse(text)
        self.assertEqual(len(runs), 1)

    def test_no_markers_refuses(self):
        self.assertIsNone(token_ab.parse("nothing tabular here"))


class GgmlTimingsGate(unittest.TestCase):
    def test_block_claims(self):
        text = "Vulkan Timings:\nADD: 2 x 1.0 us = 2.0 us\nTotal time: 2.0 us.\n"
        self.assertEqual(len(ggml_timings.parse(text)["reports"]), 1)

    def test_no_vulkan_refuses(self):
        self.assertIsNone(ggml_timings.parse("other profiler output"))


class OnedispGate(unittest.TestCase):
    def test_marker_claims(self):
        rec = xray._onedisp_text("SDPA-ONEDISP refuse=shape q=4 kv=8", "dbg.log")
        self.assertEqual(rec["meta"]["refused_calls"], 1)

    def test_no_marker_refuses(self):
        self.assertIsNone(xray._onedisp_text("debug output", "dbg.log"))


class ParseDigitRawGate(unittest.TestCase):
    def _parse(self, text):
        with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
            f.write(text)
            f.flush()
            return xray.parse(Path(f.name))

    def test_digit_stream_claims_ane_raw(self):
        rec = self._parse("\n".join(str(i) for i in range(20)))
        self.assertEqual((rec["tool"], rec["kind"]), ("ane-run", "exec-time-raw"))

    def test_indented_digit_stream_still_claims(self):
        rec = self._parse("  \n".join(str(i) for i in range(20)))
        self.assertEqual((rec["tool"], rec["kind"]), ("ane-run", "exec-time-raw"))

    def test_mixed_stream_refuses_raw(self):
        self.assertIsNone(self._parse("1 2 3 x 4 5"))


if __name__ == "__main__":
    unittest.main()
