"""agx-stats and comm-trace: offline AGX compiler statistics and exchange latency between Macs (Workbook #321)."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from coreglass import __main__ as cli
from coreglass import agx_mesh

KIB64 = 64 * 1024
PREFIX = "[ggml-agx comm direct] "


def shader(stage="CS", gprs=67, scratch=0, spills=0, fills=0, threads=1024):
    """The line of agx2_stats_fprintf, which Mesa generates from src/util/shader_stats.xml."""
    return (f"{stage} shader: 2823 instrs, 2610 alu, 1308 fscib, 412 ic, 21050 code size, {gprs} gprs, 432 uniforms, "
            f"{scratch} scratch, {threads} threads, 3 loops, {spills}:{fills} spills:fills, 12 preamble inst\n")


def row(seq, start, end, size, rank=0):
    """A trace row as comm_direct.cpp prints it."""
    return (f"{PREFIX}trace rank={rank} seq={seq} enq_start=0.0 enq_mid=0.4 enq_end=0.9 mark=0.0 xchg_start={start:.1f} "
            f"xchg_end={end:.1f} bell={end:.1f} freed={end:.1f} caller_cpu=1.2 gpu=1 bytes={size}\n")


def mesh_log(*rows, rank=0, reported=None):
    return (f"{PREFIX}rank={rank} exchange: n=2\n{PREFIX}trace base rank={rank} mono_ns=10000000\n" + "".join(rows)
            + f"{PREFIX}rank={rank} exchanges={len(rows) if reported is None else reported} gpu=2 host_chunks=0\n"
            + f"{PREFIX}rank={rank} host_path_ms=0.0 large_wire=f32 chunks16=0 clamped16=0\n")


class Files(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def file(self, text, name="a.log"):
        path = self.dir / name
        path.write_text(text if isinstance(text, str) else json.dumps(text))
        return path


class ShaderStats(Files):
    def kinds(self, text, **kw):
        report = agx_mesh.shader_stats(self.file(text), **kw)
        return [f["kind"] for f in report["findings"]]

    def test_reads_registers_scratch_and_spills_of_each_shader(self):
        report = agx_mesh.shader_stats(self.file(
            "MESA: note\n" + shader(gprs=67) + shader("CL", gprs=255, scratch=8192, spills=4, fills=9, threads=384)))
        first, second = report["shaders"]
        self.assertEqual((first["shader"], first["gprs"], first["scratch_bytes_per_thread"]), ("CS 1", 67, 0))
        self.assertEqual({k: second[k] for k in ("shader", "gprs", "uniforms", "threads", "scratch_bytes_per_thread",
                                                 "spills", "fills", "instructions", "code_bytes")},
                         {"shader": "CL 2", "gprs": 255, "uniforms": 432, "threads": 384,
                          "scratch_bytes_per_thread": 8192, "spills": 4, "fills": 9, "instructions": 2823,
                          "code_bytes": 21050})
        self.assertEqual((report["max_gprs"], report["min_threads"], report["max_scratch_bytes_per_thread"],
                          report["spills"], report["fills"], report["ok"]), (255, 384, 8192, 4, 9, False))
        self.assertEqual([(f["kind"], f["shader"]) for f in report["findings"]], [("spill", "CL 2")])

    def test_scratch_without_spills_is_not_a_spill(self):
        self.assertEqual(self.kinds(shader(scratch=512)), [])
        self.assertEqual(self.kinds(shader(fills=1)), ["spill"])

    def test_a_refused_shader_is_missed_only_without_expect(self):
        log = shader() + "q4_matvec: unsupported instruction\n"
        self.assertEqual(self.kinds(log), [])
        self.assertEqual(self.kinds(log, expect=2), ["count"])
        self.assertEqual(self.kinds(log, expect=1), [])

    def test_a_cut_or_prefixed_line_never_passes(self):
        self.assertEqual(self.kinds(shader() + shader()[:60]), ["incomplete"])
        self.assertEqual(self.kinds(shader() + "[worker 3] " + shader()), ["unread"])
        self.assertEqual(self.kinds("[worker 3] " + shader()), ["unread"])

    def test_other_gpus_are_not_counted(self):
        radv = "*** SHADER STATS ***\nVGPRs: 24\nSpilled VGPRs: 3\nCode size: 100\n********************\n"
        intel = "CS SIMD32 shader: 1054 instrs, 12656 code size, 6:6 spills:fills, 1024 scratch memory size\n"
        report = agx_mesh.shader_stats(self.file(radv + intel + shader()))
        self.assertEqual((len(report["shaders"]), report["findings"]), (1, []))
        self.assertEqual(self.kinds(radv + "[w] " + shader() + shader()), ["unread"])
        with self.assertRaisesRegex(ValueError, "no AGX shader statistics"):
            agx_mesh.shader_stats(self.file(radv + intel))


class CommTrace(Files):
    def report(self, *texts, link="tb4"):
        return agx_mesh.comm_report([f"{link}={self.file(t, f'{i}.log')}" for i, t in enumerate(texts)])["traces"]

    def test_64_kib_is_small_and_one_byte_more_is_large(self):
        trace, = self.report(mesh_log(row(0, 0, 40, KIB64), row(1, 50, 150, KIB64 + 1), row(2, 160, 180, 64),
                                      row(3, 190, 220, 64)))
        self.assertEqual((trace["link"], trace["rank"]), ("tb4", 0))
        small, large = trace["small"], trace["large"]
        self.assertEqual((small["count"], small["bytes"], small["p50_us"], small["max_us"]), (3, KIB64 + 128, 30.0, 40.0))
        self.assertEqual((large["count"], large["p50_us"]), (1, 100.0))
        self.assertAlmostEqual(large["payload_gb_s"], (KIB64 + 1) / 100e-6 / 1e9)

    def test_p99_needs_100_exchanges(self):
        rows = [row(i, 1000 * i, 1000 * i + i + 1, 64) for i in range(100)]
        self.assertIsNone(self.report(mesh_log(*rows[:99]))[0]["small"]["p99_us"])
        small = self.report(mesh_log(*rows))[0]["small"]
        self.assertEqual((small["p50_us"], small["p99_us"], small["max_us"]), (50.0, 99.0, 100.0))

    def test_an_empty_bucket_is_null_not_zero(self):
        large = self.report(mesh_log(row(0, 0, 5, 64)))[0]["large"]
        self.assertEqual((large["count"], large["p50_us"], large["payload_gb_s"]), (0, None, None))

    def test_ranks_stay_apart(self):
        first, second = self.report(mesh_log(row(0, 0, 10, 64)), mesh_log(row(0, 0, 30, 64, rank=1), rank=1))
        self.assertEqual((first["small"]["p50_us"], second["small"]["p50_us"]), (10.0, 30.0))
        with self.assertRaisesRegex(ValueError, "given twice"):
            self.report(mesh_log(row(0, 0, 10, 64)), mesh_log(row(0, 0, 10, 64)))

    def test_partial_or_mixed_traces_are_refused(self):
        a, b = row(0, 0, 10, 64), row(1, 20, 30, 64)
        for name, text in {
            "no summary": mesh_log(a, b).split(f"{PREFIX}rank=0 exchanges")[0],
            "rows missing": mesh_log(a, reported=2),
            "no base": a + b,
            "cut row": mesh_log(a, b[:-10] + "\n"),
            "repeated sequence": mesh_log(a, a),
            "two ranks": mesh_log(a, row(1, 20, 30, 64, rank=1)),
            "two runs": mesh_log(a) + mesh_log(b),
            "ends before it starts": mesh_log(row(0, 10, 5, 64)),
            "no exchanges": mesh_log(),
            "nothing": "hello\n",
        }.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.report(text)

    def test_json_covers_other_links_and_overlap_is_not_counted_twice(self):
        doc = {"schema": agx_mesh.TRACE_SCHEMA, "rank": 1, "exchanges": [
            {"start_us": 0, "end_us": 100, "bytes": 1_000_000}, {"start_us": 50, "end_us": 150, "bytes": 1_000_000},
            {"start_us": 60, "end_us": 70, "bytes": 1_000_000}]}
        large = self.report(json.dumps(doc), link="rdma")[0]["large"]
        self.assertAlmostEqual(large["payload_gb_s"], 3_000_000 / 150e-6 / 1e9)
        for bad in ({"schema": "x"}, {"rank": True}, {"rank": -1}, {"exchanges": []}, {"exchanges": [1]},
                    {"exchanges": [{"start_us": 0, "end_us": 1, "bytes": 1.5}]},
                    {"exchanges": [{"start_us": 0, "end_us": None, "bytes": 1}]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.report(json.dumps({**doc, **bad}))

    def test_the_link_label_is_required(self):
        path = self.file(mesh_log(row(0, 0, 10, 64)))
        for source in (str(path), f"={path}", "tb4="):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "LINK=FILE"):
                agx_mesh.comm_report([source])


class Cli(Files):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                cli.main([str(a) for a in argv])
                code = 0
            except SystemExit as exc:
                code = exc.code or 0
        return code, out.getvalue(), err.getvalue()

    def test_agx_stats(self):
        self.assertEqual(self.run_cli("agx-stats", self.file(shader()))[0], 0)
        self.assertEqual(self.run_cli("agx-stats", self.file(shader()), "--expect", 2)[0], 1)
        self.assertEqual(self.run_cli("agx-stats", self.file("nothing"))[0], 2)
        self.assertEqual(self.run_cli("agx-stats", self.dir / "missing.log")[0], 2)
        code, out, _ = self.run_cli("agx-stats", self.file(shader(spills=4, scratch=64)), "--json")
        self.assertEqual((code, json.loads(out)["schema"]), (1, agx_mesh.SHADER_SCHEMA))

    def test_comm_trace(self):
        path = self.file(mesh_log(row(0, 0, 40, 64)))
        code, out, _ = self.run_cli("comm-trace", f"tb4={path}")
        self.assertEqual(code, 0)
        self.assertRegex(out, r"tb4 +0 +<=64 KiB +1 +40\.0 +- +40\.0")
        self.assertRegex(out, r"tb4 +0 +>64 KiB +0 +- +- +- +-")
        self.assertEqual(json.loads(self.run_cli("comm-trace", f"tb4={path}", "--json")[1])["small_max_bytes"], 65536)
        self.assertEqual(self.run_cli("comm-trace", path)[0], 2)


if __name__ == "__main__":
    unittest.main()
